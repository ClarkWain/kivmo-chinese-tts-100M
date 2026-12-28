"""CPU or CUDA inference. No training dependencies, external dictionaries or other model files."""
from pathlib import Path
import sys
from contour import Relative,propose
import json,lzma,os,argparse,wave,math
import torch,numpy as np
from safetensors import safe_open
from int8_weights import read_weights, default_model
from cadence import Cadence as Model, echo_positions
from lexicon import Lexicon,language_word
from sequence import STYLE,SPEED,encode_units,factors
from normalizer import clean
from q_control import locate,adjust_time
from vocoder import Vocoder,RATE
MAX_BYTES=100000000
def weight(x):return 1 if not language_word(x[0]) else max(1.,len(x[1])*.42)
marks=['','。','!','?',',','、',':',';','—']
def phrases(units,limit=30):
    a=0
    while a<len(units):
        total=0;cut=None
        for i in range(a,len(units)):
            item=units[i];total+=weight(item)
            if item[2] in (1,2,3) and (i+1==len(units) or total>=6):cut=i+1;break
            if item[2] and total>=9:cut=i+1
            if total>=limit:
                if cut is None or total>limit+5:cut=i+1
                break
        if i+1==len(units) and total<limit+3:cut=i+1
        if not cut:cut=i+1
        yield units[a:cut]
        a=cut
class KivmoTTS:
    def __init__(self,bundle,device='cpu'):
        if Path(bundle).stat().st_size>MAX_BYTES:raise ValueError('文件超过一亿字节')
        with safe_open(str(bundle),framework='pt',device='cpu') as f:
            assert f.metadata()['arch']=='Serena100-J'
            self.config=json.loads(f.metadata()['config'])
            self.lex=Lexicon(f.get_tensor('lex').numpy().tobytes())
            self.words=json.loads(lzma.decompress(f.get_tensor('words').numpy().tobytes()))
            model=read_weights(f,'tts.')
            voc=read_weights(f,'voc.')
            rel=read_weights(f,'rel.')
        self.relative=Relative()
        self.relative.load_state_dict(rel,strict=True)
        self.relative.eval().to(device)
        self.dev=device;self.first_en=min(i for k,i in self.lex.vocab.items() if k.startswith('e_'))
        self.net=Model(len(self.lex.vocab)+4,max(self.words.values(),default=1)+1)
        self.net.focus_coeff=self.config.get('focus',[0.,0.,0.])
        self.net.focus_words=[]
        self.net.load_state_dict(model,strict=True);self.net.eval().to(device)
        self.decoder=Vocoder()
        self.decoder.load_state_dict({k:v.float() for k,v in voc.items()},strict=True)
        self.decoder.eval().to(device)
    def segment(self,text):
        s=clean(text);out=[]
        for group in phrases(self.lex.parse(s,True)):
            t=group
            out.append((t,group[-1][2]))
        return s,out
def balanced(units,width=42):
    a=0;total=len(units)
    while a<total:
        n=0;options=[];j=a
        while j<total:
            n+=weight(units[j]);p=units[j][2]
            j+=1
            if p:
                strength=6 if p in (1,2,3) else 2 if p in (6,7,8) else 0
                options.append((abs(n-.79*width)-strength,j))
            if n>=width:break
        if j==total:cut=j
        elif options:
            good=[o for o in options if o[1]>a+2]
            cut=min(good or options)[1]
        else:cut=j
        if cut<=a:raise ValueError('分句失败')
        yield (a,cut);a=cut
# Modest duration calibration determined on the training-side teacher holdback only.
ART={'kids':1.060,'reading':1.036,'comfort':1.043,'news':1.011,'host':1.014,'neutral':1.017,'chat':1.005,'serious':.989,'notice':.987,'surprise':.978}
class Passage(KivmoTTS):
    def units(self,text):
        spoken=clean(text)
        return spoken,self.lex.parse(spoken,True)
    @torch.inference_mode()
    def generate(self,seq,ctrl,style,rate,seed,opts):
        v=self.net;classes=v.classes(seq,self.first_en)
        z,clock,tint=v.encode(seq,ctrl)
        d=v.durations(clock,classes,rate)
        mark=seq[:,:,3]
        pause=classes==1;spoken=classes>=4
        # Carry fractional duration rounding across the utterance.
        factor=ART.get(style,1.)
        scale=torch.where(pause,torch.where(mark==4,1.10,torch.where(mark==5,1.22,torch.where(mark==6,1.15,1.0))),torch.where(spoken,factor,1.0))
        run=(d.float()*scale).cumsum(1).round().long()
        d=run.diff(dim=1,prepend=run.new_zeros((1,1))).clamp_min(1)
        d=adjust_time(d,v.focus_words,v.focus_coeff)
        n=int(d.sum());length=(n+3)//4*4
        if not 12<=length<=4500:raise ValueError('请按短句输入')
        cond,_,_,valid,_,_=v.aligned(z,d,tint,length)
        gen=torch.Generator(device='cpu').manual_seed(seed)
        y=torch.randn(1,length,100,generator=gen).to(seq.device)*opts['temp']*valid[:,:,None]
        pair=torch.cat((cond,torch.zeros_like(cond)))
        steps=int(opts['steps'])
        for i in range(steps):
            tau=torch.full((2,),i/steps,device=y.device)
            a,b=v.velocity(y.expand(2,-1,-1),tau,pair,valid.expand(2,-1)).chunk(2)
            y=(y+(b+opts['guidance']*(a-b))/steps)*valid[:,:,None]
        return ((y[0,:n]*v.std)+v.mean).clamp(-16.,5.),d[0].tolist()
    @torch.inference_mode()
    def synth(self,text,style='neutral',speed='normal',seed=85153,rate=1.,**opts):
        if not .65<=rate<=1.5:raise ValueError('rate 超出范围')
        opts=self.config['inference']|opts;ctrl=torch.tensor([factors(style,speed)],device=self.dev)
        spoken,units=self.units(text);segments=[];pieces=[];prior=None
        if 7<=len(units)<=12 and all(not language_word(v[0]) for v in units):
            opts['temp']*=.5
        positions=echo_positions(units);focus=locate(units)
        blocks=list(balanced(units))
        views=[None]*len(blocks)
        self.net.shift=None
        updates=[None]*len(blocks)
        if len(blocks)>1:
            updates,views=propose(sys.modules[__name__],self,text,style,speed,rate)
        for i,(a,b) in enumerate(blocks):
            self.net.views=views[i]
            left=max(a-6,0);right=min(b+6,len(units))
            group=units[left:right]
            seq,off,sizes,words=encode_units(self.lex,group,self.words)
            tokens=torch.tensor([seq],device=self.dev)
            self.net.focus_words=[(off[x-left],off[y-1-left]+sizes[y-1-left]) for x,y in focus if left<=x and y<=right]
            self.net.cues=[]
            for j in positions:
                if left+3<=j<right:
                    ix=torch.tensor(off[j-left-3:j-left+1],device=self.dev)
                    self.net.cues.append((ix,tokens[0,ix,1],ctrl[0,0],ctrl[0,1]))
            self.net.shift=updates[i]
            try:
                mel,d=self.generate(tokens,ctrl,style,rate,(seed+i*7919)%(2**32),opts)
            finally:
                self.net.shift=None
            at=np.cumsum([0]+d)
            lo=off[a-left];hi=off[b-left-1]+sizes[b-left-1]
            s=0 if a==0 else int(at[lo]);e=len(mel) if b==len(units) else int(at[hi])
            if prior is not None:
                incoming=mel[int(at[lo-1]):s] if seq[lo-1][0]==1 else mel[:0]
                if len(incoming) and len(prior):
                    n=round((len(incoming)+len(prior))/2)
                    # Bridge within the nonlexical pause, never across speech onsets.
                    p=torch.nn.functional.interpolate(prior.T[None],size=n,mode='linear',align_corners=False)[0].T
                    q=torch.nn.functional.interpolate(incoming.T[None],size=n,mode='linear',align_corners=False)[0].T
                    u=torch.linspace(0,1,n,device=self.dev).reshape(-1,1)
                    pieces.append(torch.lerp(p,q,u*u*(3-2*u)))
            pieces.append(mel[s:e])
            if b<len(units):
                prior=mel[e:int(at[hi+1])] if seq[hi][0]==1 else mel[:0]
            segments.append(dict(words=words[a-left:b-left],frames=d[lo:hi],punct=units[b-1][2]))
        mel=torch.cat(pieces)
        if len(mel)<=3600:
            y=self.decoder(mel[None])[0].cpu().numpy()
        else:
            # The decoder uses at most 27 frames of context. Decode the spectral stream with guard bands.
            out=[]
            for a in range(0,len(mel)-1,2400):
                lo=max(0,a-40);b=min(a+2400,len(mel)-1);hi=min(len(mel),b+41)
                wave=self.decoder(mel[None,lo:hi])[0]
                out.append(wave[(a-lo)*256:(b-lo)*256].cpu().numpy())
            y=np.concatenate(out)
        if not np.isfinite(y).all() or abs(y).max()<.003:raise ArithmeticError('输出无效')
        return y*(.91/max(.08,float(abs(y).max()))),dict(spoken=spoken,segments=segments)


KivmoTTS=Passage
def write_audio(path,y):
    if Path(path).suffix.lower()!='.wav':raise ValueError('需要 WAV 输出路径')
    if Path(path).exists():raise FileExistsError(path)
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,RATE,0,'NONE','NONE'))
        f.writeframes((y.clip(-1,1)*32767).round().astype('<i2').tobytes())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('text',nargs='?')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--model',type=Path,help='Explicit FP16 or INT8 safetensors file')
    group.add_argument('--int8',action='store_true',help='Use kivmo-tts-int8.safetensors')
    p.add_argument('--style',choices=STYLE,default='neutral');p.add_argument('--speed',choices=SPEED,default='normal')
    p.add_argument('--rate',type=float,default=1.);p.add_argument('--seed',type=int,default=85153)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--out',type=Path,default=Path('kivmo-tts.wav'))
    a=p.parse_args();torch.set_num_threads(4)
    s=KivmoTTS(a.model or default_model(a.int8),a.device)
    y,info=s.synth(a.text or input('请输入文本\n'),style=a.style,speed=a.speed,rate=a.rate,seed=a.seed)
    write_audio(a.out,y);print(a.out,len(y)/RATE)





