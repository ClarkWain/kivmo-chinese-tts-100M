from speak_j import KivmoTTS,write_audio,STYLE,SPEED,Path,torch,RATE
from datetime import datetime
from int8_weights import default_model
import argparse
torch.set_num_threads(4)
base=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--int8',action='store_true')
weights=default_model(parser.parse_args().int8)
names=['自然','聊天','新闻','朗读','主持','儿童故事','播报','惊喜','安慰','严肃']
print(f"{weights.name} · 本机朗读。按回车使用默认值，空文本退出。")
model=KivmoTTS(weights)
while True:
    text=input("输入文本 > ").strip()
    if not text:break
    print("  ".join(f"{i} {s}" for i,s in enumerate(names)))
    try:
        style=int(input("风格，默认 0 > ") or 0)
        speed=int(input("0 正常   1 慢速   2 快速 > ") or 0)
        if style not in range(len(STYLE)) or speed not in range(len(SPEED)):raise ValueError("请使用列出的编号")
        y,meta=model.synth(text,STYLE[style],SPEED[speed])
        dest=base/("kivmo-tts-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".wav")
        write_audio(dest,y)
        print(meta['spoken'], "  ",round(len(y)/RATE,2),"秒，已保存至",dest)
    except (ValueError,ArithmeticError) as exc:print(exc)
