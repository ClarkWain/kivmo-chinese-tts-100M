---
language:
  - zh
pipeline_tag: text-to-speech
tags:
  - pytorch
  - safetensors
  - mandarin
  - speech-synthesis
  - knowledge-distillation
  - int8
---

# Kivmo Chinese TTS 100M · V1

**[▶ 听《雨停了》](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/reading.wav)**　·　[试听 V2](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2#试听)　·　[Hugging Face](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M)

**[在线体验 kivmo-tts](https://huggingface.co/spaces/eieihihi/kivmo-tts)**　输入文字即可试听并下载 WAV，无需安装。支持 FP16 和 INT8，每次最多 200 字。

**kivmo-tts 是一个能在 CPU 上离线朗读普通话的语音合成模型。** 约 4,931 万参数，提供 99.78 MB 的 FP16 原版和 50.85 MB 的 INT8 量化版。两版都内含声码器和发音词典。输入一段文字，选好风格和语速，就能生成 24 kHz 的 WAV 音频。

我想把自己常用的 Serena 声音放进一个不到 100 MB 的模型里，让普通电脑也能读故事、播通知、念一段带数字和英文的消息。这个项目以 Qwen3-TTS 为教师，独立设计并训练了一个小型学生模型。推理时无需加载教师、提供参考录音或连接云服务。

## 选择权重

两种权重共用同一套代码。只需下载其中一个，和仓库根目录的 Python 文件放在一起。

| 版本 | 权重文件 | 文件大小 | 下载 |
| --- | --- | ---: | --- |
| FP16 原版 | `kivmo-tts.safetensors` | 99.78 MB | [Hugging Face](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M/resolve/main/kivmo-tts.safetensors) · [GitHub](https://raw.githubusercontent.com/ClarkWain/kivmo-chinese-tts-100M/main/kivmo-tts.safetensors) |
| INT8 量化版 | `kivmo-tts-int8.safetensors` | 50.85 MB | [Hugging Face](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M/resolve/main/kivmo-tts-int8.safetensors) · [GitHub](https://raw.githubusercontent.com/ClarkWain/kivmo-chinese-tts-100M/main/kivmo-tts-int8.safetensors) |

INT8 版的文件缩小了 **49.04%**。二维和三维权重按输出通道对称量化，每个通道保存一个 FP16 缩放系数。一维参数和词典保持原样。加载时权重还原为浮点数，沿用原有推理流程。主要收益是减少下载量和磁盘占用，运行内存和速度没有同比改善的保证。

## 先听听声音

> 你看，天边那颗星星又亮起来了！

**惊喜**　[▶ FP16 · 3.00 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/surprise.wav)　[▶ INT8 · 3.02 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/surprise.wav)

**安慰**　[▶ FP16 · 3.36 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/comfort.wav)　[▶ INT8 · 3.37 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/comfort.wav)

每一对样音使用相同的输入、风格、常速和随机种子（85153），由 CPU 直接合成，保留原始输出。点击 ▶ 可直接试听。需要原始文件时，可到 [样音目录](https://github.com/ClarkWain/kivmo-chinese-tts-100M/tree/main/samples) 下载 WAV。

| 场景 | FP16 | INT8 | 输入文字 |
| --- | ---: | ---: | --- |
| 日常聊天 | [▶ 5.67 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/chat.wav) | [▶ 5.67 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/chat.wav) | 姐姐，你先别关灯。爸爸说，今晚能从阳台上看见流星。 |
| 儿童故事 | [▶ 9.22 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/kids.wav) | [▶ 9.25 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/kids.wav) | 小狐狸蹲在岸边，突然听见有人喊它的名字。它竖起耳朵，那声音又从桥底下传了过来。 |
| 新闻播报 | [▶ 5.54 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/news.wav) | [▶ 5.54 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/news.wav) | 上半场比分是12:10，下半场将在19:30开始。 |
| 散文朗读 | [▶ 6.77 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/reading.wav) | [▶ 6.79 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/reading.wav) | 雨停了。屋檐上的水珠一颗一颗落下来，正好敲在窗台那只空花盆里。 |
| 中英混读 | [▶ 3.42 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/neutral.wav) | [▶ 3.43 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/neutral.wav) | 请打开 WiFi，把 PDF 文件发给我。 |
| 候车广播 | [▶ 18.21 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/notice.wav) | [▶ 18.24 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M@audio/samples/int8/notice.wav) | 各位旅客，晚上好。受大雾影响，发往江州的列车改在12B站台检票，预计19:35发车。候车室在二楼，您可以乘电梯到达。带小朋友出行的旅客，请照看好孩子。祝您旅途愉快。 |

## 快速开始

从 [GitHub](https://github.com/ClarkWain/kivmo-chinese-tts-100M) 或 [Hugging Face](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M) 下载代码、`requirements.txt` 和所选权重。以下命令在仓库根目录运行。已在 Windows、Python 3.10、PyTorch 2.5.1 下验证。

```bash
python -m pip install -r requirements.txt
python speak_j.py "姐姐，你先别关灯。爸爸说，今晚能从阳台上看见流星。" --style chat --out hello.wav
```

两个权重都在时默认使用 FP16，只放量化文件时会自动加载 INT8。也可以明确指定量化版。

```bash
python speak_j.py "屋檐上的水珠一颗一颗落下来。" --style reading --int8 --out reading-int8.wav
```

默认使用 CPU。Windows 用户装好依赖后，可以双击 `Speak.cmd`，或双击 `Speak-INT8.cmd` 指定量化版。使用支持 CUDA 的 PyTorch 环境时，可在命令末尾加 `--device cuda`。输出文件已存在时请换一个文件名。

### 在 Python 中调用

连续朗读多段文字时，可以只加载一次模型。要使用量化版，把下面的文件名改为 `kivmo-tts-int8.safetensors`。

```python
from speak_j import KivmoTTS, write_audio

model = KivmoTTS("kivmo-tts.safetensors", device="cpu")
audio, info = model.synth(
    "上半场比分是12:10，下半场将在19:30开始。",
    style="news",
    speed="normal",
    seed=85153,
)
print(info["spoken"])
write_audio("score.wav", audio)
```

`info["spoken"]` 可以用来核对数字和符号的展开方式。上面的例子会把 **12:10** 读作“十二比十”，把 **19:30** 读作“十九点三十分”。

| 参数 | 可选值 |
| --- | --- |
| `--style` | `neutral` 自然、`chat` 聊天、`news` 新闻、`reading` 朗读、`host` 主持、`kids` 儿童故事、`notice` 公共播报、`surprise` 惊喜、`comfort` 安慰、`serious` 严肃 |
| `--speed` | `slow` 慢速、`normal` 常速、`fast` 快速 |
| `--rate` | 语速倍率，范围 0.65–1.5，默认 1.0 |
| `--seed` | 随机种子，默认 85153。换一个种子可以尝试另一种读法 |

## 模型是怎么做的

| 项目 | 说明 |
| --- | --- |
| 教师 | Qwen3-TTS-12Hz-1.7B-CustomVoice，Serena 音色 |
| 学生 | 49,313,989 个参数，含约 1,353 万参数的 Vocos 声码器 |
| 架构 | 上下文文本编码器、时长与韵律预测、条件流声学生成器、Vocos 波形解码器 |
| 输入 | 普通话文本、固定风格、语速和随机种子，支持部分英文单词、字母、数字及常用算式 |
| 输出 | 24 kHz 单声道，命令行写入 16 位 PCM WAV |
| 权重 | 单个 Safetensors 文件。FP16 为 99,780,166 字节，INT8 为 50,845,548 字节。依赖环境、样音和运行内存另计 |

训练中，我让教师用不同风格和语速朗读同一段话，采集语音码、首码概率分布和第 14、28 层的隐藏状态。学生同时学习这些压缩后的内部表示、声谱和韵律。合成时，学生自己决定每个发音持续多久，再经过 18 步条件流生成声谱，最后还原为波形。

本次发布使用 BS1 版本的权重。下面是研发过程中反复试听、调整的三个例子。

- **“姐姐”和“爸爸”的第二个字怎么读？** 我对比了称谓在句首、句中和句尾的读法，调整了词典边界和轻声处理，并用同一句话反复检查。
- **长稿读到下一句时，语气能不能接得上？** 我让模型在不同长度的上下文里规划音高，保留相邻分句的信息，再对比整篇的停顿和重音。
- **“12:10”是比分还是时刻？** BS1 重点改进了这类数字的语境判断，也覆盖了部分配比、时长、日期区间、金额、房间号和座位号。

### 自行量化

如需从 FP16 权重重新生成 INT8 文件，可运行 `python int8_weights.py --out local-int8.safetensors`，然后在合成命令中使用 `--model local-int8.safetensors`。转换工具不会覆盖已有文件。

## 实测与局限

下方速度和字符编辑率来自 BS1 的 FP16 原版。INT8 已通过 CPU、CUDA 合成检查，尚未完成独立盲听或同规模的字符编辑率测试。本次发布补充了“落”的语境判断，区分“水珠一颗一颗落下来”（luò）和“别把钥匙落下”（là）。上面的散文样音使用了修正后的读法。

在本地 Intel Core i7-10700 上，使用 4 个 CPU 线程，从启动程序到写出上面的 **18.21 秒候车广播**，一次实测耗时 **8.69 秒**，约为 **2.1 倍实时**。这是整段生成速度，包含模型加载。短句、长稿及不同机器上的耗时会有差异。

在 60 条专门测试数字歧义的新句上，BS1 全部生成了音频，上一版 BB2 有 6 条无法解析。只比较双方都能朗读的 54 条，使用两套语音识别器转写，再与预先写好的口述稿比较，得到以下字符编辑率。数值越低越好。

| 识别器 | BB2 | BS1 | 教师三遍平均 |
| --- | ---: | ---: | ---: |
| Paraformer | 9.01% | 1.35% | 0.73% |
| FireRedASR | 8.42% | 0.51% | 0.42% |

这组题集中在容易误读的数字上，不能代表日常文本的错误率。自动转写也会混淆同音字。例如“用时五分十八秒”被两套识别器都写成了“用十五分十八秒”。对时间、金额等重要信息，建议先确认口述文本，再听一遍成品。

**目前是普通话单音色研究版。** 长稿里的重音和音高起伏仍可能不稳定。复杂公式、专名和生僻字可能读错，部分英语单词会按字母拼读。模型支持十种预设风格，不支持自由语气指令或声音克隆。整体自然度和音色相似度仍待正式盲听验证。

权重下载后可以用 [SHA256SUMS](SHA256SUMS) 核对完整性。

## 来源与致谢

感谢 Qwen3-TTS、Vocos、pypinyin 和 CMUdict。kivmo-tts 是独立研究项目。第三方组件与词典的许可说明见 [LICENSES.txt](LICENSES.txt)。

请在有权使用的场景中合成语音，公开使用时请清楚标注 AI 合成。
