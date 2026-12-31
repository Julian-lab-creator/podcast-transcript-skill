---
name: podcast-transcript
description: 把播客整理成文字稿。用户给播客链接（小宇宙、Apple Podcasts、Spotify、喜马拉雅等）或音频文件，要求文字稿、逐字稿、转录、整理成文时使用。先搜现成文字稿，没有则下载音频、本地 faster-whisper 转录，再按 shownotes 时间线分章节校对整理。
---

# 播客文字稿

把一期播客变成可读、可检索的中文文字稿。常规步骤（下载音频、装依赖、下模型、写文件）直接做完事后汇报，不要中途请示；涉及付费、登录账号、绕过访问控制时停下来说明。

## 流程总览

1. 先搜现成文字稿，有就直接用。
2. 没有则提取音频直链并下载。
3. 本地 faster-whisper 转录（中文）。
4. 按 shownotes 时间线分章节，校对整理。
5. 交付成品文件，报告路径、字数、存疑处。

## 1. 先搜现成文字稿

- 用节目名 + 期号/标题 +「文字稿 / 逐字稿 / transcript」搜一遍，也看看节目官网、公众号、shownotes 里有没有全文。
- 只有精读摘录、节目简介、时间线的不算完整文字稿，不能冒充全文交付；但 shownotes 的时间线和提到的作品/人物清单要留作第 4 步的整理骨架。
- 找到现成稿也要核对期号、发布日期、时长是否对得上，确认无误再交付，并注明来源。

## 2. 提取音频直链并下载

### 小宇宙

单集页面 HTML 里就嵌着音频直链，不用登录：

```sh
curl -sL -A "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)" \
  "https://www.xiaoyuzhoufm.com/episode/<episode_id>" -o /tmp/episode.html
grep -o '<title>[^<]*</title>' /tmp/episode.html          # 节目标题
grep -oE 'https://[^"]*\.(m4a|mp3)[^"]*' /tmp/episode.html | head -5   # 音频直链，一般在 media.xyzcdn.net
```

页面里的 `__NEXT_DATA__` JSON 还能挖到 `duration`（秒）等元数据。shownotes（时间线、提到的作品）搜节目名或看 EarsOnMe、Skribe 等聚合站的单集页。

节目主页的 `__NEXT_DATA__` 通常只含最近若干期；要找更早的单集，可以用 Apple Podcasts 的 iTunes Lookup API（`https://itunes.apple.com/lookup?id=<podcast_id>&entity=podcastEpisode&limit=200`）拿到标题和发布时间列表，再按标题搜小宇宙单集页，或直接用 RSS feed 的 `<enclosure>` 音频直链。

### 其他平台

- 同理：curl 页面后 grep `.m4a` / `.mp3` / `.aac` 直链；有 RSS feed 的直接从 feed 的 `<enclosure>` 取音频 URL，最稳。
- 只下公开可访问的音频。需要登录、付费、会员才能听的，不绕过、不借用用户的账号，停下来如实说明卡点。

### 下载与落位

```sh
mkdir -p podcasts-transcripts/<节目slug-期号>
curl -sL "<音频直链>" -o podcasts-transcripts/<节目slug-期号>/audio.m4a
ffprobe -v error -show_entries format=duration -of csv=p=0 <audio.m4a>   # 核对时长
```

## 3. 本地转录（faster-whisper）

### 环境准备

- 建一个本地 venv 装 faster-whisper：`python3 -m venv venv-whisper && venv-whisper/bin/pip install faster-whisper`
- 模型用 `Systran/faster-whisper-small`（约 464MB，int8 量化，中文够用），下到本地模型目录，如 `models/whisper-small`。
- HuggingFace 匿名下载可能被限流（429，IP 配额）。小文件能下，`model.bin`（462MB）可以改从 ModelScope 镜像下：`https://modelscope.cn/models/Systran/faster-whisper-small/resolve/master/model.bin`，其余小文件（config.json、tokenizer.json 等）从 HuggingFace 下。
- venv 和模型放在持久目录里，下次直接复用，不要每期重下。

### 转录前预处理

先转 16kHz 单声道 wav，模型吃这个最稳，也省内存：

```sh
ffmpeg -i audio.m4a -ar 16000 -ac 1 audio-16k.wav
```

### 转录脚本（自写切块，不要用带上下文的 helper）

**幻觉坑（实测）**：把上文作 `initial_prompt` 喂上下文的分块 helper，中文播客会陷入重复幻觉——一句话无限循环（如「请问我能帮助你的职业吗？」刷屏）。`initial_prompt` 还可能被当正文吐出来。所以自写切块脚本：wave 读 16k wav → numpy float32 → `WhisperModel`，按 5 分钟切块、逐块落盘 jsonl（start/end/text），中断后从已完成块续跑。

**关键参数**：`language="zh", beam_size=5, vad_filter=True, condition_on_previous_text=False`。不关 `condition_on_previous_text` 就会循环；中文节目务必指定 `language="zh"`，不要让它自动猜；不要加 `initial_prompt`。

参考实现：

```python
import wave, json, os
import numpy as np
from faster_whisper import WhisperModel

WAV = "audio-16k.wav"
OUT = "transcript.jsonl"
CHUNK = 300  # 5 分钟一块

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        done.add(json.loads(line)["start"])

w = wave.open(WAV)
sr = w.getframerate()  # 应为 16000
frames = w.readframes(w.getnframes())
audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
duration = len(audio) / sr

model = WhisperModel("models/whisper-small", device="cpu", compute_type="int8", cpu_threads=4)

with open(OUT, "a") as f:
    t = 0
    while t < duration:
        if t not in done:
            seg = audio[int(t * sr): int((t + CHUNK) * sr)]
            segments, _ = model.transcribe(
                seg,
                language="zh",
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = "".join(s.text for s in segments)
            f.write(json.dumps({"start": t, "end": min(t + CHUNK, duration), "text": text},
                               ensure_ascii=False) + "\n")
            f.flush()
        t += CHUNK
```

### 资源约束（重要）

- small int8 单进程在 4 核 / 8GB 内存的机器上能跑；不要并发开多个转录进程，也不要同时跑其他吃内存的活。
- 长音频（40 分钟以上）靠切块逐块推进，不要整段喂给模型。
- OOM 就降模型（base / tiny），或减小切块时长；先减并发再重试。
- 转录是 CPU 瓶颈：开多 agent 并行不能加速转录本身，只适合把「查 shownotes、整理校对」这类活并行掉。报进度时说清瓶颈在哪，不要承诺赶工时间。
- 速度参考：4 核 small int8 约 0.5 倍速，42 分钟音频转录约 23 分钟。开头/间奏/片尾的音乐段 VAD 会跳过或转出歌词，整理时标 [音乐间奏]/[片尾曲]；覆盖核对时差额要能用音乐段解释。

## 4. 整理规范

成品是「机器转录 + 人工校对整理」，不是把 ASR 原文原样甩出去：

- **文件头**：标题、节目信息（播客名、期号、发布日期、时长、原链接），一句话说明这是机器转录并经校对整理。
- **内容提要**：开头 3–5 句，讲清这期谈了什么、核心观点。
- **分章节**：按官方 shownotes 时间线切分，章节标题带时间戳（如 `## 14:42 章节标题`）；shownotes 没时间线时按话题转折切，并标注大致时间。
- **正文**：分段、加标点，尽量保留原话和口语质感；只删无意义的重复口头禅，不改写观点、不润色成文章腔。多人闲谈区分不了说话人就不要硬标。
- **校对专有名词**：人名、书名、作品名、机构名按 shownotes 和常识核对。ASR 把名字听错是常态，交付前逐个过一遍节目提到的人和作品。
- **存疑标注**：听不清、拿不准的词标 `[听不清]`，不要编造、不要用通顺的故事掩盖没把握的细节。
- **结尾清单**：附节目中提到的作品/人物清单（shownotes 有就以它为准补全）。
- **覆盖核对**：确认文字稿覆盖全程（对照时长和最后时间戳），缺段要说明，不要把 partial 当 complete 交付。

## 5. 成品与交付

- 成品文件命名：`<节目名><期号>-<标题>-文字稿.md`，放在用户指定的位置（没指定就放当前工作目录或约定的交付目录）。
- 中间文件（音频、wav、transcript 分块）留在工作目录，不要和成品混放。
- 交付时报告：成品路径、总字数、用的模型、是否完整覆盖全程、存疑处（`[听不清]`）数量。不要把整篇文字稿贴进聊天。

## 6. 限制

- 不付费、不使用需要用户账号/登录态的转录服务；本地跑不通就如实报告卡点（内存、模型、时长），不擅自换付费方案。
- 不绕过付费墙、会员限制和平台的访问控制；只处理公开可访问的音频和用户自己提供的文件。
- 版权内容（播客原文）只供用户个人阅读使用，不外传、不公开发布、不上传到第三方文件托管。
- 转录质量有上限：small 模型对口音、多人抢话、背景音乐段落容易出错，存疑处必须标注；宁可标 `[听不清]` 也不要猜。
