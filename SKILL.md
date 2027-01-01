---
name: podcast-transcript
description: 把小宇宙、Apple Podcasts、Spotify、喜马拉雅等播客单集链接或音频文件整理为中文文字稿、逐字稿。先核对现成全文，缺稿时在当前环境用 CPU 转录，按 shownotes 分章、校对并交付 Markdown。
---

# 播客文字稿

只处理公开可听的节目或用户提供的音频。在当前执行环境完成转录，音频和原文不外传。云端沙箱里的文件位于沙箱内。遇到登录、会员或付费限制就说明卡点，不绕过限制、不擅自接入外部转写服务。

## 1. 先判断是否需要转录

- 给了单集链接时，先读该页和 RSS。记录节目名、期号、标题、发布日期、时长、原链接，保留 shownotes 的时间线和专名。优先查看官方全文、字幕及 RSS 的 `<podcast:transcript>`。再用标题和「文字稿 / 逐字稿 / transcript」定向搜一次。
- 核对期号、日期、开头和结尾。确有完整稿可直接整理并注明来源，跳过下载、装依赖和模型推理。简介、节选和时间线只能辅助校对。
- 对用户直接提供、要求转写的本地音频，直接进入第 3 步。不要把私有内容发给搜索引擎。

## 2. 获取公开音频

- 优先用该集 RSS 的 `<enclosure>`。小宇宙单集页可解析 `__NEXT_DATA__` 的当前单集对象，查找音频地址及 `duration`。核对单集 ID，避免取到推荐节目或试听片段。找旧集可用 Apple Podcasts 的 iTunes Lookup 或节目 RSS。
- 每集单独建工作目录。先复用已核对的文件。首次下载写入临时文件，成功后改名。下例的 `URL` 是音频直链。

```sh
curl -fLsS --retry 2 --connect-timeout 15 "$URL" -o audio.part &&
  ffprobe -v error -show_entries format=duration -of csv=p=0 audio.part &&
  mv audio.part audio.media
```

核对时长与节目页是否相符。下载不全、时长异常或收到网页时先排查来源。不要在日志或稿件里保留带临时凭证的直链。

## 3. 在 CPU 沙箱转写

使用随技能提供的 `scripts/transcribe.py`，直接传入原始音频。把 `SKILL_DIR` 设为此 SKILL.md 所在目录的绝对路径，`AUDIO` 设为实际文件路径。在该集工作目录运行。无需另存整期 WAV，也无需重写切块脚本。

如果平台只导入了 SKILL.md，缺少脚本，使用下面的命令从本仓库固定版本取回并校验。校验失败时停止使用这份下载，改用完整技能包。已带脚本的安装跳过这一步。

```sh
SKILL_DIR="$PWD/.podcast-transcript"
python3 - "$SKILL_DIR" <<'PY'
import hashlib, pathlib, sys, urllib.request
url = "https://raw.githubusercontent.com/Julian-lab-creator/podcast-transcript-skill/d227438933a6711247a2a8cf9e19f7f2a3c47156/scripts/transcribe.py"
with urllib.request.urlopen(url, timeout=30) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != "2d129b8daa6903c12bdc0947665e044d87ff16e84cea007cfa16d2afd2593bc0":
    raise SystemExit("脚本校验失败")
target = pathlib.Path(sys.argv[1]) / "scripts" / "transcribe.py"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(data)
PY
```

有 Python 3.10+、FFmpeg 和 uv 时，普通话节目默认用 SenseVoiceSmall int8。

```sh
uv run --no-project --with 'sherpa-onnx==1.13.8' --with 'numpy>=1.24' \
  python "$SKILL_DIR/scripts/transcribe.py" "$AUDIO" --out asr
```

没有 uv 时，复用已有的独立 Python 环境。首次缺包可按下例安装，沙箱清空后需重新准备。缓存目录须可写，有持久工作区时优先放在那里。

```sh
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/podcast-transcript"
test -x "$CACHE/venv/bin/python" || python3 -m venv "$CACHE/venv"
PY="$CACHE/venv/bin/python"
"$PY" -c 'import numpy, sherpa_onnx' 2>/dev/null ||
  "$PY" -m pip install --only-binary=:all: 'numpy>=1.24' 'sherpa-onnx==1.13.8'
"$PY" "$SKILL_DIR/scripts/transcribe.py" "$AUDIO" --out asr
```

- 首次运行自动下载并校验模型，后续复用。可用 `--model-dir 目录` 指定持久模型目录。模型备齐后加 `--offline` 禁止脚本下载模型。一次只开一个转写进程。等候时可整理时间线、核对专名或校对已完成部分。
- 每块最多 300 秒，处理完立即保存。超时或中断后原命令续跑。若单次执行时间很短，从一开始就加 `--chunk-seconds 60 --max-chunks 1`，每次新增一块转写。该参数限制新增识别量，FFmpeg 为校验断点会额外读取少量音频，定位不准时会从头解码并跳过已识别的内容。若平台对输入文件时长本身设了硬上限，先在停顿处分成符合上限的独立文件，分别转写，合并时加回每段起始时间并复核接缝。检查 `asr/report.json`，`partial` 要继续，`complete` 只表示音频已解码到结尾。换音频、模型或块长用新输出目录。不要删除旧断点。
- 若 SenseVoice 不可用、用户要求原引擎或已有 Whisper 模型且只转很短的片段，可换回 faster-whisper small int8。使用独立输出目录。保留中文、VAD、beam 5 和 `condition_on_previous_text=False`，不传上文或提示词。若无 uv，在独立环境安装 `faster-whisper==1.2.1`，再运行下面的 Python 命令。已有模型可追加 `--model-dir /实际模型目录 --offline`。

```sh
uv run --no-project --with 'faster-whisper==1.2.1' \
  python "$SKILL_DIR/scripts/transcribe.py" "$AUDIO" --out asr-whisper --engine whisper
```

## 4. 核对并交付

1. 按 `timeline.txt` 的分段时间定位原音，按官方时间线分章，无时间线时按话题转折标大致时间。时间戳是片段的近似范围。需要兼容旧流程时读取 `transcript.jsonl` 的 `start/end/text`。
2. 把 `report.json` 的 `processed_seconds` 与实际时长、节目页对照。逐项核对 `review_gaps_5s` 中至少 5 秒没有文字的区间，抽查首尾、跨块接缝和专名。全空、漏段或重复要排查，可用 FFmpeg 单独截取疑点并换引擎复核，无需重跑整期。确认音乐后标 `[音乐间奏]`、`[片尾曲]`，漏转或无法核实的区间如实标明。不要把部分稿当全文。
3. 文件头写标题、节目信息、来源和实际校对方式。给出 3–5 句提要。章节用 `## 14:42 章节标题`。正文保留原话、观点与口语质感，分段补标点，只删无意义重复。不确定说话人时不要硬标。按 shownotes 校对人名、作品名、机构名和数字。听不清写 `[听不清]`，不猜。末尾附作品和人物清单。
4. 交付 `<节目名><期号>-<标题>-文字稿.md`，放到用户指定位置或约定交付目录。音频、模型和断点留在工作区。报告文件路径、字数、模型或现成稿来源、覆盖范围、未核实区间及 `[听不清]` 数量。仅供个人阅读检索，不在聊天里贴全文或公开发布。
