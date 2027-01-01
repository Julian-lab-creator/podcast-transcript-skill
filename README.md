# podcast-transcript

为 Muse、Dot 等能运行 Python 的智能体整理中文播客文字稿。提供单集链接或本地音频，先查找并核对官方全文，缺稿时在当前执行环境的 CPU 上转录。按 shownotes 分章、校对专有名词和存疑处，交付 Markdown。

默认使用 [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) 的 [sherpa-onnx int8 版本](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) 和 Silero VAD。可切回 [faster-whisper](https://github.com/SYSTRAN/faster-whisper) small int8。两者都无需 GPU 或付费转写服务。

## 安装

```sh
npx skills add Julian-lab-creator/podcast-transcript-skill
```

手动安装时，把 `SKILL.md` 和 `scripts/transcribe.py` 放入同一个 `podcast-transcript/` 技能目录，保留 `scripts/` 层级。如果平台只读取 SKILL.md，技能会从本仓库的固定提交获取脚本，核对 SHA-256 后再使用。确认智能体能在沙箱里读取这两个文件并运行 Python 3.10+、FFmpeg 和 ffprobe。

## 直接试跑

在仓库根目录运行。下例只生成可复用的转写中间稿，分章与校对由智能体按 [SKILL.md](SKILL.md) 完成。

```sh
uv run --no-project --with 'sherpa-onnx==1.13.8' --with 'numpy>=1.24' \
  python scripts/transcribe.py episode.m4a --out work/episode
```

没有 uv 时，可在独立虚拟环境里安装 `numpy>=1.24` 和 `sherpa-onnx==1.13.8`，然后直接执行上面的 `python` 命令。首次会下载约 240 MB 模型文件并校验 SHA-256。默认缓存位于 `$XDG_CACHE_HOME/podcast-transcript/` 或 `~/.cache/podcast-transcript/`。两个云端环境各自缓存。临时沙箱重建后需要重新准备，也可以用 `--model-dir` 指向持久目录，文件齐备后加 `--offline`。

### 长音频与执行超时

- FFmpeg 按需输出 16 kHz 单声道 PCM。脚本在低能量区间切分，每块最多 300 秒，识别模型在进程内只加载一次。默认最多用 4 个线程，参考 CPU 亲和性和常见 Linux 容器配额。可用 `--threads 2` 限制线程。
- 中断后原命令重跑，已提交的块直接复用。脚本尝试从断点前 2 秒开始解码，核对前一块末尾 1 秒的 PCM 数据。若末尾是常量或跳转不准，会从头解码并跳过已识别的内容。沙箱单次限时很短时，从首次运行就指定 `--chunk-seconds 60 --max-chunks 1`，每次只新增一块识别结果。重复执行直到 `report.json` 显示 `complete`。保留输出目录中的 `checkpoint.json`。复用断点时不要改变音频、块长或识别配置。
- 需要原引擎时使用下例。保留中文、beam 5、VAD、关闭上文条件和无提示词的设置。已有 CTranslate2 模型可追加 `--model-dir /path/to/whisper-small --offline`。引擎不同要分开存放结果。

```sh
uv run --no-project --with 'faster-whisper==1.2.1' \
  python scripts/transcribe.py episode.m4a --engine whisper --out work/episode-whisper
```

| 输出文件 | 用途 |
| --- | --- |
| `timeline.txt` | 按片段读稿和定位原音，时间为近似范围，保留毫秒以区分接缝 |
| `transcript.jsonl` | 每块一行，保留原有的 `start`、`end`、`text` 三个字段，单位为秒 |
| `report.json` | 查看处理进度、最后有文字的片段终点和至少 5 秒的无文字区间 |
| `checkpoint.json` | 保存音频校验值、转录配置与分段结果，供自动续跑 |

`complete` 表示输入已解码到结尾。静音、人声检测漏判、截短的源文件都可能留下缺口。交付前对照节目时长，抽查开头、结尾、接缝、人名和数字，复核 `review_gaps_5s`。无法辨认的词标 `[听不清]`。

## CPU 对照测试

在 Apple M5 上的 Linux ARM64 虚拟机内顺序运行。未直接测量 Muse 或 Dot 的生产沙箱。每项都从新进程启动，使用相同的 16 kHz 单声道 WAV 和已缓存权重。计时包含模型加载、识别和写文件，不含下载、安装、检索与校对。这是小样本实测，实际沙箱的处理器、配额和缓存会影响耗时。

| 音频 | 配置 | 原版 Whisper | 新版 SenseVoiceSmall | 加速比 | 字错率，原版 → 新版 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 分 56 秒朗读 | 4 核 / 4 GB | 34.49 秒 | 4.96 秒 | 6.95× | 11.46% → 9.13% |
| 5 分钟会议 | 4 核 / 4 GB | 29.58 秒 | 5.02 秒 | 5.89× | 26.06% → 13.23% |
| 39 分 23 秒会议 | 4 核 / 4 GB | 323.93 秒 | 34.60 秒 | 9.36× | 39.83% → 25.16% |
| 5 分钟会议 | 2 核 / 2 GB | 33.78 秒 | 10.22 秒 | 3.30× | 26.06% → 13.23% |

全长会议的进程峰值常驻内存从 1831 MiB 降至 679 MiB。表中记录最终脚本每项的一次实测。另一次使用相同识别配置的全长测试用时 36.71 秒，字错率相同。双核五分钟样本另一次为 34.44 秒降至 7.70 秒，显示了计时波动。多人重叠发言仍有较多识别错误，需复听校对。

- 原版使用[旧版 SKILL.md](https://github.com/Julian-lab-creator/podcast-transcript-skill/blob/fd7c79adf101c80f1b4a238bdae3e892dd6e002f/SKILL.md) 中的示例，搭配 faster-whisper 1.2.1、CTranslate2 4.9.5、small int8、beam 5。新版使用本仓库脚本、sherpa-onnx 1.13.8、SenseVoiceSmall int8 和 Silero VAD。Python 3.12.14，NumPy 2.6.0。两版使用相同线程数。双核组将旧示例的固定线程数改为 2。
- [AISHELL-1](https://www.openslr.org/33/) 取 S0002、S0003、S0004 各前 20 条有标注的录音，按文件名排序并交替拼接。[AISHELL-4](https://www.openslr.org/111/) 使用测试集 L_R003S01C02 第一个声道。五分钟样本取自同一场会议开头，与全长样本重叠。两套语料均由北京希尔贝壳提供。仓库未包含录音和原文。
- 字错率按编辑距离除以参考字符数。文本统一简繁、大小写和 Unicode 兼容形式，保留字母、数字和汉字，去除标点、空白及标注标签，不统一阿拉伯数字与中文数词。多人同时说话按起始时间排列，五分钟截点按标注区间中点取舍。分数仅用于同样本对照，不代表任意播客或官方评测结果。

## 隐私与许可

仅处理用户提供或公开可听的音频，不绕过付费墙和访问控制。模型在运行脚本的机器上推理。使用云端智能体时，原音及中间文件会留在该沙箱，脚本不把它们发送给外部转写服务。文字稿仅供个人阅读和检索，不外传或公开发布。

仓库代码采用 [MIT](LICENSE)。第三方模型权重不随技能分发，使用时遵循各自条款，参见 [SenseVoiceSmall 模型说明](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)、[Silero VAD](https://github.com/snakers4/silero-vad) 和 [Whisper small](https://huggingface.co/Systran/faster-whisper-small)。

## 开发验证

已安装 NumPy 和 FFmpeg 后，可在仓库根目录运行 `python -m unittest discover -s tests -v`。测试使用临时文件，无需联网下载模型。
