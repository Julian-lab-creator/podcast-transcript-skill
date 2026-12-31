# podcast-transcript-skill

把一期播客整理成可读、可检索的中文文字稿的 Agent Skill。

给 AI 智能体一个播客链接（小宇宙、Apple Podcasts、Spotify、喜马拉雅等）或音频文件，它会：先搜现成文字稿，没有则提取音频直链下载，本地用 faster-whisper 转录，再按 shownotes 时间线分章节、校对专有名词、标注听不清处，交付一份结构完整的 Markdown 文字稿。

## 适用场景

- 想把听过的播客存成文字，方便检索、引用、做笔记
- 播客没有官方文字稿，只有音频
- 需要逐字稿但不想付费、不用云端转录服务（全本地跑，音频不出机器）
- 批量整理一个节目的多期单集，沉淀成个人知识库

## 安装

用 skills CLI 安装（推荐）：

```sh
npx skills add Julian-lab-creator/podcast-transcript-skill
```

或手动安装：把本仓库的 `SKILL.md` 复制到你的智能体技能目录下（具体路径取决于所用工具，如 `~/.muse/skills/podcast-transcript/SKILL.md` 或项目内的技能目录）。

## 依赖

- **ffmpeg**（含 ffprobe）：音频转 16kHz 单声道 wav、核对时长
- **Python 3** + **faster-whisper**：本地转录，建议装在独立 venv 里
- **模型**：`Systran/faster-whisper-small`（约 464MB），从 HuggingFace 下载；被限流时 `model.bin` 可走 ModelScope 镜像（技能文件里有地址）

## 流程概览

1. **先搜现成稿**：节目名 + 期号 +「文字稿」搜一遍，有完整稿直接用并核对；只有摘录的不算，但 shownotes 时间线留作整理骨架。
2. **提取音频直链**：小宇宙单集页 HTML 里嵌着音频直链（media.xyzcdn.net），curl + grep 即可，不用登录；其他平台同理，或用 RSS `<enclosure>`。
3. **本地转录**：转 16k wav，自写 5 分钟切块脚本逐块落盘（断点续跑），关键参数 `condition_on_previous_text=False`——不关这个，中文播客会陷入重复幻觉循环。
4. **整理校对**：按 shownotes 时间线分章节带时间戳，分段标点保留原话，校对人名书名，听不清标 `[听不清]` 不编造，结尾附作品/人物清单。
5. **交付**：Markdown 成品 + 报告（字数、覆盖范围、存疑处数量）。

## 实测数据

- 42 分钟中文独白播客，4 核 CPU、faster-whisper small int8，转录约 23 分钟（约 0.5 倍速），全文约 1.3 万字
- 独白清晰可读；专有名词需人工校对一遍；英文短语、含糊词是主要存疑来源
- 音乐间奏/片尾曲会被 VAD 跳过或转出歌词，整理时标注即可

## 限制与版权

- 只处理公开可访问的音频和用户自己提供的文件；不绕过付费墙、会员限制和平台访问控制，不使用需要登录态的转录服务
- 文字稿是播客原文的转录，版权归原作者/节目方所有，仅供个人阅读、检索使用，请勿公开发布或商用
- 转录质量有上限：small 模型对口音、多人抢话、背景音乐段落容易出错；存疑处技能会标注 `[听不清]`，不会猜
- 转录是 CPU 瓶颈，多开 agent 并行不能加速转录本身

## License

MIT，见 [LICENSE](LICENSE)。
