# semantic-video

本地**多模态媒体语义化**工具：把视频、音频、图片登记为「资产」，切成参与检索的「语义单元」，打上可溯源标签并写入 SQLite。视频切成镜头、音频按需切成片段、图片单张成单元，统一用标签、关键词、时长和媒体类型检索，供剪辑找素材。

> **核心约定**：源文件**保持原位、绝不移动/复制进本项目**。本工具只读源文件，把处理结果（时间范围、描述、标签、OCR）写入数据库；只有 `extract` 才会按需生成副本。

## 数据模型

```
assets ──< units ──< unit_tags >── tags
                    │
                    └──< embeddings (CLAP 向量)
```

| 表 | 说明 | 关键字段 |
|---|---|---|
| `assets` | 原始媒体文件 | `path`(唯一), `kind`(video/audio/image), `width/height`, `fps`, `duration`, `sample_rate`, `channels`, `meta_json` |
| `units` | 参与检索的语义单元 | `asset_id`, `idx`, `start_time/end_time`(图片为 **NULL**), 分类标签, 数值特征, `description*`, `ocr_text`, `thumbnail_path`, `features_json` |
| `tags` | 标签字典 | `name`, `category` |
| `unit_tags` | 单元↔标签(多对多) | `source`(user/vlm/clap/dsp/ocr/cv/auto), `score`(模型原始分数), `confidence`, `model_name/version`, `status` |
| `embeddings` | CLAP 音文向量 | `unit_id`, `model_name`, `dim`, `vector`(float32 BLOB) |
| `units_fts` | 全文索引(FTS5) | `unit_id`, `description_tokens`, `tags_text`, `ocr_tokens` |
| `events` / `event_units` / `event_evidence` | 广告事件 | `asset_id`, `start/end`, `status`, `status_source`(auto/user), 证据 |

对应关系：

| 媒体 | Asset | Media Unit |
|---|---|---|
| 视频 | 一个视频文件 | 多个镜头（含子镜头切分） |
| 音频 | 一个音频文件 | 整首 1 个，或按静音切成多个片段 |
| 图片 | 一张图片 | 1 个单元（无时间轴，`start_time/end_time` 为 NULL） |

`units_fts` 由应用层在写入/更新后同步，`reindex-search` 可全量重建；FTS5 不可用时自动降级 `LIKE`。
`is_ad` 不落列，而是「落在非 rejected 事件里的单元」这一派生查询。

**切片是派生数据**：音频切段只写 `start_time/end_time`，源文件从不切割；重新切段不需要重新导入。

### 旧库自动迁移

打开含 `videos/scenes` 的旧库时，会自动备份为 `<db>.bak-<时间戳>`，在单事务里把表/列改名为新模型（`videos→assets`、`scenes→units`、`scene_tags→unit_tags`、`event_clips→event_units`、`video_id→asset_id`、`start/end→start_time/end_time`），**保留全部主键**，再重建索引与 FTS。迁移失败整体回滚，按提示用 `.bak` 恢复即可。

## 三类媒体的处理

### 视频（沿用原链路）

镜头检测（PySceneDetect，黑白片自动切 luma 模式）→ 子镜头内容切分 → 逐镜头：视觉/音频特征 + 经典 CV 标签 + 可选 Qwen2.5-VL 描述。重跑按 `(asset_id, idx)` 就地更新，时间重叠的旧单元**主键不变**。

### 音频：DSP 只测信号，语义交给 CLAP

| 层 | 工具 | 产出 |
|---|---|---|
| 信号 | FFmpeg + numpy（不依赖 librosa） | 响度/峰值、BPM、谱质心/平坦度/滚降、过零率、静音占比、淡入淡出 |
| 语义（可选） | CLAP（`transformers`，`laion/clap-htsat-unfused`） | 零样本标签（背景音乐/音效/环境音/人声 + 情绪氛围）、音文向量 |

- DSP **不根据阈值硬造语义**：频谱质心高不等于「情绪明亮」，所以 DSP 只写数值与事实性描述（`时长 / BPM / 响度 / 静音占比 / 淡入淡出`），语义标签的来源记为 `clap`。
- CLAP 的 `score` 是**余弦相似度，不是概率**；`min_score` 需按自己的素材实测。
- 音频默认整首一个单元；`audio.segmentation.enabled: true` 后按静音切段（音效合集适用）。
- 未装 `[audio]` 依赖时自动降级为纯 DSP，不报错。

### 图片：VLM 语义 + OCR 双通道

- 语义：Qwen2.5-VL 生成描述/情绪/景别/内容（与视频同一套 prompt 与字段）。
- OCR：macOS Vision 识别图中文字，存 `ocr_text`（**与描述分开**）并进全文检索，适合海报/截图/表格图。
- CV 特征：亮度/饱和度/文字密度/色调，给出 `明亮/昏暗/夜晚/黄昏`、`暖调/冷调`、`文字` 等标签。
- 读取时按 EXIF Orientation 摆正（手机竖拍不会躺倒）。

## 标签体系

| 维度 | 标签 | 来源 |
|---|---|---|
| 字幕 | `有字幕` / `无字幕` | 经典 CV（视频） |
| 景别 | `特写/近景/中景/全景/空镜` | Qwen2.5-VL（视频/图片） |
| 内容 | `人物/动物/建筑/风景/车辆/物品/文字` | Qwen2.5-VL + 图片 CV |
| 光线 | `明亮/昏暗/夜晚/黄昏` | 经典 CV |
| 色调 | `暖调` / `冷调` | 经典 CV |
| 运镜 | `固定/推/拉/摇移/手持` | 经典 CV（视频光流） |
| 动态 | `打斗/运动/静止` | 经典 CV（视频帧差） |
| 情绪 | `温馨/紧张/悲伤/欢快/压抑/神秘/浪漫/宁静/热闹/孤独/恐怖/冷峻` | Qwen2.5-VL |
| 音频类型 | `背景音乐/音效/环境音/人声/旁白` | CLAP（零样本） |
| 节奏 | `快节奏` / `慢速` | CLAP（BPM 只作为数值特征与描述，不单独造标签） |
| 事件 | `广告/博彩广告` | `scan-ads` 派生 |

每个标签都记录来源与模型版本（`source/score/confidence/model_name/model_version`），人工标签（`source='user'`）不会被机器重跑覆盖。
`tags` 表预置常用标签，未知标签自动注册。

## 安装

需要 Python ≥ 3.9 与系统 `ffmpeg`（音频分析/切片/4K 检测硬解；缺失时检测回退 OpenCV，音频相关能力跳过）。

```bash
cd semantic-video
python -m venv .venv && source .venv/bin/activate
pip install -e .              # 核心依赖(numpy/opencv/scenedetect/PyYAML)
pip install -e ".[dev]"       # 测试
pip install -e ".[caption]"   # 视频/图片语义(mlx-vlm + Qwen2.5-VL ~2GB, Apple Silicon)
pip install -e ".[audio]"     # CLAP 音频标签/向量检索(torch + transformers, 可选)
```

## 快速开始

```bash
# 入库: 自动按扩展名分派(视频/音频/图片), 可传文件或目录
semantic-video analyze /path/to/media/
semantic-video /path/to/photo.jpg
semantic-video analyze bgm.mp3 --no-caption        # 音频本来就不需要 VLM

# 查询
semantic-video list                      # 资产列表(类型/单元数/时长/规格)
semantic-video list --kind audio
semantic-video units 1                   # 某资产的单元(时间/分类/标签)
semantic-video units bgm.mp3 --tag 背景音乐
semantic-video tags                      # 标签字典(含使用次数)

# 检索(词汇检索: 重叠双字 + FTS5 + 同义词 + 单字 LIKE 兜底)
semantic-video search 孤独 夜晚
semantic-video search 森林 --kind video
semantic-video search --kind image --tag 文字
semantic-video search 夜上海                    # OCR 文本也参与检索
semantic-video search --audio-text "悬疑 低频"   # CLAP 音文向量检索(需 [audio] + 已存向量)
semantic-video search 城市 --format json --out 城市.json

# 增量补语义(可中断续跑; 图片直接读文件, 视频按时间取帧)
semantic-video caption --limit 100
semantic-video audio-tag bgm.mp3          # 重跑音频 CLAP 标签与向量

# 浏览
semantic-video thumbs                     # 视频中点帧 / 图片缩放 / 音频真实波形
semantic-video gallery                    # 静态素材页 output/gallery.html

# 导出/切片
semantic-video export 1 --format json
semantic-video export 1 --tag 人物 --out 人物素材.csv
semantic-video extract 1                  # 视频/音频按单元切段, 图片复制一份
semantic-video delete /Volumes/T9/Movies --dry-run
```

`units` 的旧命令名 `scenes` 保留为别名。`units/export/extract` 的参数可以是 `id`、路径或文件名。
`search` 多词之间是 **AND**，无结果自动降级 **OR**；单字查询走 `LIKE` 兜底。

## 配置

所有配置项见仓库里的 `config.yaml`（含注释）：

```yaml
audio:
  enabled: true
  dsp: {sample_rate: 16000, n_fft: 2048, hop: 512, silence_db: -40, fade_seconds: 1.5}
  segmentation:
    enabled: false            # 默认整首; 音效合集可开启静音切段
    min_duration: 1.0
    min_silence_duration: 0.5
    silence_threshold_db: -40
  clap:
    enabled: true             # 未装 [audio] 时自动跳过
    model: laion/clap-htsat-unfused
    device: auto              # mps 可用则 mps, 否则 cpu
    top_k: 3
    min_score: 0.10           # 余弦相似度阈值, 需按素材实测
    store_embeddings: true
    labels: {背景音乐: background music soundtrack, 音效: sound effect impact}

image:
  ocr: true
  ocr_max_side: 1600
```

## 项目结构

```
semantic-video/
├── pyproject.toml              # 元数据 + 依赖 + 入口脚本
├── config.yaml                 # 配置示例(含注释)
├── GLOSSARY.md                 # 领域术语(asset / unit / 派生切片 / 特征 vs 语义)
├── docs/adr/                   # 架构决策记录
├── src/semantic_video/
│   ├── cli.py                  # 命令行(analyze/list/units/search/caption/...)
│   ├── models.py               # AssetInfo / MediaUnit / UnitResult / TagHit
│   ├── db.py                   # SQLite 分表 + 非破坏性更新 + FTS/向量
│   ├── migrate.py              # 旧库(videos/scenes)自动迁移
│   ├── media.py                # 类型分派 + ffprobe 元数据 + EXIF 图片读取
│   ├── pipeline.py             # 三个入口: process_video/process_audio/process_image
│   ├── audio.py                # 音频 DSP(流式解码/谱特征/BPM/静音切段/波形)
│   ├── clap.py                 # CLAP 零样本标签 + 音文向量检索(可选)
│   ├── caption.py              # Qwen2.5-VL 视频/图片语义(可选)
│   ├── ocr.py                  # macOS Vision OCR(包装 swift 源码)
│   ├── events.py / ads.py      # 广告事件
│   ├── gallery.py              # 缩略图/波形 + 静态素材页
│   └── output.py               # 切片 + CSV/JSON 导出
└── tests/
```

## 工作原理

1. `media` 按扩展名判断类型并读元数据；视频打开 OpenCV，音频/图片用 `ffprobe`，缺失时降级。
2. 视频：`detection` 镜头检测 → `subshot` 内容切分 → `features` 视觉/音频特征 → `semantic`/`tags` 分类 → 可选 `caption`。
3. 音频：FFmpeg 流式解码 → `audio` 逐帧特征（RMS/谱特征/谱通量起音）→ 自相关估 BPM（起音太少则不猜）→ 按配置切段 → 可选 CLAP 标签与向量。
4. 图片：单帧 CV 特征 → 可选 `caption.describe_image` → 可选 OCR → 一个无时间轴单元。
5. `db.replace_units` 非破坏性更新：重叠单元保主键、人工标签/描述保留、机器标签重建、FTS 同步。
6. `thumbs/gallery` 按类型出图（视频帧 / 图片缩放 / 音频波形），素材页统一展示音频试听、图片预览、视频跳转。

## 说明与局限

- **语义与特征分离**：数值特征（亮度/BPM/响度…）可验证；语义描述只由 VLM/CLAP 产生。CLAP 分数是相似度，阈值要实测。
- **中文检索是词汇匹配**，不是语义检索；CLAP 向量检索只覆盖音频（`search --audio-text`），不做跨模态图片/视频向量检索。
- **音频 DSP 不含好用的节拍跟踪**：没有用 librosa，BPM 基于起音包络自相关；纯环境声/持续音不输出 BPM。自相关在半速/倍速处天然等强，用 `audio.dsp.tempo_prior_bpm`（默认 120）的对数正态先验做倍频取舍，先验只挑峰、不改测量周期。
- **CLAP 需要额外依赖**（`[audio]`，约 1~2GB 权重），未安装时音频只有 DSP 特征与时长/响度描述。
- 视频语义依赖 Qwen2.5-VL（mlx-vlm），很暗/高颗粒帧可能误判；OCR 依赖 macOS `swiftc`，缺失时图片只有语义描述。
- 缩略图/波形为一次性成本，之后只补缺；4K 视频中点抽帧约 0.7s/单元。
- 切片默认 `-c copy` 流拷贝，切点对齐关键帧，可能微小偏移；音频切段的边界同理。
- 迁移后旧库结构与新库并存会被拒绝启动（提示用 `.bak` 恢复），避免半迁移状态下丢数据。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest
```

测试默认离线运行：音频测试用合成 WAV（谱特征/BPM 接受与拒绝/静音切段/波形）；CLAP/模型相关能力在依赖缺失时自动跳过。

音频相关用例集中在 `tests/test_audio_dsp.py`（特征与 BPM）与 `tests/test_audio_segment.py`（切段：段数、`max_units` 合并、源文件字节不变）。
