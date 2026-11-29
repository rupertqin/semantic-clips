# semantic-video

基于 [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) 的视频**场景切片与语义化**工具：把一批视频自动切成镜头，给每个镜头打上语义标签，并把「视频 / 切片 / 标签」关系存入 **SQLite 数据库**，供自媒体剪辑按标签检索、导出素材。

> **核心约定**：视频文件**保持原位、绝不移动/复制进本项目**。本工具只读取源视频，把处理结果（切片时间、内容、标签等）写入数据库（以及可选的切片片段），是一种纯「数据处理」服务。

## 数据库设计（分表）

| 表 | 说明 | 关键字段 |
|---|---|---|
| `videos` | 视频列表 | `id`, `path`(唯一), `name`, `width/height`, `fps`, `duration`, `has_audio` |
| `scenes` | 视频切片 | `video_id`, `idx`, `start/end`(时间), `shot_type/content/audio/pace`, 数值特征, `description*`(描述与来源), `description_tokens`(检索 token), `thumbnail_path` |
| `tags` | 标签字典 | `name`, `category`(字幕/画面/动作/镜头) |
| `scene_tags` | 切片↔标签(多对多) | `scene_id`, `tag_id`, `source`(cv/vlm/ocr/user), `confidence`, `status`(detected/confirmed/rejected) |
| `scenes_fts` | 全文索引(FTS5) | `scene_id`, `description_tokens`, `tags_text` |
| `events` | 广告事件 | `video_id`, `kind`, `start/end`, `subtype`, `status`(detected/needs_review/confirmed/rejected), `status_source`(auto/user), `confidence`, `keywords`, `detector` |
| `event_clips` | 事件↔切片(多对多) | `event_id`, `scene_id`, `overlap` |
| `event_evidence` | 事件证据 | `event_id`, `t`, `source`(ocr/caption/vlm), `text`, `score`, `frame_path` |

`videos` → `scenes` 一对多，`scenes` ↔ `tags` 多对多，`events` ↔ `scenes` 多对多。默认数据库文件 `output/semantic_video.db`，可用 `database.path` 指定。
`scenes_fts` 由应用层在写入切片后同步，`reindex-search` 可全量重建；FTS5 不可用时检索自动降级为 `LIKE`。
`is_ad` 不落列，而是「落在非 rejected 事件里的切片」这一派生查询。

## 标签体系

每个切片自动打上 **8 个维度的标签**，由「经典 CV + 一个模型」共同生成：

| 维度 | 标签 | 来源 |
|---|---|---|
| 字幕 | `有字幕` / `无字幕` | 经典 CV（底部 1/3 文字边缘密度） |
| 景别 | `特写` / `近景` / `中景` / `全景` / `空镜` | Qwen2.5-VL |
| 内容 | `人物` / `动物` / `建筑` / `风景` / `车辆` / `物品` / `文字` … | Qwen2.5-VL |
| 光线 | `明亮` / `昏暗` / `夜晚` / `黄昏` | 经典 CV（亮度 + 色温） |
| 色调 | `暖调` / `冷调` | 经典 CV（R/B 通道差） |
| 运镜 | `固定` / `推` / `拉` / `摇移` / `手持` | 经典 CV（光流方向统计） |
| 动态 | `打斗` / `运动` / `静止` | 经典 CV（帧差运动量） |
| 情绪 | `温馨` / `紧张` / `悲伤` / `欢快` / `压抑` / `神秘` / `浪漫` / `宁静` / `热闹` / `孤独` / `恐怖` / `冷峻`（1~2 个） | Qwen2.5-VL |
| 事件 | `广告` / `博彩广告` | `scan-ads`（由 events 派生，`label rejected` 会撤回） |

每个切片还带一段**结构化描述**（`scenes.description`），同样由 Qwen2.5-VL 生成，分**场景 / 人物 / 动作 / 叙事**四部分。

> **整个项目只用 1 个模型**：Qwen2.5-VL（mlx-vlm，~2GB，Apple Silicon）。其余 5 个维度（字幕/光线/色调/运镜/动态）是经典 CV，零模型、零下载。
> 运镜基于光流启发式，对风吹/主体运动与镜头运动难以完全区分，属所有维度里最弱的一项；黑白片颗粒会抬高运动，已自动用 `bw_action` 阈值覆盖。

`tags` 表还预置了 `动物/美食/建筑/城市/舞蹈/转场` 等标签，可扩展（未知标签自动注册）。

## 安装

需要 Python ≥ 3.9，系统已安装 `ffmpeg`（音频分析、切片导出，以及 4K 场景检测的硬件加速；缺省时检测自动回退 OpenCV 软解）。

```bash
cd semantic-video
python -m venv .venv && source .venv/bin/activate
pip install -e .            # 核心依赖
pip install -e ".[dev]"     # 开发/测试依赖(可选)
pip install -e ".[caption]" # 切片语义(可选, Apple Silicon 需 mlx-vlm + 下载 ~2GB Qwen2.5-VL)
```

## 快速开始

```bash
# 入库: 检测 + 切片 + 打标签, 写入数据库(默认命令)
semantic-video /path/to/video.mp4
semantic-video analyze /path/to/videos/          # 整个目录(多视频)
semantic-video /path/to/video.mp4 --extract      # 同时切出片段

# 只检测, 打印边界 + 时长分布(不入库; 用分布直方图一眼判断欠切/过切)
semantic-video detect /path/to/video.mp4

# 查询
semantic-video list                     # 列出已入库的视频
semantic-video scenes sv_test.mp4       # 某视频的所有切片(含标签)
semantic-video scenes 1 --tag 风景       # 按标签过滤切片
semantic-video tags                     # 标签字典(含使用次数)

# 检索(中文词汇检索: 重叠双字索引 + FTS5, 不依赖 jieba)
semantic-video search 孤独 夜晚                  # 描述/标签里同时含这两个词
semantic-video search 森林 --tag 全景            # 关键词 + 结构化筛选
semantic-video search --content b_roll --min-duration 30   # 只用结构化筛选
semantic-video search 城市 --format json --out 城市.json   # 导出检索结果
semantic-video reindex-search                   # 全量重建索引(改分词/升级后跑一次)

# 只建库不要语义描述(电影级快几十倍), 之后可增量补
semantic-video analyze 电影.mkv --no-caption
semantic-video caption 电影.mkv --limit 100   # 增量补描述, 可中断续跑

# 广告(博彩)检测
semantic-video scan-ads                  # 扫描全部已入库视频(关键帧 OCR -> 区间聚合 -> VLM 复核)
semantic-video scan-ads 1 --dry-run      # 只输出候选与耗时, 不写库
semantic-video scan-ads 1 --no-vlm       # 跳过 VLM 复核(更快)
semantic-video events                    # 列出事件(id/时间/状态/置信度/线索)
semantic-video events --status needs_review
semantic-video label 3 confirmed         # 人工确认(之后重跑扫描不会覆盖)
semantic-video label 3 rejected --note 误报

# 浏览
semantic-video thumbs                    # 回填切片中点缩略图(可指定视频 id)
semantic-video gallery                   # 生成静态素材页 output/gallery.html
semantic-video gallery --out 素材库.html  # 另存到指定路径

# 导出 / 切片
semantic-video export sv_test.mp4 --format json            # 导出切片清单
semantic-video export 1 --tag 人物 --out 人物素材.csv       # 按标签导出 CSV
semantic-video export 1 --shot-type static --min-duration 3 # 结构化筛选后导出
semantic-video export 1 --exclude-ads                     # 排除落在广告事件里的切片
semantic-video extract sv_test.mp4       # 从数据库重新切片段

# 删除入库记录(源视频不动): 支持 id / 路径 / 目录
semantic-video delete sv_test.mp4                    # 单部
semantic-video delete /Volumes/T9/Movies --dry-run   # 先看目录下会删哪些
semantic-video delete /Volumes/T9/Movies --yes       # 批量删除该目录下所有已入库记录
semantic-video delete /Volumes/T9/Movies             # 不带 --yes 会先列清单并要求确认(y/N)
```

`scenes/export/extract` 里的视频参数既可以是 `id`，也可以是路径或文件名。

`search` 的多词之间是 **AND**，无结果时自动降级 **OR**；单字查询（如 `雾`）走 `LIKE` 兜底。
内置一张小同义词表（孤独/独自/一个人、夜晚/深夜/夜里……）做查询扩展，可在
`config.search.synonyms` 追加。索引在每次 analyze 写入后自动同步。

## 标签与数值特征

每个切片除标签外还存有可检索的数值特征（亮度、饱和度、清晰度、运动量、文字密度、颜色均值、音频能量/过零率/语音音乐占比），可直接用 SQL 筛选：

```sql
-- 找有人物、带字幕、时长 > 3s 的片段
SELECT s.* FROM scenes s
JOIN scene_tags st ON st.scene_id = s.id
JOIN tags t ON t.id = st.tag_id
WHERE t.name = '人物' AND s.duration > 3
  AND EXISTS (SELECT 1 FROM scene_tags st2 JOIN tags t2 ON t2.id = st2.tag_id
              WHERE st2.scene_id = s.id AND t2.name = '有字幕');
```

## 耗时与两阶段用法

一部 1.5~2 小时的电影按镜头切成 600 个切片时，时间花在「CV 特征 + VLM 描述」两段上。

**实测基线（M3 16GB，1080p，热身后）**

| 项目 | 耗时 |
| --- | --- |
| 单次 VLM 推理（image 640，输出约 36 token / 50 字） | 2.8s |
| 单次 VLM 推理（image 768） | 3.8s |
| CV 特征（seek + 6 帧采样 + 光流） | 1.4~2.5s |
| 整片检测（110 分钟，579 镜头） | 171s |

`max_tokens` **不是**速度旋钮：同一帧把上限设成 300 / 200 / 140 / 80，输出都是 36 token、耗时都是 2.8s —— 模型写完七个字段就自己 EOS，不会为凑满而多写。它只是防止偶发啰嗦输出的保险丝。

**真正的风险是内存**。16GB 机器上同时跑「2.2GB 模型 + 视频解码 + 光流数组」时，如果系统 swap 已经吃紧（`sysctl vm.swapusage` 看到 used 接近 total，本机曾出现 9.8G/11.3G），MLX 每步都要把权重从磁盘换回内存，单次推理会从 2.8s 掉到 20s 以上，整片就从 1 小时变成 8 小时。这种情况优化参数没用，要先降内存压力（见下）。

**两阶段（推荐）**

```bash
# 阶段一: 只建库不加载模型, 内存峰值低、几分钟完成, 立刻能按标签/时长/景别检索
semantic-video analyze 电影.mkv --no-caption

# 阶段二: 只跑模型(视频只 seek 单帧), 可中断、可限量、只补缺的, 每条写完就入库
semantic-video caption 电影.mkv --limit 200
semantic-video caption                      # 全库所有缺描述的切片
```

**想更快可以动这几个**

| 手段 | 效果 | 代价 |
| --- | --- | --- |
| `caption.image_size` 768 → 640 | 单次 3.8s → 2.8s | 视觉细节略降（实测语义几乎不变） |
| `sampling.max_frames` 6 → 4 | CV 采样省 1/3 | 运动/光流估计略粗 |
| 关掉占内存的程序（网盘、浏览器）+ 重启后跑 | 避免 swap，可能 10 倍提升 | 无 |
| `--no-caption` 先建库 | 电影级从小时降到分钟 | 暂时没有语义描述 |

想看清慢在哪：加 `-v` 看 DEBUG 日志，每条打印 `提示 tok / 生成 tok / tok/s`，每切片打印 `CV 耗时 + VLM 耗时`。若 `CV 耗时` 占比高说明卡在随机 seek/解码（外接盘、x265 长 GOP 更明显）；若两者都正常但整体很慢，就是内存换页。

## 广告检测（博彩类）

`scan-ads` 的链路：

1. **关键帧**：`ffmpeg -skip_frame nokey` 只解关键帧并缩到 `ads.keyframe_scale`（默认 1280）出图；时间轴以 `ffprobe` 的真实 PTS 为准（`-frame_pts` 的文件名只是帧序号，不能直接当秒用）。
2. **OCR**：项目内 `tools/vision_ocr.swift`（macOS Vision），首次运行用 `swiftc` 编译到 `~/.cache/semantic-video`，**不引入 pip 依赖**；非 JPEG 图片先由 OpenCV 转码（macOS 26 上编出的二进制经 ImageIO 解 PNG 会 SIGBUS）。
3. **候选**：博彩强词（百家乐/老虎机/首存/返水/计划群…）+ 弱词（澳门/葡京/优惠…）+ 网址/域名/电话/Telegram/邀请码模式打分；已有 Caption 描述作为**弱证据**。
4. **聚合**：间隔 < `ads.gap` 的命中共成一个区间，边界吸附到最近镜头切点；单帧单线索的候选直接进 `needs_review`。
5. **复核**：只对候选区间抽 3~5 帧问 VLM（Qwen2.5-VL）「是否博彩广告」，全票否决则 `rejected`，票数不足进 `needs_review`。

落库后：事件与 clip 多对多，重叠足够的 clip 会打上 `广告` / `博彩广告`（`source='ocr'`）；`label` 人工判定写 `status_source='user'`，之后重跑扫描不会覆盖，`export --exclude-ads` 会排除这些切片。

> **没有真实正样本时的验证方式**：用合成的博彩广告图（含 `1XBET`/`百家乐`/`首存`/网址/邀请码）合成一段视频跑全链路，可稳定命中区间；现有 6 部片用来量误报与扫描耗时。这是**词汇级**检测，召回率取决于屏幕文字是否可读，不做画面语义理解。

实测耗时（M 系列 + 1280px OCR 输入）：1080p 94 分钟片，1647 个关键帧，关键帧导出 ≈15s，全量 OCR ≈4 分钟；4K HDR 片关键帧更密（2000+），导出 40~140s，全量 OCR 10~30 分钟。默认 `ads.max_keyframes: 1500` 会按等间隔抽稀，2 小时片约 5~8s 一个采样点（足够抓 10s 以上广告），调高可提升短广告召回。

负样本实测（抽帧模式）：1080p 纪录片 331 帧命中 1 个「葡京」误报（已把地名降为弱词）、4K HDR 剧集 202 帧与 4K 电影 196 帧均 0 命中。

## 配置

复制 `config.example.yaml` 调整检测算法、标签阈值、检索、广告检测、数据库路径等。所有配置项均有注释，未配置项使用内置默认值。

## 项目结构

```
semantic-video/
├── pyproject.toml              # 元数据 + 依赖 + 入口脚本
├── config.example.yaml         # 配置示例
├── src/semantic_video/
│   ├── cli.py                  # 命令行(analyze/detect/list/scenes/tags/export/extract/search/reindex-search)
│   ├── config.py               # 配置加载
│   ├── models.py               # 数据模型
│   ├── db.py                   # SQLite 分表存储 + 非破坏性更新 + FTS 同步
│   ├── search.py               # 中文词汇检索(重叠双字 + 同义词 + 单字兜底)
│   ├── ocr.py                  # OCR Provider(包装 tools/vision_ocr.swift, 无 pip 依赖)
│   ├── ads.py                  # 广告检测: 关键帧 PTS -> OCR -> 线索打分 -> 区间聚合 -> VLM 复核
│   ├── events.py               # 事件落库/状态机/clip 映射/派生标签
│   ├── gallery.py              # 缩略图回填 + 静态 HTML 素材页
│   ├── tools/vision_ocr.swift  # macOS Vision OCR(swiftc 编译到缓存, 首次自动完成)
│   ├── detection.py            # 场景检测(PySceneDetect)
│   ├── features.py             # 视觉/音频特征提取(经典 CV)
│   ├── semantic.py             # 分类标签(shot_type/content/audio/pace)
│   ├── tags.py                 # 内容标签(经典 CV: 字幕/光线/色调/运镜/动态)
│   ├── caption.py              # 切片语义(Qwen2.5-VL: 描述/情绪/景别/内容, 可选)
│   ├── output.py               # 切片导出 + CSV/JSON 导出
│   └── pipeline.py             # 编排
└── tests/                      # 单元测试
```

## 工作原理

1. `detection` 定位镜头边界（以秒计），默认 `adaptive` 自适应阈值（对黑白/低对比度内容稳；`content` HSV 直方图法在黑白片上漏检严重）。`adaptive` 的 `threshold` 是「当前帧差值 ÷ 滚动均值」的比值，**越小越敏感**：慢电影/长镜头欠切时降到 1.5~2.0，快切/碎片过多时升到 4.0~5.0。
2. `subshot` 子镜头内容分割：对时长 >= `subshot.min_length` 的镜头，按 `gap` 采样帧、累计相邻帧的内容变化量，超过 `flux_threshold` 就切一刀。**内容变化快切得密、变化慢切得稀**（与固定时长切片不同）。适合把慢电影的超长镜头切成可用的素材片段。
3. `features` 逐场景抽帧计算视觉特征（亮度/颜色/运动/文字边缘/光流），并用 ffmpeg 解码音频算能量与过零率。**黑白片自动识别**（采样帧饱和度低于 `sampling.bw_saturation`），识别后：检测端自动 `luma_only`（忽略 hue/sat 噪声）、算运动量/内容变化帧差前先高斯去噪（`sampling.denoise`）以抑制胶片颗粒让帧差虚高。
4. `semantic` 映射为 `shot_type/content/audio/pace` 分类；`tags` 映射为 `字幕/光线/色调/运镜/动态`（经典 CV）。
5. `caption`（可选）用 Qwen2.5-VL 给每个切片一次生成 **描述（场景/人物/动作/叙事）+ 情绪 + 景别 + 内容** 四个语义维度，与经典 CV 标签合并入库。
6. `db` 写入 `videos/scenes/tags/scene_tags`，并同步 `description_tokens` 与 `scenes_fts`（中文按「重叠双字」入索引）。
7. `scan-ads`（可选）跑广告检测：关键帧 OCR → 线索打分 → 区间聚合 → 候选区间 VLM 复核 → `events/event_clips/event_evidence` + 切片派生标签。
8. `thumbs` / `gallery`（可选）回填缩略图并生成静态素材页；`output` 按需切片段 / 导出 CSV/JSON。

## 说明与局限

- **重复运行是「非破坏性」的**：视频按 `path` 唯一（`upsert`）；重跑同一视频时按 `(video_id, idx)` 就地更新 `scenes`，时间重叠的旧切片**主键不变**（后续的事件/证据引用不会错位）。机器标签会重建，但 `source='user'` 的人工标签、`description_source='user'` 的人工描述不会被覆盖；旧切片若被删掉，人工标签会先迁移到时间重叠最多的新切片。正常 analyze 路径不再重排主键。
- **抽帧复用**：特征阶段的等距采样会强制包含场景中点，caption 直接复用该帧，不再单独 seek；4K 下约省 0.45s/切片，且描述与原来“中点精确帧”完全一致。可用 `caption.reuse_feature_frames: false` 关闭。
- 经典 CV 标签（字幕/光线/色调/运镜/动态）基于边缘密度、亮度色温、光流、帧差、能量+过零率，零模型依赖、快；语义标签（描述/情绪/景别/内容）由 Qwen2.5-VL 生成，在很暗/高颗粒帧上可能偶发误判。
- **广告检测是词汇级**：只识别画面上「可读」的博彩文字/网址/联系方式；纯图形 logo、口播提及、无文字画面会漏。合成正样本只验证链路，真实召回率需要在有真实正样本后再评估。
- **OCR 依赖 macOS Vision**：需要 Xcode 命令行工具（`swiftc`）；缺失时 `scan-ads` 自动降级为「仅 Caption 线索」，不会中断。
- **中文检索是词汇匹配**，不是语义检索：同义词靠内置小表 + `config.search.synonyms`，向量检索未做。
- 缩略图按切片中点抽帧，4K 上约 0.7s/切片；全库回填是一次性成本，之后只补缺图。
- 复杂混音会归 `mixed`。
- 切片默认 `-c copy` 流拷贝（无损、快），切点对齐关键帧，可能有微小偏移；需帧级精确请改为重编码。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest
```
