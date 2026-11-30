"""配置加载: 默认值 + YAML 覆盖。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Optional

import yaml


@dataclass
class DetectionConfig:
    # adaptive(滚动均值自适应阈值, 对黑白/低对比度内容更稳, 推荐默认)
    # content(HSV 直方图差异, 对黑白片漏检严重) | threshold(帧间强度阈值)
    method: str = "adaptive"
    threshold: Optional[float] = None   # None -> 使用算法默认阈值
    min_scene_len: int = 15
    min_duration: float = 0.5
    # 黑白片只比亮度(忽略 hue/sat 噪声); 仅 content/adaptive 生效。
    # 未显式设置时, pipeline 会采样判断视频是否黑白并自动开启。
    luma_only: bool = False
    # 触发切点的最小帧差(仅 adaptive 生效); 慢电影/低对比度可降到 3~8 以抓弱切点。
    min_content_val: float = 15.0
    # 滚动均值窗口(帧, 仅 adaptive 生效); 越小越敏感, 慢电影可降到 1 抓更多切点。
    window_width: int = 2
    # 跳帧: 每 N+1 帧取 1 帧(仅检测阶段)。1=减半, 2=取 1/3。
    # 注意: 解码仍逐帧做, 只能省"取帧/缩放/比对", 实际约 1.4~1.8× 提速(非 N+1 倍)。
    # 慢电影/长镜头(切点少)设 2 很安全; 快切/碎片多务必设 0。
    frame_skip: int = 0
    # 检测帧源: auto(优先 ffmpeg 硬件解码, 不可用回退 opencv) / opencv / ffmpeg。
    # ffmpeg 方案在 4K HEVC 上比 opencv 快约 6~7 倍(解码时直接缩到 detect_scale)。
    backend: str = "auto"
    # 检测时把画面缩到长边该像素; 320 足够(检测器内部还会再缩到 ~256)。
    detect_scale: int = 320


@dataclass
class SamplingConfig:
    max_frames: int = 6
    downscale: int = 640
    motion_gap: float = 0.5       # 运动量帧对的时间间隔(秒), 近似真实镜头动态
    # 黑白/高颗粒片算运动量(帧差)前先高斯去噪, 抑制颗粒让帧差虚高。
    denoise: bool = True
    # 采样帧平均饱和度低于此值 -> 判为黑白片(用于 luma_only/去噪/阈值覆盖)。
    bw_saturation: float = 8.0


@dataclass
class AudioDspConfig:
    """音频 DSP 特征(纯 numpy, 不依赖 librosa)。

    只产出可测量的 Technical Features; 语义标签不在这里产生(见 docs/adr/0002)。
    """

    sample_rate: int = 16000       # 解码采样率(16k 足够谱特征与 BPM)
    n_fft: int = 2048
    hop: int = 512
    silence_db: float = -40.0      # 低于此帧响度算静音(用于静音占比/切段)
    fade_seconds: float = 1.5      # 淡入/淡出最大测量窗口
    chunk_seconds: float = 60.0    # 流式解码块大小(控制内存峰值)
    # BPM 的先验(只用来解决「半速/倍速」歧义, 不改变测量值):
    # 自相关在 2x/0.5x 周期上常有同等高的峰, 用对数正态先验挑更常见的那个。
    tempo_prior_bpm: float = 120.0
    tempo_prior_octaves: float = 0.5   # ±0.5 octave 的权重降至 e^-0.5(约 0.61)


@dataclass
class AudioSegmentConfig:
    """音频切段(派生数据, 源文件不切)。

    默认关闭: 整首音频作为一个单元。开启后按静音间隔切段, 适合音效合集;
    注意「声音的语义边界不一定等于静音边界」, 所以这不是默认行为。
    """

    enabled: bool = False
    strategy: str = "silence"      # 目前只实现 silence
    min_duration: float = 1.0      # 段最短时长(更短的并入相邻段)
    min_silence_duration: float = 0.5
    silence_threshold_db: float = -40.0
    max_units: int = 200           # 单文件最多切多少段(防止合集切出上千段)


@dataclass
class ClapConfig:
    """CLAP 零样本音频标签(可选; 未装 torch/transformers 时自动跳过)。"""

    enabled: bool = True
    model: str = "laion/clap-htsat-unfused"
    device: str = "auto"           # auto -> mps 可用则 mps, 否则 cpu
    top_k: int = 3
    # CLAP 输出的是余弦相似度, 不是概率; 阈值需按实际素材实测(不同曲库分布不同)。
    min_score: float = 0.10
    max_seconds: float = 30.0      # 每段只取前 N 秒编码(长 BGM 的语义通常一致)
    store_embeddings: bool = True
    labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLAP_LABELS))
    # 标签 -> 单元的 audio 分类(music/sfx/speech/ambience); 未命中保持 unknown
    type_labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLAP_TYPES))


DEFAULT_CLAP_TYPES: dict[str, str] = {
    "背景音乐": "music",
    "环境音": "ambience",
    "音效": "sfx",
    "人声": "speech",
    "旁白": "speech",
}


DEFAULT_CLAP_LABELS: dict[str, str] = {
    # 音频类型
    "背景音乐": "background music soundtrack",
    "音效": "sound effect impact",
    "环境音": "ambient environment noise",
    "人声": "human voice speaking",
    "旁白": "narration voiceover",
    # 节奏
    "快节奏": "fast tempo energetic rhythm",
    "慢速": "slow calm tempo",
    # 情绪/氛围
    "温馨": "warm gentle cozy music",
    "紧张": "tense suspenseful dramatic music",
    "悲伤": "sad melancholic music",
    "欢快": "happy upbeat cheerful music",
    "压抑": "dark oppressive heavy music",
    "神秘": "mysterious ambient music",
    "浪漫": "romantic soft music",
    "宁静": "quiet peaceful calm ambience",
    "热闹": "lively crowded busy ambience",
    "孤独": "lonely sparse music",
    "恐怖": "horror eerie scary sound",
    # 音乐风格/乐器(中英混排: CLAP 对中文描述同样有效, 混排能兼顾两种叫法)
    "影视配乐": "cinematic orchestral film score 电影配乐",
    "电子乐": "electronic synth beat 电子音乐",
    "摇滚": "rock guitar drums 摇滚乐",
    "钢琴": "solo piano melody 钢琴独奏",
    "弦乐": "string ensemble 弦乐",
    "鼓点": "drum loop percussion 鼓点节拍",
    # 常见实景音效
    "雨声": "rain falling 下雨的声音",
    "风声": "wind blowing 刮风的声音",
    "海浪": "ocean waves 海浪拍岸",
    "鸟鸣": "birds chirping 鸟叫声",
    "城市噪音": "city traffic street noise 城市街道噪音",
    "机械声": "machine engine mechanical sound 机器运转声",
    "掌声": "applause clapping crowd 掌声",
    "脚步声": "footsteps walking 走路脚步声",
    "关门声": "door closing slam 关门声",
    "提示音": "notification beep alert 电子提示音",
    "爆炸": "explosion blast 爆炸声",
    "汽车驶过": "car passing by 汽车驶过",
    "人群": "crowd chatter people talking 人群说话声",
}


@dataclass
class AudioConfig:
    """音频分析总配置: 基础(视频音轨) + DSP + 切段 + CLAP。"""

    enabled: bool = True
    sample_rate: int = 16000
    window: float = 0.025
    hop: float = 0.010
    rms_silence: float = 0.01
    zcr_speech: float = 0.10
    dsp: AudioDspConfig = field(default_factory=AudioDspConfig)
    segmentation: AudioSegmentConfig = field(default_factory=AudioSegmentConfig)
    clap: ClapConfig = field(default_factory=ClapConfig)


@dataclass
class ImageConfig:
    """图片单元: 语义沿用 Qwen2.5-VL, 文字用 macOS Vision OCR。"""

    ocr: bool = True               # 图中文字存 ocr_text 并进全文检索(与描述分开)
    ocr_max_side: int = 1600       # OCR 前缩到长边该像素(大图更稳更快)


@dataclass
class SemanticConfig:
    motion_static: float = 0.6
    motion_smooth: float = 2.5
    face_ratio: float = 0.35
    text_score: float = 0.05
    speech_ratio: float = 0.30
    music_ratio: float = 0.50
    silence_ratio: float = 0.80
    pace_fast: float = 1.0
    pace_slow: float = 3.0
    pace_long: float = 8.0
    # 黑白片阈值覆盖(胶片颗粒会让运动/文字误判, 黑白时自动抬高)
    bw_motion_static: float = 1.0
    bw_motion_smooth: float = 4.0
    bw_text_score: float = 0.10


@dataclass
class TagConfig:
    """内容标签(经典 CV 部分): 字幕/光线/色调/运镜/动态。

    语义维度(景别/内容/情绪)由 Qwen2.5-VL 在 caption.py 中生成, 不在此判定。
    """

    face: float = 0.35            # 人脸占比 -> 打斗判定(人脸检测已移除, 保留字段)
    subtitle_text: float = 0.03   # 底部 1/3 边缘密度 -> 有字幕
    image_text: float = 0.05      # 整图边缘密度 -> 图片带文字(海报/截图)
    action: float = 2.5           # 平均帧差 -> 运动
    fight: float = 8.0            # 人物 + 平均帧差 -> 打斗
    bw_action: float = 4.0        # 黑白片"运动"阈值
    # ---- 光线(明暗/时间) ----
    bright_level: float = 150.0   # 亮度 >= 此值 -> 明亮
    dim_bright: float = 70.0      # 亮度 < 此值 -> 昏暗
    night_bright: float = 40.0    # 亮度 < 此值 -> 夜晚
    dusk_lo: float = 60.0         # 黄昏亮度下限
    dusk_hi: float = 150.0        # 黄昏亮度上限
    dusk_warm: float = 18.0       # r-b 超此值且亮度在黄昏区间 -> 黄昏
    # ---- 色调 ----
    warm_tone: float = 15.0       # r-b > 此值 -> 暖调
    cool_tone: float = 15.0       # b-r > 此值 -> 冷调
    # ---- 运镜(光流) ----
    move_static: float = 1.5      # flow_mag < 此值 -> 固定
    move_zoom: float = 0.35       # |flow_radial| > 此值 -> 推/拉
    move_coherent: float = 0.45   # flow_coherence > 此值 -> 摇移


@dataclass
class SubshotConfig:
    """子镜头内容分割: 在长镜头内部按累计内容变化切分。

    与 max_scene_len(固定时长)不同, 这里是内容感知的: 内容变化快就切得密,
    变化慢就切得稀。适合把慢电影的超长镜头切成可用的素材片段。
    """

    enabled: bool = True
    min_length: float = 20.0       # 仅对时长 >= 此秒数的镜头做子镜头切分
    gap: float = 3.0               # 内容对比采样间隔(秒); 越大越快越粗
    flux_threshold: float = 300.0  # 累计内容变化量阈值; 越大子镜头越少/越长
    min_sub_length: float = 8.0    # 合并短于此秒数的子镜头


@dataclass
class CaptionConfig:
    """切片语义: 用 Qwen2.5-VL(mlx-vlm) 一次生成 描述 + 情绪 + 景别 + 内容。

    未安装 mlx-vlm 或加载失败时自动跳过, 不影响经典 CV 标签(字幕/光线/色调/运镜/动态)。
    """

    enabled: bool = True
    model: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    prompt: str = (
        "请用中文分析这张图片，严格按以下七个字段各一行输出，每行不超过18字，不要多余解释："
        "场景（地点/环境）；人物（有哪些人及特征，无则写无）；动作（正在发生什么）；"
        "叙事（这一幕在表达什么/氛围）；"
        "情绪（从温馨/紧张/悲伤/欢快/压抑/神秘/浪漫/宁静/热闹/孤独/恐怖/冷峻中选1-2个）；"
        "景别（从特写/近景/中景/全景/空镜中选一个）；"
        "内容（只从 人物/动物/建筑/风景/车辆/物品/文字 中选一个）。"
    )
    max_frames: int = 1                 # 每场景抽帧数(取中段)
    # 生成长度上限(只是保险丝)。实测七行字段写出约 36 token / 50 字后模型自己 EOS,
    # 把 300/200/140/80 都设一遍, 耗时与输出完全相同 —— 它不会"为凑满而多写"。
    # 200 是给偶尔啰嗦的输出留的安全余量, 正常不触发。
    max_tokens: int = 200
    # 送模型的图长边(像素)。实测同一帧 768 -> 570 提示 token / 3.8s, 640 -> 441 / 2.8s,
    # 视觉 token 与 prefill 都降下来, 语义质量基本不变, 是少数真正省时间的旋钮。
    image_size: int = 640
    # 复用特征采样帧: 特征阶段已按时间等距抽了 sampling.max_frames 帧, caption 直接取
    # 离目标时刻最近的一帧, 不再单独 seek。4K 随机 seek 约 0.45s/次, 短场景占多数, 省得多。
    reuse_feature_frames: bool = True
    # 最近采样帧与目标时刻的最大偏差(秒); 超过则回退为精确 seek, 避免长场景偏太多。
    reuse_max_gap: float = 2.0


@dataclass
class OcrConfig:
    """OCR 走项目内 Swift + macOS Vision, 无 pip 依赖。"""

    enabled: bool = True
    langs: tuple[str, ...] = ("zh-Hans", "en-US")
    min_confidence: float = 0.15   # 低于此置信度的行丢弃


@dataclass
class AdsConfig:
    """广告(博彩)检测: 关键帧 OCR 候选 + 区间聚合 + 候选区间 VLM 复核。"""

    enabled: bool = True
    keyframe_scale: int = 1280     # 关键帧先缩到长边该像素再 OCR(4K 全片能快 3~4 倍)
    # 单视频最多处理的关键帧数(超出按等间隔抽稀)。1500 在 1.5~2.5h 片子上约 5~8s
    # 一个采样点, 够抓 10s 以上的广告; 要抓更短的广告可调高(OCR 耗时线性增长)。
    max_keyframes: int = 1500
    gap: float = 5.0               # 相邻命中间隔小于此值合并为同一区间
    tail: float = 2.0              # 区间尾部延展(秒)
    snap: float = 3.0              # 边界吸附到镜头切点的容差(秒)
    min_score: float = 1.0         # 候选区间的最低分(强词=1.0)
    min_duration: float = 1.0      # 事件最小时长
    vlm_review: bool = True        # 是否对候选区间做 VLM 复核
    vlm_frames: int = 4            # 每个候选区间抽几帧复核(3~5)
    min_clip_overlap: float = 0.3  # clip 与事件重叠达到其时长比例才打广告标签
    keywords_extra: list[str] = field(default_factory=list)  # 追加博彩强词


@dataclass
class SearchConfig:
    """中文词汇检索(无 jieba): 重叠双字索引 + FTS5。

    这是词汇检索, 不是语义检索; 索引由 db 层在写入切片时自动同步,
    ``semantic-video reindex-search`` 可全量重建。
    """

    enabled: bool = True
    default_limit: int = 20
    max_limit: int = 200
    # 追加同义词: yaml 写 {孤独: [独处, 落单]}, 与内置同义词表合并
    synonyms: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class OutputConfig:
    dir: str = "output"
    extract: bool = False
    extract_format: str = "mp4"
    extract_prefix: str = "scene"
    ffmpeg: str = "ffmpeg"


@dataclass
class DatabaseConfig:
    path: Optional[str] = None     # None -> output.dir/semantic_video.db


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    tagging: TagConfig = field(default_factory=TagConfig)
    subshot: SubshotConfig = field(default_factory=SubshotConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    ads: AdsConfig = field(default_factory=AdsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    jobs: int = 1

    @classmethod
    def from_file(cls, path: Optional[str]) -> "Config":
        cfg = cls()
        if not path or not os.path.exists(path):
            return cfg
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        cfg = cls()
        for section_name in (
            "detection", "sampling", "audio", "semantic", "tagging",
            "subshot", "caption", "image", "search", "ocr", "ads",
            "output", "database",
        ):
            section = getattr(cfg, section_name)
            raw = data.get(section_name)
            if not isinstance(raw, dict):
                continue
            _apply_section(section, raw)
        if data.get("jobs") is not None:
            cfg.jobs = int(data["jobs"])
        return cfg


def _apply_section(section: Any, raw: dict[str, Any]) -> None:
    """把 YAML 段写进 dataclass; 嵌套段(audio.dsp 等)递归进入子 dataclass。"""
    for key, value in raw.items():
        if not hasattr(section, key):
            continue
        current = getattr(section, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_section(current, value)
        else:
            setattr(section, key, value)
