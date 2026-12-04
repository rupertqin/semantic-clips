"""配置加载: 默认值 + YAML 覆盖。"""
from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Mapping, Optional

import yaml

from . import role as rolemod

log = logging.getLogger(__name__)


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
    """CLAP 零样本音频标签(可选; 未装 torch/transformers 时自动跳过)。

    ``labels`` 有两种写法, 语义不同:

    - **分维度**(推荐): ``{维度: {标签: 提示词 或 [提示词...]}}``。每个维度**独立排名**,
      维度之间不抢名额; 维度名同时写进 ``tags.category``, 可按维度检索/过滤。
    - **扁平**(兼容旧配置): ``{标签: 提示词}``, 视为单维度「音频」。所有候选在一个
      池子里竞争 —— 标签越多, ``top_k`` 越容易被最泛化的词占满, 所以扩词前必须先分维度。
    """

    enabled: bool = True
    model: str = "laion/clap-htsat-unfused"
    device: str = "auto"           # auto -> mps 可用则 mps, 否则 cpu
    # 维度缺省值(每个维度可在 ``dimensions`` 里单独覆盖; 扁平写法直接用这三个)
    top_k: int = 2
    # CLAP 输出的是余弦相似度, 不是概率; 阈值需按实际素材实测(不同曲库分布不同)。
    # 0.10 会让每条素材都凑满 top_k(出现「2 秒提示音被判成汽车驶过」), 收紧到 0.20。
    min_score: float = 0.20
    # 「前两名太近」闸门(0 = 关闭): 命中但仍不可靠时标签状态写 uncertain 交人工核对。
    # 与 role.min_margin 同一个思路 —— CLAP 分数没有校准, 只能靠实测分布定。
    min_margin: float = 0.0
    # 两条旁证(都不新增模型), 用来把"分差太小"的命中从 uncertain 里救出来:
    # 1) prompt_confirm: 维度内所有英文措辞都指向同一标签 -> 状态写 confirmed
    # 2) dsp_veto: 用实测淡入/淡出/静音否掉物理上不成立的结构候选(见 evidence.py)
    prompt_confirm: bool = True
    dsp_veto: bool = True
    max_seconds: float = 30.0      # 单个窗口的秒数(CLAP 的舒适区)
    # 多窗口: 长音频不再只看前 max_seconds 秒 —— 97 秒曲子的后半段原来完全不可见。
    # 单元向量 = 各窗口向量均值再 L2 归一化; 标签在多窗口上投票(见 ADR 0007)。
    max_windows: int = 4
    # 局部维度: 这些标签只在某一段成立(一次性事件), 投票时要求"至少出现 1 次";
    # 其余维度是全局属性(含「结构」—— 循环/渐入/渐出描述的是整首的包络), 要求多数窗口
    # 都出现, 只在个别窗口出现的降级为 uncertain。
    local_dimensions: list[str] = field(default_factory=lambda: ["事件"])
    store_embeddings: bool = True
    labels: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_CLAP_LABELS))
    # 每维度覆盖: {维度: {top_k / min_score / min_margin / enabled}}
    dimensions: dict[str, Any] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_CLAP_DIMENSIONS)
    )
    # 标签 -> 单元的 audio 分类(music/sfx/speech/ambience); 未命中保持 unknown。
    # 只有「用途」维度的标签该出现在这里(内容维度不决定用途)。
    type_labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLAP_TYPES))


DEFAULT_CLAP_TYPES: dict[str, str] = {
    "背景音乐": "music",
    "环境音": "ambience",
    "音效": "sfx",
    "人声": "speech",
    "旁白": "speech",
}


# 提示词一律英文: ADR 0004 实测同一查询中文 top1 会跑偏(CLAP 文本塔是英文语料)。
# 标签名保持中文作规范名(展示/检索用), 一个标签可以给多条英文措辞 —— 打分取类内最大值。
# **同一维度内每个标签的措辞条数必须相等**: 分数取 max, 措辞多的标签会系统性占便宜。
DEFAULT_CLAP_LABELS: dict[str, dict[str, list[str]]] = {
    # 用途 = 素材能拿来干什么(与 role.py 的判定同源: type_labels 只映射这一维度)
    "用途": {
        "背景音乐": ["background music soundtrack"],
        "音效": ["sound effect impact"],
        "环境音": ["ambient environment noise"],
        "人声": ["human voice speaking"],
        "旁白": ["narration voiceover"],
    },
    # 声源 = 声音本身是什么(持续存在, 不强调"发生了什么")
    "来源": {
        "雨声": ["rain falling", "rainstorm downpour"],
        "风声": ["wind blowing", "strong gusty wind"],
        "雷声": ["thunder rumble", "thunderstorm crack"],
        "海浪": ["ocean waves crashing", "sea surf on shore"],
        "鸟鸣": ["birds chirping", "bird song in forest"],
        "城市噪音": ["city street traffic noise", "urban traffic honking"],
        "机械声": ["machine engine running", "industrial machinery hum"],
        "火焰声": ["fire crackling", "burning campfire"],
        "人群": ["crowd chatter people talking", "busy crowd murmur"],
    },
    # 事件 = 发生了什么(短促、有起音; 与"来源"分开才能组合检索)
    "事件": {
        "撞击": ["impact hit thud", "hard collision knock"],
        "爆炸": ["explosion blast", "bomb detonation"],
        "脚步声": ["footsteps walking", "footsteps on leaves"],
        "呼啸": ["whoosh swoosh", "fast air swoosh"],
        "滴水": ["water drip", "dripping water drops"],
        "摩擦": ["scrape friction", "rubbing metal surface"],
        "振铃": ["ringing bell telephone", "phone ring alert"],
        # UI/按键类: 实测能准确抓住键盘敲击(0.56), 只带出 6 条零散瞬态, 不污染
        "按键": ["keyboard typing clicks", "button click press"],
        "翻页": ["page turn paper", "book page flipping"],
        "掌声": ["applause clapping crowd", "audience applause"],
        "关门声": ["door closing slam", "door shut"],
        "提示音": ["notification beep alert", "electronic beep tone"],
        "汽车驶过": ["car passing by", "vehicle drive past"],
    },
    # 乐器与编制(音乐素材检索)
    "乐器": {
        "钢琴": ["solo piano melody", "piano chords"],
        "吉他": ["acoustic guitar", "electric guitar riff"],
        "弦乐": ["string ensemble violin", "bowed strings section"],
        "铜管": ["brass trumpet horn", "brass section fanfare"],
        "鼓点": ["drum loop percussion", "drum kit groove"],
        "贝斯": ["bass guitar line", "deep bass groove"],
        "合成器": ["synthesizer pad", "synth arpeggio"],
        "合唱": ["choir voices singing", "choral vocals"],
    },
    # 音乐风格
    "风格": {
        "影视配乐": ["cinematic orchestral film score", "epic trailer music"],
        "电子乐": ["electronic synth beat", "electronic dance music"],
        "古典": ["classical orchestra", "baroque chamber music"],
        "爵士": ["jazz band swing", "smooth jazz"],
        "摇滚": ["rock band guitar drums", "distorted rock riff"],
        "氛围": ["ambient drone music", "atmospheric soundscape music"],
    },
    # 音色/质感(听感描述, 不涉及情绪)
    "质感": {
        "金属感": ["metallic clang", "metal ringing tone"],
        "空灵": ["ethereal airy", "airy floating texture"],
        "厚重": ["deep heavy low end", "thick boomy bass"],
        "尖锐": ["sharp piercing high", "harsh high frequency"],
        "失真": ["distorted noisy", "clipping saturated"],
        "颗粒感": ["grainy textured crackle", "rough gritty texture"],
    },
    # 节奏与能量(与 DSP 的 BPM 数值分开: 这里是听感, 那里是测量值)
    "节奏": {
        "快节奏": ["fast tempo energetic rhythm", "rapid driving beat"],
        "慢速": ["slow calm tempo", "slow sparse pace"],
        "规律脉冲": ["steady rhythmic pulse", "repetitive steady beat"],
        "稀疏": ["sparse minimal", "few isolated sounds"],
        "强烈": ["intense loud powerful", "aggressive heavy energy"],
    },
    # 时间结构(怎么变化)
    "结构": {
        "循环": ["looping repeating loop", "seamless loop"],
        "渐入": ["fade in intro build", "gradual entrance"],
        "渐出": ["fade out ending", "gradual decay ending"],
        "爆发": ["sudden burst hit", "abrupt loud impact start"],
        "衰减": ["decaying tail", "fading resonance tail"],
    },
    # 情绪氛围(与"能量"分开记: 悲伤也可以高能量)
    "情绪": {
        "温馨": ["warm gentle cozy music", "warm tender mood"],
        "紧张": ["tense suspenseful dramatic music", "tense urgent suspense"],
        "悲伤": ["sad melancholic music", "sorrowful emotional"],
        "欢快": ["happy upbeat cheerful music", "uplifting joyful"],
        "压抑": ["dark oppressive heavy music", "bleak oppressive"],
        "神秘": ["mysterious ambient music", "enigmatic mysterious atmosphere"],
        "浪漫": ["romantic soft music", "tender romantic"],
        "宁静": ["quiet peaceful calm ambience", "serene peaceful"],
        "热闹": ["lively crowded busy ambience", "bustling lively crowd"],
        "孤独": ["lonely sparse music", "solitary desolate"],
        "恐怖": ["horror eerie scary sound", "creepy unsettling horror"],
    },
    # 人声特征(旁白已在「用途」里, 不重复定义)
    "人声特征": {
        "对话": ["conversation dialogue", "two people talking"],
        # 措辞必须具体: "singing vocals" 这类泛词会把纯器乐也拉过来(实测 97 条里 43 条命中)
        "歌唱": ["human voice singing a song", "vocalist singing words"],
        "耳语": ["whispering voice", "quiet whisper"],
        "喊叫": ["shouting scream", "loud yelling"],
        "笑声": ["laughter", "people laughing"],
    },
}

# 每维度默认参数(可在 config.yaml 的 audio.clap.dimensions 里逐维度覆盖)。
#
# 这组值是在 97 条真实素材(短音效 + 循环配乐, 以 mixkit/rodrieffects 为主)上实测出来的:
# 各维度 top1 相似度中位数差得很远 —— 来源 0.13, 质感 0.19, 乐器 0.31, 风格 0.33 ——
# 所以**一个全局 min_score 必然让某些维度恒空、某些恒满**。这正是要分维度阈值的原因。
# 目标覆盖率约 1/5~1/2: 全空说明词不对(或这段素材本来没这个属性), 每条都命中说明门槛太低。
# 换一个曲库(例如全是人声旁白)必须用 ``retag --dry-run`` 重新校准。
#
# top_k: 内容本身多值的维度(来源/事件/乐器/情绪)给 2, 互斥的维度(风格/质感/结构)给 1。
# min_margin: 抽象维度的 top1 常常只是"矮子里拔将军", 前两名太近时标 uncertain 交人工。
DEFAULT_CLAP_DIMENSIONS: dict[str, dict[str, Any]] = {
    "用途": {"top_k": 2, "min_score": 0.28, "min_margin": 0.02},
    "来源": {"top_k": 2, "min_score": 0.24, "min_margin": 0.02},
    "事件": {"top_k": 2, "min_score": 0.26, "min_margin": 0.04},
    "乐器": {"top_k": 2, "min_score": 0.28, "min_margin": 0.04},
    "风格": {"top_k": 1, "min_score": 0.28, "min_margin": 0.04},
    "质感": {"top_k": 1, "min_score": 0.26, "min_margin": 0.04},
    "节奏": {"top_k": 1, "min_score": 0.28, "min_margin": 0.04},
    "结构": {"top_k": 1, "min_score": 0.26, "min_margin": 0.06},
    "情绪": {"top_k": 2, "min_score": 0.30, "min_margin": 0.06},
    "人声特征": {"top_k": 1, "min_score": 0.26, "min_margin": 0.04},
}

# 扁平写法的标签归到这个名字下(旧的 ``labels: {标签: 提示词}`` 配置)
FLAT_CLAP_DIMENSION = "音频"


@dataclass(frozen=True)
class ClapDimension:
    """一个打分维度: 候选标签 + 各自的排名参数(已合并默认值与覆盖项)。"""

    name: str
    tags: dict[str, tuple[str, ...]]      # 标签 -> 英文提示词(≥1 条)
    top_k: int = 2
    min_score: float = 0.20
    min_margin: float = 0.0

    @property
    def prompt_count(self) -> int:
        return sum(len(v) for v in self.tags.values())


def _clap_tags(items: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """``{标签: 提示词 | [提示词]}`` -> ``{标签: (提示词...)}``; 非法项跳过并告警。"""
    tags: dict[str, tuple[str, ...]] = {}
    for raw_name, prompts in items.items():
        name = str(raw_name).strip()
        if isinstance(prompts, str):
            seq: Any = (prompts,)
        elif isinstance(prompts, (list, tuple)):
            seq = prompts
        else:
            log.warning("CLAP 标签 %s 的提示词必须是字符串或列表, 已忽略", name)
            continue
        cleaned = tuple(str(p).strip() for p in seq if str(p or "").strip())
        if not name or not cleaned:
            continue
        tags[name] = cleaned
    return tags


def embedding_key(cfg: ClapConfig) -> str:
    """音频向量的口径键: 模型 id + 窗口聚合方式。

    ADR 0004 定过 ``model`` + ``model_version`` 是唯一兼容键, 并点名了这个弱点:
    同 id 权重换了、库版本没变时键不会变。窗口聚合正好是这种情况 —— 它改变向量取值,
    但模型 id 与 transformers 版本都不动。所以把口径写进键:
    ``模型@window{窗口秒数}x{窗口数}``。换窗口策略即换键, 新旧向量不会被静默混算。
    """
    return f"{cfg.model}@window{int(cfg.max_seconds)}x{int(cfg.max_windows)}"


def clap_dimensions(cfg: ClapConfig) -> list[ClapDimension]:
    """把配置里的 ``labels`` + ``dimensions`` 归一成可打分的维度列表。

    扁平写法(``labels`` 值是字符串/列表)归一成单维度 :data:`FLAT_CLAP_DIMENSION`,
    行为与分维度之前完全一致; 分维度写法逐维度合并默认参数与 YAML 覆盖。
    """
    raw = cfg.labels or {}
    if not raw:
        return []
    nested = any(isinstance(v, dict) for v in raw.values())
    overrides = cfg.dimensions or {}
    dims: list[ClapDimension] = []
    if not nested:
        tags = _clap_tags(raw)
        if tags:
            dims.append(
                ClapDimension(
                    FLAT_CLAP_DIMENSION, tags,
                    max(1, int(cfg.top_k)), float(cfg.min_score), float(cfg.min_margin),
                )
            )
        return dims
    for raw_name, items in raw.items():
        name = str(raw_name).strip()
        if not isinstance(items, dict):
            log.warning("CLAP 维度 %s 不是「标签: 提示词」映射, 已忽略", name)
            continue
        tags = _clap_tags(items)
        if not tags:
            log.warning("CLAP 维度 %s 没有可用标签, 已忽略", name)
            continue
        knobs = {**DEFAULT_CLAP_DIMENSIONS.get(name, {}), **(overrides.get(name) or {})}
        if not bool(knobs.get("enabled", True)):
            continue
        dims.append(
            ClapDimension(
                name, tags,
                max(1, int(knobs.get("top_k", cfg.top_k))),
                float(knobs.get("min_score", cfg.min_score)),
                float(knobs.get("min_margin", cfg.min_margin)),
            )
        )
    return dims


@dataclass
class RoleConfig:
    """音频用途判定(配乐/音效/环境音/转场/人声)。

    判定只由音频向量驱动, 与文件名无关 —— 素材名可能是一串无意义数字。
    提示词用英文(CLAP 语料为英文), 每类多组措辞, 取该类最大值作为分数。
    """

    enabled: bool = True
    # 用途 -> 提示词列表(可在 config.yaml 覆盖; 改这里会让 CLAP 重新编码文本)
    prompts: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in rolemod.ROLE_PROMPTS.items()}
    )
    # 不可靠闸门: 相似度太低或前两名太近 -> needs_review(交人工核对), 不是概率阈值
    # 与 config.yaml 保持一致(0.03): 0.02 时「掌声 vs 转场」这类差 0.02 的误判会漏过
    min_score: float = 0.15
    min_margin: float = 0.03
    dirs: dict[str, str] = field(default_factory=lambda: dict(rolemod.ROLE_DIRS))


@dataclass
class AudioConfig:
    """音频分析总配置: 基础(视频音轨) + DSP + 切段 + CLAP + 用途判定。"""

    enabled: bool = True
    sample_rate: int = 16000
    window: float = 0.025
    hop: float = 0.010
    rms_silence: float = 0.01
    zcr_speech: float = 0.10
    dsp: AudioDspConfig = field(default_factory=AudioDspConfig)
    segmentation: AudioSegmentConfig = field(default_factory=AudioSegmentConfig)
    clap: ClapConfig = field(default_factory=ClapConfig)
    role: RoleConfig = field(default_factory=RoleConfig)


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


# ---- 切片语义词表(唯一来源) ----
# prompt(build_caption_prompt)、解析器(caption._parse)、标签字典(db.DEFAULT_TAGS)
# 都从这里取词, 避免三处各写一份互相漂移。
#
# 「中性」是退路: 没有它模型只能从最接近的强情绪里硬挑一个 —— 库内 top3
# (孤独/紧张/神秘)占七成, 有一部分就是"必须选一个"造成的。
MOOD_LABELS: tuple[str, ...] = (
    "温馨", "紧张", "悲伤", "欢快", "压抑", "神秘", "浪漫",
    "宁静", "热闹", "孤独", "恐怖", "冷峻",
    "中性",
)
SHOT_SCALE_LABELS: tuple[str, ...] = ("特写", "近景", "中景", "全景", "空镜")


def build_caption_prompt() -> str:
    """内置引导语: 字段与词表都由上面的常量生成, 改词表只改这一处。"""
    moods = "/".join(MOOD_LABELS)
    shots = "/".join(SHOT_SCALE_LABELS)
    return (
        "请用中文分析这张图片，严格按以下七个字段各一行输出，每行不超过18字，不要多余解释："
        "场景（地点/环境）；人物（有哪些人及特征，无则写无）；动作（正在发生什么）；"
        "叙事（这一幕在表达什么/氛围）；"
        f"情绪（从{moods}中选1-2个）；"
        f"景别（从{shots}中选一个）；"
        "内容（只从 人物/动物/建筑/风景/车辆/物品/文字 中选一个）。"
    )


@dataclass
class CaptionConfig:
    """切片语义: 用 Qwen2.5-VL(mlx-vlm) 一次生成 描述 + 情绪 + 景别 + 内容。

    未安装 mlx-vlm 或加载失败时自动跳过, 不影响经典 CV 标签(字幕/光线/色调/运镜/动态)。
    """

    enabled: bool = True
    model: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    # 空 = 用 build_caption_prompt()(由 MOOD_LABELS/SHOT_SCALE_LABELS 生成)。
    # 只有确实要手写实验性引导语时才在这里覆盖; 改词表请改常量, 不要改字符串。
    prompt: str = ""
    max_frames: int = 1                 # 每场景抽帧数(取中段)
    # 生成长度上限(保险丝)。七字段实测约 36 token 后自然 EOS; 320 是给「自定义
    # prompt / 更长的叙事」留的余量 —— 撞上限会截掉行序靠后的字段, 且以前完全
    # 静默, 现在 caption 会告警并计入 --dump 的 truncated。
    max_tokens: int = 320
    # 送模型的图长边(像素)。实测同一帧 768 -> 570 提示 token / 3.8s, 640 -> 441 / 2.8s,
    # 视觉 token 与 prefill 都降下来, 语义质量基本不变, 是少数真正省时间的旋钮。
    image_size: int = 640
    # 复用特征采样帧: 特征阶段已按时间等距抽了 sampling.max_frames 帧, caption 直接取
    # 离目标时刻最近的一帧, 不再单独 seek。4K 随机 seek 约 0.45s/次, 短场景占多数, 省得多。
    reuse_feature_frames: bool = True
    # 最近采样帧与目标时刻的最大偏差(秒); 超过则回退为精确 seek, 避免长场景偏太多。
    reuse_max_gap: float = 2.0
    # 撞上 max_tokens 或输出明显退化(刷屏字符/整句复读)时, 当场重跑该帧的次数(0 关)。
    # 关键前提: mlx-vlm 默认 temperature=0(贪心), 同参数重跑必然复现同一串坏输出,
    # 所以重试必须换采样参数(下面两项)才有效 —— 这也是「事后原样重跑」治不了的原因。
    retry_truncated: int = 2
    retry_temperature: float = 0.3        # 重试时的采样温度(打破贪心复读)
    retry_repetition_penalty: float = 1.05  # 重试时的重复惩罚(再压一层复读)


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
