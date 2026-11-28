"""数据模型: 视频信息、场景、特征、语义标签、场景结果。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class VideoInfo:
    """源视频的静态信息(只读, 不移动文件)。"""

    path: str
    name: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    duration: float = 0.0
    has_audio: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Scene:
    """一个连续场景, [start, end) 单位秒。"""

    index: int
    start: float
    end: float
    frame_start: int = 0
    frame_end: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SceneTags:
    """场景语义标签(机器可读分类)。"""

    shot_type: str = "unknown"      # static | smooth | dynamic
    content: str = "unknown"        # talking_head | title_card | text_overlay | b_roll
    audio: str = "unknown"          # speech | music | silence | mixed | no_audio
    pace: str = "unknown"           # fast_cut | normal | slow | long_take
    suggested_use: str = "一般素材"   # 面向剪辑师的使用建议

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class SceneFeatures:
    """场景的数值特征(检索/标签判定用)。"""

    brightness: Optional[float] = None
    saturation: Optional[float] = None
    is_bw: bool = False            # 采样帧平均饱和度低于阈值 -> 黑白片
    sharpness: Optional[float] = None
    motion: Optional[float] = None
    face_ratio: Optional[float] = None
    flow_mag: Optional[float] = None           # 光流平均幅值(运镜)
    flow_coherence: Optional[float] = None     # 光流方向一致性 0~1(摇移 vs 手持)
    flow_radial: Optional[float] = None        # 光流径向分量(-1~1, 推/拉)
    text_score: Optional[float] = None
    lower_text_score: Optional[float] = None   # 画面底部 1/3 的边缘密度(字幕)
    mean_r: Optional[float] = None
    mean_g: Optional[float] = None
    mean_b: Optional[float] = None
    rms: Optional[float] = None
    zcr: Optional[float] = None
    speech_ratio: Optional[float] = None
    music_ratio: Optional[float] = None
    silence_ratio: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in asdict(self).items():
            out[key] = round(value, 4) if isinstance(value, float) else value
        return out


@dataclass
class SceneResult:
    """一个场景的完整结果: 边界 + 分类标签 + 内容标签 + 特征 + 描述 + (可选)切片路径。"""

    scene: Scene
    tags: SceneTags
    features: SceneFeatures
    content_tags: list[str] = field(default_factory=list)  # 入库到 tags/scene_tags
    # 每个内容标签的来源: cv | vlm; 缺省 "auto"。source='user' 只由人工标注写入。
    tag_sources: dict[str, str] = field(default_factory=dict)
    clip_path: Optional[str] = None
    description: str = ""            # 结构化描述(Qwen2.5-VL, 可选)
    description_source: str = ""     # cv | vlm | user
    description_model: str = ""      # 生成描述用的模型名

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.scene.index,
            "start": round(self.scene.start, 3),
            "end": round(self.scene.end, 3),
            "duration": round(self.scene.duration, 3),
            "frame_start": self.scene.frame_start,
            "frame_end": self.scene.frame_end,
            "tags": self.tags.to_dict(),
            "content_tags": list(self.content_tags),
            "features": self.features.to_dict(),
            "clip": self.clip_path,
            "description": self.description,
            "description_source": self.description_source,
            "description_model": self.description_model,
        }
