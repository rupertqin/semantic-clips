"""切片语义: 用 Qwen2.5-VL(mlx-vlm) 一次生成 描述 + 情绪 + 景别 + 内容。

未安装 mlx-vlm 或加载失败时 ``load_model`` 返回 None, pipeline 自动跳过,
只保留经典 CV 标签(字幕/光线/色调/运镜/动态)。
mlx-vlm 走 Apple Silicon 原生 MLX 加速, 在 M 系列芯片上比 transformers + MPS 快。
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from .config import CaptionConfig
from .features import _read_at
from .models import MediaUnit

log = logging.getLogger(__name__)

# 合法的景别标签(与 db DEFAULT_TAGS 一致)
SHOT_SCALES = {"特写", "近景", "中景", "全景", "空镜"}
# 合法的情绪标签(与 db DEFAULT_TAGS 情绪类别一致, 有序便于子串匹配)
MOOD_ORDERED = [
    "温馨", "紧张", "悲伤", "欢快", "压抑", "神秘", "浪漫",
    "宁静", "热闹", "孤独", "恐怖", "冷峻",
]
MOOD_TAGS = set(MOOD_ORDERED)
# 内容主体规范类别 + 常见同义词归一(保证内容标签可检索、不碎片化)
CONTENT_CANONICAL = {
    "人物", "动物", "建筑", "风景", "车辆", "物品", "文字",
    "静物", "美食", "城市", "天空", "大海", "雪景", "夜景",
}
CONTENT_SYNONYMS = {
    "人": "人物", "男子": "人物", "男人": "人物", "女人": "人物",
    "女孩": "人物", "男孩": "人物", "老人": "人物", "小孩": "人物",
    "孩子": "人物", "农夫": "人物", "农民": "人物", "囚犯": "人物",
    "马": "动物", "牛": "动物", "狗": "动物", "猫": "动物", "鸟": "动物",
    "房子": "建筑", "房屋": "建筑", "谷仓": "建筑", "农舍": "建筑",
    "车": "车辆", "马车": "车辆", "汽车": "车辆",
    "树": "风景", "山": "风景", "田野": "风景", "草地": "风景",
}


@dataclass
class CaptionResult:
    """Qwen 单场景输出: 描述 + 三个语义标签维度。"""

    description: str = ""
    mood: list[str] = field(default_factory=list)   # 情绪标签(1~2 个)
    shot_scale: str = ""                             # 景别
    content: str = ""                                # 内容主体类别


def model_version() -> str:
    """mlx-vlm 的库版本(写入标签/描述的 model_version, 便于追溯批次)。"""
    try:
        from importlib.metadata import version

        return str(version("mlx-vlm"))
    except Exception:
        return ""


def load_model(mcfg: CaptionConfig) -> Optional[dict[str, Any]]:
    """加载 Qwen2.5-VL 模型; 未安装 mlx-vlm 或失败时返回 None。"""
    try:
        from mlx_vlm import load
    except ImportError:
        log.warning("未安装 mlx-vlm, 跳过切片语义 (pip install mlx-vlm)")
        return None
    started = time.time()
    log.info("加载语义模型 %s(首次会下载权重, 请稍候)…", mcfg.model)
    try:
        model, processor = load(mcfg.model)
    except Exception as exc:  # 模型名错误 / 下载失败等
        log.warning("加载语义模型失败: %s", exc)
        return None
    log.info("语义模型就绪(%.1fs)", time.time() - started)
    return {"model": model, "processor": processor}


def _generate(
    model_pack: dict[str, Any], image_path: str, mcfg: CaptionConfig
) -> str:
    """对单帧图片生成原始文本。"""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model = model_pack["model"]
    processor = model_pack["processor"]
    prompt = apply_chat_template(
        processor, config=model.config, prompt=mcfg.prompt, num_images=1
    )
    started = time.time()
    result = generate(
        model, processor, prompt, image=image_path, max_tokens=mcfg.max_tokens
    )
    text = (result.text or "").strip()
    # 关键指标: 生成 token 数与速度。若生成 token 数贴着 max_tokens 上限, 说明模型
    # 在字段之后继续编造, 调小 caption.max_tokens 能直接省时间。
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "VLM %.1fs: 提示 %s tok(%s tok/s) + 生成 %s tok(%s tok/s), 上限 %d",
            time.time() - started,
            getattr(result, "prompt_tokens", "?"),
            f"{getattr(result, 'prompt_tps', 0):.1f}",
            getattr(result, "generation_tokens", "?"),
            f"{getattr(result, 'generation_tps', 0):.1f}",
            mcfg.max_tokens,
        )
    return text


def _clean(v: str) -> str:
    """去掉值末尾的句号/逗号等标点与空白。"""
    return v.strip().strip("。．.；;，,、/ ")


def _parse(text: str) -> CaptionResult:
    """把 Qwen 的七行输出解析为结构化结果(容忍行序/标点/多余内容)。"""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        for key in ("场景", "人物", "动作", "叙事", "情绪", "景别", "内容"):
            m = re.match(rf"{key}\s*[:：]\s*(.+)$", line)
            if m:
                fields[key] = _clean(m.group(1))
                break

    res = CaptionResult()
    # 描述 = 场景/人物/动作/叙事 四行拼接(缺失字段跳过)
    desc_parts = [f"{k}：{fields[k]}" for k in ("场景", "人物", "动作", "叙事") if fields.get(k)]
    res.description = "\n".join(desc_parts) or text.strip()

    # 情绪: 在整个情绪串里按合法标签子串匹配(容忍"略带孤独"这类修饰)
    mood_raw = fields.get("情绪", "")
    res.mood = [tag for tag in MOOD_ORDERED if tag in mood_raw][:2]

    if fields.get("景别") in SHOT_SCALES:
        res.shot_scale = fields["景别"]
    if fields.get("内容"):
        raw = fields["内容"].split("/")[0].strip()[:16]  # 取第一个主体
        if raw in CONTENT_CANONICAL:
            res.content = raw
        elif raw in CONTENT_SYNONYMS:
            res.content = CONTENT_SYNONYMS[raw]
        # 其余未知词丢弃, 保持标签字典干净
    return res


def _nearest_sample(
    samples: list[tuple[float, np.ndarray]], t: float, max_gap: float
) -> Optional[np.ndarray]:
    """取离目标时刻最近的已采样帧; 偏差超过 max_gap 返回 None(调用方回退精确 seek)。"""
    if not samples:
        return None
    ts, frame = min(samples, key=lambda s: abs(s[0] - t))
    if max_gap is not None and abs(ts - t) > max_gap:
        return None
    return frame


def _resize_for_model(frame: np.ndarray, image_size: int) -> np.ndarray:
    """降采样再送模型: 全分辨率会拖慢视觉编码, 768 长边对语义已足够。"""
    h, w = frame.shape[:2]
    scale = min(1.0, image_size / max(1, max(h, w)))
    if scale < 1.0:
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


def _describe_frames(
    frames: list[np.ndarray], model_pack: dict[str, Any], mcfg: CaptionConfig
) -> CaptionResult:
    """对若干帧逐帧生成语义并合并(描述拼接、标签取并集)。"""
    merged = CaptionResult()
    seen_desc: list[str] = []
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as fh:
            tmp_path = fh.name
        for frame in frames:
            frame = _resize_for_model(frame, mcfg.image_size)
            if not cv2.imwrite(tmp_path, frame):
                continue
            txt = _generate(model_pack, tmp_path, mcfg)
            if not txt:
                continue
            r = _parse(txt)
            if r.description:
                seen_desc.append(r.description)
            for m in r.mood:
                if m not in merged.mood:
                    merged.mood.append(m)
            if not merged.shot_scale and r.shot_scale:
                merged.shot_scale = r.shot_scale
            if not merged.content and r.content:
                merged.content = r.content
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    merged.description = " / ".join(seen_desc)
    return merged


def scene_description(
    cap: Any,
    scene: MediaUnit,
    fps: float,
    model_pack: dict[str, Any],
    mcfg: CaptionConfig,
    frames: Optional[list[tuple[float, np.ndarray]]] = None,
) -> CaptionResult:
    """对单个单元抽帧并生成结构化语义; 多帧时合并(描述拼接、标签取并集)。

    ``frames`` 是特征阶段已采好的 ``[(时刻, 帧)]``; 传入时优先复用最近的一帧,
    省掉一次随机 seek(4K 上约 0.45s)。偏差超过 ``mcfg.reuse_max_gap`` 才回退 seek。
    """
    n = max(1, int(mcfg.max_frames))
    start = scene.start_time or 0.0
    end = scene.end_time if scene.end_time is not None else start
    duration = scene.duration or 0.0
    if n == 1:
        times = [start + duration / 2.0]
    else:
        lo = start + duration * 0.2
        hi = end - duration * 0.2
        times = list(np.linspace(lo, hi, n))

    picked: list[np.ndarray] = []
    for t in times:
        frame = _nearest_sample(frames, t, mcfg.reuse_max_gap) if frames else None
        if frame is None:
            frame = _read_at(cap, t, fps, scene)
        if frame is not None:
            picked.append(frame)
    return _describe_frames(picked, model_pack, mcfg)


def describe_image(
    path: str, model_pack: dict[str, Any], mcfg: CaptionConfig
) -> CaptionResult:
    """对一张图片直接生成结构化语义(图片没有时间轴, 不需要 seek)。"""
    from .media import read_image

    frame = read_image(path)   # 按 EXIF Orientation 摆正
    if frame is None:
        log.warning("读不到图片, 跳过语义: %s", path)
        return CaptionResult()
    return _describe_frames([frame], model_pack, mcfg)
