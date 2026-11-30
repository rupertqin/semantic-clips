"""内容标签推导(经典 CV 部分): 由视觉特征映射为多维度标签。

经典 CV 负责 5 个维度(每个维度 0~1 个):
    字幕(有/无) + 光线(明亮/昏暗/夜晚/黄昏) + 色调(暖调/冷调)
    + 运镜(固定/推/拉/摇移/手持) + 动态(打斗/运动/静止)

语义维度(景别/内容/情绪)由 Qwen2.5-VL 在 caption.py 中生成。
"""
from __future__ import annotations

from typing import Optional

from .config import TagConfig
from .models import UnitFeatures


def _lighting(feat: UnitFeatures, tcfg: TagConfig) -> Optional[str]:
    """光线/时间: 明亮/昏暗/夜晚/黄昏。"""
    b = feat.brightness
    if b is None:
        return None
    r = feat.mean_r or 0.0
    bl = feat.mean_b or 0.0
    warm = r - bl
    # 黄昏: 暖色 + 中亮度
    if warm >= tcfg.dusk_warm and tcfg.dusk_lo <= b < tcfg.dusk_hi:
        return "黄昏"
    if b < tcfg.night_bright:
        return "夜晚"
    if b < tcfg.dim_bright:
        return "昏暗"
    if b >= tcfg.bright_level:
        return "明亮"
    return None


def _tone(feat: UnitFeatures, tcfg: TagConfig) -> Optional[str]:
    """色调: 暖调/冷调(黑白片或中性则不标)。"""
    r = feat.mean_r
    bl = feat.mean_b
    if r is None or bl is None:
        return None
    if r - bl >= tcfg.warm_tone:
        return "暖调"
    if bl - r >= tcfg.cool_tone:
        return "冷调"
    return None


def _camera_move(feat: UnitFeatures, tcfg: TagConfig) -> Optional[str]:
    """运镜: 由光流方向统计判断 固定/推/拉/摇移/手持。"""
    mag = feat.flow_mag
    if mag is None:
        return None
    if mag < tcfg.move_static:
        return "固定"
    radial = feat.flow_radial or 0.0
    if radial >= tcfg.move_zoom:
        return "推"
    if radial <= -tcfg.move_zoom:
        return "拉"
    coherence = feat.flow_coherence or 0.0
    if coherence >= tcfg.move_coherent:
        return "摇移"
    return "手持"


def _motion_tag(feat: UnitFeatures, tcfg: TagConfig) -> str:
    """动态(主体运动强度): 打斗/运动/静止。"""
    face = feat.face_ratio or 0.0
    motion = feat.motion or 0.0
    action_thr = tcfg.bw_action if feat.is_bw else tcfg.action
    if face >= tcfg.face and motion >= tcfg.fight:
        return "打斗"
    if motion >= action_thr:
        return "运动"
    return "静止"


def derive_image_tags(feat: UnitFeatures, tcfg: TagConfig) -> list[str]:
    """图片派生标签: 光线 + 色调 + 是否有大量文字(没有运镜/动态/字幕概念)。"""
    tags: list[str] = []
    light = _lighting(feat, tcfg)
    if light:
        tags.append(light)
    tone = _tone(feat, tcfg)
    if tone:
        tags.append(tone)
    if (feat.text_score or 0.0) >= tcfg.image_text:
        tags.append("文字")
    return tags


def derive_tags(feat: UnitFeatures, tcfg: TagConfig) -> list[str]:
    """每个场景派生经典 CV 标签(字幕 + 光线 + 色调 + 运镜 + 动态)。"""
    tags: list[str] = []

    # 1) 字幕
    lower = feat.lower_text_score or 0.0
    tags.append("有字幕" if lower >= tcfg.subtitle_text else "无字幕")

    # 2) 光线
    light = _lighting(feat, tcfg)
    if light:
        tags.append(light)

    # 3) 色调
    tone = _tone(feat, tcfg)
    if tone:
        tags.append(tone)

    # 4) 运镜
    move = _camera_move(feat, tcfg)
    if move:
        tags.append(move)

    # 5) 动态
    tags.append(_motion_tag(feat, tcfg))

    return tags
