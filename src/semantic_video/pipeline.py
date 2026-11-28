"""处理流水线: 检测 -> 切片 -> 特征 -> 语义 -> 入库。"""
from __future__ import annotations

import logging
import os
import time
from typing import Iterable

from . import db as dbmod
from . import caption, detection, features, output, semantic, subshot, tags
from .config import Config
from .models import SceneResult

log = logging.getLogger(__name__)


def _fmt_duration(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def process_video(path: str, cfg: Config) -> int:
    """处理单个视频, 写入数据库, 返回 video_id。源视频保持原位, 只读。"""
    t0 = time.time()
    info, cap = features.probe_video(path)
    fps = info.fps or 1.0
    log.info(
        "开始处理 %s(%s, %dx%d, %.2ffps)",
        os.path.basename(path), _fmt_duration(info.duration or 0.0),
        info.width, info.height, fps,
    )

    # 黑白片预检: 采样判断是否黑白, 是则检测端忽略 hue/sat 噪声(仅在未显式配置时)
    if not cfg.detection.luma_only and features.probe_grayscale(cap, cfg.sampling.bw_saturation):
        cfg.detection.luma_only = True

    # 1) 场景检测
    log.info("检测镜头边界…")
    scenes = detection.detect_scenes(path, cfg.detection)
    log.info("检测到 %d 个镜头(%.1fs)", len(scenes), time.time() - t0)
    # 1.5) 子镜头内容分割: 长镜头内部按内容变化再切分
    before = len(scenes)
    scenes = subshot.split_subshots(cap, scenes, fps, cfg.sampling, cfg.subshot)
    if len(scenes) != before:
        log.info("子镜头分割后 %d 个切片(%+d)", len(scenes), len(scenes) - before)
    for sc in scenes:  # 以 cv2 帧率为准, 重算帧号
        sc.frame_start = int(round(sc.start * fps))
        sc.frame_end = int(round(sc.end * fps))

    # 2) 音频解码(整段一次)
    audio_track = None
    if cfg.audio.enabled:
        audio_track = features.decode_audio(path, cfg.audio)
    info.has_audio = audio_track is not None
    log.info("音频: %s", "已解码" if audio_track is not None else "无/未解码")

    # 3) 逐场景: 视觉/音频特征 + 经典 CV 标签 + Qwen 语义(描述/情绪/景别/内容)
    caption_model = caption.load_model(cfg.caption) if cfg.caption.enabled else None
    results: list[SceneResult] = []
    total = len(scenes)
    step = max(1, total // 20)          # 大约每 5% 报一次进度
    log.info("开始逐切片分析: %d 个切片%s", total, " + 语义描述" if caption_model else "(仅 CV 标签)")
    try:
        for i, sc in enumerate(scenes, 1):
            t_cv = time.time()
            # 每个场景只 seek 一次: 特征与 caption 复用同一批采样帧
            samples = features.sample_scene_frames(cap, sc, fps, cfg.sampling)
            feat = features.analyze_visual(
                cap, sc, fps, cfg.sampling, frames=[f for _, f in samples]
            )
            if audio_track is not None:
                rms, zcr, speech, music, silence = features.scene_audio_features(
                    audio_track, sc, cfg.audio
                )
                feat.rms, feat.zcr = rms, zcr
                feat.speech_ratio, feat.music_ratio, feat.silence_ratio = speech, music, silence
            cls = semantic.classify(sc, feat, cfg.semantic, audio_available=info.has_audio)
            cv_tags = tags.derive_tags(feat, cfg.tagging)  # 字幕/光线/色调/运镜/动态
            content_tags = list(cv_tags)
            tag_sources = {t: "cv" for t in cv_tags}
            description = ""
            cv_cost = time.time() - t_cv
            vlm_cost = 0.0
            if caption_model is not None:
                t_vlm = time.time()
                reuse = samples if cfg.caption.reuse_feature_frames else None
                cap_res = caption.scene_description(
                    cap, sc, fps, caption_model, cfg.caption, frames=reuse
                )
                description = cap_res.description
                vlm_tags = list(cap_res.mood)                     # 情绪
                if cap_res.shot_scale:
                    vlm_tags.append(cap_res.shot_scale)           # 景别
                if cap_res.content:
                    vlm_tags.append(cap_res.content)              # 内容
                content_tags.extend(vlm_tags)
                for name in vlm_tags:
                    tag_sources.setdefault(name, "vlm")
                vlm_cost = time.time() - t_vlm
            results.append(SceneResult(
                scene=sc, tags=cls, features=feat, content_tags=content_tags,
                tag_sources=tag_sources,
                description=description,
                description_source="vlm" if description else "",
                description_model=cfg.caption.model if description else "",
            ))
            log.debug("切片 %d: CV %.2fs + VLM %.2fs", i, cv_cost, vlm_cost)
            if i % step == 0 or i == total:
                elapsed = time.time() - t0
                eta = elapsed / i * (total - i)
                log.info(
                    "切片 %d/%d (%.0f%%) 已用 %s, 预计还需 %s",
                    i, total, 100.0 * i / total,
                    _fmt_duration(elapsed), _fmt_duration(eta),
                )
    finally:
        cap.release()

    # 4) 可选: 实际切片段
    if cfg.output.extract:
        log.info("切出片段…")
        output.extract_clips(path, results, cfg)

    # 5) 入库: upsert 视频 -> 非破坏性更新场景
    #    不再 renumber_ids(): 主键被事件/人工标注引用, 重排会让这些引用错位。
    log.info("写入数据库…")
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        video_id = db.upsert_video(info)
        db.replace_scenes(video_id, results)

    log.info(
        "已处理 %s: %d 个切片, 耗时 %s",
        os.path.basename(path), len(results), _fmt_duration(time.time() - t0),
    )
    return video_id


def process_many(paths: Iterable[str], cfg: Config) -> list[int]:
    paths = list(paths)
    ids: list[int] = []
    for n, path in enumerate(paths, 1):
        if len(paths) > 1:
            log.info("===== [%d/%d] %s =====", n, len(paths), os.path.basename(path))
        ids.append(process_video(path, cfg))
    return ids
