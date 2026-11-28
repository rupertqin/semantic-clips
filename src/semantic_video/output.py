"""输出: ffmpeg 切片导出 + CSV/JSON 导出。"""
from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
from typing import Any

from .config import Config
from .models import SceneResult

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    stem = os.path.splitext(name)[0]
    keep = [ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem]
    return "".join(keep) or "video"


def output_dir(cfg: Config, video_name: str) -> str:
    d = os.path.join(cfg.output.dir, _safe_name(video_name))
    os.makedirs(d, exist_ok=True)
    return d


def cut_clip(src: str, start: float, duration: float, dst: str, ffmpeg: str) -> None:
    """流拷贝切出片段(不重编码, 快; 切点对齐关键帧)。"""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-i", src,
        "-t", f"{duration:.3f}",
        "-c", "copy", "-avoid_negative_ts", "make_zero",
        dst,
    ]
    subprocess.run(cmd, check=True)


def extract_clips(path: str, results: list[SceneResult], cfg: Config) -> None:
    """按场景边界切出片段, 并把路径写回 result.clip_path。"""
    ffmpeg = shutil.which(cfg.output.ffmpeg)
    if not ffmpeg:
        log.warning("未找到 ffmpeg, 跳过切片")
        return
    out_dir = output_dir(cfg, os.path.basename(path))
    ext = cfg.output.extract_format.lstrip(".")
    for r in results:
        dst = os.path.join(out_dir, f"{cfg.output.extract_prefix}_{r.scene.index:03d}.{ext}")
        cut_clip(path, r.scene.start, r.scene.duration, dst, ffmpeg)
        r.clip_path = dst


def export_rows(rows: list[dict[str, Any]], out_path: str, fmt: str = "csv") -> None:
    """把场景查询结果导出为 CSV 或 JSON。"""
    if fmt == "json":
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2, default=str)
        return
    if not rows:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("")
        return
    data = []
    for r in rows:
        d = dict(r)
        d["tags"] = ",".join(d.get("tags") or [])
        data.append(d)
    fieldnames = list(data[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
