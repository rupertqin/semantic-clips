"""CLAP 零样本音频标签与音文向量检索(可选依赖)。

- 用 ``transformers`` 的 ``ClapModel``(默认 ``laion/clap-htsat-unfused``);
- 未安装 torch/transformers 时 :func:`load_model` 返回 None, 调用方自动降级为纯 DSP;
- 文本候选来自 ``config.audio.clap.labels``(标签名 -> 英文提示词),
  对每段音频算余弦相似度, 取 top-k 且过 ``min_score`` 的名字作为标签;
- 音频向量存 ``embeddings``(float32 BLOB), 用于「文字找音频」的全量余弦检索。

注意: CLAP 输出的是相似度(**不是校准概率**), 所以写入 ``score`` 而不是 margin/confidence。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from . import audio
from .config import ClapConfig

log = logging.getLogger(__name__)

_SAMPLE_RATE = 48000          # CLAP 的特征提取器按 48kHz 训练
_EPS = 1e-10
_MODEL_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], "ClapPack"] = {}


@dataclass
class ClapPack:
    """已加载的 CLAP 模型与文本候选向量(进程内复用)。"""

    model: Any
    processor: Any
    device: str
    labels: dict[str, str]
    text_features: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)


def model_version() -> str:
    """CLAP 权重无关的库版本(写入标签/向量的 model_version)。"""
    try:
        import transformers

        return str(transformers.__version__)
    except ImportError:
        return ""


def _pick_device(cfg: ClapConfig) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if cfg.device and cfg.device != "auto":
        return cfg.device
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except AttributeError:  # pragma: no cover - 老版本 torch
        pass
    return "cpu"


def _normalize(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norm, _EPS)


def load_model(cfg: ClapConfig) -> Optional[ClapPack]:
    """加载 CLAP 并缓存; 依赖缺失/加载失败返回 None。

    缓存键包含标签集合: 同一进程内改 ``labels`` 不会复用旧的文本向量。
    """
    if not cfg.enabled:
        return None
    labels = dict(cfg.labels)
    cache_key = (cfg.model, tuple(sorted(labels.items())))
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        import torch  # noqa: F401
        from transformers import ClapModel, ClapProcessor
    except ImportError:
        log.info(
            '未安装 torch/transformers, 跳过 CLAP 语义标签'
            '(需要时 pip install -e ".[audio]")'
        )
        return None

    device = _pick_device(cfg)
    try:
        log.info("加载 CLAP 模型 %s(%s)…", cfg.model, device)
        model = ClapModel.from_pretrained(cfg.model)
        processor = ClapProcessor.from_pretrained(cfg.model)
        model.eval().to(device)
    except Exception as exc:  # 下载失败/设备不支持等
        log.warning("CLAP 加载失败, 跳过音频语义: %s", exc)
        return None

    pack = ClapPack(model=model, processor=processor, device=device, labels=labels)
    texts = list(labels.values())
    try:
        pack.text_features = _encode_text(pack, texts)
    except Exception as exc:  # pragma: no cover - 依赖 torch 行为
        log.warning("CLAP 文本编码失败, 跳过音频语义: %s", exc)
        return None
    log.info("CLAP 就绪(%d 个文本候选)", len(texts))
    _MODEL_CACHE[cache_key] = pack
    return pack


def _encode_text(pack: ClapPack, texts: list[str]) -> np.ndarray:
    import torch

    processor = pack.processor
    model = pack.model
    device = pack.device
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    return _normalize(feats.detach().cpu().numpy().astype(np.float32))


def _encode_audio(pack: ClapPack, waveform: np.ndarray) -> np.ndarray:
    import torch

    processor = pack.processor
    model = pack.model
    device = pack.device
    inputs = processor(audios=[waveform], sampling_rate=_SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        feats = model.get_audio_features(**inputs)
    return _normalize(feats.detach().cpu().numpy().astype(np.float32))[0]


def _run_audio(pack: ClapPack, waveform: np.ndarray) -> np.ndarray:
    """编码音频; MPS 不支持时回退 CPU 并记住设备。"""
    try:
        return _encode_audio(pack, waveform)
    except Exception as exc:  # pragma: no cover - 设备/算子兼容性
        if pack.device == "cpu":
            raise
        log.warning("CLAP 在 %s 上失败, 回退 CPU: %s", pack.device, exc)
        pack.device = "cpu"
        pack.model.to("cpu")
        return _encode_audio(pack, waveform)


def analyze(
    path: str, start: float, end: float, pack: ClapPack, cfg: ClapConfig
) -> tuple[list[tuple[str, float]], Optional[np.ndarray]]:
    """对一段音频做零样本标签; 返回 ``[(标签, 余弦相似度)]`` 与音频向量。"""
    duration = max(0.0, float(end) - float(start))
    waveform = audio.decode_pcm_array(
        path, _SAMPLE_RATE, max_seconds=min(duration, cfg.max_seconds) or cfg.max_seconds,
        start=start,
    )
    if waveform is None or waveform.size < _SAMPLE_RATE // 10:
        return [], None
    vec = _run_audio(pack, waveform)
    text = pack.text_features
    if text is None:
        return [], vec
    sims = text @ vec
    labels = list(pack.labels.keys())
    order = np.argsort(-sims)
    hits: list[tuple[str, float]] = []
    for idx in order[: max(1, int(cfg.top_k))]:
        score = float(sims[idx])
        if score < cfg.min_score:
            continue
        hits.append((labels[idx], round(score, 4)))
    return hits, vec


def text_embedding(pack: ClapPack, text: str) -> Optional[np.ndarray]:
    """把查询文本编码成向量(与音频向量同空间)。"""
    if not text.strip():
        return None
    try:
        return _encode_text(pack, [text])[0]
    except Exception as exc:  # pragma: no cover
        log.warning("CLAP 文本编码失败: %s", exc)
        return None


def search_units(
    db: Any, query: str, pack: ClapPack, cfg: ClapConfig, limit: int = 20
) -> list[dict[str, Any]]:
    """用自然语言找音频单元(全量余弦; 万级单元只需几 MB 内存)。"""
    vec = text_embedding(pack, query)
    if vec is None:
        return []
    rows = db.iter_embeddings(cfg.model)
    if not rows:
        return []
    ids: list[int] = []
    scores: list[float] = []
    for unit_id, dim, blob in rows:
        if dim != vec.size:
            continue
        arr = np.frombuffer(blob, dtype=np.float32)
        if arr.size != vec.size:
            continue
        ids.append(unit_id)
        scores.append(float(arr @ vec))
    if not ids:
        return []
    order = np.argsort(-np.asarray(scores))[: max(1, int(limit))]
    picked = [(ids[i], scores[i]) for i in order if scores[i] >= cfg.min_score]
    if not picked:
        return []
    rows_by_id = {int(r["id"]): r for r in db.get_units_by_ids([i for i, _ in picked])}
    out: list[dict[str, Any]] = []
    for unit_id, score in picked:
        row = rows_by_id.get(unit_id)
        if row is None:
            continue
        row = dict(row)
        row["semantic_score"] = round(score, 4)
        out.append(row)
    return out
