import numpy as np
import pytest

mlx_vlm = pytest.importorskip("mlx_vlm")

from semantic_video import caption
from semantic_video.caption import _generate, _nearest_sample, _parse
from semantic_video.config import CaptionConfig
from semantic_video.models import MediaUnit


class _FakeModel:
    config = object()


class _FakeResult:
    text = "场景：乡村。人物：农夫。动作：行走。叙事：宁静。"


def test_generate_returns_raw_text(monkeypatch):
    import mlx_vlm.prompt_utils

    monkeypatch.setattr(
        mlx_vlm.prompt_utils,
        "apply_chat_template",
        lambda processor, config, prompt, num_images: prompt,
    )

    captured = {}

    def fake_generate(model, processor, prompt, image, max_tokens):
        captured["image"] = image
        captured["max_tokens"] = max_tokens
        return _FakeResult()

    monkeypatch.setattr(mlx_vlm, "generate", fake_generate)

    pack = {"model": _FakeModel(), "processor": object()}
    cfg = CaptionConfig()
    out, truncated = _generate(pack, "/tmp/x.jpg", cfg)
    assert "场景" in out and "叙事" in out
    assert truncated is False            # 假结果没有 generation_tokens, 不判截断
    assert captured["image"] == "/tmp/x.jpg"
    assert captured["max_tokens"] == cfg.max_tokens


def test_parse_full_seven_fields():
    text = (
        "场景：一个阴郁的乡村道路\n"
        "人物：一个农夫和一匹马\n"
        "动作：马在拉车\n"
        "叙事：传达孤独艰辛的氛围\n"
        "情绪：悲伤、压抑\n"
        "景别：全景\n"
        "内容：人物"
    )
    r = _parse(text)
    assert "场景：一个阴郁的乡村道路" in r.description
    assert r.mood == ["悲伤", "压抑"]
    assert r.shot_scale == "全景"
    assert r.content == "人物"


def test_parse_filters_invalid_and_tolerates_noise():
    # 情绪里混入非法词; 景别非法时置空; 有无关开场白也能解析
    text = (
        "好的，以下是我的分析：\n"
        "场景：农舍前\n"
        "人物：无\n"
        "动作：静止\n"
        "叙事：平静\n"
        "情绪：开心、悲伤\n"
        "景别：大远景\n"  # 非法景别
        "内容：动物"
    )
    r = _parse(text)
    assert r.mood == ["悲伤"]          # "开心"不在合法情绪集, 被过滤
    assert r.shot_scale == ""          # "大远景"非法, 置空
    assert r.content == "动物"


def test_parse_strips_punctuation_and_mood_modifier():
    # 真实输出带句号、情绪带修饰词、内容多值
    text = (
        "场景：乡村农舍，石墙，木门，木制马车。\n"
        "人物：一个穿着长袍的人，站在马车旁边。\n"
        "动作：人走向马车，马站在马车旁边。\n"
        "叙事：日常生活的场景，农舍的日常活动。\n"
        "情绪：宁静，略带孤独。\n"
        "景别：中景。\n"
        "内容：人物/动物。"
    )
    r = _parse(text)
    assert r.shot_scale == "中景"
    assert r.mood == ["宁静", "孤独"]
    assert r.content == "人物"


def test_parse_content_synonym_normalization():
    assert _parse("内容：男子").content == "人物"
    assert _parse("内容：马").content == "动物"
    assert _parse("内容：谷仓").content == "建筑"
    assert _parse("内容：随便什么词").content == ""  # 未知词丢弃


def test_parse_neutral_mood():
    """「中性」是退路: 没有明显情绪的镜头不该被硬塞一个强情绪。"""
    r = _parse("情绪：中性")
    assert r.mood == ["中性"]


def test_parse_empty_text():
    r = _parse("")
    assert r.description == ""
    assert r.mood == []
    assert r.shot_scale == ""
    assert r.content == ""


def _frame(val=0):
    return np.full((8, 8, 3), val, dtype=np.uint8)


def test_nearest_sample_picks_closest_and_respects_gap():
    samples = [(0.0, _frame(1)), (5.0, _frame(2)), (10.0, _frame(3))]
    assert _nearest_sample(samples, 4.0, max_gap=2.0) is samples[1][1]
    # 偏差 2.5s > max_gap 2s -> 回退(None)
    assert _nearest_sample(samples, 7.5, max_gap=2.0) is None
    assert _nearest_sample([], 1.0, max_gap=2.0) is None


def test_scene_description_reuses_frames_without_seek(monkeypatch):
    """传入采样帧后不应再调用 _read_at(即不再随机 seek)。"""
    calls = {"n": 0}

    def _boom(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("不应回退到 _read_at")

    monkeypatch.setattr(caption, "_read_at", _boom)
    monkeypatch.setattr(
        caption, "_generate",
        lambda *a, **k: ("场景：森林\n人物：无\n动作：无\n叙事：无", False),
    )

    scene = MediaUnit(index=0, start_time=0.0, end_time=10.0, frame_start=0, frame_end=240)
    samples = [(0.0, _frame(10)), (5.0, _frame(20)), (10.0, _frame(30))]
    res = caption.scene_description(
        None, scene, 24.0, {}, CaptionConfig(max_frames=1), frames=samples
    )
    assert "森林" in res.description
    assert calls["n"] == 0


def test_scene_description_falls_back_to_seek_when_gap_too_large(monkeypatch):
    """最近采样帧离中点过远时仍走精确 seek。"""
    calls = {"n": 0}

    def _read(cap, t, fps, scene):
        calls["n"] += 1
        return _frame(99)

    monkeypatch.setattr(caption, "_read_at", _read)
    monkeypatch.setattr(
        caption, "_generate",
        lambda *a, **k: ("场景：草地\n人物：无\n动作：无\n叙事：无", False),
    )

    scene = MediaUnit(index=0, start_time=0.0, end_time=60.0, frame_start=0, frame_end=1440)
    samples = [(0.0, _frame(10)), (59.0, _frame(20))]  # 离中点 30s 太远
    res = caption.scene_description(
        object(), scene, 24.0, {}, CaptionConfig(max_frames=1, reuse_max_gap=2.0),
        frames=samples,
    )
    assert "草地" in res.description
    assert calls["n"] == 1
