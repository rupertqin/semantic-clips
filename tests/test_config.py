from semantic_video.config import Config


def test_defaults():
    c = Config()
    assert c.detection.method == "adaptive"
    assert c.detection.min_duration == 0.5
    assert c.detection.frame_skip == 0
    assert c.tagging.face == 0.35
    assert c.database.path is None
    assert c.jobs == 1


def test_from_dict_overrides():
    c = Config.from_dict(
        {"detection": {"method": "adaptive", "threshold": 5.0}, "tagging": {"fight": 10.0}, "jobs": 3}
    )
    assert c.detection.method == "adaptive"
    assert c.detection.threshold == 5.0
    assert c.tagging.fight == 10.0
    assert c.jobs == 3


def test_from_dict_ignores_unknown_keys():
    c = Config.from_dict({"detection": {"nope": 1}, "bogus": {"x": 1}})
    assert c.detection.method == "adaptive"


def test_from_file_missing_returns_defaults(tmp_path):
    c = Config.from_file(str(tmp_path / "missing.yaml"))
    assert c.detection.method == "adaptive"


def test_from_file_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("database:\n  path: /tmp/foo.db\n")
    c = Config.from_file(str(p))
    assert c.database.path == "/tmp/foo.db"


def test_nested_sections():
    c = Config.from_dict(
        {
            "audio": {
                "segmentation": {"enabled": True, "min_duration": 2.0},
                "clap": {"top_k": 5, "labels": {"雨声": "rain"}},
                "dsp": {"n_fft": 1024},
            },
            "image": {"ocr": False, "ocr_max_side": 800},
        }
    )
    assert c.audio.segmentation.enabled is True
    assert c.audio.segmentation.min_duration == 2.0
    assert c.audio.clap.top_k == 5
    assert c.audio.clap.labels == {"雨声": "rain"}
    assert c.audio.dsp.n_fft == 1024
    assert c.image.ocr is False
    assert c.image.ocr_max_side == 800
    # 未覆盖的嵌套字段仍是默认值
    assert c.audio.dsp.hop == 512


def test_nested_sections_ignore_unknown():
    c = Config.from_dict({"audio": {"dsp": {"nope": 1}, "nope": 2}})
    assert c.audio.dsp.n_fft == 2048
