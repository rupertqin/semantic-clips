"""CLI 层: delete 的目录批量删除、dry-run 与确认。"""
import io
import os

from semantic_video.cli import main
from semantic_video.config import Config
from semantic_video.db import Database, db_path
from semantic_video.models import Scene, SceneFeatures, SceneResult, SceneTags, VideoInfo


def _scene(i, s, e):
    return SceneResult(
        scene=Scene(index=i, start=s, end=e),
        tags=SceneTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=SceneFeatures(brightness=100.0),
    )


def _make_db(out_dir, paths):
    db = Database(str(out_dir / "semantic_video.db"))
    ids = []
    for path in paths:
        vid = db.upsert_video(VideoInfo(path=path, name=os.path.basename(path)))
        db.replace_scenes(vid, [_scene(0, 0.0, 2.0), _scene(1, 2.0, 4.0)])
        ids.append(vid)
    db.close()
    return ids


def _cfg(out_dir):
    cfg = Config()
    cfg.output.dir = str(out_dir)
    return cfg


def test_videos_under_matches_only_real_subtree(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    base = tmp_path / "base"
    ids = _make_db(
        out,
        [str(base / "a.mp4"), str(base / "sub" / "b.mp4"), str(tmp_path / "baseX" / "c.mp4")],
    )
    db = Database(str(db_path(_cfg(out))))
    assert {v["id"] for v in db.videos_under(str(base))} == {ids[0], ids[1]}
    assert {v["id"] for v in db.videos_under(str(base / "a.mp4"))} == {ids[0]}
    db.close()


def test_delete_directory_dry_run_then_yes(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    base = tmp_path / "base"
    _make_db(
        out,
        [str(base / "a.mp4"), str(base / "sub" / "b.mp4"), str(tmp_path / "other" / "c.mp4")],
    )

    assert main(["delete", str(base), "-o", str(out), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "将删除 2 个已入库视频的记录" in printed
    assert "--dry-run" in printed
    db = Database(str(out / "semantic_video.db"))
    assert len(db.list_videos()) == 3          # dry-run 不删
    db.close()

    assert main(["delete", str(base), "-o", str(out), "--yes"]) == 0
    db = Database(str(out / "semantic_video.db"))
    left = db.list_videos()
    assert [v["name"] for v in left] == ["c.mp4"]
    db.close()


def test_delete_without_yes_in_non_tty(tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4")])
    monkeypatch.setattr("sys.stdin", io.StringIO())   # isatty() 为 False
    assert main(["delete", "1", "-o", str(out)]) == 1
    assert "非交互环境" in capsys.readouterr().err
    db = Database(str(out / "semantic_video.db"))
    assert len(db.list_videos()) == 1
    db.close()


def test_delete_unknown_ref_reports(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4")])
    assert main(["delete", "不存在的片子", "-o", str(out), "--yes"]) == 1
    assert "未找到匹配的视频" in capsys.readouterr().err


def test_delete_by_id_still_works(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    _make_db(out, [str(tmp_path / "v" / "a.mp4"), str(tmp_path / "v" / "b.mp4")])
    assert main(["delete", "2", "-o", str(out), "--yes"]) == 0
    db = Database(str(out / "semantic_video.db"))
    assert [v["name"] for v in db.list_videos()] == ["a.mp4"]
    db.close()
