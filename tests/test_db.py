import os
import sqlite3

from semantic_video.config import Config
from semantic_video.db import SCHEMA, Database, db_path
from semantic_video.models import Scene, SceneFeatures, SceneResult, SceneTags, VideoInfo


def _result(i, s, e, tags=None):
    return SceneResult(
        scene=Scene(index=i, start=s, end=e),
        tags=SceneTags(shot_type="static", content="b_roll", audio="music", pace="normal"),
        features=SceneFeatures(brightness=100.0, motion=0.5, face_ratio=0.0, text_score=0.0),
        content_tags=tags or [],
    )


def test_roundtrip(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    info = VideoInfo(
        path="/v/a.mp4", name="a.mp4", width=1920, height=1080,
        fps=30.0, duration=6.0, total_frames=180,
    )
    vid = db.upsert_video(info)
    db.replace_scenes(
        vid,
        [_result(0, 0, 2, ["人物", "有字幕"]), _result(1, 2, 6, ["风景", "静止", "无字幕"])],
    )

    vids = db.list_videos()
    assert len(vids) == 1
    assert vids[0]["scene_count"] == 2

    scenes = db.list_scenes(vid)
    assert len(scenes) == 2
    assert scenes[0]["tags"] == ["人物", "有字幕"]
    assert scenes[1]["tags"] == ["无字幕", "静止", "风景"]

    assert len(db.list_scenes(vid, tag="人物")) == 1
    assert len(db.list_scenes(vid, tag="风景")) == 1

    assert db.resolve_video("1") == vid
    assert db.resolve_video("/v/a.mp4") == vid
    assert db.resolve_video("a.mp4") == vid
    assert db.resolve_video("missing") is None
    db.close()


def test_upsert_idempotent(tmp_path):
    db = Database(str(tmp_path / "t2.db"))
    info = VideoInfo(path="/v/a.mp4", name="a.mp4")
    v1 = db.upsert_video(info)
    v2 = db.upsert_video(info)
    assert v1 == v2
    assert len(db.list_videos()) == 1
    db.close()


def test_replace_scenes_overwrites(tmp_path):
    db = Database(str(tmp_path / "t3.db"))
    info = VideoInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_video(info)
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"])])
    db.replace_scenes(vid, [_result(0, 0, 3, ["风景"])])
    scenes = db.list_scenes(vid)
    assert len(scenes) == 1
    assert scenes[0]["tags"] == ["风景"]
    assert scenes[0]["end"] == 3.0
    db.close()


def test_db_path_default(tmp_path):
    cfg = Config()
    cfg.output.dir = str(tmp_path)
    assert db_path(cfg) == os.path.join(str(tmp_path), "semantic_video.db")


def test_unknown_tag_auto_registered(tmp_path):
    db = Database(str(tmp_path / "t4.db"))
    info = VideoInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_video(info)
    db.replace_scenes(vid, [_result(0, 0, 2, ["自定义标签"])])
    scenes = db.list_scenes(vid)
    assert scenes[0]["tags"] == ["自定义标签"]
    db.close()


def test_migrate_drops_autoincrement(tmp_path):
    # 模拟旧库(带 AUTOINCREMENT) + 数据, 打开后应自动迁移去掉 AUTOINCREMENT 且保留数据
    path = str(tmp_path / "old.db")
    old_schema = SCHEMA.replace("INTEGER PRIMARY KEY,", "INTEGER PRIMARY KEY AUTOINCREMENT,")
    conn = sqlite3.connect(path)
    conn.executescript(old_schema)
    conn.execute("INSERT INTO videos(path, name) VALUES ('/v/a.mp4', 'a.mp4')")
    conn.execute("INSERT INTO tags(name, category) VALUES ('自定义', '其他')")
    conn.commit()
    conn.close()

    db = Database(path)  # 触发迁移
    # 数据保留
    assert db.list_videos()[0]["name"] == "a.mp4"
    assert any(r["name"] == "自定义" for r in db.list_tags())
    # AUTOINCREMENT 已去掉
    for t in ("videos", "scenes", "tags"):
        sql = db._conn.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()["sql"]
        assert "AUTOINCREMENT" not in sql
    # upsert 同一视频不再涨 id(老 bug 会每次 +1)
    v1 = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    v2 = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    assert v1 == v2 == 1
    db.close()


def test_renumber_ids(tmp_path):
    # 历史空洞 id -> 重排成连续 1..N, 且按"名字"的引用关系保持不变
    db = Database(str(tmp_path / "t7.db"))
    db._conn.execute("INSERT INTO videos(id, path, name) VALUES (4, '/v/b.mp4', 'b.mp4')")
    db._conn.execute("INSERT INTO videos(id, path, name) VALUES (9, '/v/a.mp4', 'a.mp4')")
    db._conn.execute(
        "INSERT INTO scenes(id, video_id, idx, start, end, duration) VALUES (5, 4, 0, 0, 5, 5)"
    )
    db._conn.execute(
        "INSERT INTO scenes(id, video_id, idx, start, end, duration) VALUES (12, 9, 0, 0, 3, 3)"
    )
    db._conn.execute("INSERT INTO tags(id, name, category) VALUES (100, '自定义X', '其他')")
    db._conn.execute("INSERT INTO scene_tags(scene_id, tag_id) VALUES (5, 100)")
    pid = db._conn.execute("SELECT id FROM tags WHERE name='人物'").fetchone()["id"]
    db._conn.execute("INSERT INTO scene_tags(scene_id, tag_id) VALUES (12, ?)", (pid,))
    db._conn.commit()

    db.renumber_ids()

    # 三张表 id 都连续 1..N
    for t in ("videos", "scenes", "tags"):
        ids = [r["id"] for r in db._conn.execute(f"SELECT id FROM {t} ORDER BY id")]
        assert ids == list(range(1, len(ids) + 1)), (t, ids)
    # 引用按名字保持正确(场景->标签、场景->视频)
    def scene_tags(video_id):
        return [
            r["name"]
            for r in db._conn.execute(
                "SELECT t.name FROM scene_tags st JOIN tags t ON t.id=st.tag_id "
                "JOIN scenes s ON s.id=st.scene_id WHERE s.video_id=? ORDER BY t.name",
                (video_id,),
            )
        ]

    assert scene_tags(1) == ["自定义X"]   # 原视频 4(b.mp4) 重排为 1
    assert scene_tags(2) == ["人物"]      # 原视频 9(a.mp4) 重排为 2
    db.close()


def test_seed_tags_does_not_waste_ids(tmp_path):
    # 预置标签反复 seed 不应让 AUTOINCREMENT 序列跳号(否则 tags.id 会出空洞)
    path = str(tmp_path / "t6.db")
    db = Database(path)
    ids1 = {r["id"] for r in db._conn.execute("SELECT id FROM tags")}
    db.close()

    db = Database(path)
    ids2 = {r["id"] for r in db._conn.execute("SELECT id FROM tags")}
    db.close()

    assert ids1 == ids2
    assert max(ids2) == len(ids2)  # id 连续: 1..N, 无空洞


def test_delete_video_cascades(tmp_path):
    db = Database(str(tmp_path / "t5.db"))
    info = VideoInfo(path="/v/a.mp4", name="a.mp4")
    vid = db.upsert_video(info)
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 4, ["风景"])])

    deleted = db.delete_video(vid)
    assert deleted is not None
    assert deleted["name"] == "a.mp4"
    assert db.list_videos() == []
    assert db.list_scenes(vid) == []
    # 场景-标签关联也一并删除
    rows = db._conn.execute("SELECT COUNT(*) AS n FROM scene_tags").fetchone()
    assert rows["n"] == 0
    assert db.delete_video(vid) is None
    db.close()


# ---- 非破坏性重跑 ----

def _user_tag(db, scene_id, name, status="confirmed"):
    row = db._conn.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()
    if row is None:
        cur = db._conn.execute(
            "INSERT INTO tags(name, category) VALUES (?, '其他')", (name,)
        )
        tag_id = cur.lastrowid
    else:
        tag_id = row["id"]
    db._conn.execute(
        "INSERT INTO scene_tags(scene_id, tag_id, source, status) VALUES (?, ?, 'user', ?)",
        (scene_id, tag_id, status),
    )
    db._conn.commit()


def test_replace_scenes_keeps_scene_ids(tmp_path):
    db = Database(str(tmp_path / "n1.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 6, ["风景"])])
    ids = [s["id"] for s in db.list_scenes(vid)]

    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 6, ["风景"])])
    assert [s["id"] for s in db.list_scenes(vid)] == ids
    db.close()


def test_rerun_preserves_user_tag(tmp_path):
    db = Database(str(tmp_path / "n2.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"])])
    scene_id = db.list_scenes(vid)[0]["id"]
    _user_tag(db, scene_id, "客户指定")

    # 机器标签变化 + 重跑, 人工标签必须保留
    db.replace_scenes(vid, [_result(0, 0, 2, ["风景"])])
    scene = db.list_scenes(vid)[0]
    assert scene["id"] == scene_id
    assert "客户指定" in scene["tags"]
    assert scene["user_tags"] == ["客户指定"]
    src = db._conn.execute(
        "SELECT source FROM scene_tags st JOIN tags t ON t.id = st.tag_id "
        "WHERE st.scene_id = ? AND t.name = '客户指定'",
        (scene_id,),
    ).fetchone()["source"]
    assert src == "user"
    db.close()


def test_rerun_rebuilds_machine_tags(tmp_path):
    db = Database(str(tmp_path / "n3.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物", "有字幕"])])
    db.replace_scenes(vid, [_result(0, 0, 2, ["风景"])])
    assert db.list_scenes(vid)[0]["tags"] == ["风景"]
    db.close()


def test_rerun_preserves_user_description(tmp_path):
    db = Database(str(tmp_path / "n4.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"])])
    scene_id = db.list_scenes(vid)[0]["id"]
    db._conn.execute(
        "UPDATE scenes SET description = '人工写的描述', description_source = 'user' "
        "WHERE id = ?",
        (scene_id,),
    )
    db._conn.commit()

    r = _result(0, 0, 2, ["人物"])
    r.description = "机器生成的描述"
    r.description_source = "vlm"
    db.replace_scenes(vid, [r])

    scene = db.list_scenes(vid)[0]
    assert scene["description"] == "人工写的描述"
    assert scene["description_source"] == "user"
    db.close()


def test_user_tag_kept_when_segment_survives(tmp_path):
    # 旧 0-5 被切成 0-2 / 2-5: 旧切片与 idx 0 重叠, 就地保留 -> 人工标签留在原地
    db = Database(str(tmp_path / "n5.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 5, ["人物"])])
    old_id = db.list_scenes(vid)[0]["id"]
    _user_tag(db, old_id, "客户指定")

    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 5, ["人物"])])
    scenes = db.list_scenes(vid)
    assert len(scenes) == 2
    assert scenes[0]["id"] == old_id
    assert scenes[0]["user_tags"] == ["客户指定"]
    assert scenes[1]["user_tags"] == []
    db.close()


def test_user_tag_migrates_when_old_scene_disappears(tmp_path):
    # 旧 0-2 / 2-5 被合并成 0-5: 0-2 这条被删, 人工标签迁到保留的 2-5 上
    db = Database(str(tmp_path / "n5b.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2, ["人物"]), _result(1, 2, 5, ["人物"])])
    first_id = db.list_scenes(vid)[0]["id"]
    _user_tag(db, first_id, "客户指定")

    db.replace_scenes(vid, [_result(0, 0, 5, ["人物"])])
    scenes = db.list_scenes(vid)
    assert len(scenes) == 1
    assert scenes[0]["user_tags"] == ["客户指定"]
    db.close()


def test_fts_synced_on_write_and_rerun(tmp_path):
    db = Database(str(tmp_path / "n6.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    r = _result(0, 0, 2, ["人物"])
    r.description = "夜晚森林里独自散步"
    r.description_source = "vlm"
    db.replace_scenes(vid, [r])
    assert [s["idx"] for s in db.search_scenes("森林")] == [0]

    r2 = _result(0, 0, 2, ["人物"])
    r2.description = "热闹的城市街头"
    r2.description_source = "vlm"
    db.replace_scenes(vid, [r2])
    assert db.search_scenes("森林") == []
    assert [s["idx"] for s in db.search_scenes("城市")] == [0]
    db.close()


def test_scenes_without_description_and_update(tmp_path):
    db = Database(str(tmp_path / "inc.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2), _result(1, 2, 6)])

    pending = db.scenes_without_description()
    assert [r["idx"] for r in pending] == [0, 1]
    assert pending[0]["video_path"] == "/v/a.mp4"

    db.update_scene_description(pending[0]["id"], "场景：森林\n人物：一个男子", model="m")
    left = db.scenes_without_description(video_id=vid)
    assert [r["idx"] for r in left] == [1]
    # 描述写入后立刻可检索(description_tokens + FTS 同步)
    assert db.search_scenes("森林")
    # 人工描述不被覆盖
    db.conn.execute(
        "UPDATE scenes SET description_source = 'user' WHERE id = ?", (pending[1]["id"],)
    )
    db.update_scene_description(pending[1]["id"], "机器描述")
    row = db.conn.execute(
        "SELECT description FROM scenes WHERE id = ?", (pending[1]["id"],)
    ).fetchone()
    assert row["description"] != "机器描述"
    db.close()


def test_delete_video_removes_events_and_files(tmp_path):
    from semantic_video import events
    from semantic_video.ads import AdCandidate

    db = Database(str(tmp_path / "del.db"))
    vid = db.upsert_video(VideoInfo(path="/v/a.mp4", name="a.mp4"))
    db.replace_scenes(vid, [_result(0, 0, 2), _result(1, 2, 4)])
    events.save_candidates(db, vid, [AdCandidate(start=0.0, end=4.0, confidence=0.9)])

    scenes = db.list_scenes(vid)
    thumbs, clips = tmp_path / "thumbs", tmp_path / "clips"
    thumbs.mkdir(); clips.mkdir()
    for row in scenes:
        (thumbs / f"{row['id']}.jpg").write_bytes(b"x")
        (clips / f"{row['id']}.mp4").write_bytes(b"x")
        db.conn.execute(
            "UPDATE scenes SET thumbnail_path = ?, clip_path = ? WHERE id = ?",
            (str(thumbs / f"{row['id']}.jpg"), str(clips / f"{row['id']}.mp4"), row["id"]),
        )
    db.commit()

    video = db.delete_video(vid)
    assert video["deleted_files"] == 4                      # 2 缩略图 + 2 切片
    assert not thumbs.exists() and not clips.exists()   # 空目录被回收
    for table in ("events", "event_clips", "event_evidence", "scenes", "scene_tags"):
        n = db.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        assert n == 0, table
    db.close()
