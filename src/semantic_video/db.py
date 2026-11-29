"""SQLite 存储: 视频/切片/标签/切片-标签 分表设计。

表结构:
    videos      视频列表(路径、尺寸、时长等)
    scenes      切片(时间、内容、分类、数值特征、描述与检索 token)
    tags        标签字典(名称、类别)
    scene_tags  切片 <-> 标签 多对多(带来源/置信度/状态)
    scenes_fts  描述与标签的全文索引(FTS5, 应用层同步)

非破坏性重跑: ``replace_scenes`` 按 ``(video_id, idx)`` 就地更新, 时间重叠的旧
切片保留主键(因此事件/人工标注天然跟随), 机器标签重建而 ``source='user'``
的标签、人工描述原样保留。
"""
from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from . import search as searchmod
from .config import Config
from .models import SceneResult, Scene, VideoInfo

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id            INTEGER PRIMARY KEY,
    path          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    width         INTEGER DEFAULT 0,
    height        INTEGER DEFAULT 0,
    fps           REAL DEFAULT 0,
    duration      REAL DEFAULT 0,
    total_frames  INTEGER DEFAULT 0,
    has_audio     INTEGER DEFAULT 0,
    created_at    TEXT,
    analyzed_at   TEXT
);

CREATE TABLE IF NOT EXISTS scenes (
    id            INTEGER PRIMARY KEY,
    video_id      INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,
    start         REAL NOT NULL,
    end           REAL NOT NULL,
    duration      REAL NOT NULL,
    frame_start   INTEGER DEFAULT 0,
    frame_end     INTEGER DEFAULT 0,
    shot_type     TEXT,
    content       TEXT,
    audio         TEXT,
    pace          TEXT,
    suggested_use TEXT,
    clip_path     TEXT,
    description   TEXT,
    description_tokens TEXT,
    description_source TEXT,
    description_model  TEXT,
    description_at     TEXT,
    thumbnail_path     TEXT,
    brightness    REAL,
    saturation    REAL,
    sharpness     REAL,
    motion        REAL,
    face_ratio    REAL,
    text_score    REAL,
    lower_text_score REAL,
    mean_r        REAL,
    mean_g        REAL,
    mean_b        REAL,
    rms           REAL,
    zcr           REAL,
    speech_ratio  REAL,
    music_ratio   REAL,
    silence_ratio REAL,
    UNIQUE(video_id, idx)
);

CREATE TABLE IF NOT EXISTS tags (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    category TEXT
);

CREATE TABLE IF NOT EXISTS scene_tags (
    scene_id   INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    tag_id     INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source     TEXT,
    confidence REAL,
    status     TEXT,
    PRIMARY KEY (scene_id, tag_id)
);

CREATE INDEX IF NOT EXISTS idx_scenes_video ON scenes(video_id);
CREATE INDEX IF NOT EXISTS idx_scene_tags_tag ON scene_tags(tag_id);

-- Release 2: 广告事件(目前只服务 advertisement 一个消费者)
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY,
    video_id      INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    kind          TEXT NOT NULL,
    start         REAL NOT NULL,
    end           REAL NOT NULL,
    subtype       TEXT,
    status        TEXT,
    status_source TEXT,          -- auto | user(人工判定优先)
    confidence    REAL,
    score         REAL,
    keywords      TEXT,
    detector      TEXT,
    model         TEXT,
    model_version TEXT,
    note          TEXT,
    created_at    TEXT,
    updated_at    TEXT
);

CREATE TABLE IF NOT EXISTS event_clips (
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    scene_id INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    overlap  REAL,
    PRIMARY KEY (event_id, scene_id)
);

CREATE TABLE IF NOT EXISTS event_evidence (
    id         INTEGER PRIMARY KEY,
    event_id   INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    t          REAL,
    source     TEXT,
    text       TEXT,
    score      REAL,
    frame_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_video ON events(video_id);
CREATE INDEX IF NOT EXISTS idx_event_clips_scene ON event_clips(scene_id);
CREATE INDEX IF NOT EXISTS idx_event_evidence_event ON event_evidence(event_id);
"""

# FTS5 独立表(非 external-content): 由应用层在每次写 scenes 后同步。
# 单独建表的好处是旧库可以直接补建, 也不受 scenes 表结构变更影响。
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS scenes_fts USING fts5(
    scene_id UNINDEXED,
    description_tokens,
    tags_text,
    tokenize = 'unicode61'
);
"""

# 旧库补列: 表 -> {列名: 类型}
_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "scenes": {
        "description": "TEXT",
        "description_tokens": "TEXT",
        "description_source": "TEXT",
        "description_model": "TEXT",
        "description_at": "TEXT",
        "thumbnail_path": "TEXT",
    },
    "scene_tags": {
        "source": "TEXT",
        "confidence": "REAL",
        "status": "TEXT",
    },
}

# 预置标签字典 (名称, 类别)
DEFAULT_TAGS = [
    # 字幕
    ("有字幕", "字幕"), ("无字幕", "字幕"),
    # 景别
    ("特写", "景别"), ("近景", "景别"), ("中景", "景别"),
    ("全景", "景别"), ("空镜", "景别"),
    # 内容
    ("人物", "内容"), ("风景", "内容"), ("静物", "内容"), ("文字", "内容"),
    ("动物", "内容"), ("美食", "内容"), ("建筑", "内容"), ("城市", "内容"),
    ("天空", "内容"), ("大海", "内容"), ("雪景", "内容"), ("夜景", "内容"),
    ("车辆", "内容"), ("物品", "内容"),
    # 光线
    ("明亮", "光线"), ("昏暗", "光线"), ("夜晚", "光线"), ("黄昏", "光线"),
    # 色调
    ("暖调", "色调"), ("冷调", "色调"),
    # 运镜
    ("固定", "运镜"), ("推", "运镜"), ("拉", "运镜"),
    ("摇移", "运镜"), ("手持", "运镜"),
    # 动态
    ("运动", "动态"), ("打斗", "动态"), ("舞蹈", "动态"), ("静止", "动态"),
    # 情绪(Qwen2.5-VL 生成)
    ("温馨", "情绪"), ("紧张", "情绪"), ("悲伤", "情绪"), ("欢快", "情绪"),
    ("压抑", "情绪"), ("神秘", "情绪"), ("浪漫", "情绪"), ("宁静", "情绪"),
    ("热闹", "情绪"), ("孤独", "情绪"), ("恐怖", "情绪"), ("冷峻", "情绪"),
    # 其他
    ("转场", "镜头"),
    # 事件(广告检测写入)
    ("广告", "事件"), ("博彩广告", "事件"),
]


def db_path(cfg: Config) -> str:
    """数据库文件路径: 优先 config 显式指定, 否则放在输出目录下。"""
    return cfg.database.path or os.path.join(cfg.output.dir, "semantic_video.db")


class Database:
    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.fts_enabled = False
        self._create_schema()
        self._migrate()
        self._create_fts()
        self._seed_tags()

    # ---- 生命周期 ----
    @property
    def conn(self) -> sqlite3.Connection:
        """底层连接(events.py 等模块在同一事务内操作事件表)。"""
        return self._conn

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _create_schema(self) -> None:
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def _migrate(self) -> None:
        """旧库结构升级: 缺列就补 + 去掉不必要的 AUTOINCREMENT(幂等)。"""
        for table, columns in _ADDED_COLUMNS.items():
            existing = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for name, sqltype in columns.items():
                if name not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sqltype}")
        self._conn.commit()
        self._drop_autoincrement()

    def _create_fts(self) -> None:
        """建 FTS5 索引表(若该 SQLite 未编译 FTS5 则降级为纯 LIKE 检索)。"""
        try:
            self._conn.executescript(FTS_SCHEMA)
            self._conn.commit()
            self.fts_enabled = True
        except sqlite3.Error as exc:  # pragma: no cover - 取决于 SQLite 编译选项
            self.fts_enabled = False
            log.warning("SQLite 不支持 FTS5, 全文检索降级为 LIKE: %s", exc)

    def _drop_autoincrement(self) -> None:
        """把 videos/scenes/tags 的 AUTOINCREMENT 去掉。

        AUTOINCREMENT 会让"upsert 冲突变成 UPDATE"和"delete+reinsert"每次都消耗
        一个自增 ID(序列无限上涨), 导致主键大量空洞。本项目 ID 只是内部引用,
        不需要"永不复用"的保证, 故去掉更合理。
        """
        self._conn.execute("PRAGMA foreign_keys = OFF")
        try:
            for table in ("videos", "scenes", "tags"):
                row = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
                sql = (row["sql"] if row else "") or ""
                if "AUTOINCREMENT" not in sql:
                    continue
                # 重建: 建临时表 -> 拷贝数据 -> 删旧表 -> 临时表改名
                new_sql = sql.replace("AUTOINCREMENT", "")
                new_sql = new_sql.replace(
                    f"CREATE TABLE {table}", f"CREATE TABLE {table}_new", 1
                )
                self._conn.executescript(
                    "BEGIN;\n"
                    + new_sql + ";\n"
                    + f"INSERT INTO {table}_new SELECT * FROM {table};\n"
                    + f"DROP TABLE {table};\n"
                    + f"ALTER TABLE {table}_new RENAME TO {table};\n"
                    + "COMMIT;\n"
                )
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON")

    def _seed_tags(self) -> None:
        # 分开 insert/update: 用 upsert(ON CONFLICT DO UPDATE) 在 AUTOINCREMENT 下
        # 每次都会为"已存在的标签"白白消耗一个自增 ID, 导致 tags.id 大量空洞。
        existing = {r["name"] for r in self._conn.execute("SELECT name FROM tags")}
        for name, category in DEFAULT_TAGS:
            if name in existing:
                self._conn.execute(
                    "UPDATE tags SET category = ? WHERE name = ?", (category, name)
                )
            else:
                self._conn.execute(
                    "INSERT INTO tags(name, category) VALUES (?, ?)", (name, category)
                )
        self._conn.commit()

    def renumber_ids(self) -> None:
        """把 videos/scenes/tags 的主键重排成连续 1..N, 并同步更新外键引用。

        修复历史 AUTOINCREMENT 造成的空洞(如 videos 1/4/8、scenes 到 981、tags 到 677)。
        """
        self._conn.execute("PRAGMA foreign_keys = OFF")
        try:
            self._conn.execute("BEGIN")
            self._renumber_table("videos", [("scenes", "video_id")])
            self._renumber_table("scenes", [("scene_tags", "scene_id")])
            self._renumber_table("tags", [("scene_tags", "tag_id")])
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON")

    def _renumber_table(self, table: str, references: list[tuple[str, str]]) -> None:
        """把 ``table`` 的 id 按当前顺序重排成 1..N, 并同步 ``references`` 中 (表, 列) 的外键。"""
        big = 10_000_000  # 先挪到高位, 避免唯一主键冲突
        rows = self._conn.execute(f"SELECT id FROM {table} ORDER BY id").fetchall()
        for r in rows:
            self._conn.execute(
                f"UPDATE {table} SET id = id + ? WHERE id = ?", (big, r["id"])
            )
            for tbl, col in references:
                self._conn.execute(
                    f"UPDATE {tbl} SET {col} = {col} + ? WHERE {col} = ?",
                    (big, r["id"]),
                )
        for i, r in enumerate(rows, start=1):
            self._conn.execute(
                f"UPDATE {table} SET id = ? WHERE id = ?", (i, big + r["id"])
            )
            for tbl, col in references:
                self._conn.execute(
                    f"UPDATE {tbl} SET {col} = ? WHERE {col} = ?", (i, big + r["id"])
                )

    # ---- 视频 ----
    def upsert_video(self, info: VideoInfo) -> int:
        self._conn.execute(
            """INSERT INTO videos(path, name, width, height, fps, duration, total_frames, has_audio, created_at, analyzed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(path) DO UPDATE SET
                 name=excluded.name, width=excluded.width, height=excluded.height,
                 fps=excluded.fps, duration=excluded.duration,
                 total_frames=excluded.total_frames, has_audio=excluded.has_audio,
                 analyzed_at=excluded.analyzed_at""",
            (
                info.path, info.name, info.width, info.height, info.fps,
                info.duration, info.total_frames, int(info.has_audio),
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()
        row = self._conn.execute("SELECT id FROM videos WHERE path = ?", (info.path,)).fetchone()
        return int(row["id"])

    def get_video(self, video_id: int) -> Optional[dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return dict(row) if row else None

    def videos_under(self, directory: str) -> list[dict[str, Any]]:
        """列出源文件位于 ``directory`` 下(含自身)的全部视频。

        用绝对路径做前缀匹配(要求整段目录名相等), 避免 ``/Volumes/T9`` 误匹配
        ``/Volumes/T9x``; 目录本身已被拔掉/移除时也能按记录里的路径匹配。
        """
        root = os.path.abspath(directory).rstrip(os.sep) or os.sep
        prefix = root + os.sep if root != os.sep else os.sep
        out = []
        for video in self.list_videos():
            path = os.path.abspath(video["path"])
            if path == root or path.startswith(prefix):
                out.append(video)
        return out

    def delete_video(self, video_id: int) -> Optional[dict[str, Any]]:
        """删除某视频及其全部切片/标签关联/广告事件/产物文件, 源视频文件不动。

        级联链: ``videos`` -> ``scenes`` -> ``scene_tags`` / ``event_clips``;
        ``videos`` -> ``events`` -> ``event_evidence``。
        额外清理: ``scenes_fts`` 索引行、数据库记录的缩略图与切片文件
        (只删记录里的确切路径, 删空目录用 ``rmdir``, 不做递归删除)。

        返回被删除的视频记录(含 ``deleted_files`` 文件数); 不存在返回 None。
        """
        video = self.get_video(video_id)
        if video is None:
            return None
        rows = self._conn.execute(
            "SELECT id, thumbnail_path, clip_path FROM scenes WHERE video_id = ?",
            (video_id,),
        ).fetchall()
        scene_ids = [int(r["id"]) for r in rows]
        paths = [p for r in rows for p in (r["thumbnail_path"], r["clip_path"]) if p]

        if self.fts_enabled and scene_ids:
            self._conn.executemany(
                "DELETE FROM scenes_fts WHERE scene_id = ?", [(i,) for i in scene_ids]
            )
        # 外键已 ON DELETE CASCADE, 这里显式再删一次: 兼容早期没建外键的库
        self._conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
        self._conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
        self._conn.commit()

        video["deleted_files"] = self._remove_files(paths)
        return video

    @staticmethod
    def _remove_files(paths: list[str]) -> int:
        """删掉记录在案的产物文件, 并回收变空的目录。"""
        removed = 0
        parents: set[str] = set()
        for path in paths:
            parents.add(os.path.dirname(path))
            try:
                os.remove(path)
                removed += 1
            except OSError:
                continue
        for directory in sorted(parents, key=len, reverse=True):
            try:
                os.rmdir(directory)  # 只有空了才会成功
            except OSError:
                pass
        return removed

    def list_videos(self, tag: Optional[str] = None) -> list[dict[str, Any]]:
        sql = """SELECT v.id, v.path, v.name, v.width, v.height, v.fps, v.duration,
                        v.total_frames, v.has_audio, v.analyzed_at,
                        (SELECT COUNT(*) FROM scenes s WHERE s.video_id = v.id) AS scene_count
                 FROM videos v"""
        params: list[Any] = []
        if tag:
            sql += """ WHERE EXISTS (
                SELECT 1 FROM scenes s
                JOIN scene_tags st ON st.scene_id = s.id
                JOIN tags t ON t.id = st.tag_id
                WHERE s.video_id = v.id AND t.name = ?
            )"""
            params.append(tag)
        sql += " ORDER BY v.id"
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def resolve_video(self, ref: str) -> Optional[int]:
        """把 id / 绝对路径 / 文件名 解析为 video_id。"""
        if ref.isdigit():
            row = self._conn.execute("SELECT id FROM videos WHERE id = ?", (int(ref),)).fetchone()
            if row:
                return int(row["id"])
        row = self._conn.execute("SELECT id FROM videos WHERE path = ?", (ref,)).fetchone()
        if row:
            return int(row["id"])
        row = self._conn.execute(
            "SELECT id FROM videos WHERE name = ?", (os.path.basename(ref),)
        ).fetchone()
        return int(row["id"]) if row else None

    # ---- 切片 ----
    # 机器写入列(UPDATE 用, 不含 video_id; 与 _scene_values 的顺序严格一致)
    _SCENE_SET = """idx = ?, start = ?, end = ?, duration = ?, frame_start = ?, frame_end = ?,
                    shot_type = ?, content = ?, audio = ?, pace = ?, suggested_use = ?,
                    clip_path = ?, description = ?, description_source = ?,
                    description_model = ?, description_at = ?,
                    brightness = ?, saturation = ?, sharpness = ?, motion = ?,
                    face_ratio = ?, text_score = ?, lower_text_score = ?,
                    mean_r = ?, mean_g = ?, mean_b = ?,
                    rms = ?, zcr = ?, speech_ratio = ?, music_ratio = ?, silence_ratio = ?"""

    def replace_scenes(self, video_id: int, results: list[SceneResult]) -> None:
        """按 ``(video_id, idx)`` 非破坏性更新某视频的切片。

        与「先全删再插」不同:

        - 时间上有重叠的旧切片**原地更新**(主键不变), 挂在它上面的事件/人工标注天然跟随;
        - 机器标签重建, 但 ``source='user'`` 的标签保留;
        - ``description_source='user'`` 的人工描述不会被机器描述覆盖;
        - 删掉的旧切片若带人工标签, 先迁移到时间重叠最多的新切片。
        """
        existing = [
            dict(r)
            for r in self._conn.execute(
                "SELECT id, idx, start, end, description, description_source, "
                "description_model, description_at FROM scenes WHERE video_id = ? ORDER BY idx",
                (video_id,),
            )
        ]
        user_tagged = {
            int(r["scene_id"])
            for r in self._conn.execute(
                "SELECT DISTINCT st.scene_id FROM scene_tags st "
                "JOIN scenes s ON s.id = st.scene_id "
                "WHERE s.video_id = ? AND st.source = 'user'",
                (video_id,),
            )
        }
        matched: dict[int, dict[str, Any]] = {}
        used: set[int] = set()
        for r in results:
            old = _best_match([e for e in existing if int(e["id"]) not in used], r.scene)
            if old is not None:
                used.add(int(old["id"]))
                matched[r.scene.index] = old
        # 先把 idx 挪到负区, 避免换位时撞 UNIQUE(video_id, idx)
        self._conn.execute(
            "UPDATE scenes SET idx = -idx - 1 WHERE video_id = ? AND idx >= 0", (video_id,)
        )

        new_ids: dict[int, int] = {}
        for r in results:
            old = matched.get(r.scene.index)
            if old is None:
                scene_id = self._insert_scene(video_id, r)
            else:
                scene_id = int(old["id"])
                self._update_scene(scene_id, r, old)
            new_ids[r.scene.index] = scene_id
            self._rebuild_machine_tags(scene_id, r)
            self._sync_fts(scene_id)

        for old in existing:
            sid = int(old["id"])
            if sid in used:
                continue
            if sid in user_tagged:
                target = _overlap_target(results, new_ids, old)
                if target is not None:
                    self._migrate_user_tags(sid, target)
            self._conn.execute("DELETE FROM scenes WHERE id = ?", (sid,))
            if self.fts_enabled:
                self._conn.execute("DELETE FROM scenes_fts WHERE scene_id = ?", (sid,))
        self._conn.commit()

    def _insert_scene(self, video_id: int, r: SceneResult) -> int:
        desc, dsrc, dmodel, dat = _description_for(r, None)
        cur = self._conn.execute(
            f"""INSERT INTO scenes
                (video_id, {self._SCENE_SET.replace(' = ?', '').replace(' = ?,', ',')})
                VALUES ({','.join('?' * 32)})""",
            (video_id, *_scene_values(r, desc, dsrc, dmodel, dat)),
        )
        return int(cur.lastrowid or 0)

    def _update_scene(self, scene_id: int, r: SceneResult, old: dict[str, Any]) -> None:
        desc, dsrc, dmodel, dat = _description_for(r, old)
        self._conn.execute(
            f"UPDATE scenes SET {self._SCENE_SET} WHERE id = ?",
            (*_scene_values(r, desc, dsrc, dmodel, dat), scene_id),
        )

    def _rebuild_machine_tags(self, scene_id: int, r: SceneResult) -> None:
        """重建 CV/语义标签。

        人工标签(``source='user'``)与广告事件标签(``source='ocr'``)不动 —— 后者由
        重跑广告扫描维护, 不该被一次 analyze 抹掉。
        """
        self._conn.execute(
            "DELETE FROM scene_tags WHERE scene_id = ? "
            "AND (source IS NULL OR source IN ('cv', 'vlm', 'auto'))",
            (scene_id,),
        )
        sources = r.tag_sources or {}
        for name in r.content_tags:
            self._add_scene_tags(scene_id, [name], source=sources.get(name, "auto"))

    def _add_scene_tags(
        self,
        scene_id: int,
        tag_names: list[str],
        source: str = "auto",
        confidence: Optional[float] = None,
        status: str = "detected",
    ) -> None:
        for name in tag_names:
            row = self._conn.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()
            if row is None:
                cur = self._conn.execute(
                    "INSERT INTO tags(name, category) VALUES (?, '其他')", (name,)
                )
                tag_id = cur.lastrowid
            else:
                tag_id = row["id"]
            # DO NOTHING: 已存在的人工标签不会被机器重跑覆盖
            self._conn.execute(
                "INSERT INTO scene_tags(scene_id, tag_id, source, confidence, status) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(scene_id, tag_id) DO NOTHING",
                (scene_id, tag_id, source, confidence, status),
            )

    def _migrate_user_tags(self, src_scene: int, dst_scene: int) -> None:
        rows = self._conn.execute(
            "SELECT tag_id, confidence, status FROM scene_tags "
            "WHERE scene_id = ? AND source = 'user'",
            (src_scene,),
        ).fetchall()
        for r in rows:
            self._conn.execute(
                "INSERT INTO scene_tags(scene_id, tag_id, source, confidence, status) "
                "VALUES (?, ?, 'user', ?, ?) "
                "ON CONFLICT(scene_id, tag_id) DO UPDATE SET "
                "source = 'user', confidence = excluded.confidence, "
                "status = excluded.status",
                (dst_scene, r["tag_id"], r["confidence"], r["status"]),
            )

    def scenes_without_description(
        self, video_id: Optional[int] = None, limit: int = 0
    ) -> list[dict[str, Any]]:
        """列出还没生成描述的切片(用于 ``caption`` 命令增量补齐)。"""
        parts = [
            """SELECT s.id, s.idx, s.start, s.end, s.duration, s.video_id,
                      v.path AS video_path, v.name AS video_name
                 FROM scenes s JOIN videos v ON v.id = s.video_id
                WHERE (s.description IS NULL OR s.description = '')
                  AND (s.description_source IS NULL OR s.description_source = '')"""
        ]
        params: list[Any] = []
        if video_id is not None:
            parts.append("AND s.video_id = ?")
            params.append(int(video_id))
        parts.append("ORDER BY s.video_id, s.idx")
        if limit:
            parts.append(f"LIMIT {int(limit)}")
        return [dict(r) for r in self._conn.execute(" ".join(parts), params)]

    def update_scene_description(
        self, scene_id: int, description: str, source: str = "vlm", model: str = ""
    ) -> None:
        """写入单个切片的描述并同步检索索引(不覆盖人工描述)。"""
        description = (description or "").strip()
        if not description:
            return
        row = self._conn.execute(
            "SELECT description_source FROM scenes WHERE id = ?", (scene_id,)
        ).fetchone()
        if row is not None and row["description_source"] == "user":
            return
        self._conn.execute(
            "UPDATE scenes SET description = ?, description_source = ?, "
            "description_model = ?, description_at = ? WHERE id = ?",
            (description, source, model, datetime.now(timezone.utc).isoformat(), scene_id),
        )
        self._sync_fts(scene_id)

    def _sync_fts(self, scene_id: int) -> None:
        """把某切片的描述/标签同步到 ``description_tokens`` 与 ``scenes_fts``。"""
        row = self._conn.execute(
            "SELECT description FROM scenes WHERE id = ?", (scene_id,)
        ).fetchone()
        if row is None:
            return
        desc_tokens = searchmod.tokens_text(row["description"] or "")
        names = [
            r["name"]
            for r in self._conn.execute(
                "SELECT t.name FROM scene_tags st JOIN tags t ON t.id = st.tag_id "
                "WHERE st.scene_id = ? ORDER BY t.name",
                (scene_id,),
            )
        ]
        self._conn.execute(
            "UPDATE scenes SET description_tokens = ? WHERE id = ?", (desc_tokens, scene_id)
        )
        if not self.fts_enabled:
            return
        self._conn.execute("DELETE FROM scenes_fts WHERE scene_id = ?", (scene_id,))
        self._conn.execute(
            "INSERT INTO scenes_fts(scene_id, description_tokens, tags_text) VALUES (?, ?, ?)",
            (scene_id, desc_tokens, searchmod.tag_tokens_text(names)),
        )

    def list_scenes(self, video_id: int, tag: Optional[str] = None) -> list[dict[str, Any]]:
        sql = """SELECT s.id, s.idx, s.start, s.end, s.duration, s.frame_start, s.frame_end,
                        s.shot_type, s.content, s.audio, s.pace, s.suggested_use, s.clip_path,
                        s.description, s.description_source, s.description_model,
                        s.thumbnail_path,
                        s.brightness, s.motion, s.face_ratio, s.text_score,
                        s.mean_r, s.mean_g, s.mean_b,
                        (SELECT GROUP_CONCAT(t.name, ',')
                           FROM scene_tags st JOIN tags t ON t.id = st.tag_id
                          WHERE st.scene_id = s.id) AS tags,
                        (SELECT GROUP_CONCAT(t.name, ',')
                           FROM scene_tags st JOIN tags t ON t.id = st.tag_id
                          WHERE st.scene_id = s.id AND st.source = 'user') AS user_tags
                 FROM scenes s
                 WHERE s.video_id = ?"""
        params: list[Any] = [video_id]
        if tag:
            sql += """ AND EXISTS (
                SELECT 1 FROM scene_tags st JOIN tags t ON t.id = st.tag_id
                WHERE st.scene_id = s.id AND t.name = ?
            )"""
            params.append(tag)
        sql += " ORDER BY s.idx"
        out = []
        for r in self._conn.execute(sql, params).fetchall():
            out.append(_split_tags(dict(r)))
        return out

    def get_scene(self, scene_id: int) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            """SELECT s.*, v.name AS video_name, v.path AS video_path
                 FROM scenes s JOIN videos v ON v.id = s.video_id
                WHERE s.id = ?""",
            (scene_id,),
        ).fetchone()
        if row is None:
            return None
        d = _split_tags(dict(row))
        d["tags"] = d.get("tags") or []
        return d

    # ---- 检索 ----
    def reindex_search(self) -> int:
        """全量重建描述/标签索引(改了分词规则或旧库升级后跑一次)。"""
        ids = [int(r["id"]) for r in self._conn.execute("SELECT id FROM scenes")]
        if self.fts_enabled:
            self._conn.execute("DELETE FROM scenes_fts")
        for scene_id in ids:
            self._sync_fts(scene_id)
        self._conn.commit()
        return len(ids)

    def search_scenes(
        self,
        query: str = "",
        *,
        tag: Optional[str] = None,
        shot_type: Optional[str] = None,
        content: Optional[str] = None,
        min_duration: Optional[float] = None,
        max_duration: Optional[float] = None,
        video_id: Optional[int] = None,
        synonyms: Optional[dict[str, list[str]]] = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """词汇检索 + 结构化筛选, 返回按相关度(无查询时按视频/序号)排序的切片。"""
        fts_terms, like_terms = searchmod.split_query(query, synonyms)
        filters: list[str] = []
        params: list[Any] = []
        if tag:
            filters.append(
                "EXISTS (SELECT 1 FROM scene_tags st JOIN tags t ON t.id = st.tag_id "
                "WHERE st.scene_id = s.id AND t.name = ?)"
            )
            params.append(tag)
        if shot_type:
            filters.append("s.shot_type = ?")
            params.append(shot_type)
        if content:
            filters.append("s.content = ?")
            params.append(content)
        if min_duration is not None:
            filters.append("s.duration >= ?")
            params.append(float(min_duration))
        if max_duration is not None:
            filters.append("s.duration <= ?")
            params.append(float(max_duration))
        if video_id is not None:
            filters.append("s.video_id = ?")
            params.append(int(video_id))
        for term in like_terms:
            # 单字(或切不出双字的词)无法命中索引, 用 LIKE 兜底
            pattern = f"%{_escape_like(term)}%"
            filters.append(
                "(COALESCE(s.description, '') LIKE ? ESCAPE '\\' OR EXISTS ("
                "SELECT 1 FROM scene_tags lst JOIN tags lt ON lt.id = lst.tag_id "
                "WHERE lst.scene_id = s.id AND lt.name LIKE ? ESCAPE '\\'))"
            )
            params.extend([pattern, pattern])

        ids = self._search_ids(fts_terms, filters, params, synonyms, limit)
        return self._rows_for_ids(ids)

    def _search_ids(
        self,
        fts_terms: list[str],
        filters: list[str],
        params: list[Any],
        synonyms: Optional[dict[str, list[str]]],
        limit: int,
    ) -> list[int]:
        where = (" AND " + " AND ".join(filters)) if filters else ""
        if fts_terms and self.fts_enabled:
            for op in ("AND", "OR"):  # AND 无结果时降级 OR, 提升召回
                expr = searchmod.match_expr(fts_terms, op, synonyms)
                if not expr:
                    continue
                sql = (
                    "SELECT s.id AS id FROM scenes_fts f JOIN scenes s ON s.id = f.scene_id "
                    f"WHERE scenes_fts MATCH ?{where} "
                    "ORDER BY bm25(scenes_fts) LIMIT ?"
                )
                rows = self._conn.execute(sql, [expr, *params, int(limit)]).fetchall()
                if rows:
                    return [int(r["id"]) for r in rows]
            return []
        sql = (
            f"SELECT s.id AS id FROM scenes s WHERE 1 = 1{where} "
            "ORDER BY s.video_id, s.idx LIMIT ?"
        )
        rows = self._conn.execute(sql, [*params, int(limit)]).fetchall()
        return [int(r["id"]) for r in rows]

    def _rows_for_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"""SELECT s.id, s.video_id, v.name AS video_name, v.path AS video_path,
                       s.idx, s.start, s.end, s.duration, s.shot_type, s.content,
                       s.audio, s.pace, s.suggested_use, s.clip_path,
                       s.description, s.description_source, s.description_model,
                       s.thumbnail_path,
                       (SELECT GROUP_CONCAT(t.name, ',')
                          FROM scene_tags st JOIN tags t ON t.id = st.tag_id
                         WHERE st.scene_id = s.id) AS tags
                  FROM scenes s JOIN videos v ON v.id = s.video_id
                 WHERE s.id IN ({placeholders})""",
            ids,
        ).fetchall()
        by_id = {int(r["id"]): _split_tags(dict(r)) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def set_clip_path(self, scene_id: int, clip_path: str) -> None:
        self._conn.execute(
            "UPDATE scenes SET clip_path = ? WHERE id = ?", (clip_path, scene_id)
        )
        self._conn.commit()

    # ---- 标签 ----
    def list_tags(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT name, category, "
            "(SELECT COUNT(*) FROM scene_tags st JOIN tags t ON t.id = st.tag_id WHERE t.id = tags.id) AS cnt "
            "FROM tags ORDER BY category, name"
        ).fetchall()
        return [dict(r) for r in rows]


# ---- 模块级工具 ----

def _scene_values(
    r: SceneResult,
    description: str,
    desc_source: str,
    desc_model: Optional[str],
    desc_at: Optional[str],
) -> tuple[Any, ...]:
    """与 ``Database._SCENE_SET`` 顺序一致(不含 video_id)。"""
    sc, cls, feat = r.scene, r.tags, r.features
    return (
        sc.index, sc.start, sc.end, sc.duration, sc.frame_start, sc.frame_end,
        cls.shot_type, cls.content, cls.audio, cls.pace, cls.suggested_use, r.clip_path,
        description, desc_source, desc_model, desc_at,
        feat.brightness, feat.saturation, feat.sharpness, feat.motion,
        feat.face_ratio, feat.text_score, feat.lower_text_score,
        feat.mean_r, feat.mean_g, feat.mean_b,
        feat.rms, feat.zcr, feat.speech_ratio, feat.music_ratio, feat.silence_ratio,
    )


def _description_for(
    r: SceneResult, old: Optional[dict[str, Any]]
) -> tuple[str, str, Optional[str], Optional[str]]:
    """决定本次要写入的描述(人工描述优先保留, 机器描述在本次为空时也保留)。"""
    if old:
        if old.get("description_source") == "user":
            return (
                old.get("description") or "",
                "user",
                old.get("description_model"),
                old.get("description_at"),
            )
        if not r.description:
            return (
                old.get("description") or "",
                old.get("description_source") or "",
                old.get("description_model"),
                old.get("description_at"),
            )
    source = r.description_source or ("vlm" if r.description else "")
    return (
        r.description,
        source,
        r.description_model if r.description else None,
        datetime.now(timezone.utc).isoformat() if r.description else None,
    )


def _split_tags(row: dict[str, Any]) -> dict[str, Any]:
    tags = row.pop("tags", None)
    row["tags"] = sorted(t for t in (tags or "").split(",") if t)
    if "user_tags" in row:
        raw = row.pop("user_tags")
        row["user_tags"] = sorted(t for t in (raw or "").split(",") if t)
    return row


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _best_match(
    candidates: list[dict[str, Any]], scene: Scene
) -> Optional[dict[str, Any]]:
    """在旧切片中找与新切片时间重叠最多的一条; 无重叠时退化为同 idx。"""
    best: Optional[dict[str, Any]] = None
    best_ov = 0.0
    for row in candidates:
        ov = _overlap(float(row["start"]), float(row["end"]), scene.start, scene.end)
        if ov > best_ov:
            best, best_ov = row, ov
    if best is not None:
        return best
    for row in candidates:
        if int(row["idx"]) == scene.index:
            return row
    return None


def _overlap_target(
    results: list[SceneResult], new_ids: dict[int, int], old: dict[str, Any]
) -> Optional[int]:
    """旧切片被删除时, 从新切片里挑时间重叠最多的作为人工标注的迁移目标。"""
    best: Optional[int] = None
    best_ov = 0.0
    for r in results:
        ov = _overlap(
            float(old["start"]), float(old["end"]), r.scene.start, r.scene.end
        )
        if ov > best_ov:
            best, best_ov = new_ids.get(r.scene.index), ov
    return best
