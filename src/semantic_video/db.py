"""SQLite 存储: 媒体资产 / 语义单元 / 标签 分表设计。

表结构:
    assets     原始媒体文件(视频/音频/图片)
    units      语义单元(视频镜头 / 音频整首或切段 / 图片)
    tags             标签字典(名称、类别)
    unit_tags  单元 <-> 标签 多对多(带来源/分数/模型/状态)
    units_fts  描述/标签/OCR 的全文索引(FTS5, 应用层同步)
    embeddings  CLAP 音文向量(float32 BLOB)

非破坏性重跑: ``replace_units`` 按 ``(asset_id, idx)`` 就地更新, 时间重叠的旧
单元保留主键(因此事件/人工标注天然跟随), 机器标签重建而 ``source='user'``
的标签、人工描述原样保留。

旧库(videos/scenes)在打开时由 :mod:`semantic_video.migrate` 自动迁移。
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence, Union

from . import search as searchmod
from .config import DEFAULT_CLAP_LABELS, MOOD_LABELS, SHOT_SCALE_LABELS, Config
from .models import AssetInfo, MediaUnit, TagHit, UnitFeatures, UnitResult

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id            INTEGER PRIMARY KEY,
    path          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,            -- video | audio | image
    mime          TEXT,
    size_bytes    INTEGER DEFAULT 0,
    width         INTEGER DEFAULT 0,
    height        INTEGER DEFAULT 0,
    fps           REAL DEFAULT 0,
    total_frames  INTEGER DEFAULT 0,
    duration      REAL,
    has_audio     INTEGER DEFAULT 0,
    bitrate       INTEGER,
    sample_rate   INTEGER,
    channels      INTEGER,
    meta_json     TEXT,
    created_at    TEXT,
    analyzed_at   TEXT
);

CREATE TABLE IF NOT EXISTS units (
    id            INTEGER PRIMARY KEY,
    asset_id      INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,
    start_time    REAL,                    -- 图片为 NULL
    end_time      REAL,
    duration      REAL,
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
    ocr_text      TEXT,
    ocr_tokens    TEXT,
    features_json TEXT,
    thumbnail_path     TEXT,
    is_bw         INTEGER DEFAULT 0,
    brightness    REAL,
    saturation    REAL,
    sharpness     REAL,
    motion        REAL,
    face_ratio    REAL,
    flow_mag      REAL,
    flow_coherence REAL,
    flow_radial   REAL,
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
    bpm           REAL,
    loudness_db   REAL,
    peak_db       REAL,
    spectral_centroid REAL,
    spectral_flatness REAL,
    spectral_rolloff  REAL,
    onset_rate    REAL,
    fade_in       REAL,
    fade_out      REAL,
    -- 用途判定(CLAP 音频向量驱动, 与文件名无关; 见 role.py 与 docs/adr/0003)
    audio_role    TEXT,
    role_score    REAL,
    role_margin   REAL,
    role_second   TEXT,
    role_scores   TEXT,
    role_source   TEXT,
    UNIQUE(asset_id, idx)
);

CREATE TABLE IF NOT EXISTS tags (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    category TEXT
);

CREATE TABLE IF NOT EXISTS unit_tags (
    unit_id    INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    tag_id     INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source     TEXT,                 -- user | vlm | clap | dsp | ocr | cv | auto
    score      REAL,                 -- 模型原始分数(CLAP 余弦等), 不是概率
    confidence REAL,                 -- 0~1 判定置信度
    model_name TEXT,
    model_version TEXT,
    status     TEXT,
    PRIMARY KEY (unit_id, tag_id)
);

CREATE TABLE IF NOT EXISTS embeddings (
    unit_id       INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    model_name    TEXT NOT NULL,
    model_version TEXT,
    dim           INTEGER NOT NULL,
    vector        BLOB NOT NULL,
    created_at    TEXT,
    PRIMARY KEY (unit_id, model_name)
);

-- Release 2: 广告事件(目前只服务 advertisement 一个消费者)
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY,
    asset_id      INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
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

CREATE TABLE IF NOT EXISTS event_units (
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    unit_id  INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    overlap  REAL,
    PRIMARY KEY (event_id, unit_id)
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

"""

# 索引单独建: 旧库迁移时表已存在但新列(kind 等)还没补, 索引必须等 _migrate() 之后建。
INDEX_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_units_asset ON units(asset_id);
CREATE INDEX IF NOT EXISTS idx_units_asset_idx ON units(asset_id, idx);
CREATE INDEX IF NOT EXISTS idx_unit_tags_tag ON unit_tags(tag_id);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets(kind);
CREATE INDEX IF NOT EXISTS idx_events_asset ON events(asset_id);
CREATE INDEX IF NOT EXISTS idx_event_units_unit ON event_units(unit_id);
CREATE INDEX IF NOT EXISTS idx_event_evidence_event ON event_evidence(event_id);
"""

# FTS5 独立表(非 external-content): 由应用层在每次写单元后同步。
# 单独建表的好处是旧库可以直接补建, 也不受 units 表结构变更影响。
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
    unit_id UNINDEXED,
    description_tokens,
    tags_text,
    ocr_tokens,
    tokenize = 'unicode61'
);
"""

# FTS5 的 bm25 权重按「列序」对齐, UNINDEXED 列也占一个位置(缺省的列权重为 1.0)。
# 表列序 = unit_id(UNINDEXED), description_tokens, tags_text, ocr_tokens,
# 所以必须给满 4 个权重: OCR 只做辅助命中, 权重压到 0.6。
FTS_BM25_WEIGHTS = "0.0, 1.0, 1.0, 0.6"

# 旧库补列: 表 -> {列名: 类型}
_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "assets": {
        "kind": "TEXT NOT NULL DEFAULT 'video'",
        "mime": "TEXT",
        "size_bytes": "INTEGER DEFAULT 0",
        "bitrate": "INTEGER",
        "sample_rate": "INTEGER",
        "channels": "INTEGER",
        "meta_json": "TEXT",
    },
    "units": {
        "description": "TEXT",
        "description_tokens": "TEXT",
        "description_source": "TEXT",
        "description_model": "TEXT",
        "description_at": "TEXT",
        "thumbnail_path": "TEXT",
        "ocr_text": "TEXT",
        "ocr_tokens": "TEXT",
        "features_json": "TEXT",
        "is_bw": "INTEGER DEFAULT 0",
        "flow_mag": "REAL",
        "flow_coherence": "REAL",
        "flow_radial": "REAL",
        "bpm": "REAL",
        "loudness_db": "REAL",
        "peak_db": "REAL",
        "spectral_centroid": "REAL",
        "spectral_flatness": "REAL",
        "spectral_rolloff": "REAL",
        "onset_rate": "REAL",
        "fade_in": "REAL",
        "fade_out": "REAL",
        "audio_role": "TEXT",
        "role_score": "REAL",
        "role_margin": "REAL",
        "role_second": "TEXT",
        "role_scores": "TEXT",
        "role_source": "TEXT",
    },
    "unit_tags": {
        "score": "REAL",
        "model_name": "TEXT",
        "model_version": "TEXT",
        "status": "TEXT",
    },
}

# 预置标签字典 (名称, 类别)
_DEFAULT_TAGS = [
    # 字幕
    ("有字幕", "字幕"), ("无字幕", "字幕"),
    # 景别: 与 config.SHOT_SCALE_LABELS 同源
    *((s, "景别") for s in SHOT_SCALE_LABELS),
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
    # 情绪(Qwen2.5-VL 生成): 与 config.MOOD_LABELS 同源
    *((m, "情绪") for m in MOOD_LABELS),
    # 其他
    ("转场", "镜头"),
    # 事件(广告检测写入)
    ("广告", "事件"), ("博彩广告", "事件"),
    # 音频语义维度(CLAP 零样本): 与 config.DEFAULT_CLAP_LABELS 同源, 不另写一份。
    # 维度名就是 tags.category(用途/来源/事件/乐器/风格/质感/节奏/结构/情绪/人声特征)。
    *((tag, dim) for dim, tags in DEFAULT_CLAP_LABELS.items() for tag in tags),
    # 节奏(DSP 的速度分档, 属可测量特征而非语义; 「中速」不是 CLAP 候选)
    ("中速", "节奏"),
]

# 同一标签可能被视觉标签表与音频维度表同时登记(如「情绪:温馨」), 而 tags.name 唯一。
# 按名称去重, **后出现者优先**: 维度表在最后, 类别以它为准(一个标签只能属于一个类别)。
DEFAULT_TAGS: list[tuple[str, str]] = list(dict(_DEFAULT_TAGS).items())

# units 表中由技术特征直接填充的列(顺序与 _unit_values 严格一致)
_UNIT_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_bw", "brightness", "saturation", "sharpness", "motion", "face_ratio",
    "flow_mag", "flow_coherence", "flow_radial",
    "text_score", "lower_text_score",
    "mean_r", "mean_g", "mean_b",
    "rms", "zcr", "speech_ratio", "music_ratio", "silence_ratio",
    "bpm", "loudness_db", "peak_db",
    "spectral_centroid", "spectral_flatness", "spectral_rolloff",
    "onset_rate", "fade_in", "fade_out",
)

# 机器写入列(UPDATE 用, 不含 asset_id; 与 _unit_values 的顺序严格一致)
_UNIT_SET_COLUMNS: tuple[str, ...] = (
    "idx", "start_time", "end_time", "duration", "frame_start", "frame_end",
    "shot_type", "content", "audio", "pace", "suggested_use", "clip_path",
    "description", "description_source", "description_model", "description_at",
    "ocr_text", "ocr_tokens", "features_json",
) + _UNIT_FEATURE_COLUMNS

# 机器重跑时会被重建的标签来源(人工 user 与广告 ocr 标签不动)
_MACHINE_SOURCES = ("cv", "vlm", "clap", "dsp", "auto")

TagInput = Union[str, TagHit]


def db_path(cfg: Config) -> str:
    """数据库文件路径: 优先 config 显式指定, 否则放在输出目录下。"""
    return cfg.database.path or os.path.join(cfg.output.dir, "semantic_video.db")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        self.migrated = self._migrate_legacy()
        self._create_schema()
        self._migrate()
        self._create_indexes()
        self._create_fts()
        self._seed_tags()
        if self.migrated:
            count = self.reindex_search()
            log.info("旧库迁移完成: 已重建 %d 个单元的检索索引", count)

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

    def _migrate_legacy(self) -> bool:
        from .migrate import migrate_legacy

        try:
            return migrate_legacy(self._conn, self.path)
        except Exception:
            log.exception("旧库迁移失败; 数据库未被修改(迁移前已备份)")
            raise

    def _create_schema(self) -> None:
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def _create_indexes(self) -> None:
        self._conn.executescript(INDEX_SCHEMA)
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
        """把 assets/units/tags 的 AUTOINCREMENT 去掉。

        AUTOINCREMENT 会让"upsert 冲突变成 UPDATE"和"delete+reinsert"每次都消耗
        一个自增 ID(序列无限上涨), 导致主键大量空洞。本项目 ID 只是内部引用,
        不需要"永不复用"的保证, 故去掉更合理。
        """
        self._conn.execute("PRAGMA foreign_keys = OFF")
        try:
            for table in ("assets", "units", "tags"):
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
        """把主键重排成连续 1..N 并同步外键(**仅手动维护用**, 会改变主键)。

        日常 analyze 不再调用: 主键被事件与人工标注引用, 重排会让外部引用错位。
        """
        self._conn.execute("PRAGMA foreign_keys = OFF")
        try:
            self._conn.execute("BEGIN")
            self._renumber_table(
                "assets",
                [("units", "asset_id"), ("events", "asset_id")],
            )
            self._renumber_table(
                "units",
                [
                    ("unit_tags", "unit_id"),
                    ("event_units", "unit_id"),
                    ("embeddings", "unit_id"),
                ],
            )
            self._renumber_table("tags", [("unit_tags", "tag_id")])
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

    # ---- 媒体资产 ----
    def upsert_asset(self, info: AssetInfo) -> int:
        now = _now()
        self._conn.execute(
            """INSERT INTO assets
                 (path, name, kind, mime, size_bytes, width, height, fps,
                  total_frames, duration, has_audio, bitrate, sample_rate, channels,
                  meta_json, created_at, analyzed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(path) DO UPDATE SET
                 name=excluded.name, kind=excluded.kind, mime=excluded.mime,
                 size_bytes=excluded.size_bytes, width=excluded.width,
                 height=excluded.height, fps=excluded.fps,
                 total_frames=excluded.total_frames, duration=excluded.duration,
                 has_audio=excluded.has_audio, bitrate=excluded.bitrate,
                 sample_rate=excluded.sample_rate, channels=excluded.channels,
                 meta_json=excluded.meta_json, analyzed_at=excluded.analyzed_at""",
            (
                info.path, info.name, info.kind, info.mime, int(info.size_bytes or 0),
                info.width, info.height, info.fps, info.total_frames,
                info.duration, int(info.has_audio), info.bitrate,
                info.sample_rate, info.channels,
                json.dumps(info.meta, ensure_ascii=False) if info.meta else None,
                now, now,
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id FROM assets WHERE path = ?", (info.path,)
        ).fetchone()
        return int(row["id"])

    def get_asset(self, asset_id: int) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM assets WHERE id = ?", (asset_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_asset_path(
        self, asset_id: int, new_path: str, commit: bool = True
    ) -> None:
        """源文件被移动后同步 ``assets.path``(与 ``name``), 保持库内引用有效。

        ``assets.path`` 有唯一约束: 目标路径已被别的资产占用时直接报错,
        由调用方(organize)回滚文件, 避免两条资产指向同一个文件。

        ``commit=False`` 供「移动文件 + 改库」需要放在同一事务里的场景。
        """
        new_path = os.path.abspath(new_path)
        taken = self._conn.execute(
            "SELECT id FROM assets WHERE path = ? AND id != ?", (new_path, int(asset_id))
        ).fetchone()
        if taken is not None:
            raise ValueError(f"目标路径已被资产 #{taken['id']} 占用: {new_path}")
        self._conn.execute(
            "UPDATE assets SET path = ?, name = ? WHERE id = ?",
            (new_path, os.path.basename(new_path), int(asset_id)),
        )
        if commit:
            self._conn.commit()

    def assets_under(self, directory: str) -> list[dict[str, Any]]:
        """列出源文件位于 ``directory`` 下(含自身)的全部资产。

        用绝对路径做前缀匹配(要求整段目录名相等), 避免 ``/Volumes/T9`` 误匹配
        ``/Volumes/T9x``; 目录本身已被拔掉/移除时也能按记录里的路径匹配。
        """
        root = os.path.abspath(directory).rstrip(os.sep) or os.sep
        prefix = root + os.sep if root != os.sep else os.sep
        out = []
        for asset in self.list_assets():
            path = os.path.abspath(asset["path"])
            if path == root or path.startswith(prefix):
                out.append(asset)
        return out

    def delete_asset(self, asset_id: int) -> Optional[dict[str, Any]]:
        """删除某资产及其全部单元/标签关联/事件/产物文件, 源文件不动。

        级联链: ``assets`` -> ``units`` -> ``unit_tags`` /
        ``event_units`` / ``embeddings``; ``assets`` -> ``events`` ->
        ``event_evidence``。额外清理: ``units_fts`` 索引行、数据库记录的
        缩略图与切片文件(只删记录里的确切路径, 删空目录用 ``rmdir``, 不做递归删除)。
        """
        asset = self.get_asset(asset_id)
        if asset is None:
            return None
        rows = self._conn.execute(
            "SELECT id, thumbnail_path, clip_path FROM units WHERE asset_id = ?",
            (asset_id,),
        ).fetchall()
        unit_ids = [int(r["id"]) for r in rows]
        paths = [p for r in rows for p in (r["thumbnail_path"], r["clip_path"]) if p]

        if self.fts_enabled and unit_ids:
            self._conn.executemany(
                "DELETE FROM units_fts WHERE unit_id = ?", [(i,) for i in unit_ids]
            )
        # 外键已 ON DELETE CASCADE, 这里显式再删一次: 兼容早期没建外键的库
        self._conn.execute("DELETE FROM events WHERE asset_id = ?", (asset_id,))
        self._conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        self._conn.commit()

        asset["deleted_files"] = self._remove_files(paths)
        return asset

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

    def list_assets(
        self, tag: Optional[str] = None, kind: Optional[str] = None
    ) -> list[dict[str, Any]]:
        sql = """SELECT a.id, a.path, a.name, a.kind, a.mime, a.size_bytes,
                        a.width, a.height, a.fps, a.duration, a.total_frames,
                        a.has_audio, a.sample_rate, a.channels, a.analyzed_at,
                        (SELECT COUNT(*) FROM units u WHERE u.asset_id = a.id) AS unit_count
                 FROM assets a"""
        where: list[str] = []
        params: list[Any] = []
        if tag:
            where.append("""EXISTS (
                SELECT 1 FROM units u
                JOIN unit_tags ut ON ut.unit_id = u.id
                JOIN tags t ON t.id = ut.tag_id
                WHERE u.asset_id = a.id AND t.name = ?
            )""")
            params.append(tag)
        if kind:
            where.append("a.kind = ?")
            params.append(kind)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY a.id"
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def resolve_asset(self, ref: str) -> Optional[int]:
        """把 id / 绝对路径 / 文件名 解析为 asset_id。"""
        if ref.isdigit():
            row = self._conn.execute(
                "SELECT id FROM assets WHERE id = ?", (int(ref),)
            ).fetchone()
            if row:
                return int(row["id"])
        row = self._conn.execute(
            "SELECT id FROM assets WHERE path = ?", (ref,)
        ).fetchone()
        if row:
            return int(row["id"])
        row = self._conn.execute(
            "SELECT id FROM assets WHERE name = ?", (os.path.basename(ref),)
        ).fetchone()
        return int(row["id"]) if row else None

    def asset_id_for_unit(self, unit_id: int) -> Optional[int]:
        """单元 id -> 资产 id。

        ``list`` / ``search`` 输出的是单元 id(``id4676``), 而 ``analyze`` 以资产
        (= 一个文件) 为单位处理, 所以要能按单元 id 反查。
        """
        row = self._conn.execute(
            "SELECT asset_id FROM units WHERE id = ?", (int(unit_id),)
        ).fetchone()
        return int(row["asset_id"]) if row else None

    # ---- 语义单元 ----
    def replace_units(
        self, asset_id: int, results: list[UnitResult], *, prune: bool = True
    ) -> dict[int, int]:
        """按 ``(asset_id, idx)`` 非破坏性更新某资产的单元; 返回 ``{idx: unit_id}``。

        与「先全删再插」不同:

        - 时间上有重叠的旧单元**原地更新**(主键不变), 挂在它上面的事件/人工标注天然跟随;
        - 机器标签重建, 但 ``source='user'`` 的标签保留;
        - ``description_source='user'`` 的人工描述不会被机器描述覆盖;
        - 删掉的旧单元若带人工标签, 先迁移到时间重叠最多的新单元。

        ``prune=False`` 用于**批量检查点写入**: 只写传入的这批单元, 不删本次没
        传的旧单元(它们还没跑到)。跑完后再用 ``prune=True`` 调一次做收尾,
        否则旧分割多出来的单元会一直留着。
        """
        existing = [
            dict(r)
            for r in self._conn.execute(
                "SELECT id, idx, start_time, end_time, description, description_source, "
                "description_model, description_at, ocr_text, clip_path "
                "FROM units WHERE asset_id = ? ORDER BY idx",
                (asset_id,),
            )
        ]
        user_tagged = {
            int(r["unit_id"])
            for r in self._conn.execute(
                "SELECT DISTINCT ut.unit_id FROM unit_tags ut "
                "JOIN units u ON u.id = ut.unit_id "
                "WHERE u.asset_id = ? AND ut.source = 'user'",
                (asset_id,),
            )
        }
        matched: dict[int, dict[str, Any]] = {}
        used: set[int] = set()
        for r in results:
            old = _best_match([e for e in existing if int(e["id"]) not in used], r.unit)
            if old is not None:
                used.add(int(old["id"]))
                matched[r.unit.index] = old
        # 先把 idx 挪到负区, 避免换位时撞 UNIQUE(asset_id, idx)
        self._conn.execute(
            "UPDATE units SET idx = -idx - 1 WHERE asset_id = ? AND idx >= 0",
            (asset_id,),
        )

        new_ids: dict[int, int] = {}
        for r in results:
            old = matched.get(r.unit.index)
            if old is None:
                unit_id = self._insert_unit(asset_id, r)
            else:
                unit_id = int(old["id"])
                self._update_unit(unit_id, r, old)
            new_ids[r.unit.index] = unit_id
            self._rebuild_machine_tags(unit_id, r)
            self._sync_fts(unit_id)

        if prune:
            for old in existing:
                uid = int(old["id"])
                if uid in used:
                    continue
                if uid in user_tagged:
                    target = _overlap_target(results, new_ids, old)
                    if target is not None:
                        self._migrate_user_tags(uid, target)
                self._conn.execute("DELETE FROM units WHERE id = ?", (uid,))
                if self.fts_enabled:
                    self._conn.execute("DELETE FROM units_fts WHERE unit_id = ?", (uid,))
        else:
            # 本次没写到的单元还停在负区(上一行为了避开 UNIQUE 把它们挪过去了),
            # 恢复原 idx, 否则下一批的移位逻辑只会动 idx>=0 的行, 它们永远留负值。
            self._conn.execute(
                "UPDATE units SET idx = -idx - 1 WHERE asset_id = ? AND idx < 0",
                (asset_id,),
            )
        self._conn.commit()
        return new_ids

    def _insert_unit(self, asset_id: int, r: UnitResult) -> int:
        desc, dsrc, dmodel, dat, ocr = _text_for(r, None)
        cols = ", ".join(_UNIT_SET_COLUMNS)
        placeholders = ",".join("?" * (len(_UNIT_SET_COLUMNS) + 1))
        cur = self._conn.execute(
            f"INSERT INTO units (asset_id, {cols}) VALUES ({placeholders})",
            (asset_id, *_unit_values(r, desc, dsrc, dmodel, dat, ocr)),
        )
        return int(cur.lastrowid or 0)

    def _update_unit(self, unit_id: int, r: UnitResult, old: dict[str, Any]) -> None:
        desc, dsrc, dmodel, dat, ocr = _text_for(r, old)
        # 本次没有切片段(没跑 extract)时保留已有的 clip_path, 别把引用抹成 NULL
        clip_path = r.clip_path or old.get("clip_path")
        sets = ", ".join(f"{c} = ?" for c in _UNIT_SET_COLUMNS)
        self._conn.execute(
            f"UPDATE units SET {sets} WHERE id = ?",
            (*_unit_values(r, desc, dsrc, dmodel, dat, ocr, clip_path), unit_id),
        )

    def _rebuild_machine_tags(self, unit_id: int, r: UnitResult) -> None:
        """重建**本次实际产出**的机器标签。

        只按本次命中的来源重建: 用 ``--no-caption`` / ``--no-clap`` 重跑时,
        上次 VLM/CLAP 写下的标签不该被抹掉(重复处理不产生副作用)。
        人工标签(``source='user'``)与广告事件标签(``source='ocr'``)始终不动。
        """
        if not r.hits:
            return
        sources = sorted({str(h.source or "auto") for h in r.hits})
        placeholders = ",".join("?" * len(sources))
        self._conn.execute(
            f"DELETE FROM unit_tags WHERE unit_id = ? AND "
            f"(source IS NULL OR source IN ({placeholders}))",
            (unit_id, *sources),
        )
        self.add_unit_tags(unit_id, r.hits)

    def add_unit_tags(
        self,
        unit_id: int,
        tags: Sequence[TagInput],
        source: str = "auto",
        confidence: Optional[float] = None,
        status: str = "detected",
        score: Optional[float] = None,
        model_name: str = "",
        model_version: str = "",
        sync: bool = False,
    ) -> None:
        """给单元加标签(支持 ``str`` 列表或 ``TagHit`` 列表)。

        - 人工标签(``source='user'``)与事件标签(``source='ocr'``)不会被覆盖;
        - 同一标签有多个机器来源时, 后写的(模型分更高/更具体)覆盖前一个,
          保证 ``score/model_name`` 不丢;
        - ``sync=True`` 时立即刷新检索索引(增量补标签的场景用)。
        """
        for item in tags:
            if isinstance(item, TagHit):
                name, hit = item.name, item
            else:
                name = str(item or "")
                hit = TagHit(
                    name=name, source=source, score=score, confidence=confidence,
                    model_name=model_name, model_version=model_version, status=status,
                )
            if not name:
                continue
            category = str(getattr(hit, "category", "") or "").strip()
            row = self._conn.execute(
                "SELECT id, category FROM tags WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                cur = self._conn.execute(
                    "INSERT INTO tags(name, category) VALUES (?, ?)",
                    (name, category or "其他"),
                )
                tag_id = cur.lastrowid
            else:
                tag_id = row["id"]
                # 自动建过的标签默认落在「其他」: 有明确类别时补上; 人工整理的类别不动
                if category and (row["category"] or "其他") == "其他":
                    self._conn.execute(
                        "UPDATE tags SET category = ? WHERE id = ?", (category, tag_id)
                    )
            self._conn.execute(
                "INSERT INTO unit_tags"
                "(unit_id, tag_id, source, score, confidence, model_name, model_version, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(unit_id, tag_id) DO UPDATE SET "
                "source=excluded.source, score=excluded.score, "
                "confidence=excluded.confidence, model_name=excluded.model_name, "
                "model_version=excluded.model_version, status=excluded.status "
                "WHERE unit_tags.source IS NULL "
                "OR unit_tags.source NOT IN ('user', 'ocr')",
                (
                    unit_id, tag_id, hit.source or source, hit.score, hit.confidence,
                    hit.model_name, hit.model_version, hit.status or status,
                ),
            )
        if sync:
            self._sync_fts(unit_id)

    # 向后兼容的私有别名(events.py/gallery.py 早期调用点)
    _add_scene_tags = add_unit_tags

    def replace_tags_by_source(
        self,
        unit_id: int,
        source: str,
        tags: Sequence[TagInput],
        model_name: str = "",
        model_version: str = "",
        sync: bool = True,
    ) -> int:
        """整体替换某来源的标签, 返回删除的旧标签数。

        与 :meth:`_rebuild_machine_tags` 的区别: 后者在 ``tags`` 为空时直接 return
        (保护 ``--no-clap`` 重跑不清空旧标签), 这里语义是「该来源的结果就该是这些」,
        空列表也照样清空 —— 重算标签后旧的噪声标签不会残留。

        人工(``user``)与广告(``ocr``)来源不在替换范围内, 调用方也不该传这两个来源。
        """
        if source in ("user", "ocr"):
            raise ValueError(f"不允许整体替换 {source} 来源的标签")
        removed = self._conn.execute(
            "DELETE FROM unit_tags WHERE unit_id = ? AND source = ?", (unit_id, source)
        ).rowcount
        if tags:
            self.add_unit_tags(
                unit_id, tags, source=source,
                model_name=model_name, model_version=model_version, sync=sync,
            )
        elif sync:
            self._sync_fts(unit_id)
        return int(removed or 0)

    def _migrate_user_tags(self, src_unit: int, dst_unit: int) -> None:
        rows = self._conn.execute(
            "SELECT tag_id, confidence, status FROM unit_tags "
            "WHERE unit_id = ? AND source = 'user'",
            (src_unit,),
        ).fetchall()
        for r in rows:
            self._conn.execute(
                "INSERT INTO unit_tags(unit_id, tag_id, source, confidence, status) "
                "VALUES (?, ?, 'user', ?, ?) "
                "ON CONFLICT(unit_id, tag_id) DO UPDATE SET "
                "source = 'user', confidence = excluded.confidence, "
                "status = excluded.status",
                (dst_unit, r["tag_id"], r["confidence"], r["status"]),
            )

    def units_without_description(
        self,
        asset_id: Optional[int] = None,
        limit: int = 0,
        kind: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """列出还没生成描述的单元(用于 ``caption`` 命令增量补齐)。"""
        parts = [
            """SELECT u.id, u.idx, u.start_time, u.end_time, u.duration, u.asset_id,
                      a.kind AS asset_kind, a.path AS asset_path, a.name AS asset_name
                 FROM units u JOIN assets a ON a.id = u.asset_id
                WHERE (u.description IS NULL OR u.description = '')
                  AND (u.description_source IS NULL OR u.description_source = '')"""
        ]
        params: list[Any] = []
        if asset_id is not None:
            parts.append("AND u.asset_id = ?")
            params.append(int(asset_id))
        if kind:
            parts.append("AND a.kind = ?")
            params.append(kind)
        parts.append("ORDER BY u.asset_id, u.idx")
        if limit:
            parts.append(f"LIMIT {int(limit)}")
        return [dict(r) for r in self._conn.execute(" ".join(parts), params)]

    def units_for_caption(
        self,
        asset_id: Optional[int] = None,
        *,
        redo: bool = False,
        ids: Optional[Sequence[int]] = None,
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        """列出 caption 要处理的单元(视频/图片; 音频描述由 DSP 模板生成, 不在这里)。

        ``redo=False`` 只补没有描述的(增量); ``redo=True`` 重跑**已有机器描述**的
        单元 —— 人工描述(``description_source='user'``)永远排除, 不会被覆盖。
        ``ids`` 用于只重跑候选池里的若干单元(增量实验), 不必全库重跑。
        """
        sql = [
            """SELECT u.id, u.idx, u.start_time, u.end_time, u.duration, u.asset_id,
                      u.description, u.description_at, u.description_source,
                      a.kind AS asset_kind, a.path AS asset_path, a.name AS asset_name
                 FROM units u JOIN assets a ON a.id = u.asset_id
                WHERE a.kind != 'audio'"""
        ]
        params: list[Any] = []
        if redo:
            sql.append(
                "AND u.description IS NOT NULL AND u.description != '' "
                "AND COALESCE(u.description_source, '') != 'user'"
            )
        else:
            sql.append(
                "AND (u.description IS NULL OR u.description = '') "
                "AND (u.description_source IS NULL OR u.description_source = '')"
            )
        if ids:
            uniq = list(dict.fromkeys(int(i) for i in ids))
            sql.append(f"AND u.id IN ({','.join('?' * len(uniq))})")
            params.extend(uniq)
        if asset_id is not None:
            sql.append("AND u.asset_id = ?")
            params.append(int(asset_id))
        sql.append("ORDER BY u.asset_id, u.idx")
        if limit:
            sql.append(f"LIMIT {int(limit)}")
        return [dict(r) for r in self._conn.execute(" ".join(sql), params)]

    def update_unit_description(
        self, unit_id: int, description: str, source: str = "vlm", model: str = ""
    ) -> None:
        """写入单个单元的描述并同步检索索引(不覆盖人工描述)。"""
        description = (description or "").strip()
        if not description:
            return
        row = self._conn.execute(
            "SELECT description_source FROM units WHERE id = ?", (unit_id,)
        ).fetchone()
        if row is not None and row["description_source"] == "user":
            return
        self._conn.execute(
            "UPDATE units SET description = ?, description_source = ?, "
            "description_model = ?, description_at = ? WHERE id = ?",
            (description, source, model, _now(), unit_id),
        )
        self._sync_fts(unit_id)

    def clear_unit_description(self, unit_id: int) -> bool:
        """清空机器描述, 让单元回到「待补描述」池(人工描述不动)。

        重跑时新输出被判为截断/退化而丢弃时用: 旧脏值留着会让这个单元永远进不了
        增量补描述的范围(``units_for_caption`` 只挑描述为空的), 清空后才能自愈。
        """
        row = self._conn.execute(
            "SELECT description_source FROM units WHERE id = ?", (unit_id,)
        ).fetchone()
        if row is None or row["description_source"] == "user":
            return False
        cur = self._conn.execute(
            "UPDATE units SET description = NULL, description_tokens = NULL, "
            "description_source = NULL, description_model = NULL, description_at = NULL "
            "WHERE id = ?",
            (unit_id,),
        )
        if not cur.rowcount:
            return False
        self._sync_fts(unit_id)
        return True

    def set_unit_ocr(self, unit_id: int, text: str) -> None:
        """写入图中文字并同步检索索引(OCR 与描述分开存)。"""
        text = (text or "").strip()
        self._conn.execute(
            "UPDATE units SET ocr_text = ?, ocr_tokens = ? WHERE id = ?",
            (text or None, searchmod.tokens_text(text) or None, unit_id),
        )
        self._sync_fts(unit_id)

    def _sync_fts(self, unit_id: int) -> None:
        """把某单元的描述/标签/OCR 同步到 token 列与 ``units_fts``。"""
        row = self._conn.execute(
            "SELECT description, ocr_text FROM units WHERE id = ?", (unit_id,)
        ).fetchone()
        if row is None:
            return
        desc_tokens = searchmod.tokens_text(row["description"] or "")
        ocr_tokens = searchmod.tokens_text(row["ocr_text"] or "")
        names = [
            r["name"]
            for r in self._conn.execute(
                "SELECT t.name FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
                "WHERE ut.unit_id = ? ORDER BY t.name",
                (unit_id,),
            )
        ]
        self._conn.execute(
            "UPDATE units SET description_tokens = ?, ocr_tokens = ? WHERE id = ?",
            (desc_tokens, ocr_tokens, unit_id),
        )
        if not self.fts_enabled:
            return
        self._conn.execute("DELETE FROM units_fts WHERE unit_id = ?", (unit_id,))
        self._conn.execute(
            "INSERT INTO units_fts"
            "(unit_id, description_tokens, tags_text, ocr_tokens) VALUES (?, ?, ?, ?)",
            (unit_id, desc_tokens, searchmod.tag_tokens_text(names), ocr_tokens),
        )

    def list_units(
        self,
        asset_id: int,
        tag: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        sql = """SELECT s.id, s.asset_id, s.idx, s.start_time, s.end_time, s.duration,
                        s.frame_start, s.frame_end,
                        s.shot_type, s.content, s.audio, s.pace, s.suggested_use,
                        s.clip_path, s.description, s.description_source,
                        s.description_model, s.ocr_text, s.thumbnail_path,
                        s.brightness, s.motion, s.face_ratio, s.text_score,
                        s.mean_r, s.mean_g, s.mean_b, s.bpm, s.loudness_db,
                        a.name AS asset_name, a.path AS asset_path, a.kind AS kind,
                        (SELECT GROUP_CONCAT(t.name, ',')
                           FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                          WHERE ut.unit_id = s.id) AS tags,
                        (SELECT GROUP_CONCAT(t.name, ',')
                           FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                          WHERE ut.unit_id = s.id AND ut.source = 'user') AS user_tags
                 FROM units s JOIN assets a ON a.id = s.asset_id
                 WHERE s.asset_id = ?"""
        params: list[Any] = [asset_id]
        if tag:
            sql += """ AND EXISTS (
                SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                WHERE ut.unit_id = s.id AND t.name = ?
            )"""
            params.append(tag)
        sql += " ORDER BY s.idx"
        out = []
        for r in self._conn.execute(sql, params).fetchall():
            out.append(_split_tags(dict(r)))
        return out

    def get_unit(self, unit_id: int) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            """SELECT s.*, a.name AS asset_name, a.path AS asset_path, a.kind AS kind
                 FROM units s JOIN assets a ON a.id = s.asset_id
                WHERE s.id = ?""",
            (unit_id,),
        ).fetchone()
        if row is None:
            return None
        d = _split_tags(dict(row))
        d["tags"] = d.get("tags") or []
        return d

    # ---- 向量(CLAP 等) ----
    def upsert_embedding(
        self, unit_id: int, model_name: str, model_version: str,
        dim: int, vector: bytes,
    ) -> None:
        self._conn.execute(
            "INSERT INTO embeddings"
            "(unit_id, model_name, model_version, dim, vector, created_at) "
            "VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(unit_id, model_name) DO UPDATE SET "
            "model_version=excluded.model_version, dim=excluded.dim, "
            "vector=excluded.vector, created_at=excluded.created_at",
            (unit_id, model_name, model_version, int(dim), vector, _now()),
        )
        self._conn.commit()

    def iter_embeddings(self, model_name: str) -> list[tuple[int, int, bytes]]:
        rows = self._conn.execute(
            "SELECT unit_id, dim, vector FROM embeddings WHERE model_name = ?",
            (model_name,),
        ).fetchall()
        return [(int(r["unit_id"]), int(r["dim"]), bytes(r["vector"])) for r in rows]

    def iter_embeddings_detail(self, model_name: str) -> list[dict[str, Any]]:
        """向量 + 模型版本(导出契约用)。

        与 :meth:`iter_embeddings` 同源但返回形状不同: 那条路径被检索热循环调用,
        不为了多一个字段去改它; 导出是离线操作, 用带元信息的形状更方便。
        """
        rows = self._conn.execute(
            "SELECT unit_id, model_name, model_version, dim, vector FROM embeddings "
            "WHERE model_name = ? ORDER BY unit_id",
            (model_name,),
        ).fetchall()
        return [
            {
                "unit_id": int(r["unit_id"]),
                "model_name": r["model_name"],
                "model_version": r["model_version"] or "",
                "dim": int(r["dim"]),
                "vector": bytes(r["vector"]),
            }
            for r in rows
        ]

    # ---- 检索 ----
    def reindex_search(self) -> int:
        """全量重建描述/标签/OCR 索引(改了分词规则或旧库升级后跑一次)。"""
        ids = [int(r["id"]) for r in self._conn.execute("SELECT id FROM units")]
        if self.fts_enabled:
            self._conn.execute("DELETE FROM units_fts")
        for unit_id in ids:
            self._sync_fts(unit_id)
        self._conn.commit()
        return len(ids)

    def search_units(
        self,
        query: str = "",
        *,
        tag: Optional[str] = None,
        shot_type: Optional[str] = None,
        content: Optional[str] = None,
        min_duration: Optional[float] = None,
        max_duration: Optional[float] = None,
        asset_id: Optional[int] = None,
        kind: Optional[str] = None,
        synonyms: Optional[dict[str, list[str]]] = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """词汇检索 + 结构化筛选, 返回按相关度(无查询时按资产/序号)排序的单元。"""
        fts_terms, like_terms = searchmod.split_query(query, synonyms)
        filters: list[str] = []
        params: list[Any] = []
        if tag:
            filters.append(
                "EXISTS (SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
                "WHERE ut.unit_id = s.id AND t.name = ?)"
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
        if asset_id is not None:
            filters.append("s.asset_id = ?")
            params.append(int(asset_id))
        if kind:
            filters.append(
                "s.asset_id IN (SELECT id FROM assets WHERE kind = ?)"
            )
            params.append(kind)
        for term in like_terms:
            # 单字(或切不出双字的词)无法命中索引, 用 LIKE 兜底
            clause, clause_params = _like_clause(term)
            filters.append(clause)
            params.extend(clause_params)

        ids = self._search_ids(fts_terms, filters, params, synonyms, limit)
        if not ids and fts_terms and any(len(t) == 1 for t in fts_terms):
            # 含单字时 FTS 只命中同义词; 用全部词做一次 LIKE 兜底(保留 AND 语义)
            extra_filters = list(filters)
            extra_params = list(params)
            for term in fts_terms:
                clause, clause_params = _like_clause(term)
                extra_filters.append(clause)
                extra_params.extend(clause_params)
            ids = self._search_ids([], extra_filters, extra_params, synonyms, limit)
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
                    "SELECT s.id AS id FROM units_fts f "
                    "JOIN units s ON s.id = f.unit_id "
                    f"WHERE units_fts MATCH ?{where} "
                    f"ORDER BY bm25(units_fts, {FTS_BM25_WEIGHTS}) LIMIT ?"
                )
                rows = self._conn.execute(sql, [expr, *params, int(limit)]).fetchall()
                if rows:
                    return [int(r["id"]) for r in rows]
            return []
        sql = (
            f"SELECT s.id AS id FROM units s WHERE 1 = 1{where} "
            "ORDER BY s.asset_id, s.idx LIMIT ?"
        )
        rows = self._conn.execute(sql, [*params, int(limit)]).fetchall()
        return [int(r["id"]) for r in rows]

    def _rows_for_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"""SELECT s.id, s.asset_id, a.name AS asset_name, a.path AS asset_path,
                       a.kind AS kind,
                       s.idx, s.start_time, s.end_time, s.duration,
                       s.shot_type, s.content, s.audio, s.pace, s.suggested_use,
                       s.clip_path, s.description, s.description_source,
                       s.description_model, s.ocr_text, s.thumbnail_path,
                       (SELECT GROUP_CONCAT(t.name, ',')
                          FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                         WHERE ut.unit_id = s.id) AS tags
                  FROM units s JOIN assets a ON a.id = s.asset_id
                 WHERE s.id IN ({placeholders})""",
            ids,
        ).fetchall()
        by_id = {int(r["id"]): _split_tags(dict(r)) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def get_units_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        """按给定顺序返回单元行(向量检索排序后取详情用)。"""
        return self._rows_for_ids(ids)

    def set_clip_path(self, unit_id: int, clip_path: str) -> None:
        self._conn.execute(
            "UPDATE units SET clip_path = ? WHERE id = ?", (clip_path, unit_id)
        )
        self._conn.commit()

    # ---- 音频用途(role) ----
    def set_unit_role(
        self,
        unit_id: int,
        role: str,
        score: Optional[float] = None,
        margin: Optional[float] = None,
        second: str = "",
        scores: Optional[dict[str, float]] = None,
        source: str = "clap",
        commit: bool = True,
        overwrite_user: bool = False,
    ) -> None:
        """写入用途判定结果(含四类分数, 便于人工核对时复盘)。

        默认**不覆盖人工指定**(``role_source='user'``): ``analyze``/``retag``
        重跑时人工改判的用途必须保留, 只有 ``retag --set`` 自己才传
        ``overwrite_user=True``(人工改判人工)。
        """
        sql = (
            "UPDATE units SET audio_role = ?, role_score = ?, role_margin = ?, "
            "role_second = ?, role_scores = ?, role_source = ? WHERE id = ?"
        )
        if not overwrite_user:
            sql += " AND (role_source IS NULL OR role_source != 'user')"
        self._conn.execute(
            sql,
            (
                role or None, score, margin, second or None,
                json.dumps(scores or {}, ensure_ascii=False) if scores else None,
                source, int(unit_id),
            ),
        )
        if commit:
            self._conn.commit()

    def set_unit_audio_class(
        self, unit_id: int, audio: str, suggested_use: str = "", commit: bool = True
    ) -> None:
        """更新单元的音频分类与建议用途(用途重算后与 role 保持一致)。"""
        self._conn.execute(
            "UPDATE units SET audio = ?, suggested_use = ? WHERE id = ?",
            (audio or None, suggested_use or None, int(unit_id)),
        )
        if commit:
            self._conn.commit()

    def audio_units(self, role: Optional[str] = None) -> list[dict[str, Any]]:
        """列出全部音频单元(含用途判定列与素材规格), 按资产/序号排序。

        一条音频若被切段会有多行; 当前 ``audio.segmentation.enabled: false``
        时一资产一行。用途判定、catalog 导出都用这个查询。
        """
        sql = """SELECT u.id, u.asset_id, u.idx, u.start_time, u.end_time, u.duration,
                        u.rms, u.loudness_db, u.peak_db, u.bpm,
                        u.silence_ratio, u.fade_in, u.fade_out,
                        u.spectral_centroid, u.spectral_flatness, u.spectral_rolloff,
                        u.onset_rate, u.description, u.description_source,
                        u.audio_role, u.role_score, u.role_margin, u.role_second,
                        u.role_scores, u.role_source,
                        a.path AS asset_path, a.name AS asset_name,
                        a.sample_rate, a.channels, a.duration AS asset_duration
                   FROM units u JOIN assets a ON a.id = u.asset_id
                  WHERE a.kind = 'audio'"""
        params: list[Any] = []
        if role:
            sql += " AND u.audio_role = ?"
            params.append(role)
        sql += " ORDER BY u.asset_id, u.idx"
        return [dict(r) for r in self._conn.execute(sql, params)]

    def unit_tags_detail(self, unit_ids: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
        """``{unit_id: [{name, category, source, score}]}``, 供清单导出附标签。"""
        ids = [int(i) for i in unit_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"""SELECT ut.unit_id, t.name, t.category, ut.source, ut.score
                  FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                 WHERE ut.unit_id IN ({placeholders})
                 ORDER BY ut.unit_id, t.name""",
            ids,
        ).fetchall()
        out: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(int(r["unit_id"]), []).append(
                {
                    "name": r["name"],
                    "category": r["category"],
                    "source": r["source"],
                    "score": r["score"],
                }
            )
        return out

    # ---- 标签 ----
    def list_tags(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT name, category, "
            "(SELECT COUNT(*) FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id "
            " WHERE t.id = tags.id) AS cnt "
            "FROM tags ORDER BY category, name"
        ).fetchall()
        return [dict(r) for r in rows]


# ---- 模块级工具 ----

def _feature_value(feat: UnitFeatures, name: str) -> Any:
    value = getattr(feat, name, None)
    if isinstance(value, bool):
        return int(value)
    return value


def _unit_values(
    r: UnitResult,
    description: str,
    desc_source: str,
    desc_model: Optional[str],
    desc_at: Optional[str],
    ocr_text: str,
    clip_path: Optional[str] = None,
) -> tuple[Any, ...]:
    """与 ``_UNIT_SET_COLUMNS`` 顺序一致(不含 asset_id)。"""
    u, cls, feat = r.unit, r.tags, r.features
    head = (
        u.index, u.start_time, u.end_time, u.duration, u.frame_start, u.frame_end,
        cls.shot_type, cls.content, cls.audio, cls.pace, cls.suggested_use,
        r.clip_path if clip_path is None else clip_path,
        description or None, desc_source or None, desc_model, desc_at,
        ocr_text or None, searchmod.tokens_text(ocr_text) or None,
        json.dumps(feat.extra, ensure_ascii=False) if feat.extra else None,
    )
    return head + tuple(_feature_value(feat, name) for name in _UNIT_FEATURE_COLUMNS)


def _text_for(
    r: UnitResult, old: Optional[dict[str, Any]]
) -> tuple[str, str, Optional[str], Optional[str], str]:
    """决定本次写入的描述与 OCR 文本(人工内容优先保留, 机器内容为空时也保留)。"""
    ocr_text = r.ocr_text
    if old is not None and not ocr_text:
        ocr_text = old.get("ocr_text") or ""
    if old:
        if old.get("description_source") == "user":
            return (
                old.get("description") or "",
                "user",
                old.get("description_model"),
                old.get("description_at"),
                ocr_text,
            )
        if not r.description:
            return (
                old.get("description") or "",
                old.get("description_source") or "",
                old.get("description_model"),
                old.get("description_at"),
                ocr_text,
            )
    source = r.description_source or ("vlm" if r.description else "")
    return (
        r.description,
        source,
        r.description_model if r.description else None,
        _now() if r.description else None,
        ocr_text,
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


def _like_clause(term: str) -> tuple[str, list[str]]:
    """描述/OCR/标签名 的 LIKE 兜底条件(单字查询用)。"""
    pattern = f"%{_escape_like(term)}%"
    sql = (
        "(COALESCE(s.description, '') LIKE ? ESCAPE '\\' "
        "OR COALESCE(s.ocr_text, '') LIKE ? ESCAPE '\\' OR EXISTS ("
        "SELECT 1 FROM unit_tags lut JOIN tags lt ON lt.id = lut.tag_id "
        "WHERE lut.unit_id = s.id AND lt.name LIKE ? ESCAPE '\\'))"
    )
    return sql, [pattern, pattern, pattern]


def _overlap(a0: Optional[float], a1: Optional[float], b0: Optional[float], b1: Optional[float]) -> float:
    if a0 is None or a1 is None or b0 is None or b1 is None:
        return 0.0
    return max(0.0, min(a1, b1) - max(a0, b0))


def _best_match(
    candidates: list[dict[str, Any]], unit: MediaUnit
) -> Optional[dict[str, Any]]:
    """在旧单元中找与新单元时间重叠最多的一条; 无重叠/无时间轴时退化为同 idx。"""
    if unit.start_time is None or unit.end_time is None:
        for row in candidates:
            if int(row["idx"]) == unit.index:
                return row
        return None
    best: Optional[dict[str, Any]] = None
    best_ov = 0.0
    for row in candidates:
        if row.get("start_time") is None or row.get("end_time") is None:
            continue          # 旧单元无时间轴(图片), 不参与时间重叠匹配
        ov = _overlap(
            float(row["start_time"]), float(row["end_time"]), unit.start_time, unit.end_time
        )
        if ov > best_ov:
            best, best_ov = row, ov
    if best is not None:
        return best
    for row in candidates:
        if int(row["idx"]) == unit.index:
            return row
    return None


def _overlap_target(
    results: list[UnitResult], new_ids: dict[int, int], old: dict[str, Any]
) -> Optional[int]:
    """旧单元被删除时, 从新单元里挑时间重叠最多的作为人工标注的迁移目标。"""
    best: Optional[int] = None
    best_ov = 0.0
    for r in results:
        ov = _overlap(
            old.get("start_time"), old.get("end_time"), r.unit.start_time, r.unit.end_time
        )
        if ov > best_ov:
            best, best_ov = new_ids.get(r.unit.index), ov
    if best is None:
        # 图片等无时间轴单元: 退化为同 idx
        for r in results:
            if r.unit.start_time is None and r.unit.index == int(old.get("idx", -1)):
                return new_ids.get(r.unit.index)
    return best


# 供外部遍历特征列(CLI 导出/文档)
def feature_columns() -> tuple[str, ...]:
    return _UNIT_FEATURE_COLUMNS
