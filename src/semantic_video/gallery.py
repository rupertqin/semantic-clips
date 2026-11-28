"""Release 3: 缩略图回填 + 静态 HTML 素材页(零依赖, 单文件, 直接双击打开)。

- 缩略图按需生成(取切片中点帧, 缩到 320px 宽), 路径写回 ``scenes.thumbnail_path``;
- 素材页内联 CSS/JS, 客户端筛选(关键词/标签/视频/是否广告), 点卡片用
  ``file:///...#t=秒`` 在本地播放器里跳到该时间点。
"""
from __future__ import annotations

import html
import json
import logging
import os
import urllib.parse
from typing import Any, Optional

import cv2

from .config import Config
from .db import Database

log = logging.getLogger(__name__)

THUMB_WIDTH = 320


def thumb_dir(cfg: Config) -> str:
    return os.path.join(cfg.output.dir, "thumbs")


def _thumb_path(cfg: Config, scene_id: int) -> str:
    return os.path.join(thumb_dir(cfg), f"{scene_id:06d}.jpg")


def grab_frame(cap: Any, t: float, width: int = THUMB_WIDTH) -> Optional[Any]:
    """按秒取一帧并缩到指定宽度。"""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0.0, t) * fps))
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    h, w = frame.shape[:2]
    if w > width:
        scale = width / float(w)
        frame = cv2.resize(frame, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return frame


def generate_thumbnails(
    db: Database,
    cfg: Config,
    video_id: Optional[int] = None,
    force: bool = False,
    width: int = THUMB_WIDTH,
) -> int:
    """给缺缩略图的切片补图; 返回新生成的张数。"""
    os.makedirs(thumb_dir(cfg), exist_ok=True)
    sql = "SELECT id, video_id, start, end, thumbnail_path FROM scenes"
    params: list[Any] = []
    if video_id is not None:
        sql += " WHERE video_id = ?"
        params.append(int(video_id))
    sql += " ORDER BY video_id, idx"
    rows = [dict(r) for r in db.conn.execute(sql, params)]

    made = 0
    current_video: Optional[int] = None
    cap = None
    try:
        for row in rows:
            dst = _thumb_path(cfg, int(row["id"]))
            if not force and row["thumbnail_path"] and os.path.exists(row["thumbnail_path"]):
                continue
            if current_video != int(row["video_id"]):
                if cap is not None:
                    cap.release()
                video = db.get_video(int(row["video_id"]))
                cap = cv2.VideoCapture(video["path"]) if video else None
                current_video = int(row["video_id"])
            if cap is None or not cap.isOpened():
                log.warning("打不开视频, 跳过缩略图: video_id=%s", row["video_id"])
                continue
            mid = (float(row["start"]) + float(row["end"])) / 2.0
            frame = grab_frame(cap, mid, width=width)
            if frame is None:
                continue
            if not cv2.imwrite(dst, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]):
                continue
            db.conn.execute("UPDATE scenes SET thumbnail_path = ? WHERE id = ?", (dst, row["id"]))
            made += 1
            if made % 200 == 0:
                db.commit()
                log.info("缩略图进度: %d", made)
    finally:
        if cap is not None:
            cap.release()
        db.commit()
    return made


def _file_url(path: str, t: float) -> str:
    return f"file://{urllib.parse.quote(os.path.abspath(path))}#t={max(0.0, t):.2f}"


def _fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def _load_rows(db: Database) -> list[dict[str, Any]]:
    from .events import ad_scene_ids

    rows = []
    for r in db.conn.execute(
        """SELECT s.id, s.idx, s.start, s.end, s.duration, s.shot_type, s.content,
                  s.description, s.thumbnail_path, s.clip_path,
                  v.id AS video_id, v.name AS video_name, v.path AS video_path,
                  (SELECT GROUP_CONCAT(t.name, ',')
                     FROM scene_tags st JOIN tags t ON t.id = st.tag_id
                    WHERE st.scene_id = s.id) AS tags
             FROM scenes s JOIN videos v ON v.id = s.video_id
            ORDER BY v.id, s.idx"""
    ):
        d = dict(r)
        d["tags"] = sorted(t for t in (d.get("tags") or "").split(",") if t)
        rows.append(d)
    ads = ad_scene_ids(db)
    for r in rows:
        r["is_ad"] = int(r["id"]) in ads
    return rows


_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  --bg: #0f1115; --card: #171a21; --line: #262b36; --fg: #e8ecf3;
  --muted: #9aa4b2; --accent: #4c8dff; --ad: #ff5c5c; --ok: #38d39f;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.6 -apple-system, "PingFang SC", "Helvetica Neue", sans-serif; }}
header {{ position: sticky; top: 0; z-index: 10; background: rgba(15,17,21,.94);
  backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 14px 20px; }}
h1 {{ margin: 0 0 8px; font-size: 18px; font-weight: 600; letter-spacing: .3px; }}
.stats {{ color: var(--muted); font-size: 12px; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }}
input[type=search], select {{
  background: #11151c; color: var(--fg); border: 1px solid var(--line);
  border-radius: 8px; padding: 7px 10px; font-size: 13px; outline: none; min-width: 180px;
}}
input[type=search]:focus, select:focus {{ border-color: var(--accent); }}
.toggle {{ display: inline-flex; align-items: center; gap: 6px; color: var(--muted);
  font-size: 13px; cursor: pointer; user-select: none; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; max-height: 88px; overflow: auto; }}
.chip {{ border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px;
  font-size: 12px; color: var(--muted); cursor: pointer; white-space: nowrap; }}
.chip.on {{ border-color: var(--accent); color: var(--fg); background: rgba(76,141,255,.16); }}
main {{ padding: 18px 20px 60px; }}
.grid {{ display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  overflow: hidden; display: flex; flex-direction: column; }}
.card.ad {{ border-color: rgba(255,92,92,.55); }}
.thumb {{ position: relative; aspect-ratio: 16/9; background: #0b0d12; }}
.thumb img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.thumb .none {{ display: flex; align-items: center; justify-content: center;
  height: 100%; color: #4a5464; font-size: 12px; }}
.badge {{ position: absolute; left: 8px; bottom: 8px; background: rgba(0,0,0,.72);
  border-radius: 6px; padding: 2px 7px; font-size: 11px; color: #fff; }}
.badge.ad {{ left: auto; right: 8px; background: var(--ad); font-weight: 600; }}
.body {{ padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 6px; }}
.meta {{ color: var(--muted); font-size: 12px; display: flex; justify-content: space-between; gap: 8px; }}
.desc {{ font-size: 12.5px; color: #c8d0dc; display: -webkit-box; -webkit-line-clamp: 3;
  -webkit-box-orient: vertical; overflow: hidden; }}
.tags {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.tag {{ background: rgba(76,141,255,.12); color: #a9c4ff; border-radius: 4px;
  padding: 1px 6px; font-size: 11px; }}
a.play {{ margin-top: 2px; color: var(--accent); font-size: 12px; text-decoration: none; }}
a.play:hover {{ text-decoration: underline; }}
.empty {{ color: var(--muted); text-align: center; padding: 60px 0; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="stats" id="stats"></div>
  <div class="toolbar">
    <input type="search" id="q" placeholder="搜索描述 / 标签…">
    <select id="video"><option value="">全部视频</option></select>
    <label class="toggle"><input type="checkbox" id="hideAds"> 隐藏广告切片</label>
    <label class="toggle"><input type="checkbox" id="onlyThumb"> 只看有缩略图</label>
  </div>
  <div class="chips" id="chips"></div>
</header>
<main>
  <div class="grid" id="grid"></div>
  <div class="empty" id="empty" style="display:none">没有匹配的切片</div>
</main>
<script>
const DATA = {data};
const grid = document.getElementById('grid');
const chips = document.getElementById('chips');
const q = document.getElementById('q');
const videoSel = document.getElementById('video');
const hideAds = document.getElementById('hideAds');
const onlyThumb = document.getElementById('onlyThumb');
const empty = document.getElementById('empty');
const activeTags = new Set();

const videos = [...new Set(DATA.map(d => d.video_name))];
for (const v of videos) {{
  const o = document.createElement('option'); o.value = v; o.textContent = v;
  videoSel.appendChild(o);
}}
const allTags = {{}};
for (const d of DATA) for (const t of d.tags) allTags[t] = (allTags[t] || 0) + 1;
Object.entries(allTags).sort((a, b) => b[1] - a[1]).slice(0, 40).forEach(([t, n]) => {{
  const el = document.createElement('div');
  el.className = 'chip'; el.textContent = `${{t}} ${{n}}`;
  el.onclick = () => {{
    activeTags.has(t) ? activeTags.delete(t) : activeTags.add(t);
    el.classList.toggle('on'); render();
  }};
  chips.appendChild(el);
}});

function match(d) {{
  if (hideAds.checked && d.is_ad) return false;
  if (onlyThumb.checked && !d.thumb) return false;
  if (videoSel.value && d.video_name !== videoSel.value) return false;
  for (const t of activeTags) if (!d.tags.includes(t)) return false;
  const kw = q.value.trim().toLowerCase();
  if (kw) {{
    const hay = (d.description + ' ' + d.tags.join(' ') + ' ' + d.video_name).toLowerCase();
    if (!hay.includes(kw)) return false;
  }}
  return true;
}}

function esc(s) {{
  return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function render() {{
  const rows = DATA.filter(match);
  document.getElementById('stats').textContent =
    `显示 ${{rows.length}} / ${{DATA.length}} 个切片 · ${{videos.length}} 个视频 · ` +
    `广告切片 ${{DATA.filter(d => d.is_ad).length}}`;
  empty.style.display = rows.length ? 'none' : 'block';
  grid.innerHTML = rows.map(d => `
    <article class="card ${{d.is_ad ? 'ad' : ''}}">
      <div class="thumb">
        ${{d.thumb ? `<img loading="lazy" src="${{esc(d.thumb)}}" alt="">`
                   : `<div class="none">无缩略图</div>`}}
        <span class="badge">${{d.time}}</span>
        ${{d.is_ad ? '<span class="badge ad">广告</span>' : ''}}
      </div>
      <div class="body">
        <div class="meta"><span>${{esc(d.video_name)}}</span><span>#${{d.idx}}</span></div>
        <div class="desc">${{esc(d.description || '(无描述)')}}</div>
        <div class="tags">${{d.tags.slice(0, 8).map(t => `<span class="tag">${{esc(t)}}</span>`).join('')}}</div>
        <a class="play" href="${{esc(d.play)}}" target="_blank" rel="noopener">跳到源视频 ${{d.time}}</a>
      </div>
    </article>`).join('');
}}

q.addEventListener('input', render);
videoSel.addEventListener('change', render);
hideAds.addEventListener('change', render);
onlyThumb.addEventListener('change', render);
render();
</script>
</body>
</html>
"""


def build_gallery(
    db: Database,
    cfg: Config,
    out_path: Optional[str] = None,
    title: str = "素材库",
) -> str:
    """生成静态 HTML 素材页, 返回文件路径。"""
    out_path = out_path or os.path.join(cfg.output.dir, "gallery.html")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    base = os.path.dirname(os.path.abspath(out_path))

    payload = []
    for row in _load_rows(db):
        thumb = row.get("thumbnail_path") or ""
        if thumb and os.path.exists(thumb):
            rel = os.path.relpath(thumb, base)
            thumb = rel.replace(os.sep, "/")
        else:
            thumb = ""
        payload.append(
            {
                "id": int(row["id"]),
                "idx": int(row["idx"]),
                "video_name": row["video_name"],
                "time": f'{_fmt_time(float(row["start"]))}-{_fmt_time(float(row["end"]))}',
                "duration": round(float(row["duration"]), 2),
                "description": (row.get("description") or "").replace("\n", " / "),
                "tags": row["tags"],
                "thumb": thumb,
                "is_ad": bool(row["is_ad"]),
                "play": _file_url(row["video_path"], float(row["start"])),
            }
        )

    data = json.dumps(payload, ensure_ascii=False)
    document = _HTML.format(title=html.escape(title), data=data)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(document)
    return out_path
