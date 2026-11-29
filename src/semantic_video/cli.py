"""命令行入口。"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import shutil
import sys
import tempfile
from typing import Callable, Optional

from . import __version__
from . import db as dbmod
from . import output
from . import search as searchmod
from .config import Config

log = logging.getLogger("semantic_video")

_VIDEO_EXTS = ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.webm", "*.m4v", "*.ts", "*.flv")
_COMMANDS = {
    "analyze", "detect", "list", "scenes", "tags", "export", "extract", "delete",
    "search", "reindex-search", "scan-ads", "events", "label",
    "thumbs", "gallery", "caption",
}


def _expand(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for ext in _VIDEO_EXTS:
                out.extend(glob.glob(os.path.join(p, "**", ext), recursive=True))
        else:
            out.append(p)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="semantic-video",
        description="视频场景检测、切片与语义化: 结果存入数据库, 供自媒体素材检索(不移动源视频)。",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="YAML 配置文件路径")
    p.add_argument("-o", "--output", help="输出目录(覆盖 config 中的 output.dir)")
    p.add_argument("--extract", action="store_true", help="analyze 时用 ffmpeg 实际切出片段")
    p.add_argument("-j", "--jobs", type=int, default=None, help="并发数(预留)")
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    p.add_argument("--tag", help="按标签过滤(配合 list / scenes / export / search)")
    p.add_argument("--format", choices=["csv", "json"], default="csv", help="export 输出格式")
    p.add_argument("--out", help="export 输出文件路径")
    # 结构化筛选(search / scenes / export 通用)
    p.add_argument("--shot-type", help="按运镜分类过滤: static/smooth/dynamic")
    p.add_argument("--content", help="按内容分类过滤: talking_head/title_card/text_overlay/b_roll")
    p.add_argument("--min-duration", type=float, help="最短时长(秒)")
    p.add_argument("--max-duration", type=float, help="最长时长(秒)")
    p.add_argument("--limit", type=int, help="search 返回条数上限")
    # 广告事件(Release 2)
    p.add_argument("--exclude-ads", action="store_true", help="排除落在广告事件内的切片")
    p.add_argument("--status", help="events/label: 事件状态 detected/needs_review/confirmed/rejected")
    p.add_argument("--note", help="label: 备注")
    p.add_argument("--dry-run", action="store_true", help="scan-ads: 只输出候选, 不写库")
    p.add_argument("--no-vlm", action="store_true", help="scan-ads: 跳过 VLM 复核")
    p.add_argument("--max-keyframes", type=int, help="scan-ads: 单视频最多处理的关键帧数")
    p.add_argument("--force", action="store_true", help="thumbs: 重新生成已有缩略图")
    p.add_argument("-y", "--yes", action="store_true", help="delete: 跳过确认直接删除")
    p.add_argument("--no-caption", action="store_true", help="analyze: 跳过语义描述(快几十倍, 只建 CV 标签)")

    p.add_argument(
        "command",
        nargs="?",
        default="analyze",
        help=(
            "analyze(默认)/detect/list/scenes/tags/export/extract/delete/"
            "search/reindex-search/scan-ads/events/label/thumbs/gallery/caption"
        ),
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help=(
            "analyze/detect: 视频文件或目录; delete: 视频 id / 文件路径 / 目录(递归匹配已入库记录); "
            "scenes/export/extract: 视频 id 或路径"
        ),
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.from_file(args.config)
    if args.output:
        cfg.output.dir = args.output
    if args.extract:
        cfg.output.extract = True
    if args.jobs:
        cfg.jobs = args.jobs

    command = args.command
    if command not in _COMMANDS:
        # 不带子命令的裸视频路径 -> 视为 analyze
        args.inputs = [command, *args.inputs]
        command = "analyze"

    handler: Callable[[argparse.Namespace, Config], int] = {
        "analyze": _cmd_analyze,
        "detect": _cmd_detect,
        "list": _cmd_list,
        "scenes": _cmd_scenes,
        "tags": _cmd_tags,
        "export": _cmd_export,
        "extract": _cmd_extract,
        "delete": _cmd_delete,
        "search": _cmd_search,
        "reindex-search": _cmd_reindex_search,
        "scan-ads": _cmd_scan_ads,
        "events": _cmd_events,
        "label": _cmd_label,
        "thumbs": _cmd_thumbs,
        "gallery": _cmd_gallery,
        "caption": _cmd_caption,
    }[command]
    return handler(args, cfg)


def _require_inputs(args: argparse.Namespace, usage: str) -> Optional[str]:
    if not args.inputs:
        print(f"缺少参数, 用法: {usage}", file=sys.stderr)
        return None
    return args.inputs[0]


# ---- 处理 ----
def _cmd_analyze(args: argparse.Namespace, cfg: Config) -> int:
    from .pipeline import process_video

    if args.no_caption:
        cfg.caption.enabled = False
        log.info("已跳过语义描述(--no-caption), 只做 CV 标签; 之后可用 caption 命令补齐")
    inputs = _expand(args.inputs)
    if not inputs:
        print("未找到输入视频, 用法: semantic-video analyze <视频文件或目录>", file=sys.stderr)
        return 1
    failed = 0
    for p in inputs:
        try:
            process_video(p, cfg)
        except FileNotFoundError as exc:
            # 路径被 shell/剪贴板改写(& 空格 括号 全角标点)时最常见
            log.error("%s", exc)
            failed += 1
        except RuntimeError as exc:
            log.error("%s", exc)
            failed += 1
    return 1 if failed else 0


def _cmd_detect(args: argparse.Namespace, cfg: Config) -> int:
    from . import detection, subshot
    import cv2

    inputs = _expand(args.inputs)
    if not inputs:
        print("未找到输入视频, 用法: semantic-video detect <视频文件或目录>", file=sys.stderr)
        return 1
    for p in inputs:
        scenes = detection.detect_scenes(p, cfg.detection)
        if cfg.subshot.enabled:
            cap = cv2.VideoCapture(p)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0
            scenes = subshot.split_subshots(cap, scenes, fps, cfg.sampling, cfg.subshot)
            cap.release()
        print(f"{p}: {len(scenes)} 个场景")
        for sc in scenes:
            print(f"  #{sc.index:03d}  {sc.start:9.2f}s -> {sc.end:9.2f}s  ({sc.duration:6.2f}s)")
        print(_scene_stats(scenes))
    return 0


def _scene_stats(scenes) -> str:
    """场景时长统计 + 分布直方图, 便于一眼判断欠切/过切。"""
    if not scenes:
        return "  (无场景)"
    import statistics

    durs = [sc.duration for sc in scenes]
    lines = [
        "  时长统计: min={:.1f}s  max={:.1f}s  平均={:.1f}s  中位={:.1f}s".format(
            min(durs), max(durs), statistics.mean(durs), statistics.median(durs)
        )
    ]
    bounds = [
        ("<1s", 0.0, 1.0),
        ("1-3s", 1.0, 3.0),
        ("3-8s", 3.0, 8.0),
        ("8-30s", 8.0, 30.0),
        ("30-120s", 30.0, 120.0),
        (">120s", 120.0, None),
    ]
    rows = []
    for label, lo, hi in bounds:
        cnt = sum(1 for d in durs if d >= lo and (hi is None or d < hi))
        rows.append((label, cnt))
    maxc = max((c for _, c in rows), default=0) or 1
    lines.append("  时长分布:")
    for label, cnt in rows:
        bar = "#" * int(round(cnt / maxc * 40)) if cnt else "-"
        lines.append(f"    {label:>7}  {cnt:3d}  {bar}")
    return "\n".join(lines)


# ---- 查询 ----
def _cmd_list(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        vids = db.list_videos(tag=args.tag)
    if not vids:
        print("数据库暂无视频, 先用 semantic-video analyze <视频> 入库")
        return 0
    print(f"{'id':>4}  {'场景数':>4}  {'时长':>8}  {'分辨率':>10}  {'音频':>4}  名称")
    for v in vids:
        audio = "有" if v["has_audio"] else "无"
        res = f"{v['width']}x{v['height']}"
        print(
            f"{v['id']:>4}  {v['scene_count']:>4}  {v['duration']:>8.2f}  {res:>10}  "
            f"{audio:>4}  {v['name']}"
        )
    return 0


def _cmd_scenes(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-video scenes <视频 id 或路径> [--tag 标签]")
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        vid = db.resolve_video(ref)
        if vid is None:
            print(f"未找到视频: {ref}", file=sys.stderr)
            return 1
        scenes = _scenes_for_video(db, vid, args)
        scenes = _drop_ads(db, scenes, args.exclude_ads)
    print(f"共 {len(scenes)} 个场景")
    for s in scenes:
        print(_format_scene_line(s, show_video=False))
        if s.get("description"):
            print(f"      {_one_line(s['description'])}")
    return 0


def _filter_kwargs(args: argparse.Namespace) -> dict:
    """把命令行筛选参数收敛成 db.search_scenes 的关键字。"""
    return {
        "tag": args.tag,
        "shot_type": args.shot_type,
        "content": args.content,
        "min_duration": args.min_duration,
        "max_duration": args.max_duration,
    }


def _has_extra_filters(args: argparse.Namespace) -> bool:
    return any(
        (
            args.shot_type,
            args.content,
            args.min_duration is not None,
            args.max_duration is not None,
        )
    )


def _scenes_for_video(db: "dbmod.Database", vid: int, args: argparse.Namespace) -> list[dict]:
    if _has_extra_filters(args):
        return db.search_scenes(video_id=vid, limit=1_000_000, **_filter_kwargs(args))
    return db.list_scenes(vid, tag=args.tag)


def _format_scene_line(s: dict, show_video: bool = True) -> str:
    marks = []
    if s.get("user_tags"):
        marks.append("人工")
    src = s.get("description_source")
    if src:
        marks.append(str(src))
    mark = f" [{'/'.join(marks)}]" if marks else ""
    if show_video:
        # 检索结果跨视频, 需要 scene_id(后续 label 用) + 视频名 + 该视频内序号
        head = f"id{s['id']:>4}  {s.get('video_name') or '?':<28} #{s['idx']:03d}"
    else:
        head = f"#{s['idx']:03d}"
    return (
        f"  {head}  {s['start']:8.2f}s -> {s['end']:8.2f}s  ({s['duration']:6.2f}s)"
        f"  [{s.get('content') or '-':>12}]  {','.join(s.get('tags') or [])}{mark}"
    )


def _one_line(text: str) -> str:
    """描述是多行结构化文本, 列表展示时压成单行。"""
    return " / ".join(part.strip() for part in (text or "").splitlines() if part.strip())


def _cmd_tags(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        tags = db.list_tags()
    if not tags:
        print("暂无标签")
        return 0
    current = None
    for t in tags:
        if t["category"] != current:
            current = t["category"]
            print(f"\n[{current}]")
        print(f"  {t['name']:<8} (使用 {t['cnt']} 次)")
    return 0


def _cmd_export(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-video export <视频 id 或路径> [--format csv|json] [--out 路径]")
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        vid = db.resolve_video(ref)
        if vid is None:
            print(f"未找到视频: {ref}", file=sys.stderr)
            return 1
        video = db.get_video(vid)
        scenes = _scenes_for_video(db, vid, args)
        scenes = _drop_ads(db, scenes, args.exclude_ads)

    fmt = args.format
    ext = "json" if fmt == "json" else "csv"
    if args.out:
        out_path = args.out
    else:
        out_path = os.path.join(output.output_dir(cfg, video["name"]), f"scenes.{ext}")
    output.export_rows(scenes, out_path, fmt)
    print(f"已导出 {len(scenes)} 个场景到 {out_path}")
    return 0


# ---- 检索 ----
def _cmd_search(args: argparse.Namespace, cfg: Config) -> int:
    query = " ".join(args.inputs).strip()
    if not query and not (args.tag or _has_extra_filters(args)):
        print(
            "用法: semantic-video search <关键词...> [--tag 标签] [--limit N] "
            "[--format csv|json --out 路径]",
            file=sys.stderr,
        )
        return 1
    limit = int(args.limit or cfg.search.default_limit)
    limit = max(1, min(limit, int(cfg.search.max_limit)))
    synonyms = searchmod.build_synonyms(cfg.search.synonyms)

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        # 排除广告时多取一些, 过滤后再截断, 避免结果条数明显变少
        fetch = limit * 4 if args.exclude_ads else limit
        rows = db.search_scenes(
            query, synonyms=synonyms, limit=fetch, **_filter_kwargs(args)
        )
        rows = _drop_ads(db, rows, args.exclude_ads)[:limit]
        if args.out:
            output.export_rows(rows, args.out, args.format)

    if not rows:
        print(f"没有匹配的切片: {query or '(仅筛选条件)'}")
    else:
        print(f"命中 {len(rows)} 个切片")
        for s in rows:
            print(_format_scene_line(s))
            if s.get("description"):
                print(f"        {_one_line(s['description'])}")
    if args.out:
        print(f"已导出到 {args.out}")
    return 0


def _cmd_reindex_search(args: argparse.Namespace, cfg: Config) -> int:
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        count = db.reindex_search()
        if not db.fts_enabled:
            print("警告: 当前 SQLite 未启用 FTS5, 检索将降级为 LIKE", file=sys.stderr)
    print(f"已重建 {count} 个切片的检索索引")
    return 0


# ---- 广告事件 ----
def _drop_ads(db: "dbmod.Database", rows: list[dict], exclude: bool) -> list[dict]:
    if not exclude or not rows:
        return rows
    from .events import ad_scene_ids

    blocked = ad_scene_ids(db)
    return [r for r in rows if int(r.get("id") or 0) not in blocked]


def _remove_images(directory: str) -> None:
    """只删本次扫描产生的 .jpg, 再删空目录(不做递归强删)。"""
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        if name.endswith(".jpg"):
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass
    try:
        os.rmdir(directory)
    except OSError:
        pass


def _cmd_scan_ads(args: argparse.Namespace, cfg: Config) -> int:
    from . import ads as adsmod
    from . import caption as captionmod
    from . import events as eventsmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        vids: list[int] = []
        if args.inputs:
            for ref in args.inputs:
                vid = db.resolve_video(ref)
                if vid is None:
                    print(f"未找到视频(先 analyze 入库): {ref}", file=sys.stderr)
                else:
                    vids.append(vid)
        else:
            vids = [int(v["id"]) for v in db.list_videos()]
        if not vids:
            print("没有可扫描的视频, 用法: semantic-video scan-ads [视频 id 或路径]", file=sys.stderr)
            return 1

        ffmpeg, ffprobe = adsmod.find_ffmpeg(cfg.output.ffmpeg)
        model_pack = None
        if not args.no_vlm and cfg.ads.vlm_review and cfg.caption.enabled:
            model_pack = captionmod.load_model(cfg.caption)
        ads_root = os.path.join(cfg.output.dir, "ads")
        os.makedirs(ads_root, exist_ok=True)
        total = 0
        for vid in vids:
            video = db.get_video(vid)
            if video is None:
                continue
            scenes = db.list_scenes(vid)
            cuts = [s["start"] for s in scenes]
            if scenes:
                cuts.append(scenes[-1]["end"])
            captions = [(s["start"], s["description"]) for s in scenes if s.get("description")]
            # 关键帧是临时产物(一部片可能上千张), 放系统临时目录, 扫完就删
            work = tempfile.mkdtemp(prefix=f"sv_ads_{vid}_")
            result = adsmod.scan_video(
                video["path"], cfg.ads, ocr_cfg=cfg.ocr, cuts=cuts, captions=captions,
                work_dir=work, ffmpeg=ffmpeg, ffprobe=ffprobe,
                limit=args.max_keyframes or 0,
            )
            _remove_images(work)

            if args.dry_run:
                payload = {
                    "video": video["name"],
                    **result.summary(),
                    "candidates": [
                        {
                            "start": c.start, "end": c.end, "confidence": c.confidence,
                            "subtype": c.subtype, "score": c.score,
                            "keywords": c.keywords[:12],
                        }
                        for c in result.candidates
                    ],
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2))
                continue

            if result.candidates and model_pack:
                review_dir = os.path.join(ads_root, f"review_{vid}")
                adsmod.review_candidates(
                    video["path"], result.candidates, model_pack, cfg.caption, cfg.ads,
                    review_dir, ffmpeg=ffmpeg,
                )
            ids = eventsmod.save_candidates(
                db, vid, result.candidates,
                min_clip_overlap=cfg.ads.min_clip_overlap,
                model=cfg.caption.model if model_pack else "",
            )
            total += len(ids)
            print(
                f"{video['name']}: 关键帧 {result.frames}, 命中帧 {result.hits}, "
                f"候选 {len(result.candidates)}, 新增事件 {len(ids)}, 耗时 {result.seconds:.1f}s"
            )
        if not args.dry_run:
            print(f"共扫描 {len(vids)} 个视频, 新增 {total} 个广告事件")
    return 0


def _cmd_events(args: argparse.Namespace, cfg: Config) -> int:
    from . import events as eventsmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        video_id = None
        if args.inputs:
            video_id = db.resolve_video(args.inputs[0])
            if video_id is None:
                print(f"未找到视频: {args.inputs[0]}", file=sys.stderr)
                return 1
        rows = eventsmod.list_events(db, video_id=video_id, status=args.status)
    if not rows:
        print("暂无广告事件, 先跑 semantic-video scan-ads")
        return 0
    print(f"共 {len(rows)} 个事件")
    for e in rows:
        src = "*" if e.get("status_source") == "user" else " "
        print(
            f"  {src}id{e['id']:>4}  {e['start']:8.2f}s -> {e['end']:8.2f}s  "
            f"[{e['status'] or '-':>12}]  conf={e.get('confidence') or 0:.2f}  "
            f"clips={e['clip_count']}  {e.get('subtype') or '-':<9} {e.get('video_name') or ''}"
        )
        if e.get("keywords"):
            print(f"        线索: {e['keywords']}")
        if e.get("note"):
            print(f"        备注: {e['note']}")
    return 0


def _cmd_caption(args: argparse.Namespace, cfg: Config) -> int:
    """给缺描述的切片增量补语义(可中断续跑: 每条写完就入库)。"""
    import cv2

    from . import caption as captionmod
    from .models import Scene
    from .pipeline import _fmt_duration

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        video_id = None
        if args.inputs:
            video_id = db.resolve_video(args.inputs[0])
            if video_id is None:
                print(f"未找到视频: {args.inputs[0]}", file=sys.stderr)
                return 1
        rows = db.scenes_without_description(video_id, limit=args.limit or 0)
        if not rows:
            print("没有需要补描述的切片")
            return 0
        log.info("待补描述: %d 个切片", len(rows))
        model_pack = captionmod.load_model(cfg.caption)
        if model_pack is None:
            print("语义模型不可用, 先用 analyze 确认 mlx-vlm 可加载", file=sys.stderr)
            return 1

        started = time.time()
        done = skipped = 0
        cap = None
        current: Optional[int] = None
        try:
            for n, row in enumerate(rows, 1):
                if row["video_id"] != current:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(row["video_path"])
                    current = int(row["video_id"])
                    if not cap.isOpened():
                        log.error("打不开视频(本视频的切片全部跳过): %s", row["video_path"])
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                scene = Scene(index=int(row["idx"]), start=float(row["start"]), end=float(row["end"]))
                res = captionmod.scene_description(cap, scene, fps, model_pack, cfg.caption)
                if not res.description:
                    skipped += 1
                else:
                    db.update_scene_description(
                        int(row["id"]), res.description, source="vlm", model=cfg.caption.model
                    )
                    extra = list(res.mood)
                    if res.shot_scale:
                        extra.append(res.shot_scale)
                    if res.content:
                        extra.append(res.content)
                    if extra:
                        db._add_scene_tags(int(row["id"]), extra, source="vlm")
                    done += 1
                if n % 10 == 0 or n == len(rows):
                    db.commit()
                    elapsed = time.time() - started
                    eta = elapsed / n * (len(rows) - n)
                    log.info(
                        "补描述 %d/%d (%.0f%%) 已用 %s, 预计还需 %s",
                        n, len(rows), 100.0 * n / len(rows),
                        _fmt_duration(elapsed), _fmt_duration(eta),
                    )
        except KeyboardInterrupt:
            log.warning("已中断; 已完成的描述都已入库, 再次运行会从中断处继续")
        finally:
            if cap is not None:
                cap.release()
            db.commit()
    print(f"补描述完成: 新增 {done} 个, 跳过 {skipped} 个")
    return 0


def _cmd_thumbs(args: argparse.Namespace, cfg: Config) -> int:
    from . import gallery as gallerymod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        video_id = None
        if args.inputs:
            video_id = db.resolve_video(args.inputs[0])
            if video_id is None:
                print(f"未找到视频: {args.inputs[0]}", file=sys.stderr)
                return 1
        made = gallerymod.generate_thumbnails(db, cfg, video_id=video_id, force=args.force)
    print(f"已生成 {made} 张缩略图 -> {gallerymod.thumb_dir(cfg)}")
    return 0


def _cmd_gallery(args: argparse.Namespace, cfg: Config) -> int:
    from . import gallery as gallerymod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        path = gallerymod.build_gallery(db, cfg, out_path=args.out)
    print(f"素材页已生成: {path}")
    return 0


def _cmd_label(args: argparse.Namespace, cfg: Config) -> int:
    from . import events as eventsmod

    if len(args.inputs) < 2:
        print(
            "用法: semantic-video label <事件 id> <detected|needs_review|confirmed|rejected> "
            "[--note 说明]",
            file=sys.stderr,
        )
        return 1
    try:
        event_id = int(args.inputs[0])
    except ValueError:
        print(f"事件 id 必须是整数: {args.inputs[0]}", file=sys.stderr)
        return 1
    status = args.inputs[1]
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        event = eventsmod.set_status(db, event_id, status, args.note or "")
    if event is None:
        print(f"未找到事件: {event_id}", file=sys.stderr)
        return 1
    print(f"事件 {event_id} -> {event['status']}(人工判定, 重跑扫描不会覆盖)")
    return 0


def _cmd_delete(args: argparse.Namespace, cfg: Config) -> int:
    """删除已入库影片的记录与产物; 支持 id / 路径 / 文件名 / 目录(递归匹配)。"""
    if not args.inputs:
        print(
            "缺少参数, 用法: semantic-video delete <视频 id | 文件路径 | 目录> [--dry-run] [--yes]",
            file=sys.stderr,
        )
        return 1

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        all_videos = db.list_videos()
        by_id = {int(v["id"]): v for v in all_videos}   # 带 scene_count, 统一形状
        targets: dict[int, dict] = {}
        for ref in args.inputs:
            matched = 0
            vid = db.resolve_video(ref)
            if vid is not None and vid in by_id:
                targets[vid] = by_id[vid]
                matched += 1
            # 目录 / 路径前缀: 即使目录已被拔掉, 也能按记录里的路径匹配
            root = os.path.abspath(ref).rstrip(os.sep) or os.sep
            prefix = root + os.sep if root != os.sep else os.sep
            for video in all_videos:
                path = os.path.abspath(video["path"])
                if (path == root or path.startswith(prefix)) and video["id"] not in targets:
                    targets[video["id"]] = video
                    matched += 1
            if not matched:
                print(f"未找到匹配的视频: {ref}", file=sys.stderr)

        if not targets:
            print("没有可删除的记录", file=sys.stderr)
            return 1

        rows = sorted(targets.values(), key=lambda v: v["id"])
        total_scenes = sum(int(v["scene_count"] or 0) for v in rows)
        print(f"将删除 {len(rows)} 个已入库视频的记录(共 {total_scenes} 个切片):")
        for video in rows:
            print(f"  id{video['id']:>3}  {video['scene_count']:>4} 切片  {video['name']}")

        if args.dry_run:
            print("--dry-run: 未做任何删除")
            return 0

        if not args.yes:
            if not sys.stdin.isatty():
                print(
                    "检测到非交互环境; 确认无误请加 --yes 重跑(不会删除源视频文件)",
                    file=sys.stderr,
                )
                return 1
            answer = input("确认删除以上记录? 源视频文件不会被删除 [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("已取消")
                return 0

        files = 0
        removed = 0
        for video in rows:
            result = db.delete_video(int(video["id"]))
            if result is None:
                continue
            removed += 1
            files += int(result.get("deleted_files") or 0)

    extra = f", 清理 {files} 个产物文件(缩略图/切片)" if files else ""
    print(f"已删除 {removed} 个视频记录{extra}(源视频文件未动)")
    return 0


def _cmd_extract(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-video extract <视频 id 或路径>")
    if ref is None:
        return 1
    ffmpeg = shutil.which(cfg.output.ffmpeg)
    if not ffmpeg:
        print("未找到 ffmpeg", file=sys.stderr)
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        vid = db.resolve_video(ref)
        if vid is None:
            print(f"未找到视频: {ref}", file=sys.stderr)
            return 1
        video = db.get_video(vid)
        scenes = db.list_scenes(vid)
        out_dir = output.output_dir(cfg, video["name"])
        ext = cfg.output.extract_format.lstrip(".")
        for s in scenes:
            dst = os.path.join(out_dir, f"{cfg.output.extract_prefix}_{s['idx']:03d}.{ext}")
            output.cut_clip(video["path"], s["start"], s["duration"], dst, ffmpeg)
            db.set_clip_path(s["id"], dst)
            print(f"已切出 {dst}")
    return 0
