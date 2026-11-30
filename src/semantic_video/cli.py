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
import time
from typing import Callable, Optional

from . import __version__
from . import db as dbmod
from . import media
from . import output
from . import search as searchmod
from .config import Config
from .models import KIND_AUDIO, KIND_IMAGE, KIND_LABELS, KIND_VIDEO, MediaUnit

log = logging.getLogger("semantic_video")

_COMMANDS = {
    "analyze", "detect", "list", "units", "scenes", "tags", "export", "extract",
    "delete", "search", "reindex-search", "scan-ads", "events", "label",
    "thumbs", "gallery", "caption", "audio-tag",
}
_KIND_CHOICES = (KIND_VIDEO, KIND_AUDIO, KIND_IMAGE)


def _expand(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for ext in media.ALL_EXTS:
                out.extend(glob.glob(os.path.join(p, "**", f"*{ext}"), recursive=True))
        else:
            out.append(p)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="semantic-video",
        description=(
            "媒体资产语义化: 视频切片、音频切段、图片解析, 统一标签与检索"
            "(源文件保持原位, 不移动/复制)。"
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="YAML 配置文件路径")
    p.add_argument("-o", "--output", help="输出目录(覆盖 config 中的 output.dir)")
    p.add_argument("--extract", action="store_true", help="analyze 时用 ffmpeg 实际切出片段")
    p.add_argument("-j", "--jobs", type=int, default=None, help="并发数(预留)")
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    p.add_argument("--tag", help="按标签过滤(配合 list / units / export / search)")
    p.add_argument("--kind", choices=_KIND_CHOICES, help="按媒体类型过滤: video/audio/image")
    p.add_argument("--format", choices=["csv", "json"], default="csv", help="export 输出格式")
    p.add_argument("--out", help="export 输出文件路径")
    # 结构化筛选(units / search / export 通用)
    p.add_argument("--shot-type", help="按运镜分类过滤: static/smooth/dynamic")
    p.add_argument("--content", help="按内容分类过滤: talking_head/title_card/text_overlay/b_roll")
    p.add_argument("--min-duration", type=float, help="最短时长(秒)")
    p.add_argument("--max-duration", type=float, help="最长时长(秒)")
    p.add_argument("--limit", type=int, help="search 返回条数上限")
    # 广告事件(Release 2)
    p.add_argument("--exclude-ads", action="store_true", help="排除落在广告事件内的单元")
    p.add_argument("--status", help="events/label: 事件状态 detected/needs_review/confirmed/rejected")
    p.add_argument("--note", help="label: 备注")
    p.add_argument("--dry-run", action="store_true", help="scan-ads: 只输出候选, 不写库")
    p.add_argument("--no-vlm", action="store_true", help="scan-ads: 跳过 VLM 复核")
    p.add_argument("--max-keyframes", type=int, help="scan-ads: 单资产最多处理的关键帧数")
    p.add_argument("--force", action="store_true", help="thumbs: 重新生成已有缩略图")
    p.add_argument("-y", "--yes", action="store_true", help="delete: 跳过确认直接删除")
    p.add_argument("--no-caption", action="store_true", help="analyze: 跳过语义描述(快几十倍)")
    p.add_argument(
        "--no-clap",
        action="store_true",
        help="analyze: 跳过 CLAP 音频标签(不加载模型/不下载权重, 只做 DSP 特征)",
    )
    p.add_argument(
        "--audio-text", help="search: 用自然语言找音频(CLAP 向量检索, 需装 audio 依赖)"
    )

    p.add_argument(
        "command",
        nargs="?",
        default="analyze",
        help=(
            "analyze(默认)/detect/list/units/scenes/audio-tag/tags/export/extract/"
            "delete/search/reindex-search/scan-ads/events/label/thumbs/gallery/caption"
        ),
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help=(
            "analyze/detect: 媒体文件或目录; delete: 资产 id / 文件路径 / 目录; "
            "units/export/extract: 资产 id 或路径"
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
        # 不带子命令的裸媒体路径 -> 视为 analyze
        args.inputs = [command, *args.inputs]
        command = "analyze"

    handler: Callable[[argparse.Namespace, Config], int] = {
        "analyze": _cmd_analyze,
        "detect": _cmd_detect,
        "list": _cmd_list,
        "units": _cmd_units,
        "scenes": _cmd_units,          # 旧命令名, 保留为别名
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
        "audio-tag": _cmd_audio_tag,
    }[command]
    return handler(args, cfg)


def _require_inputs(args: argparse.Namespace, usage: str) -> Optional[str]:
    if not args.inputs:
        print(f"缺少参数, 用法: {usage}", file=sys.stderr)
        return None
    return args.inputs[0]


# ---- 处理 ----
def _cmd_analyze(args: argparse.Namespace, cfg: Config) -> int:
    from . import caption as captionmod
    from . import clap as clapmod
    from .pipeline import process_asset

    if args.no_caption:
        cfg.caption.enabled = False
        log.info("已跳过语义描述(--no-caption), 只做 CV 标签; 之后可用 caption 命令补齐")
    if args.no_clap:
        cfg.audio.clap.enabled = False
        log.info("已跳过 CLAP 音频标签(--no-clap), 只做 DSP 特征; 之后可用 audio-tag 补齐")
    inputs = _expand(args.inputs)
    if not inputs:
        print(
            "未找到输入媒体, 用法: semantic-video analyze <视频/音频/图片 或目录>",
            file=sys.stderr,
        )
        return 1
    # 模型只加载一次(目录里几百张图也不会重复加载);
    # 只按实际出现的媒体类型加载, 避免纯视频目录白白 import torch / 加载 CLAP
    kinds = {media.kind_for(p) for p in inputs}
    caption_model = (
        captionmod.load_model(cfg.caption)
        if cfg.caption.enabled and kinds & {KIND_VIDEO, KIND_IMAGE}
        else None
    )
    clap_model = (
        clapmod.load_model(cfg.audio.clap)
        if cfg.audio.clap.enabled and KIND_AUDIO in kinds
        else None
    )
    total = len(inputs)
    failed: list[tuple[str, str]] = []
    for n, p in enumerate(inputs, 1):
        if total > 1:
            # 批量时先打一行进度, 日志被重定向到文件后也能看出跑到哪了
            log.info("===== [%d/%d] %s =====", n, total, os.path.basename(p))
        try:
            process_asset(p, cfg, caption_model, clap_model)
        except FileNotFoundError as exc:
            # 路径被 shell/剪贴板改写(& 空格 括号 全角标点)时最常见
            log.error("%s", exc)
            failed.append((p, str(exc)))
        except Exception as exc:  # noqa: BLE001 - 单个文件出错不该毁掉整批(几小时的活)
            log.exception("处理失败(跳过): %s", p)
            failed.append((p, str(exc)))
    if failed:
        log.warning("完成 %d/%d, 失败 %d 个:", total - len(failed), total, len(failed))
        for p, msg in failed:
            log.warning("  %s -> %s", p, msg)
    return 1 if failed else 0


def _cmd_detect(args: argparse.Namespace, cfg: Config) -> int:
    from . import detection, subshot
    import cv2

    inputs = _expand(args.inputs)
    if not inputs:
        print("未找到输入视频, 用法: semantic-video detect <视频文件或目录>", file=sys.stderr)
        return 1
    for p in inputs:
        kind = media.kind_for(p)
        if kind != KIND_VIDEO:
            log.warning("跳过非视频资产(%s): %s", kind or "unknown", p)
            continue
        scenes = detection.detect_scenes(p, cfg.detection)
        if cfg.subshot.enabled:
            cap = cv2.VideoCapture(p)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0
            scenes = subshot.split_subshots(cap, scenes, fps, cfg.sampling, cfg.subshot)
            cap.release()
        print(f"{p}: {len(scenes)} 个场景")
        for sc in scenes:
            print(
                f"  #{sc.index:03d}  {sc.start_time or 0:9.2f}s -> "
                f"{sc.end_time or 0:9.2f}s  ({(sc.duration or 0):6.2f}s)"
            )
        print(_scene_stats(scenes))
    return 0


def _scene_stats(scenes) -> str:
    """场景时长统计 + 分布直方图, 便于一眼判断欠切/过切。"""
    if not scenes:
        return "  (无场景)"
    import statistics

    durs = [sc.duration or 0.0 for sc in scenes]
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
        assets = db.list_assets(tag=args.tag, kind=args.kind)
    if not assets:
        print("数据库暂无资产, 先用 semantic-video analyze <文件或目录> 入库")
        return 0
    print(f"{'id':>4}  {'类型':>4}  {'单元数':>5}  {'时长':>8}  {'规格':>11}  名称")
    for a in assets:
        dur = f"{a['duration']:.2f}" if a["duration"] is not None else "-"
        if a["kind"] == KIND_AUDIO:
            spec = f"{a['sample_rate'] or '?'}Hz/{a['channels'] or '?'}ch"
        else:
            spec = f"{a['width']}x{a['height']}"
        print(
            f"{a['id']:>4}  {KIND_LABELS.get(a['kind'], a['kind']):>4}  "
            f"{a['unit_count']:>5}  {dur:>8}  {spec:>11}  {a['name']}"
        )
    return 0


def _cmd_units(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-video units <资产 id 或路径> [--tag 标签]")
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        units = _units_for_asset(db, asset_id, args)
        units = _drop_ads(db, units, args.exclude_ads)
    print(f"{asset['name']}({KIND_LABELS.get(asset['kind'], asset['kind'])})共 {len(units)} 个单元")
    for u in units:
        print(_format_unit_line(u, show_asset=False))
        if u.get("description"):
            print(f"      {_one_line(u['description'])}")
        if u.get("ocr_text"):
            print(f"      OCR: {_one_line(u['ocr_text'])}")
    return 0


def _filter_kwargs(args: argparse.Namespace) -> dict:
    """把命令行筛选参数收敛成 db.search_units 的关键字。"""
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


def _units_for_asset(db: "dbmod.Database", asset_id: int, args: argparse.Namespace) -> list[dict]:
    if args.kind:
        # 单元属于哪类媒体由所在资产决定, 所以要显式比对, 不能让 --kind 静默失效
        asset = db.get_asset(asset_id)
        actual = asset["kind"] if asset else None
        if actual != args.kind:
            print(
                f"资产 {asset_id} 的类型是 {actual or '未知'}, 不是 {args.kind}, 无匹配单元",
                file=sys.stderr,
            )
            return []
    if _has_extra_filters(args):
        return db.search_units(asset_id=asset_id, limit=1_000_000, **_filter_kwargs(args))
    return db.list_units(asset_id, tag=args.tag)


def _format_unit_line(s: dict, show_asset: bool = True) -> str:
    marks = []
    if s.get("user_tags"):
        marks.append("人工")
    src = s.get("description_source")
    if src:
        marks.append(str(src))
    mark = f" [{'/'.join(marks)}]" if marks else ""
    start, end = s.get("start_time"), s.get("end_time")
    span = "        —        " if start is None or end is None else f"{start:8.2f}s -> {end:8.2f}s"
    dur = f"{s['duration']:6.2f}s" if s.get("duration") is not None else "     —"
    if show_asset:
        # 检索结果跨资产, 需要 unit_id(后续 label 用) + 资产名 + 该资产内序号
        kind = KIND_LABELS.get(s.get("kind") or "", "")
        head = f"id{s['id']:>4}  {kind}  {(s.get('asset_name') or '?'):<24} #{s['idx']:03d}"
    else:
        head = f"#{s['idx']:03d}"
    return (
        f"  {head}  {span}  ({dur})  "
        f"[{s.get('content') or '-':>12}]  {','.join(s.get('tags') or [])}{mark}"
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
    ref = _require_inputs(
        args, "semantic-video export <资产 id 或路径> [--format csv|json] [--out 路径]"
    )
    if ref is None:
        return 1
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        units = _units_for_asset(db, asset_id, args)
        units = _drop_ads(db, units, args.exclude_ads)

    fmt = args.format
    ext = "json" if fmt == "json" else "csv"
    if args.out:
        out_path = args.out
    else:
        out_path = os.path.join(output.output_dir(cfg, asset["name"]), f"units.{ext}")
    output.export_rows(units, out_path, fmt)
    print(f"已导出 {len(units)} 个单元到 {out_path}")
    return 0


# ---- 检索 ----
def _cmd_search(args: argparse.Namespace, cfg: Config) -> int:
    query = " ".join(args.inputs).strip()
    if not query and not args.audio_text and not (args.tag or args.kind or _has_extra_filters(args)):
        print(
            "用法: semantic-video search <关键词...> [--tag 标签] [--kind audio] "
            "[--audio-text 描述] [--limit N]",
            file=sys.stderr,
        )
        return 1
    limit = int(args.limit or cfg.search.default_limit)
    limit = max(1, min(limit, int(cfg.search.max_limit)))

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        if args.audio_text:
            from . import clap as clapmod

            pack = clapmod.load_model(cfg.audio.clap)
            if pack is None:
                print(
                    "音频语义检索不可用: 需要安装 audio 依赖 "
                    '(pip install -e ".[audio]") 并已生成音频向量',
                    file=sys.stderr,
                )
                return 1
            rows = clapmod.search_units(db, args.audio_text, pack, cfg.audio.clap, limit=limit)
            if args.kind:
                rows = [r for r in rows if r.get("kind") == args.kind]
            if args.tag:
                rows = [r for r in rows if args.tag in (r.get("tags") or [])]
        else:
            synonyms = searchmod.build_synonyms(cfg.search.synonyms)
            # 排除广告时多取一些, 过滤后再截断, 避免结果条数明显变少
            fetch = limit * 4 if args.exclude_ads else limit
            rows = db.search_units(
                query, synonyms=synonyms, limit=fetch, kind=args.kind, **_filter_kwargs(args)
            )
            rows = _drop_ads(db, rows, args.exclude_ads)[:limit]
        if args.out:
            output.export_rows(rows, args.out, args.format)

    if not rows:
        print(f"没有匹配的单元: {args.audio_text or query or '(仅筛选条件)'}")
    else:
        print(f"命中 {len(rows)} 个单元")
        for s in rows:
            print(_format_unit_line(s))
            if s.get("semantic_score") is not None:
                print(f"        (相似度 {s['semantic_score']})")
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
    print(f"已重建 {count} 个单元的检索索引")
    return 0


# ---- 广告事件 ----
def _drop_ads(db: "dbmod.Database", rows: list[dict], exclude: bool) -> list[dict]:
    if not exclude or not rows:
        return rows
    from .events import ad_unit_ids

    blocked = ad_unit_ids(db)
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
        asset_ids: list[int] = []
        if args.inputs:
            for ref in args.inputs:
                aid = db.resolve_asset(ref)
                if aid is None:
                    print(f"未找到资产(先 analyze 入库): {ref}", file=sys.stderr)
                else:
                    asset_ids.append(aid)
        else:
            asset_ids = [
                int(a["id"]) for a in db.list_assets() if a["kind"] == KIND_VIDEO
            ]
        asset_ids = [
            aid for aid in asset_ids
            if (db.get_asset(aid) or {}).get("kind") == KIND_VIDEO
        ]
        if not asset_ids:
            print(
                "没有可扫描的视频资产, 用法: semantic-video scan-ads [资产 id 或路径]",
                file=sys.stderr,
            )
            return 1

        ffmpeg, ffprobe = adsmod.find_ffmpeg(cfg.output.ffmpeg)
        model_pack = None
        if not args.no_vlm and cfg.ads.vlm_review and cfg.caption.enabled:
            model_pack = captionmod.load_model(cfg.caption)
        ads_root = os.path.join(cfg.output.dir, "ads")
        os.makedirs(ads_root, exist_ok=True)
        total = 0
        for aid in asset_ids:
            asset = db.get_asset(aid)
            if asset is None:
                continue
            units = db.list_units(aid)
            cuts = [u["start_time"] for u in units if u.get("start_time") is not None]
            if units and units[-1].get("end_time") is not None:
                cuts.append(units[-1]["end_time"])
            captions = [
                (u["start_time"], u["description"])
                for u in units
                if u.get("description") and u.get("start_time") is not None
            ]
            # 关键帧是临时产物(一部片可能上千张), 放系统临时目录, 扫完就删
            work = tempfile.mkdtemp(prefix=f"sv_ads_{aid}_")
            result = adsmod.scan_video(
                asset["path"], cfg.ads, ocr_cfg=cfg.ocr, cuts=cuts, captions=captions,
                work_dir=work, ffmpeg=ffmpeg, ffprobe=ffprobe,
                limit=args.max_keyframes or 0,
            )
            _remove_images(work)

            if args.dry_run:
                payload = {
                    "asset": asset["name"],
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
                review_dir = os.path.join(ads_root, f"review_{aid}")
                adsmod.review_candidates(
                    asset["path"], result.candidates, model_pack, cfg.caption, cfg.ads,
                    review_dir, ffmpeg=ffmpeg,
                )
            ids = eventsmod.save_candidates(
                db, aid, result.candidates,
                min_clip_overlap=cfg.ads.min_clip_overlap,
                model=cfg.caption.model if model_pack else "",
            )
            total += len(ids)
            print(
                f"{asset['name']}: 关键帧 {result.frames}, 命中帧 {result.hits}, "
                f"候选 {len(result.candidates)}, 新增事件 {len(ids)}, 耗时 {result.seconds:.1f}s"
            )
        if not args.dry_run:
            print(f"共扫描 {len(asset_ids)} 个视频, 新增 {total} 个广告事件")
    return 0


def _cmd_events(args: argparse.Namespace, cfg: Config) -> int:
    from . import events as eventsmod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = None
        if args.inputs:
            asset_id = db.resolve_asset(args.inputs[0])
            if asset_id is None:
                print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
                return 1
        rows = eventsmod.list_events(db, asset_id=asset_id, status=args.status)
    if not rows:
        print("暂无广告事件, 先跑 semantic-video scan-ads")
        return 0
    print(f"共 {len(rows)} 个事件")
    for e in rows:
        src = "*" if e.get("status_source") == "user" else " "
        print(
            f"  {src}id{e['id']:>4}  {e['start']:8.2f}s -> {e['end']:8.2f}s  "
            f"[{e['status'] or '-':>12}]  conf={e.get('confidence') or 0:.2f}  "
            f"units={e['unit_count']}  {e.get('subtype') or '-':<9} {e.get('asset_name') or ''}"
        )
        if e.get("keywords"):
            print(f"        线索: {e['keywords']}")
        if e.get("note"):
            print(f"        备注: {e['note']}")
    return 0


def _cmd_caption(args: argparse.Namespace, cfg: Config) -> int:
    """给缺描述的单元增量补语义(可中断续跑: 每条写完就入库)。

    视频按时间取帧、图片直接读文件; 音频的描述由 DSP/CLAP 模板生成, 不在此处理。
    """
    import cv2

    from . import caption as captionmod
    from .pipeline import _fmt_duration
    from .models import MediaUnit

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = None
        if args.inputs:
            asset_id = db.resolve_asset(args.inputs[0])
            if asset_id is None:
                print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
                return 1
        rows = db.units_without_description(asset_id, limit=args.limit or 0)
        rows = [r for r in rows if r.get("asset_kind") != KIND_AUDIO]
        if not rows:
            print("没有需要补描述的单元")
            return 0
        log.info("待补描述: %d 个单元", len(rows))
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
                if row.get("asset_kind") == KIND_IMAGE:
                    res = captionmod.describe_image(row["asset_path"], model_pack, cfg.caption)
                else:
                    if row["asset_id"] != current:
                        if cap is not None:
                            cap.release()
                        cap = cv2.VideoCapture(row["asset_path"])
                        current = int(row["asset_id"])
                        if not cap.isOpened():
                            log.error("打不开视频(本视频的单元全部跳过): %s", row["asset_path"])
                    if cap is None or not cap.isOpened():
                        skipped += 1
                        continue
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                    unit = MediaUnit(
                        index=int(row["idx"]), start_time=row["start_time"],
                        end_time=row["end_time"],
                    )
                    res = captionmod.scene_description(cap, unit, fps, model_pack, cfg.caption)
                if not res.description:
                    skipped += 1
                else:
                    db.update_unit_description(
                        int(row["id"]), res.description, source="vlm", model=cfg.caption.model
                    )
                    extra = list(res.mood)
                    if res.shot_scale:
                        extra.append(res.shot_scale)
                    if res.content:
                        extra.append(res.content)
                    if extra:
                        db.add_unit_tags(int(row["id"]), extra, source="vlm", sync=True)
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


def _cmd_audio_tag(args: argparse.Namespace, cfg: Config) -> int:
    """重跑音频语义(CLAP 标签 + 向量); 只处理音频资产。"""
    from .pipeline import process_audio

    if not args.inputs:
        print("用法: semantic-video audio-tag <音频资产 id 或路径>", file=sys.stderr)
        return 1
    if not cfg.audio.clap.enabled:
        print("CLAP 已在配置中关闭(audio.clap.enabled: false)", file=sys.stderr)
        return 1
    failed = 0
    for ref in args.inputs:
        with dbmod.Database(dbmod.db_path(cfg)) as db:
            aid = db.resolve_asset(ref)
            asset = db.get_asset(aid) if aid is not None else None
        if asset is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            failed += 1
            continue
        if asset["kind"] != KIND_AUDIO:
            print(f"不是音频资产: {ref}", file=sys.stderr)
            failed += 1
            continue
        try:
            process_audio(asset["path"], cfg)
        except (RuntimeError, FileNotFoundError) as exc:
            log.error("%s", exc)
            failed += 1
    return 1 if failed else 0


def _cmd_thumbs(args: argparse.Namespace, cfg: Config) -> int:
    from . import gallery as gallerymod

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = None
        if args.inputs:
            asset_id = db.resolve_asset(args.inputs[0])
            if asset_id is None:
                print(f"未找到资产: {args.inputs[0]}", file=sys.stderr)
                return 1
        made = gallerymod.generate_thumbnails(db, cfg, asset_id=asset_id, force=args.force)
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
    """删除已入库资产的记录与产物; 支持 id / 路径 / 文件名 / 目录(递归匹配)。"""
    if not args.inputs:
        print(
            "缺少参数, 用法: semantic-video delete <资产 id | 文件路径 | 目录> "
            "[--dry-run] [--yes]",
            file=sys.stderr,
        )
        return 1

    with dbmod.Database(dbmod.db_path(cfg)) as db:
        all_assets = db.list_assets()
        by_id = {int(a["id"]): a for a in all_assets}   # 带 unit_count, 统一形状
        targets: dict[int, dict] = {}
        for ref in args.inputs:
            matched = 0
            aid = db.resolve_asset(ref)
            if aid is not None and aid in by_id:
                targets[aid] = by_id[aid]
                matched += 1
            # 目录 / 路径前缀: 即使目录已被拔掉, 也能按记录里的路径匹配
            root = os.path.abspath(ref).rstrip(os.sep) or os.sep
            prefix = root + os.sep if root != os.sep else os.sep
            for asset in all_assets:
                path = os.path.abspath(asset["path"])
                if (path == root or path.startswith(prefix)) and asset["id"] not in targets:
                    targets[asset["id"]] = asset
                    matched += 1
            if not matched:
                print(f"未找到匹配的资产: {ref}", file=sys.stderr)

        if not targets:
            print("没有可删除的记录", file=sys.stderr)
            return 1

        rows = sorted(targets.values(), key=lambda a: a["id"])
        total_units = sum(int(a["unit_count"] or 0) for a in rows)
        print(f"将删除 {len(rows)} 个已入库资产的记录(共 {total_units} 个单元):")
        for asset in rows:
            kind = KIND_LABELS.get(asset["kind"], asset["kind"])
            print(f"  id{asset['id']:>3}  {kind}  {asset['unit_count']:>4} 单元  {asset['name']}")

        if args.dry_run:
            print("--dry-run: 未做任何删除")
            return 0

        if not args.yes:
            if not sys.stdin.isatty():
                print(
                    "检测到非交互环境; 确认无误请加 --yes 重跑(不会删除源文件)",
                    file=sys.stderr,
                )
                return 1
            answer = input("确认删除以上记录? 源文件不会被删除 [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("已取消")
                return 0

        files = 0
        removed = 0
        for asset in rows:
            result = db.delete_asset(int(asset["id"]))
            if result is None:
                continue
            removed += 1
            files += int(result.get("deleted_files") or 0)

    extra = f", 清理 {files} 个产物文件(缩略图/切片)" if files else ""
    print(f"已删除 {removed} 个资产记录{extra}(源文件未动)")
    return 0


def _extract_ext(cfg: Config, asset: dict) -> str:
    """导出扩展名: 视频用配置格式, 音频/图片沿用源文件后缀(避免无谓转码)。"""
    if asset["kind"] == KIND_VIDEO:
        return cfg.output.extract_format.lstrip(".")
    ext = os.path.splitext(asset["path"])[1].lstrip(".")
    return ext or ("jpg" if asset["kind"] == KIND_IMAGE else "m4a")


def _cmd_extract(args: argparse.Namespace, cfg: Config) -> int:
    ref = _require_inputs(args, "semantic-video extract <资产 id 或路径>")
    if ref is None:
        return 1
    ffmpeg = shutil.which(cfg.output.ffmpeg)
    with dbmod.Database(dbmod.db_path(cfg)) as db:
        asset_id = db.resolve_asset(ref)
        if asset_id is None:
            print(f"未找到资产: {ref}", file=sys.stderr)
            return 1
        asset = db.get_asset(asset_id)
        if not ffmpeg and asset["kind"] != KIND_IMAGE:
            print("未找到 ffmpeg(音频/视频切片需要)", file=sys.stderr)
            return 1
        units = db.list_units(asset_id)
        out_dir = output.output_dir(cfg, asset["name"])
        ext = _extract_ext(cfg, asset)
        for u in units:
            dst = os.path.join(out_dir, f"{cfg.output.extract_prefix}_{u['idx']:03d}.{ext}")
            unit = MediaUnit(
                index=int(u["idx"]), start_time=u["start_time"], end_time=u["end_time"]
            )
            if not output.extract_one(asset["path"], unit, dst, ffmpeg, asset["kind"]):
                continue
            db.set_clip_path(u["id"], dst)
            print(f"已导出 {dst}")
    return 0


if __name__ == "__main__":  # python -m semantic_video.cli ...
    raise SystemExit(main())
