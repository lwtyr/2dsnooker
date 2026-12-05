"""命令行入口：单帧分析、批量回归、合成自检、实时悬浮层。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .engine import Engine
from .overlay import HOTKEY_HELP, create_overlay, save_layer_preview
from .params import Params
from .render import ascii_map, overlay_layer, plan_summary, render_debug

POCKET_KEYS = ["TL", "TM", "TR", "BR", "BM", "BL"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="snookerlab",
        description="QQ 2D 桌球（斯诺克）纯视觉瞄准辅助器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = p.add_argument_group("运行模式")
    mode.add_argument("--frame", metavar="IMG", help="分析单张图片")
    mode.add_argument("--video", metavar="PATH", help="分析视频/回放文件")
    mode.add_argument("--batch", metavar="DIR", help="批量分析目录中的图片（回归用）")
    mode.add_argument("--limit", type=int, default=0, help="批量模式最多处理几张")
    mode.add_argument("--demo", action="store_true", help="合成场景自检（无头可跑）")
    mode.add_argument(
        "--demo-scene", choices=["rack", "open", "clearance"], default="open",
        help="合成场景类型：满盘/散开/清彩",
    )
    mode.add_argument(
        "--frames", type=int, default=0,
        help="单图/演示模式重复喂入的帧数（跟踪器需要连续帧才能确认球，0=自动）",
    )

    cap = p.add_argument_group("捕获")
    cap.add_argument("--region", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    cap.add_argument("--window-title", help="按窗口标题自动定位区域（Windows）")
    cap.add_argument("--list-windows", action="store_true", help="列出候选窗口矩形")

    run = p.add_argument_group("运行参数")
    run.add_argument("--analysis-width", type=int, help="分析宽度（越小越快）")
    run.add_argument("--fps", type=float, help="目标分析帧率")
    run.add_argument("--max-cushions", type=int, choices=[0, 1, 2], help="最多几库解围")
    run.add_argument("--no-overlay", action="store_true", help="不创建悬浮层（无头）")
    run.add_argument("--config", help="配置文件路径（默认 ~/.snookerlab/config.json）")

    out = p.add_argument_group("输出")
    out.add_argument("--ascii", action="store_true", help="输出 ASCII 台面图")
    out.add_argument("--json", action="store_true", help="输出完整 JSON 摘要")
    out.add_argument("--save-png", metavar="PATH", help="保存标注图")
    out.add_argument("--save-layer", metavar="PATH", help="保存悬浮层 PNG（无头替代）")
    out.add_argument("--debug-dir", metavar="DIR", help="实时模式定期写标注图")
    out.add_argument("--debug-every", type=int, default=0, help="每 N 帧写一张标注图")
    out.add_argument("--quiet", action="store_true", help="批量模式只输出汇总")
    out.add_argument("--print-hotkeys", action="store_true")
    out.add_argument("--version", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"snookerlab {__version__}")
        return 0
    if args.print_hotkeys:
        print(HOTKEY_HELP)
        return 0

    params = Params.load(args.config)
    if args.analysis_width:
        params.vision.analysis_width = args.analysis_width
    if args.fps:
        params.runtime.fps = args.fps
    if args.max_cushions is not None:
        params.planner.max_cushions = args.max_cushions
    params.validate()

    if args.list_windows:
        from .capture import find_window_rect
        for title in ("QQ", "桌球", "斯诺克", "llk", "game"):
            rect = find_window_rect(title)
            if rect:
                print(f"{title}: x={rect[0]} y={rect[1]} w={rect[2]} h={rect[3]}")
        return 0

    if args.frame:
        img = cv2.imdecode(np.fromfile(args.frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"读不到图片: {args.frame}", file=sys.stderr)
            return 2
        return _analyze_once(params, img, args, source_name=args.frame)

    if args.demo:
        from .synth import build_named_scene

        scene = build_named_scene(params, args.demo_scene)
        return _analyze_once(
            params, scene.image, args, source_name=f"demo({args.demo_scene})"
        )

    if args.batch:
        return _run_batch(params, args)

    return _run_live(params, args)


# --------------------------------------------------------------------------- #
def _analyze_once(params: Params, img: np.ndarray, args, *, source_name: str) -> int:
    """分析单张图。跟踪器需要连续帧才能确认球，所以把同一张图重复喂几次。"""
    engine = Engine(params)
    t0 = time.perf_counter()
    frames = args.frames if args.frames > 0 else 8
    result = None
    for _ in range(max(1, frames)):
        result = engine.process(img)
    ri = engine.render_input(result)
    summary = plan_summary(ri)

    print(f"== {source_name} ==")
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(summary, ensure_ascii=False))
    if args.ascii:
        print(ascii_map(result.model, result.scene, ri))
    if args.save_png:
        annotated = render_debug(img, ri, params, scale=result.scale)
        cv2.imwrite(args.save_png, annotated)
        print(f"标注图: {args.save_png}")
    if args.save_layer:
        layer = overlay_layer((img.shape[1], img.shape[0]), ri, params, scale=result.scale)
        save_layer_preview(layer, args.save_layer)
        print(f"图层: {args.save_layer}")
    print(f"[timing] {result.timings}  wall={(time.perf_counter() - t0) * 1000:.0f}ms")
    return 0


def _run_batch(params: Params, args) -> int:
    """批量回归：每张图一行紧凑结果，最后给汇总。"""
    root = Path(args.batch)
    files = sorted(
        [p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
    )
    if args.limit:
        files = files[: args.limit]
    ok = 0
    total_plans = 0
    times: list[float] = []
    # 和 _analyze_once 一样：跟踪器要先确认球、裁判要等场景稳定下来才会给路线，
    # 单张图重复喂的次数太少就会停在 settling
    frames = args.frames if args.frames > 0 else 8
    for path in files:
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path.name}: <读图失败>")
            continue
        # 每张图用独立引擎：跟踪器/裁判的状态不能在图片之间串味
        engine = Engine(params)
        result = None
        for _ in range(max(1, frames)):
            result = engine.process(img)
        summary = plan_summary(engine.render_input(result))
        times.append(result.timings.get("total", 0.0))
        plan = summary.get("plan")
        if plan:
            total_plans += 1
        if not args.quiet:
            desc = (
                f"{plan['target']}->{plan['pocket']} {plan['chance'] * 100:.0f}%"
                if plan
                else (summary.get("note") or summary.get("state", "?"))
            )
            print(
                f"{path.name[:28]:<28} {summary.get('state', '?'):<9}"
                f" balls={summary.get('balls', 0):>2}"
                f" cov={summary.get('coverage', 0):.2f}"
                f" blk={summary.get('blocked', 0):.2f}"
                f" {result.timings.get('total', 0):6.1f}ms  {desc}"
            )
        if args.save_png:
            out = Path(args.save_png) / f"{path.stem}_annot.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), render_debug(img, engine.render_input(result), params, result.scale))
    if times:
        arr = np.array(times)
        print(
            f"汇总: {len(times)} 张, 有路线 {total_plans}, "
            f"分析耗时 p50={np.percentile(arr, 50):.1f}ms p90={np.percentile(arr, 90):.1f}ms"
        )
    return 0


# --------------------------------------------------------------------------- #
def _run_live(params: Params, args) -> int:
    from .capture import IS_WINDOWS, find_window_rect, open_source

    region = tuple(args.region) if args.region else None
    if args.window_title:
        rect = find_window_rect(args.window_title)
        if rect:
            region = rect
        else:
            print(f"没找到标题包含 {args.window_title!r} 的窗口", file=sys.stderr)
    if not IS_WINDOWS:
        print(
            "当前平台没有屏幕捕获能力：\n"
            "  * 想验证识别效果：python main.py --frame 截图.png 或 --demo\n"
            "  * 实时悬浮层请在 Windows 桌面（游戏所在的系统）里运行本程序",
            file=sys.stderr,
        )
        return 3
    src = open_source("screen", params, region=region)
    size = src.size or (1920, 1080)
    engine = Engine(params)

    overlay = None
    if not args.no_overlay:
        try:
            overlay = create_overlay(
                region[0] if region else 0,
                region[1] if region else 0,
                size[0],
                size[1],
                click_through=params.runtime.click_through,
            )
        except Exception as exc:  # pragma: no cover
            print(f"创建悬浮层失败（继续无界面运行）: {exc}", file=sys.stderr)

    print(HOTKEY_HELP)
    print(f"捕获区域 {region or '全屏'}，分析宽度 {params.vision.analysis_width}，Ctrl+C 退出")
    frame_period = 1.0 / max(params.runtime.fps, 1.0)
    last_log = time.time()
    perf: list[float] = []
    last_result = None
    pending_cue = None
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            started = time.time()
            frame = src.grab()
            if frame is None:
                time.sleep(0.02)
                continue
            result = engine.process(frame)
            last_result = result
            perf.append(result.timings.get("total", 0.0))
            ri = engine.render_input(result)
            if result.scene is not None and result.scene.cue() is not None:
                pending_cue = result.scene.cue().pos
            if overlay is not None:
                layer = overlay_layer((frame.shape[1], frame.shape[0]), ri, params, result.scale)
                overlay.render(layer)
            if debug_dir and args.debug_every and result.frame_index % args.debug_every == 0:
                cv2.imwrite(
                    str(debug_dir / f"frame_{result.frame_index:06d}.png"),
                    render_debug(frame, ri, params, result.scale),
                )
            for ev in (overlay.poll_events() if overlay is not None else []):
                if _handle_hotkey(ev, engine, overlay, params, last_result, pending_cue):
                    raise KeyboardInterrupt
            now = time.time()
            if now - last_log >= params.runtime.log_every and perf:
                arr = np.array(perf[-60:])
                print(
                    f"[{now - last_log:4.1f}s] state={result.state} chains={len(arr)} "
                    f"p50={np.percentile(arr, 50):5.1f}ms "
                    f"balls={len(result.scene.confirmed()) if result.scene else 0} "
                    f"{(result.plan.describe() if result.plan else result.note) or ''}"
                )
                perf.clear()
                last_log = now
            elapsed = time.time() - started
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        print("退出")
    finally:
        if overlay is not None:
            overlay.destroy()
        src.close()
    return 0


def _handle_hotkey(ev: str, engine: Engine, overlay, params: Params, result, cue) -> bool:
    """返回 True 表示退出。"""
    if ev == "esc":
        return True
    if ev in "123456":
        idx = int(ev) - 1
        engine.set_manual_pocket(POCKET_KEYS[idx], cue)
        print(f"[热键] 锁定袋口 {POCKET_KEYS[idx]}（0 恢复自动）")
    elif ev == "0":
        engine.set_manual_pocket(None)
        print("[热键] 袋口回到自动")
    elif ev == "g":
        if overlay is not None and result is not None and result.scene is not None:
            cur = overlay.cursor_pos()
            if cur is not None:
                from . import geom as _geom

                scale = result.scale or 1.0
                ax = (cur[0] - (overlay.x if hasattr(overlay, "x") else 0)) / scale
                ay = (cur[1] - (overlay.y if hasattr(overlay, "y") else 0)) / scale
                best, best_d = None, 1e9
                for b in result.scene.confirmed():
                    d = _geom.dist((ax, ay), b.pos)
                    if d < best_d:
                        best, best_d = b, d
                r_px = max(best.radius if best else 8.0, 4.0)
                if best is not None and best_d <= 2.0 * r_px:
                    engine.set_forced_color(best.color, cue)
                    engine.referee.set_override(
                        "reds" if best.color == "红球" else "color", cue,
                        reset_dist=params.table.ball_diameter * 1.2,
                    )
                    print(f"[热键] 手动目标: {best.color}")
    elif ev == "q":
        engine.set_forced_color(None, cue)
        engine.referee.set_override("color", cue, reset_dist=params.table.ball_diameter * 1.2)
        print("[热键] 本杆打彩球")
    elif ev == "w":
        engine.set_forced_color("红球", cue)
        engine.referee.set_override("reds", cue, reset_dist=params.table.ball_diameter * 1.2)
        print("[热键] 强制打红球")
    elif ev == "p":
        engine.only_cushions = not getattr(engine, "only_cushions", False)
        print(f"[热键] 库边解围模式: {'开' if engine.only_cushions else '关'}")
    elif ev == "v":
        params.render.show_ghost = not params.render.show_ghost
        print(f"[热键] 鬼球显示: {params.render.show_ghost}")
    elif ev == "r":
        engine.reset_detection()
        print("[热键] 重新识别")
    elif ev == "x":
        if overlay is not None:
            overlay.set_click_through(not overlay.click_through)
            print(f"[热键] 鼠标穿透: {overlay.click_through}")
    elif ev == "t":
        if overlay is not None:
            overlay.set_visible(not overlay.visible)
            print(f"[热键] 悬浮层显示: {overlay.visible}")
    elif ev == "f8":
        if result is not None:
            engine.log_shot("pot", result)
            print("[热键] 记录：进球")
    elif ev == "f9":
        if result is not None:
            engine.log_shot("miss", result)
            print("[热键] 记录：丢球")
    return False


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
