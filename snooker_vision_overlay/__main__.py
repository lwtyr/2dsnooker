"""CLI entry point. DPI awareness precedes all Qt/capture imports."""
import argparse
import json
import logging
from pathlib import Path
import sys
import time

from .dpi import initialize_dpi


def parser():
    p = argparse.ArgumentParser(description="Pure vision snooker overlay (no game memory access or shot automation)")
    p.add_argument("--config", type=Path)
    p.add_argument("--window-title", help="Case-insensitive target title substring")
    p.add_argument("--list-windows", action="store_true")
    p.add_argument("--image", type=Path, help="Analyze a screenshot without live capture")
    p.add_argument("--cursor", nargs=2, type=float, metavar=("X", "Y"), help="Client physical pixels for offline aiming")
    p.add_argument("--output", type=Path, default=Path("out/vision_analysis.png"))
    p.add_argument("--demo", action="store_true", help="Animate synthetic aiming on a transparent desktop overlay")
    p.add_argument("--seconds", type=float, default=0, help="Exit after this many seconds; 0 means no limit")
    p.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    import math
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser().error("--seconds must be a finite nonnegative number")
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .config import load_config
    import yaml
    try:
        config = load_config(args.config)
        if args.window_title:
            config["window"]["title"] = args.window_title
        if args.image:
            from .calibrator import analyze_image
            # Headless mode deliberately avoids Qt and Windows initialization.
            return analyze_image(args.image, config, args.output, cursor=tuple(args.cursor) if args.cursor else None)
        if sys.platform != "win32":
            raise RuntimeError("Live capture and desktop overlay require Windows 10/11")
        logging.info("DPI mode: %s", initialize_dpi())
        if args.list_windows:
            from .capture import list_windows
            for info in list_windows():
                print(json.dumps({"hwnd": info.hwnd, "title": info.title,
                                  "rect": vars(info.rect), "foreground": info.foreground}, ensure_ascii=False))
            return 0
        return run_gui(config, args)
    except (ValueError, OSError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        logging.error("%s", exc)
        return 2


def run_gui(config, args):
    from PySide6.QtCore import QObject, QTimer, Signal, QLockFile, QStandardPaths
    from PySide6.QtGui import QAction, QColor, QIcon, QPixmap
    from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox, QSystemTrayIcon
    from .status import StatusWindow
    from .hotkeys import HotkeyPoller
    from .models import Ball, BallColor, FrameState, Rect, TableGeometry, VisionResult
    from .overlay import OverlayWindow
    from .physics import solve
    from .worker import LatestState, VisionWorker

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Table Study")
    app.setQuitOnLastWindowClosed(False)
    instance_lock = None
    if not args.demo:
        import hashlib
        identity = hashlib.sha256(str(Path(__file__).resolve().parent).encode()).hexdigest()[:16]
        instance_lock = QLockFile(str(Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)) /
                                      f"snooker-overlay-{identity}.lock"))
        if not instance_lock.tryLock(100):
            QMessageBox.information(None, "已在运行", "请勿重复启动。可在系统托盘打开“运行状态”，或按 Ctrl+Shift+Q 退出后重新启动。")
            return 0
    overlay = OverlayWindow(config)
    mailbox = LatestState()
    worker = None if args.demo else VisionWorker(config, mailbox)
    status_window = None if args.demo else StatusWindow(config)
    # Deliberately not shown at startup: a resident window is a plain-text
    # fingerprint of what this program is. State lives in the tray tooltip; the
    # panel opens on demand (tray double-click, menu, or a failure notice).
    enabled = True

    class Controls(QObject):
        command = Signal(str)
    controls = Controls()

    tray = QSystemTrayIcon(app)
    pixmap = QPixmap(32, 32)
    pixmap.fill(QColor("#16895a"))
    tray.setIcon(QIcon(pixmap))
    tray.setToolTip("Table Study | F8 toggle | Ctrl+Shift+Q quit")
    menu = QMenu()
    for label, command in [("运行状态", "status"), ("指定窗口标题", "target"),
                           ("显示/隐藏 (F8)", "toggle"), ("重新校准 (F9)", "reset"),
                           ("切换瞄准模式 (F10)", "mode"), ("识别调试 (F11)", "debug"),
                           ("退出 (Ctrl+Shift+Q)", "quit")]:
        action = QAction(label, menu)
        action.triggered.connect(lambda checked=False, cmd=command: controls.command.emit(cmd))
        menu.addAction(action)
    tray.setContextMenu(menu)
    tray.show()

    def handle(command):
        nonlocal enabled
        if command == "quit":
            app.quit()
        elif command == "status" and status_window:
            status_window.show()
            status_window.raise_()
        elif command == "target" and status_window:
            from .capture import list_windows
            titles = sorted({item.title for item in list_windows()
                             if any(keyword.casefold() in item.title.casefold()
                                    for keyword in config["window"]["title_keywords"])})
            current = config["window"]["title"]
            if current and current not in titles:
                titles.insert(0, current)
            value, accepted = QInputDialog.getItem(status_window, "选择游戏窗口", "选择实际窗口标题，也可以手动输入：",
                                                   titles, 0, True)
            if accepted and value.strip():
                config["window"]["title"] = value.strip()
                worker.reset()
                logging.info("Target title changed to %s", value.strip())
        elif command == "toggle":
            enabled = not enabled
            if not enabled:
                overlay.hide()
        elif command == "reset" and worker:
            worker.reset()
        elif command == "mode" and worker:
            logging.info("Aim mode: %s", worker.toggle_mode())
        elif command == "debug":
            overlay.debug = not overlay.debug
    controls.command.connect(handle)
    if status_window:
        status_window.command.connect(handle)
    tray.activated.connect(lambda reason: handle("status") if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None)

    # Polling key state instead of installing a keyboard hook: a WH_KEYBOARD_LL
    # hook is system-wide and resident, which reads as a keylogger to any
    # process inspecting its own input path. See hotkeys.py.
    listener = HotkeyPoller(controls.command.emit)
    listener.start()
    timer = QTimer()
    demo_rect = None
    if args.demo:
        import win32api
        origin = win32api.GetCursorPos()
        monitor = win32api.GetMonitorInfo(win32api.MonitorFromPoint(origin, 2))["Work"]
        demo_rect = Rect(monitor[0]+50, monitor[1]+80, min(1050, monitor[2]-monitor[0]-100),
                         min(600, monitor[3]-monitor[1]-160))

    def refresh():
        if args.demo:
            import win32api
            now = time.perf_counter()
            rect = demo_rect
            table = TableGeometry(Rect(20, 20, rect.w-40, rect.h-40), [])
            cue = Ball(rect.w*.3, rect.h*.55, 11.5, BallColor.CUE)
            target = Ball(rect.w*.65, rect.h*.5, 11.5, BallColor.RED)
            cursor = win32api.GetCursorPos()
            d = cursor[0]-rect.x-cue.x, cursor[1]-rect.y-cue.y
            vision = VisionResult(table, [cue, target], cue, d, status="DEMO — move mouse; F8 toggle")
            state = FrameState(rect, vision, solve(table, [cue, target], d), 60, 0, "DEMO", "synthetic", now, True)
            overlay.debug = True
        else:
            state = mailbox.read()
            if state.backend == "mss":
                # MSS composites layered windows into its frames, so a deferred
                # exclusion must be armed now or the overlay feeds back into
                # detection. GDI BitBlt (SRCCOPY) never needs this.
                overlay.enable_capture_exclusion()
            # Recheck on the GUI tick as well as after analysis.
            import win32gui
            if state.active:
                hwnd = state.hwnd
                try:
                    expected = state.client_rect
                    actual = win32gui.GetClientRect(hwnd)
                    origin = win32gui.ClientToScreen(hwnd, (0, 0))
                    valid = (not win32gui.IsIconic(hwnd) and origin == (expected.x, expected.y)
                             and actual[2:] == (expected.w, expected.h))
                    if config["window"]["require_foreground"]:
                        valid = valid and win32gui.GetForegroundWindow() == hwnd
                except Exception:
                    valid = False
                if not valid:
                    status_window.update_state(state, enabled, overlay.capture_excluded)
                    overlay.hide()
                    return
                if worker.aim_mode == "mouse":
                    import win32api
                    from .aim import refresh_mouse_aim
                    state = refresh_mouse_aim(config, state, win32api.GetCursorPos())
            status_window.update_state(state, enabled, overlay.capture_excluded)
        overlay.present(state, enabled, allow_unexcluded=args.demo)
        tray.setToolTip(f"Table Study | {state.status[:80]} | {state.fps:.0f} FPS")
    timer.timeout.connect(refresh)
    timer.start(16)
    if args.seconds > 0:
        QTimer.singleShot(int(args.seconds*1000), app.quit)
    if worker:
        if not overlay.capture_excluded:
            logging.error("Live overlay cannot be shown: capture exclusion check failed")
            tray.showMessage("Table Study", "Capture exclusion unavailable; overlay disabled. See log.")
        worker.start()
    logging.info("Started. F8 show/hide, F9 reset, F10 aim mode, F11 debug, Ctrl+Shift+Q exit.")
    try:
        return app.exec()
    finally:
        timer.stop()
        overlay.hide()
        listener.stop()
        if worker:
            worker.stop()
            # Do not destroy a running QThread. Capture is synchronous and must finish before release.
            if not worker.wait(5000):
                logging.warning("Waiting for capture driver to release")
                worker.wait()
        listener.join(timeout=2)
        tray.hide()


if __name__ == "__main__":
    raise SystemExit(main())
