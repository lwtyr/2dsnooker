"""Self-contained native overlay smoke test; does not send input to other apps."""
import argparse
import json
import time
from pathlib import Path

from .dpi import initialize_dpi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--backend", choices=("gdi", "mss", "auto", "dxcam"), default="gdi")
    parser.add_argument("--output", type=Path, default=Path("out/overlay/native_smoke.json"))
    args = parser.parse_args()
    initialize_dpi()
    import win32con
    import win32gui
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QColor, QPainter
    from PySide6.QtWidgets import QApplication, QWidget
    import numpy as np
    from .capture import ScreenCapturer
    from .config import load_config
    from .models import Ball, BallColor, FrameState, Rect, TableGeometry, VisionResult
    from .overlay import OverlayWindow
    from .physics import solve

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)

    class Surface(QWidget):
        def paintEvent(self, event):
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#167447"))
            painter.setPen(QColor("white"))
            painter.drawText(20, 30, "Snooker overlay smoke test — closes automatically")
            painter.end()

    base = Surface()
    base.setWindowTitle("Smoke Surface")
    base.resize(800, 450)
    base.show()
    overlay = OverlayWindow(load_config())
    report = {"capture_excluded": overlay.capture_excluded,
              "capture_exclusion_deferred": getattr(overlay, "_exclusion_pending", False)}
    capturer = ScreenCapturer(args.backend)
    before = None

    def setup():
        nonlocal before
        hwnd = int(base.winId())
        x, y = win32gui.ClientToScreen(hwnd, (0, 0))
        _, _, w, h = win32gui.GetClientRect(hwnd)
        rect = Rect(x, y, w, h)
        before = capturer.grab(rect)
        report["capture_backend_before"] = capturer.backend
        cue = Ball(150, 210, 12, BallColor.CUE)
        target = Ball(490, 230, 12, BallColor.RED)
        table = TableGeometry(Rect(20, 45, w-40, h-65), [])
        vision = VisionResult(table, [cue, target], cue, (1, .04), False, "Smoke test")
        state = FrameState(rect, vision, solve(table, [cue, target], (1, .04)),
                           60, 0, "Smoke test", "mss", time.perf_counter(), True)
        overlay.max_age = args.seconds + 2
        overlay.debug = True
        overlay.present(state)
        report["client_rect"] = vars(rect)
        report["dpr"] = overlay.devicePixelRatioF()
        report["shown"] = overlay.isVisible()
        report["native_overlay_rect"] = list(win32gui.GetWindowRect(int(overlay.winId())))
        report["physical_alignment"] = tuple(report["native_overlay_rect"]) == (x, y, x+w, y+h)
        styles = win32gui.GetWindowLong(int(overlay.winId()), win32con.GWL_EXSTYLE)
        report["layered"] = bool(styles & win32con.WS_EX_LAYERED)
        report["transparent_input"] = bool(styles & win32con.WS_EX_TRANSPARENT)
        report["no_activate"] = bool(styles & win32con.WS_EX_NOACTIVATE)
        report["overlay_did_not_take_focus"] = win32gui.GetForegroundWindow() != int(overlay.winId())
        point = (x+150, y+210)
        report["hit_test_passes_through"] = win32gui.WindowFromPoint(point) != int(overlay.winId())
        QTimer.singleShot(250, lambda: verify(rect))

    def verify(rect):
        after = capturer.grab(rect)
        difference = np.abs(after.astype(np.int16)-before.astype(np.int16))
        report["capture_difference_mean"] = float(difference.mean())
        report["capture_pixels_changed_ratio"] = float(np.any(difference > 8, axis=2).mean())
        report["capture_exclusion_observed"] = report["capture_pixels_changed_ratio"] < .001
        # A zero diff only means exclusion works if the layer actually drew.
        report["overlay_paints"] = int(getattr(overlay, "paints", 0))
        report["overlay_painted"] = report["overlay_paints"] > 0
        checks = ("capture_excluded", "shown", "physical_alignment", "layered", "transparent_input",
                  "no_activate", "overlay_did_not_take_focus", "hit_test_passes_through",
                  "capture_exclusion_observed", "overlay_painted")
        report["passed"] = all(report[k] for k in checks)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        QTimer.singleShot(max(0, int(args.seconds*1000)-250), app.quit)

    QTimer.singleShot(500, setup)
    QTimer.singleShot(max(5000, int(args.seconds*1000)+3000), app.quit)
    try:
        app.exec()
    finally:
        overlay.hide()
        base.close()
        capturer.close()
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
