"""Exercise real capture -> vision -> physics -> QThread -> Qt on a synthetic window."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from .dpi import initialize_dpi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--backend", choices=("mss", "auto", "dxcam"), default="mss")
    p.add_argument("--output", type=Path, default=Path("out/overlay/live_smoke.json"))
    args = p.parse_args()
    initialize_dpi()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from .config import load_config
    from .overlay import OverlayWindow
    from .worker import LatestState, VisionWorker
    config = load_config(Path(__file__).with_name("examples") / "sample.yaml")
    config["window"]["title"] = "Snooker Vision Synthetic Target"
    config["window"]["require_foreground"] = False
    config["window"]["capture_backend"] = args.backend
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    overlay = OverlayWindow(config)
    mailbox = LatestState()
    worker = VisionWorker(config, mailbox)
    child = subprocess.Popen([sys.executable, "-m", "snooker_vision_overlay.sample_window",
                              "--seconds", str(args.seconds+2)], cwd=Path(__file__).resolve().parent.parent)
    seen = set()
    latencies, ages, fps, balls, backends = [], [], [], [], set()
    shown = 0
    last_status = ""

    def tick():
        nonlocal shown, last_status
        state = mailbox.read()
        last_status = state.status
        overlay.present(state)
        if state.active and state.captured_at not in seen:
            seen.add(state.captured_at)
            latencies.append(state.latency_ms)
            ages.append((time.perf_counter()-state.captured_at)*1000)
            fps.append(state.fps)
            balls.append(len(state.vision.balls))
            backends.add(state.backend)
            shown += overlay.isVisible()
    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(8)
    QTimer.singleShot(int(args.seconds*1000), app.quit)
    worker.start()
    try:
        app.exec()
    finally:
        timer.stop()
        overlay.hide()
        worker.stop()
        worker.wait()
        child.wait(timeout=6)
    ordered = sorted(latencies)
    report = {"scope": "Real capture and Qt on synthetic table; desktop compositor/display scanout excluded",
              "captured_results": len(seen), "shown_results": shown,
              "detected_balls_min": min(balls) if balls else 0,
              "detected_balls_max": max(balls) if balls else 0,
              "processing_mean_ms": statistics.mean(latencies) if latencies else None,
              "processing_p95_ms": ordered[min(len(ordered)-1, int(len(ordered)*.95))] if ordered else None,
              "gui_delivery_mean_ms": statistics.mean(ages) if ages else None,
              "worker_fps_median": statistics.median(fps[5:]) if len(fps) > 5 else 0,
              "backends": sorted(backends), "last_status": last_status,
              "capture_excluded": overlay.capture_excluded,
              "passed": bool(len(seen) >= 20 and shown >= 20 and max(balls or [0]) == 22)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
