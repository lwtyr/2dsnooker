"""Timed offline stability run with process memory and CPU measurements."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from .config import load_config
from .physics import solve
from .vision import VisionPipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--seconds", type=float, default=1800)
    p.add_argument("--fps", type=float, default=45)
    p.add_argument("--output", type=Path, default=Path("out/overlay/soak.json"))
    args = p.parse_args()
    if not np.isfinite([args.seconds, args.fps]).all() or args.seconds <= 0 or not 1 <= args.fps <= 240:
        p.error("seconds must be positive and fps must be in [1, 240]")
    frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        p.error("Cannot decode image")
    config = load_config(args.config)
    pipeline = VisionPipeline(config)
    process = psutil.Process()
    for _ in range(20):
        pipeline.process(frame)
    cpu_start = process.cpu_times()
    start = time.perf_counter()
    baseline = process.memory_info().rss
    peak = baseline
    count = 0
    latencies = []
    next_sample = start
    while time.perf_counter() - start < args.seconds:
        iteration = time.perf_counter()
        vision = pipeline.process(frame, cursor=(frame.shape[1]*.8, frame.shape[0]*.5))
        if vision.table and vision.cue_ball and vision.aim_direction:
            solve(vision.table, vision.balls, vision.aim_direction, **config["physics"])
        count += 1
        elapsed = time.perf_counter()-iteration
        if iteration >= next_sample:
            peak = max(peak, process.memory_info().rss)
            latencies.append(elapsed*1000)
            next_sample = iteration+1
        time.sleep(max(0, 1/args.fps-elapsed))
    duration = time.perf_counter()-start
    cpu_end = process.cpu_times()
    cpu_seconds = cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
    ending = process.memory_info().rss
    report = {"scope": "Offline static-frame vision/geometry; no capture, UI or game",
              "duration_seconds": duration, "frames": count, "effective_fps": count/duration,
              "rss_start_mb": baseline/1048576, "rss_end_mb": ending/1048576,
              "rss_growth_mb": (ending-baseline)/1048576, "rss_peak_mb": peak/1048576,
              "cpu_one_core_percent": cpu_seconds/duration*100,
              "cpu_machine_percent": cpu_seconds/duration*100/(psutil.cpu_count() or 1),
              "sample_p95_ms": float(np.percentile(latencies, 95)),
              "detected_balls": len(vision.balls)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
