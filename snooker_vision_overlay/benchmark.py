"""Reproducible offline latency benchmark; excludes capture and desktop composition."""
import argparse
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from .config import load_config
from .physics import solve
from .vision import VisionPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--force-detection", action="store_true", help="Clear the exact-image detector cache before each iteration")
    parser.add_argument("--output", type=Path, default=Path("out/overlay_benchmark.json"))
    args = parser.parse_args()
    if args.frames < 10:
        parser.error("--frames must be at least 10")
    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Image could not be decoded")
    config = load_config(args.config)
    pipeline = VisionPipeline(config)
    samples = []
    for i in range(args.frames + 10):
        if args.force_detection:
            pipeline.invalidate_detection_cache()
        start = time.perf_counter()
        result = pipeline.process(image, cursor=(image.shape[1]*.7, image.shape[0]*.5))
        if result.table and result.cue_ball and result.aim_direction:
            solve(result.table, result.balls, result.aim_direction, **config["physics"])
        if i >= 10:
            samples.append((time.perf_counter()-start)*1000)
    report = {"image": str(args.image), "shape": list(image.shape), "frames": args.frames,
              "mean_ms": statistics.mean(samples), "p50_ms": float(np.percentile(samples, 50)),
              "p95_ms": float(np.percentile(samples, 95)), "max_ms": max(samples),
              "balls": len(result.balls), "table_detected": result.table is not None,
              "cue_detected": result.cue_ball is not None,
              "workload": "Fresh detector pass on every frame" if args.force_detection else "Repeated static image; exact-image cache allowed",
              "scope": "Offline vision + geometry only; capture/Qt/compositor excluded"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
