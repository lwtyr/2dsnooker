#!/usr/bin/env python3
"""合成场景多分辨率扫描：命中数 / 圆心误差 / 耗时。

    python tools/sweep_scale.py [--width 960,1028,1200,1366,1600]

会打印一张表；任何一组未做到 22/22 都会在最后汇总里标出来（退出码 1）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snookerlab.params import Params
from snookerlab.synth import build_scene
from snookerlab.vision import detect_balls, detect_surface


def match(dets, truth):
    used: set[int] = set()
    errs: list[float] = []
    misses: list[str] = []
    for color, pos, r in truth:
        best, bd = None, 1e9
        for i, d in enumerate(dets):
            if i in used or d.color != color:
                continue
            dd = float(np.hypot(d.pos[0] - pos[0], d.pos[1] - pos[1]))
            if dd < bd:
                bd, best = dd, i
        if best is not None and bd < 3 * r:
            used.add(best)
            errs.append(bd)
        else:
            misses.append(color)
    extras = [d for i, d in enumerate(dets) if i not in used]
    return errs, misses, extras


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", default="960,1028,1200,1366,1600")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    params = Params()
    bad = 0
    print(f"{'分辨率':>12} {'耗时':>8} {'命中':>7} {'均值':>7} {'最大':>7} {'红球':>5} 备注")
    for w in [int(v) for v in args.width.split(",")]:
        h = int(round(w * 9 / 16))
        ss = 2 if w >= 1500 else 1
        scene = build_scene(params, width=w, height=h, supersample=ss, noise=0.6, seed=args.seed)
        surf = detect_surface(scene.image, params)
        t0 = time.perf_counter()
        dets = detect_balls(scene.image, surf, params)
        dt = (time.perf_counter() - t0) * 1000.0
        errs, misses, extras = match(dets, scene.truth_px())
        reds = sum(1 for d in dets if d.color == "红球")
        ok = not misses and not extras
        bad += 0 if ok else 1
        print(
            f"{w}x{h:<6} {dt:7.0f}ms {len(errs):3d}/{len(scene.truth_px()):<3d} "
            f"{np.mean(errs) if errs else -1:7.2f} {max(errs) if errs else -1:7.2f} {reds:5d} "
            + ("OK" if ok else f"漏检={misses} 多余={len(extras)}")
        )
    print("\n全部通过" if not bad else f"\n有 {bad} 组未通过")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
