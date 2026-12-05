#!/usr/bin/env python3
"""把球掩膜/台面四边形叠加到帧上存 PNG，用来肉眼排查识别问题。

    python tools/dump_mask.py shot.png out.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snookerlab.params import Params
from snookerlab.vision import detect_surface
from snookerlab.vision.colors import felt_distance
from snookerlab.vision import balls as balls_mod


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    params = Params()
    img = cv2.imread(src)
    if img is None:
        print(f"读不到图片: {src}")
        return 2
    surf = detect_surface(img, params)
    if surf is None:
        print("未检测到台面")
        return 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dist = felt_distance(hsv, surf.felt_hsv, params.vision)
    mask = (dist > 0.5).astype(np.uint8) * 255
    vis = img.copy()
    vis[mask > 0] = (0.45 * vis[mask > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    quad = np.array([[int(round(x)), int(round(y))] for x, y in surf.quad], np.int32)
    cv2.polylines(vis, [quad], True, (255, 255, 0), 2, cv2.LINE_AA)
    for name, pos in surf.pockets.items():
        cv2.circle(vis, (int(pos[0]), int(pos[1])), 6, (255, 0, 255), 2, cv2.LINE_AA)
    tf = surf.transform(params)
    r_phys = tf.mm_to_px(params.table.ball_diameter / 2.0)
    for cx, cy, rr in balls_mod._pocket_discs(surf, params, r_phys):
        cv2.circle(vis, (int(round(cx)), int(round(cy))), int(rr), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(dst, vis)
    print(f"已写出 {dst}（红=球掩膜，青=台面四边形，黄=袋口排除盘，紫=袋口）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
