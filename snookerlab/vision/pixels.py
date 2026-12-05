"""像素采样小工具（浮点双线性采样、亚像素剖面）。"""

from __future__ import annotations

import numpy as np


def bilinear(arr: np.ndarray, x: float, y: float) -> float:
    """在浮点坐标 (x, y) 处对单通道数组做双线性插值；越界返回 0。"""
    h, w = arr.shape[:2]
    if x < 0 or y < 0 or x > w - 1 or y > h - 1:
        return 0.0
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    v00 = float(arr[y0, x0])
    v10 = float(arr[y0, x1])
    v01 = float(arr[y1, x0])
    v11 = float(arr[y1, x1])
    return (
        v00 * (1 - fx) * (1 - fy)
        + v10 * fx * (1 - fy)
        + v01 * (1 - fx) * fy
        + v11 * fx * fy
    )


def bilinear_point(arr: np.ndarray, x: float, y: float) -> float:
    return bilinear(arr, x, y)


def crossing_between(v0: float, v1: float, level: float) -> float:
    """v0→v1 之间跨越 level 的插值参数 t∈[0,1]（v0 在 level 一侧）。"""
    denom = v1 - v0
    if abs(denom) < 1e-12:
        return 0.0
    return (level - v0) / denom


def sample_ray(
    arr: np.ndarray,
    cx: float,
    cy: float,
    angle: float,
    t_start: float,
    t_end: float,
    step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """沿射线采样，返回 (距离数组, 数值数组)。"""
    n = max(int((t_end - t_start) / step) + 1, 2)
    ts = np.linspace(t_start, t_end, n)
    ca, sa = np.cos(angle), np.sin(angle)
    xs = cx + ts * ca
    ys = cy + ts * sa
    vals = np.array([bilinear(arr, float(x), float(y)) for x, y in zip(xs, ys)])
    return ts, vals


def sample_points(arr: np.ndarray, xs, ys) -> np.ndarray:
    """向量化双线性采样：一次给一批坐标（越界处返回 0）。"""
    h, w = arr.shape[:2]
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    valid = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.floor(xc).astype(np.int64)
    y0 = np.floor(yc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = xc - x0
    fy = yc - y0
    v = (
        arr[y0, x0] * (1 - fx) * (1 - fy)
        + arr[y0, x1] * fx * (1 - fy)
        + arr[y1, x0] * (1 - fx) * fy
        + arr[y1, x1] * fx * fy
    )
    return np.where(valid, v, 0.0)
