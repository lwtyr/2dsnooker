"""纯几何工具：向量运算、线段判定、镜像反射、圆拟合。

这一层不 import numpy / cv2，全部用标准库 math 实现，好处是：
* 单元测试毫秒级、任何 Python 环境都能跑；
* 规划器（热路径）不受 ndarray 分配开销影响。

坐标约定：所有 ``Point = (x, y)``，x 向右、y 向下（图像坐标系）。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Point = tuple[float, float]


# --------------------------------------------------------------------------- #
# 基础向量运算
# --------------------------------------------------------------------------- #
def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def mul(a: Point, s: float) -> Point:
    return (a[0] * s, a[1] * s)


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def length(v: Point) -> float:
    return math.hypot(v[0], v[1])


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(v: Point) -> Point:
    n = math.hypot(v[0], v[1])
    if n < 1e-12:
        return (0.0, 0.0)
    return (v[0] / n, v[1] / n)


def perp(v: Point) -> Point:
    """逆时针旋转 90°。"""
    return (-v[1], v[0])


def lerp(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def angle_deg(v: Point) -> float:
    """向量方向角（度），x 轴为 0，顺时针为正（图像坐标系）。"""
    return math.degrees(math.atan2(v[1], v[0]))


def angle_between_deg(u: Point, v: Point) -> float:
    """两向量夹角（0~180 度）；零向量返回 0。"""
    nu, nv = length(u), length(v)
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    c = clamp(dot(u, v) / (nu * nv), -1.0, 1.0)
    return math.degrees(math.acos(c))


def wrap180(deg: float) -> float:
    """折算到 (-180, 180]。"""
    d = math.fmod(deg + 180.0, 360.0)
    if d < 0:
        d += 360.0
    return d - 180.0


# --------------------------------------------------------------------------- #
# 线段 / 圆
# --------------------------------------------------------------------------- #
def closest_point_on_segment(p: Point, a: Point, b: Point) -> tuple[Point, float]:
    """返回线段 ab 上离 p 最近的点及该距离。"""
    ab = sub(b, a)
    denom = dot(ab, ab)
    if denom < 1e-12:
        return a, dist(p, a)
    t = clamp(dot(sub(p, a), ab) / denom, 0.0, 1.0)
    q = add(a, mul(ab, t))
    return q, dist(p, q)


def segment_clearance(a: Point, b: Point, c: Point) -> float:
    """点 c 到线段 ab 的最短距离（即"球心到球心路径"的净空）。"""
    return closest_point_on_segment(c, a, b)[1]


def segment_blocked(a: Point, b: Point, c: Point, radius: float) -> bool:
    """球心沿 a→b 移动时，是否会被球心在 c、半径为 radius 的障碍挡住。"""
    return segment_clearance(a, b, c) < radius - 1e-9


def segment_intersection(
    p1: Point, p2: Point, p3: Point, p4: Point
) -> tuple[Point, float, float] | None:
    """线段 p1p2 与直线 p3p4 的交点。

    返回 ``(交点, t, s)``：t 为交点在线段 p1p2 上的参数（0~1 表示在线段内），
    s 为其在直线 p3p4 上的参数。两线平行时返回 None。
    """
    d1 = sub(p2, p1)
    d2 = sub(p4, p3)
    denom = cross(d1, d2)
    if abs(denom) < 1e-12:
        return None
    t = cross(sub(p3, p1), d2) / denom
    s = cross(sub(p3, p1), d1) / denom
    return (add(p1, mul(d1, t)), t, s)


def reflect_point(p: Point, a: Point, b: Point) -> Point:
    """把点 p 关于直线 ab 做镜像。"""
    ab = unit(sub(b, a))
    if abs(ab[0]) < 1e-12 and abs(ab[1]) < 1e-12:
        return p
    ap = sub(p, a)
    proj = dot(ap, ab)
    foot = add(a, mul(ab, proj))
    return sub(mul(foot, 2.0), p)


# --------------------------------------------------------------------------- #
# 圆拟合
# --------------------------------------------------------------------------- #
def kasa_circle_fit(points: Sequence[Point]) -> tuple[float, float, float] | None:
    """Kåsa 代数圆拟合（最小二乘）。

    对亚像素边缘点做圆拟合，输入点数 < 3 或退化时返回 None。
    """
    n = len(points)
    if n < 3:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sxy = syy = sxz = syz = szz = 0.0
    for x, y in points:
        u = x - mx
        v = y - my
        z = u * u + v * v
        sxx += u * u
        sxy += u * v
        syy += v * v
        sxz += u * z
        syz += v * z
        szz += z
    det = sxx * syy - sxy * sxy
    if abs(det) < 1e-9:
        return None
    # 最小二乘：z = A·u + B·v + C，圆心 = (mx + A/2, my + B/2)
    a = (syy * sxz - sxy * syz) / det
    b = (sxx * syz - sxy * sxz) / det
    cx = mx + a / 2.0
    cy = my + b / 2.0
    r = math.sqrt(max(a * a / 4.0 + b * b / 4.0 + szz / n, 0.0))
    return (cx, cy, r)


def fit_circle_residual(points: Sequence[Point], circle: tuple[float, float, float]) -> float:
    """边缘点到拟合圆的 RMS 残差（用于置信度评估）。"""
    if not points:
        return float("inf")
    cx, cy, r = circle
    acc = 0.0
    for x, y in points:
        d = math.hypot(x - cx, y - cy) - r
        acc += d * d
    return math.sqrt(acc / len(points))


# --------------------------------------------------------------------------- #
# 多边形
# --------------------------------------------------------------------------- #
def polygon_area(poly: Sequence[Point]) -> float:
    """鞋带公式，返回有符号面积（图像坐标系下顺时针为负）。"""
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return acc / 2.0


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """射线法（边界视为在内）。"""
    n = len(poly)
    if n < 3:
        return False
    x, y = p
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def inset_polygon(poly: Sequence[Point], margin: float) -> list[Point]:
    """按质心方向内缩多边形（近似，足够用于"台面内缩一圈"的判定）。"""
    n = len(poly)
    if n == 0:
        return []
    cx = sum(p[0] for p in poly) / n
    cy = sum(p[1] for p in poly) / n
    out: list[Point] = []
    for x, y in poly:
        d = math.hypot(x - cx, y - cy)
        if d < 1e-9:
            out.append((x, y))
            continue
        k = max(d - margin, 0.0) / d
        out.append((cx + (x - cx) * k, cy + (y - cy) * k))
    return out


def polyline_length(points: Iterable[Point]) -> float:
    pts = list(points)
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def nearest_free_angle(deg: float, allowed: Sequence[float]) -> float:
    """在允许方向里挑一个最接近 deg 的（用于归一化热键袋口选择）。"""
    if not allowed:
        return deg
    return min(allowed, key=lambda a: abs(wrap180(a - deg)))
