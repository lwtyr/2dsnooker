"""台面模型：袋口几何、毫米坐标 ↔ 像素坐标映射、标准点位。

坐标系统
--------
* **台面坐标（mm）**：原点在*击球区*角点，+x 沿长边、+y 沿短边；长度
  ``play_length``、宽度 ``play_width``。袋口、球位、规划全部在这一坐标系内计算。
* **像素坐标（px）**：截屏图像的 (x, y)，x 向右、y 向下。
* 变换用单应矩阵（4 点对应），因此轻微透视/缩放都能正确映射。台面在图像里
  横放或竖放都支持：由四边形边长自动判定长边方向。

与"2000 宽标准坐标"的关系：外部真值文件（如旧实现的 labels）常用 x∈[0,2000]、
y∈[0,≈996] 的归一化台面坐标，`:meth:`QuadTransform.table_to_standard`` 提供换算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from . import geom
from .geom import Point
from .params import TableParams

STANDARD_WIDTH = 2000.0  # 旧实现/真值文件的归一化台面宽度


# --------------------------------------------------------------------------- #
# 单应变换（自实现 8x8 线性求解，不依赖 cv2）
# --------------------------------------------------------------------------- #
Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def solve_homography(src: Sequence[Point], dst: Sequence[Point]) -> Matrix3:
    """求把 src 四点映射到 dst 四点的单应矩阵（h33 = 1）。"""
    if len(src) != 4 or len(dst) != 4:
        raise ValueError("homography 需要 4 点对应")
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    h = _solve_linear(rows, rhs)
    return ((h[0], h[1], h[2]), (h[3], h[4], h[5]), (h[6], h[7], 1.0))


def mat_mul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )


def mat_apply(m: Matrix3, p: Point) -> Point:
    x, y = p
    w = m[2][0] * x + m[2][1] * y + m[2][2]
    if abs(w) < 1e-12:
        w = 1e-12
    return (
        (m[0][0] * x + m[0][1] * y + m[0][2]) / w,
        (m[1][0] * x + m[1][1] * y + m[1][2]) / w,
    )


def mat_inv(m: Matrix3) -> Matrix3:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("矩阵不可逆")
    inv = (
        ((e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det),
        ((f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det),
        ((d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det),
    )
    return inv


def _solve_linear(rows: list[list[float]], rhs: list[float]) -> list[float]:
    """高斯消元（部分主元）。规模只有 8×8，直接实现，避免引入 numpy 依赖。"""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(rows)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("线性系统奇异")
        a[col], a[pivot] = a[pivot], a[col]
        inv_pivot = 1.0 / a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] * inv_pivot
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                a[r][k] -= factor * a[col][k]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        acc = a[row][n] - sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = acc / a[row][row]
    return x


# --------------------------------------------------------------------------- #
# 袋口
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pocket:
    """一个袋口。

    ``center`` 是"瞄准点"（球心理想到达处），不一定等于几何角点：
    角袋沿对角线向内收一点、中袋沿法线向内收一点，收多少由参数控制。
    """

    name: str                 # 台面坐标下的逻辑名：TL/TM/TR/BR/BM/BL
    center: Point             # 瞄准点（mm）
    corner: Point             # 几何参考点（mm）：角袋为角点，中袋为边中点
    aperture: float           # 开口宽度（mm）
    inward: Point             # 指向台内的单位向量
    is_corner: bool

    def key(self) -> str:
        return self.name


def default_pockets(t: TableParams) -> dict[str, Pocket]:
    """按参数生成 6 个袋口。TL=左上角…（图像视角，开球区默认在左）。"""
    L, W = t.play_length, t.play_width
    r = t.ball_diameter / 2.0
    pockets: dict[str, Pocket] = {}
    corner_defs = {
        "TL": ((0.0, 0.0), (1.0, 1.0)),
        "TR": ((L, 0.0), (-1.0, 1.0)),
        "BR": ((L, W), (-1.0, -1.0)),
        "BL": ((0.0, W), (1.0, -1.0)),
    }
    depth = t.corner_aperture * t.corner_depth_ratio
    for name, (corner, inward) in corner_defs.items():
        u = geom.unit(inward)
        pockets[name] = Pocket(
            name=name,
            center=geom.add(corner, geom.mul(u, depth)),
            corner=corner,
            aperture=t.corner_aperture,
            inward=u,
            is_corner=True,
        )
    mid_defs = {
        "TM": ((L / 2.0, 0.0), (0.0, 1.0)),
        "BM": ((L / 2.0, W), (0.0, -1.0)),
    }
    mdepth = t.middle_aperture * t.middle_depth_ratio
    for name, (corner, inward) in mid_defs.items():
        u = geom.unit(inward)
        pockets[name] = Pocket(
            name=name,
            center=geom.add(corner, geom.mul(u, mdepth)),
            corner=corner,
            aperture=t.middle_aperture,
            inward=u,
            is_corner=False,
        )
    # 参考：ball radius 供调用者换算，这里不使用但保持接口对称
    _ = r
    return pockets


def standard_spots(t: TableParams) -> dict[str, Point]:
    """标准点位（mm）。开球区在左（``baulk_at_left=True``）时：黄上、绿下。"""
    L, W = t.play_length, t.play_width
    half = W / 2.0
    yellow_y = half - t.d_radius
    green_y = half + t.d_radius
    if not t.baulk_at_left:  # 镜像命名（视觉上仍是黄在上），保证点位本身对称
        yellow_y, green_y = green_y, yellow_y
    return {
        "黄球": (t.baulk_line, yellow_y),
        "绿球": (t.baulk_line, green_y),
        "棕球": (t.baulk_line, half),
        "蓝球": (L / 2.0, half),
        "粉球": (L * 0.75, half),
        "黑球": (L - t.black_spot_from_top, half),
    }


def red_pack_positions(t: TableParams, rows: int = 5) -> list[Point]:
    """开球时 15 颗红球的位置（三角形摆放，顶点紧贴粉球后方）。"""
    spots = standard_spots(t)
    pink = spots["粉球"]
    d = t.ball_diameter
    gap = 0.35  # mm，避免合成图里完全相切导致分水岭不可分辨
    apex_x = pink[0] + d + gap
    out: list[Point] = []
    for i in range(rows):
        x = apex_x + i * (d * math.sin(math.radians(60)) + gap * 0.5)
        for j in range(i + 1):
            y = t.play_width / 2.0 + (j - i / 2.0) * (d + gap)
            out.append((x, y))
    return out


# --------------------------------------------------------------------------- #
# 像素 ↔ 台面坐标
# --------------------------------------------------------------------------- #
@dataclass
class QuadTransform:
    """用四边形（图像中的击球区四角）建立 mm 与像素的双向映射。"""

    quad_px: list[Point]              # 顺序：TL, TR, BR, BL（图像视角）
    play_length: float
    play_width: float
    _h_fwd: Matrix3 = field(init=False, repr=False)
    _h_inv: Matrix3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        src = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self._h_fwd = solve_homography(src, self.quad_px)
        self._h_inv = mat_inv(self._h_fwd)

    # ---- 基本换算 ----
    def table_to_px(self, p: Point) -> Point:
        return mat_apply(self._h_fwd, (p[0] / self.play_length, p[1] / self.play_width))

    def px_to_table(self, p: Point) -> Point:
        u, v = mat_apply(self._h_inv, p)
        return (u * self.play_length, v * self.play_width)

    def table_to_standard(self, p: Point) -> Point:
        """换算到"2000 宽"归一化台面坐标（用于与外部真值/旧标签对照）。"""
        k = STANDARD_WIDTH / self.play_length
        return (p[0] * k, p[1] * k)

    def standard_to_table(self, p: Point) -> Point:
        k = self.play_length / STANDARD_WIDTH
        return (p[0] * k, p[1] * k)

    @property
    def px_per_mm(self) -> float:
        """像素/毫米，取四条边的平均值（用于把毫米阈值换算到像素）。"""
        edges = [
            (0, 1, self.play_length),
            (1, 2, self.play_width),
            (2, 3, self.play_length),
            (3, 0, self.play_width),
        ]
        ratios = [
            geom.dist(self.quad_px[a], self.quad_px[b]) / mm
            for a, b, mm in edges
            if mm > 0
        ]
        return sum(ratios) / len(ratios) if ratios else 0.0

    def mm_to_px(self, mm: float) -> float:
        return mm * self.px_per_mm

    def px_to_mm(self, px: float) -> float:
        s = self.px_per_mm
        return px / s if s > 1e-9 else 0.0

    def scaled(self, factor: float) -> "QuadTransform":
        """分析分辨率下的四边形 → 原始分辨率（factor = 原图/分析图）。"""
        return QuadTransform(
            quad_px=[(x * factor, y * factor) for x, y in self.quad_px],
            play_length=self.play_length,
            play_width=self.play_width,
        )


def order_quad(points: Sequence[Point]) -> list[Point]:
    """把任意顺序的 4 点整理成 TL → TR → BR → BL（图像视角）。

    步骤：按质心角序排成环 → 找出属于"长边"的那一对边 → 让 u 轴（长边方向）
    指向右/下为正、v 轴（短边方向）指向下/右为正 → 由此确定 TL 起点。
    这样横放和竖放（旋转 90°）的台面都能得到一致映射。
    """
    pts = list(points)
    if len(pts) != 4:
        raise ValueError("需要 4 个角点")
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    ring = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    # 四条边：e0=ring0→ring1, e1=ring1→ring2, ...
    edges = [(ring[i], ring[(i + 1) % 4]) for i in range(4)]
    lengths = [geom.dist(a, b) for a, b in edges]
    # 长边是 0,2 还是 1,3？
    if lengths[0] + lengths[2] >= lengths[1] + lengths[3]:
        long_idx, short_idx = (0, 2), (1, 3)
    else:
        long_idx, short_idx = (1, 3), (0, 2)

    def extents(idx: tuple[int, int]) -> tuple[float, float]:
        a, b = edges[idx[0]]
        d = geom.sub(b, a)
        return (abs(d[0]), abs(d[1]))

    # 长边方向：优先指右（|dx| 更大），否则指下
    lx, ly = extents(long_idx)
    want_horizontal = lx >= ly
    idx = long_idx[0]
    a, b = edges[idx]
    d = geom.sub(b, a)
    if (want_horizontal and d[0] < 0) or (not want_horizontal and d[1] < 0):
        # 反向：把环倒过来（等价于沿反方向走）
        ring = [ring[0]] + ring[1:][::-1]
        edges = [(ring[i], ring[(i + 1) % 4]) for i in range(4)]
        lengths = [geom.dist(p, q) for p, q in edges]
        if lengths[0] + lengths[2] >= lengths[1] + lengths[3]:
            long_idx, short_idx = (0, 2), (1, 3)
        else:
            long_idx, short_idx = (1, 3), (0, 2)

    # 找到 TL：以长边为 u 轴、短边为 v 轴，取 u+v 最小的角
    def axis_vec(idx: tuple[int, int]) -> Point:
        # 取两条平行边里方向更"正"的一条
        for i in idx:
            a, b = edges[i]
            d = geom.unit(geom.sub(b, a))
            if (want_horizontal and abs(d[0]) >= abs(d[1])) or (
                not want_horizontal and abs(d[1]) >= abs(d[0])
            ):
                if d[0] > 1e-9 or (want_horizontal is False and d[1] > 1e-9):
                    return d
        # 兜底：第一条
        a, b = edges[idx[0]]
        return geom.unit(geom.sub(b, a))

    u_axis = axis_vec(long_idx)
    v_axis = axis_vec(short_idx)
    # 让 v 轴朝下（图像 y 增大）
    if v_axis[1] < 0:
        v_axis = (-v_axis[0], -v_axis[1])
    scores = [(p[0] * u_axis[0] + p[1] * u_axis[1] + p[0] * v_axis[0] + p[1] * v_axis[1], p) for p in ring]
    tl = min(scores, key=lambda s: s[0])[1]
    # 从 tl 出发沿 u 轴找 TR，沿 v 轴找 BL
    def nearest_towards(origin: Point, direction: Point) -> Point:
        best, best_score = None, -1e18
        for p in ring:
            if p == origin:
                continue
            d = geom.sub(p, origin)
            score = geom.dot(d, direction) - 0.5 * abs(geom.cross(geom.unit(d), direction)) * geom.length(d)
            if score > best_score:
                best, best_score = p, score
        assert best is not None
        return best

    tr = nearest_towards(tl, u_axis)
    bl = nearest_towards(tl, v_axis)
    br = next(p for p in ring if p not in (tl, tr, bl))
    return [tl, tr, br, bl]


@dataclass
class TableModel:
    """台面几何汇总：袋口 + 点位 + 变换 + 常用换算。"""

    params: TableParams
    transform: QuadTransform
    pockets: dict[str, Pocket] = field(init=False)
    ball_radius: float = field(init=False)

    def __post_init__(self) -> None:
        self.pockets = default_pockets(self.params)
        self.ball_radius = self.params.ball_diameter / 2.0

    # ---- 便捷：mm 世界里的常用量 ----
    @property
    def length(self) -> float:
        return self.params.play_length

    @property
    def width(self) -> float:
        return self.params.play_width

    def pocket_list(self) -> list[Pocket]:
        return list(self.pockets.values())

    def pocket_px(self, name: str) -> Point:
        return self.transform.table_to_px(self.pockets[name].center)

    def ball_radius_px(self) -> float:
        return self.transform.mm_to_px(self.ball_radius)

    def is_inside(self, p: Point, margin: float = 0.0) -> bool:
        r = self.ball_radius
        return (
            margin - r <= p[0] <= self.length - margin + r
            and margin - r <= p[1] <= self.width - margin + r
        )

    def pot_corridor(self, pocket: Pocket) -> float:
        """球心可通过的横向半宽（mm）：开口半宽 - 球半径。"""
        return max(pocket.aperture / 2.0 - self.ball_radius, 0.0)
