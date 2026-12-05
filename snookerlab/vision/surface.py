"""台面检测：四边形（含亚像素边缘）、袋口、遮挡度量、跨帧稳定。

为什么不用 minAreaRect 一步到位
-------------------------------
游戏窗口的台面边缘有抗锯齿与阴影，轮廓法（approxPolyDP）能给出±2~4px 的粗框；
本模块在此基础上做**沿法线的"台呢度"剖面扫描**，把四条边各自拟合到亚像素精度，
再求相邻边交点得到角点。球位精度直接受台面映射影响，这一步值得做细。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import geom
from ..geom import Point
from ..params import Params
from ..table import QuadTransform, order_quad
from .colors import estimate_felt, felt_distance
from .pixels import bilinear, crossing_between, sample_points

POCKET_NAMES = ("TL", "TM", "TR", "BR", "BM", "BL")


@dataclass
class Surface:
    """一帧的台面检测结果（坐标均为**分析分辨率**像素）。"""

    quad: list[Point]                    # TL, TR, BR, BL
    felt_hsv: tuple[int, int, int]
    coverage: float                      # 台呢掩膜占四边形面积
    blocked_ratio: float                 # 四边形内非台呢部分（已扣袋口）
    confidence: float
    pockets: dict[str, Point] = field(default_factory=dict)
    frame_shape: tuple[int, int] = (0, 0)
    quality_note: str = ""

    def transform(self, params: Params) -> QuadTransform:
        return QuadTransform(self.quad, params.table.play_length, params.table.play_width)

    def inset_quad(self, margin_px: float) -> list[Point]:
        return geom.inset_polygon(self.quad, margin_px)


# --------------------------------------------------------------------------- #
# 主检测
# --------------------------------------------------------------------------- #
def detect_surface(bgr: np.ndarray, params: Params) -> Surface | None:
    """检测台面四边形与袋口。看不清（覆盖不足/形状异常）时返回 None。"""
    vp = params.vision
    h, w = bgr.shape[:2]
    frame_area = float(h * w)
    felt = estimate_felt(bgr, vp)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dist = felt_distance(hsv, felt, vp)
    feltness = 1.0 - dist  # 越大越像台呢

    mask = ((dist < 0.55) & (hsv[..., 1] > max(20, vp.felt_min_sat * 0.5))).astype(np.uint8) * 255
    if vp.blur_ksize >= 3:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((vp.blur_ksize | 1, vp.blur_ksize | 1), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[best, cv2.CC_STAT_AREA])
    if area < frame_area * 0.05:
        return None  # 台面太小 → 多半是没对准/被遮挡

    comp = (labels == best).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    quad = _coarse_quad(contour)
    if quad is None:
        return None
    quad = order_quad(quad)

    # --- 两段式边缘精修 ---
    # 粗掩膜会把"库边"也算进台呢（两者色差小），所以先用内缩区域重新取台呢实色，
    # 再收紧明度/饱和度窗口，让"库边→台呢"的跃迁成为最外层的 0.5 穿越点。
    felt_core = _interior_felt(hsv, comp, quad)
    tight = _tight_copy(vp)
    tightness = 1.0 - felt_distance(hsv, felt_core, tight)
    refined = _refine_quad(tightness, quad, vp)
    if refined is not None:
        quad = refined
    # 合理性检查：长宽比
    a, b, c, d = quad
    long_side = max(geom.dist(a, b), geom.dist(b, c))
    short_side = max(min(geom.dist(a, b), geom.dist(b, c)), 1e-6)
    ratio = long_side / short_side
    if not (1.45 <= ratio <= 2.9):
        return None

    pockets = _find_pockets(bgr, hsv, felt_core, quad, vp)
    coverage, blocked = _coverage_metrics(comp, quad, pockets, vp)
    confidence = geom.clamp(coverage * (1.0 - blocked), 0.0, 1.0)
    note = ""
    if coverage < vp.min_surface_coverage:
        note = "台面覆盖不足"
    elif blocked > vp.occlusion_block_ratio:
        note = "台面被遮挡"
    return Surface(
        quad=quad,
        felt_hsv=felt_core,
        coverage=coverage,
        blocked_ratio=blocked,
        confidence=confidence,
        pockets=pockets,
        frame_shape=(h, w),
        quality_note=note,
    )


def _quad_short_side(quad: list[Point]) -> float:
    return min(
        geom.dist(quad[0], quad[3]), geom.dist(quad[1], quad[2]),
        geom.dist(quad[0], quad[1]), geom.dist(quad[2], quad[3]),
    )


def _tight_copy(vp: VisionParams) -> VisionParams:
    """收紧窗口的副本（用于区分台呢与同色系库边）。"""
    import copy

    tight = copy.copy(vp)
    tight.felt_val_window = max(int(vp.felt_val_window * 0.45), 18)
    tight.felt_sat_window = max(int(vp.felt_sat_window * 0.6), 25)
    tight.felt_hue_window = max(int(vp.felt_hue_window * 0.7), 8)
    return tight


def _interior_felt(hsv: np.ndarray, comp: np.ndarray, quad: list[Point]) -> tuple[int, int, int]:
    """从四边形内部（避开边缘 12%）重新取台呢实色，避免库边/阴影污染。"""
    h, w = comp.shape[:2]
    inner = np.zeros((h, w), np.uint8)
    cv2.fillPoly(
        inner,
        [np.array([[int(round(x)), int(round(y))] for x, y in geom.inset_polygon(quad, 0.12 * min(
            geom.dist(quad[0], quad[1]), geom.dist(quad[0], quad[3])))], np.int32)],
        255,
    )
    sel = (comp > 0) & (inner > 0)
    if sel.sum() < 200:
        sel = comp > 0
    if sel.sum() < 50:
        return FELT_FALLBACK
    # 取台呢实色只要统计量：隔行隔列抽样即可，几十万像素的全量 astype 很贵
    sel = sel[::2, ::2]
    px = hsv[::2, ::2][sel].astype(np.float32)
    # 色相用圆均值，避免 0/179 处取中位数取错
    rad = np.radians(px[:, 0] * 2.0)
    hue = (math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0) / 2.0
    return (
        int(round(hue)),
        int(np.median(px[:, 1])),
        int(np.median(px[:, 2])),
    )


def _coarse_quad(contour: np.ndarray) -> list[Point] | None:
    peri = cv2.arcLength(contour, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) == 4:
            return [(float(p[0][0]), float(p[0][1])) for p in approx]
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return [(float(p[0]), float(p[1])) for p in box]


def _refine_quad(feltness: np.ndarray, quad: list[Point], vp) -> list[Point] | None:
    """四条边分别找亚像素边界，再求交点。"""
    lines: list[tuple[Point, Point]] = []
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        edge_vec = geom.sub(b, a)
        edge_len = geom.length(edge_vec)
        if edge_len < 20:
            return None
        direction = geom.unit(edge_vec)
        normal = geom.perp(direction)  # 指向图像的某一侧
        short_side = min(geom.length(edge_vec), _quad_short_side(quad))
        pts: list[tuple[float, float]] = []  # (沿边参数 u, 沿法线的穿越位置)
        # 扫描范围要"向外少、向内多"：粗框是台呢+库边的外沿，真正要找到的是它的内边界
        outer = max(vp.edge_scan_px * 0.5, 0.012 * short_side)
        inner = max(vp.edge_scan_px * 1.8, 0.055 * short_side)
        offsets = np.linspace(-outer, inner, max(vp.edge_scan_steps * 2, 48))
        steps = int(vp.edge_scan_steps)
        us = 0.06 + 0.88 * (np.arange(steps) / max(steps - 1, 1))
        # 一次把四条边（2 个法线方向 × 全部扫描步）的采样点都算出来：逐条射线调用
        # sample_points 的 Python 开销能占掉整个台面检测的一半
        both = np.concatenate([offsets, -offsets])
        bx = a[0] + (b[0] - a[0]) * us
        by = a[1] + (b[1] - a[1]) * us
        grid = sample_points(
            feltness,
            bx[:, None] + normal[0] * both[None, :],
            by[:, None] + normal[1] * both[None, :],
        )
        n_off = len(offsets)
        for k in range(steps):
            u = float(us[k])
            # 从外侧向内侧扫描：先看哪一侧"不像台呢"
            samples = []
            row = grid[k]
            for sign_slice in (slice(0, n_off), slice(n_off, None)):
                vals = row[sign_slice]
                signs = 1.0 if sign_slice.start == 0 else -1.0
                prof = list(zip((offsets * signs).tolist(), vals.tolist()))
                samples.append(prof)
            # 选择"外侧值低、往内侧升高"的那个方向
            chosen = None
            for prof in samples:
                if prof[0][1] < 0.35 and prof[-1][1] > 0.65:
                    chosen = prof
                    break
            if chosen is None:
                continue
            # 从外到内找第一次越过 0.5
            for j in range(len(chosen) - 1):
                v0 = chosen[j][1]
                v1 = chosen[j + 1][1]
                if v0 < 0.5 <= v1:
                    t = crossing_between(v0, v1, 0.5)
                    offset = chosen[j][0] + t * (chosen[j + 1][0] - chosen[j][0])
                    pts.append((u, offset))
                    break
        if len(pts) < 6:
            return None
        # 稳健直线拟合：offset = p0 + slope*(u-0.5)，做一次离群剔除
        us = np.array([p[0] for p in pts], dtype=np.float64)
        os_ = np.array([p[1] for p in pts], dtype=np.float64)
        # 以 u=0.5 为中心回归，这样 intercept 就是中点处的偏移
        slope, intercept = _robust_line(us - 0.5, os_)
        if slope is None:
            return None
        p0 = geom.add(geom.lerp(a, b, 0.5), geom.mul(normal, intercept))
        p1 = geom.add(geom.lerp(a, b, 1.0), geom.mul(normal, slope * 0.5 + intercept))
        lines.append((p0, p1))

    corners: list[Point] = []
    for i in range(4):
        l1 = lines[(i - 1) % 4]
        l2 = lines[i]
        hit = geom.segment_intersection(
            l1[0], geom.add(l1[0], geom.mul(geom.sub(l1[1], l1[0]), 10.0)),
            l2[0], geom.add(l2[0], geom.mul(geom.sub(l2[1], l2[0]), 10.0)),
        )
        if hit is None:
            return None
        corners.append(hit[0])
    return order_quad(corners)


def _robust_line(xs: np.ndarray, ys: np.ndarray) -> tuple[float | None, float]:
    """一次离群剔除的直线拟合。返回 (斜率, 截距)。"""
    if len(xs) < 4:
        return None, 0.0
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = np.abs(ys - (slope * xs + intercept))
    keep = resid <= max(2.0 * np.median(resid), 1.5)
    if keep.sum() < 4:
        return None, 0.0
    slope, intercept = np.polyfit(xs[keep], ys[keep], 1)
    return float(slope), float(intercept)


def _find_pockets(
    bgr: np.ndarray,
    hsv: np.ndarray,
    felt: tuple[int, int, int],
    quad: list[Point],
    vp,
) -> dict[str, Point]:
    """在预期位置附近找"暗块"作为袋口；找不到就用几何默认值。"""
    tl, tr, br, bl = quad
    length = geom.dist(tl, tr)
    width = geom.dist(tl, bl)
    expected = {
        "TL": tl,
        "TR": tr,
        "BR": br,
        "BL": bl,
        "TM": geom.lerp(tl, tr, 0.5),
        "BM": geom.lerp(bl, br, 0.5),
    }
    v = hsv[..., 2].astype(np.float32)
    felt_v = float(felt[2])
    win = max(int(0.035 * length), 6)
    out: dict[str, Point] = {}
    for name, pos in expected.items():
        x0 = int(max(pos[0] - win, 0))
        x1 = int(min(pos[0] + win, bgr.shape[1]))
        y0 = int(max(pos[1] - win, 0))
        y1 = int(min(pos[1] + win, bgr.shape[0]))
        best = None
        if x1 - x0 > 3 and y1 - y0 > 3:
            patch = v[y0:y1, x0:x1]
            dark = patch < (felt_v - max(35.0, vp.felt_val_window * 0.6))
            if dark.sum() >= 6:
                ys, xs = np.nonzero(dark)
                best = (x0 + float(xs.mean()), y0 + float(ys.mean()))
        out[name] = best if best is not None else pos
    return out


def _coverage_metrics(
    comp: np.ndarray, quad: list[Point], pockets: dict[str, Point], vp
) -> tuple[float, float]:
    """coverage=台呢占比；blocked=四边形内非台呢且非袋口部分的比例。"""
    h, w = comp.shape
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [np.array([[int(round(x)), int(round(y))] for x, y in quad], np.int32)], 255)
    inside = poly > 0
    total = float(inside.sum())
    if total < 1:
        return 0.0, 1.0
    felt_inside = float(((comp > 0) & inside).sum())
    # 袋口区域从"非台呢"里扣除
    excluded = np.zeros((h, w), bool)
    for pos in pockets.values():
        rr = int(max(4.0, np.sqrt(total) * 0.02))
        cv2.circle(excluded.view(np.uint8), (int(round(pos[0])), int(round(pos[1]))), rr, 1, -1)
    blocked = float((inside & (comp == 0) & (~excluded)).sum())
    return felt_inside / total, blocked / total


# --------------------------------------------------------------------------- #
# 跨帧稳定
# --------------------------------------------------------------------------- #
@dataclass
class SurfaceTracker:
    """台面锁定：小抖动做 EMA 平滑；大跳变（窗口移动）连续确认后才接受。

    这样逐帧的四边形/袋口抖动不会传导到球位映射上，而窗口真的被拖动时
    又能在几帧内跟上。
    """

    ema_alpha: float = 0.30
    move_tolerance: float = 0.012   # 相对画面对角线
    accept_after: int = 8

    def __post_init__(self) -> None:
        """允许直接传 VisionParams（`SurfaceTracker(params.vision)`）。"""
        vp = self.ema_alpha
        if not isinstance(vp, (int, float)):
            self.ema_alpha = float(getattr(vp, "surface_ema_alpha", 0.30))
            self.move_tolerance = float(getattr(vp, "surface_move_tolerance", 0.012))
            self.accept_after = int(getattr(vp, "surface_accept_after", 8))
    _quad: list[Point] | None = None
    _felt: tuple[int, int, int] | None = None
    _reject: int = 0
    _last: Surface | None = None

    def update(self, surface: Surface | None) -> Surface | None:
        if surface is None:
            return self._last
        if self._quad is None:
            self._quad = list(surface.quad)
            self._felt = surface.felt_hsv
            self._last = _with_quad(surface, self._quad)
            return self._last

        diag = float(np.hypot(*surface.frame_shape))
        move = float(
            np.mean([geom.dist(a, b) for a, b in zip(surface.quad, self._quad)]) / max(diag, 1e-6)
        )
        if move <= self.move_tolerance:
            self._quad = [
                geom.lerp(old, new, self.ema_alpha) for old, new in zip(self._quad, surface.quad)
            ]
            self._reject = 0
            if self._felt is not None:
                self._felt = _blend_felt(self._felt, surface.felt_hsv, 0.2)
        else:
            self._reject += 1
            if self._reject >= self.accept_after:
                self._quad = list(surface.quad)
                self._felt = surface.felt_hsv
                self._reject = 0
        self._last = _with_quad(surface, self._quad, self._felt)
        return self._last

    def reset(self) -> None:
        self._quad = None
        self._felt = None
        self._reject = 0
        self._last = None

    @property
    def locked(self) -> bool:
        return self._quad is not None


def _with_quad(
    surface: Surface, quad: list[Point], felt: tuple[int, int, int] | None = None
) -> Surface:
    return Surface(
        quad=list(quad),
        felt_hsv=felt if felt is not None else surface.felt_hsv,
        coverage=surface.coverage,
        blocked_ratio=surface.blocked_ratio,
        confidence=surface.confidence,
        pockets=_scale_pockets(surface.pockets, surface.quad, quad),
        frame_shape=surface.frame_shape,
        quality_note=surface.quality_note,
    )


def _scale_pockets(
    pockets: dict[str, Point], old_quad: list[Point], new_quad: list[Point]
) -> dict[str, Point]:
    """袋口跟着四边形一起走：用四边形归一化坐标换算。"""
    if not pockets or old_quad == new_quad:
        return dict(pockets)
    out: dict[str, Point] = {}
    for name, p in pockets.items():
        u, v = _quad_uv(p, old_quad)
        out[name] = _uv_quad(u, v, new_quad)
    return out


def _quad_uv(p: Point, quad: list[Point]) -> tuple[float, float]:
    """点在四边形内的归一化坐标（双线性近似）。"""
    tl, tr, br, bl = quad
    ex = geom.sub(tr, tl)
    ey = geom.sub(bl, tl)
    det = ex[0] * ey[1] - ex[1] * ey[0]
    d = geom.sub(p, tl)
    if abs(det) < 1e-9:
        return 0.0, 0.0
    u = (d[0] * ey[1] - d[1] * ey[0]) / det
    v = (ex[0] * d[1] - ex[1] * d[0]) / det
    return u, v


def _uv_quad(u: float, v: float, quad: list[Point]) -> Point:
    tl, tr, br, bl = quad
    top = geom.lerp(tl, tr, u)
    bottom = geom.lerp(bl, br, u)
    return geom.lerp(top, bottom, v)


def _blend_felt(
    old: tuple[int, int, int], new: tuple[int, int, int], alpha: float
) -> tuple[int, int, int]:
    dh = geom.wrap180(new[0] - old[0]) * alpha
    return (
        int(round((old[0] + dh) % 180)),
        int(round(old[1] + (new[1] - old[1]) * alpha)),
        int(round(old[2] + (new[2] - old[2]) * alpha)),
    )
