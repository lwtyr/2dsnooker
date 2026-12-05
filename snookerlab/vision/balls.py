"""球检测：球掩膜 → 连通域 → （粘连簇分水岭）→ 核心色分类 → 亚像素圆拟合。

为什么这样切
------------
* 不用"每种颜色一个阈值掩膜"：棕球/红球、绿球/台呢、白球/高光在真实截图里会互相
  混叠。改成"先找**不像台呢**的块"，再按块的核心中位色分类。
* 粘连（开球球堆）必须单独处理：面积 > 1.75 个球 → 分水岭切开；
  切出来的每一块再各自做射线边缘拟合；红球堆额外做**三角形晶格拟合**，
  因为 15 颗红球本来就摆在晶格上，拟合晶格比逐球局部拟合更准。
* 亚像素：沿射线找"台呢度"的半程穿越点（双线性插值），再对边缘点做 Kåsa 圆拟合。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .. import geom
from ..geom import Point
from ..params import Params
from .colors import classify_hsv, color_consistency, felt_distance, palette_mask
from .pixels import bilinear, crossing_between, sample_points
from .surface import Surface


@dataclass
class Detection:
    """一颗检出的球（分析分辨率像素坐标）。"""

    color: str
    pos: Point
    radius: float
    score: float
    refined: bool = False
    from_cluster: bool = False
    label: int = -1


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def detect_balls(bgr: np.ndarray, surface: Surface, params: Params) -> list[Detection]:
    """从一帧图像里找出所有球（颜色 + 亚像素圆心 + 半径）。

    流程：台呢距离掩膜 → 开运算去噪 → 连通域 → 单球直接测 / 粘连块分水岭切分 →
    形状与颜色一致性过滤 → 红球堆晶格校正。
    所有逐球计算都在该连通域的局部窗口里做：整幅 1600×900 上的 `nonzero` 一次要
    1 ms 上下，缩到 30×30 的窗口后基本免费。
    """
    vp = params.vision
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    felt = surface.felt_hsv
    dist = felt_distance(hsv, felt, vp)
    feltness = (1.0 - dist).astype(np.float32)
    tf = surface.transform(params)
    r_phys = tf.mm_to_px(params.table.ball_diameter / 2.0)

    # --- 球掩膜：不像台呢 + 在台面内 + 不在袋口里 ---
    mask = (dist > 0.5).astype(np.uint8)
    quad = surface.inset_quad(max(r_phys * 0.55, 2.0))
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.array([[int(round(x)), int(round(y))] for x, y in quad], np.int32)], 1)
    mask &= inside
    discs = _pocket_discs(surface, params, r_phys)
    for cx, cy, rr in discs:
        cv2.circle(mask, (int(round(cx)), int(round(cy))), int(rr), 0, -1)
    k3 = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    # 再腐蚀一圈：`dist > 0.5` 的判据落在抗锯齿过渡带的外缘，掩膜半径会比真球半径
    # 大 10%~17%（球越小越明显），相邻球的外晕因此贴在一起，分水岭拿不到"每球一峰"
    # 的结构。腐蚀一圈后缝隙重新出现，面积/半径的估计在各处保持同一尺度。
    mask = cv2.erode(mask, k3)
    # 注意：这里刻意不做闭运算。相切两球之间的台呢缝隙往往只有 1~2 px，闭运算会把
    # 整堆球填成一个实心块，距离变换就失去了"每球一个峰"的结构（两球粘连也会并成
    # 一块），后面的分水岭便无从下手。掩膜里的高光空洞对面积估计影响很小。

    n, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return []

    a1 = math.pi * r_phys * r_phys
    comps: list[int] = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 0.30 * a1:
            continue
        if stats[i, cv2.CC_STAT_WIDTH] < 3 or stats[i, cv2.CC_STAT_HEIGHT] < 3:
            continue
        comps.append(i)

    # --- 实测球半径（用单球块的面积估计），与物理换算互相对照 ---
    radii = [
        math.sqrt(float(stats[i, cv2.CC_STAT_AREA]) / math.pi)
        for i in comps
        if 0.35 * a1 <= float(stats[i, cv2.CC_STAT_AREA]) <= 1.8 * a1
    ]
    r_use = r_phys
    if len(radii) >= 2:
        med = float(np.median(radii))
        if 0.62 * r_phys <= med <= 1.45 * r_phys:
            r_use = med
    a1 = math.pi * r_use * r_use

    detections: list[Detection] = []
    red_cluster_dets: list[Detection] = []
    solid_blobs: list[tuple[int, tuple[int, int, int, int]]] = []
    pack_fitted = False

    for i in comps:
        area = float(stats[i, cv2.CC_STAT_AREA])
        win = _component_window(stats, i, (h, w))
        if win is None:
            continue
        x0, y0, x1, y1 = win
        win_hsv = hsv[y0:y1, x0:x1]
        win_felt = feltness[y0:y1, x0:x1]
        win_mask = labels[y0:y1, x0:x1] == i
        origin = (float(x0), float(y0))
        if _mostly_in_pocket(win_mask, origin, discs):
            continue  # 袋口/库边残留，不是球
        cw = float(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0)
        ch = float(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0)
        if _pocket_debris((cw, ch), area, a1, discs, params):
            continue
        k = max(1, int(round(area / a1)))
        if k <= 1:
            ys, xs = np.nonzero(win_mask)
            det = _detect_single(
                win_hsv, win_felt, win_mask, ys, xs, origin, r_use, felt, params
            )
            if det is not None:
                detections.append(det)
        else:
            pieces = _split_cluster(win_mask, k, r_use)
            multi_ball = any(px.size > 1.8 * a1 for _py, px in pieces)
            for ys, xs in pieces:
                if ys.size > 1.8 * a1:
                    continue  # 这一块跨了多颗球，位置不可信（交给下面的晶格拟合）
                det = _detect_cluster_piece(
                    win_hsv, win_felt, win_mask, ys, xs, origin, r_use, felt, params
                )
                if det is None:
                    continue
                detections.append(det)
                if det.color == "红球":
                    red_cluster_dets.append(det)
            if multi_ball and area >= 4.0 * a1:
                solid_blobs.append((i, win))

    # 未被亚像素细化的球（如球堆内部的球）沿用掩膜面积推出的半径，会系统性偏大
    # （掩膜阈值 0.5 落在抗锯齿过渡区之外）。若同帧已有足够多精细拟合结果，就用
    # 它们的中位半径统一校正，半径只影响接触圆与切分判据，一致性比绝对值更重要。
    fit_radii = [d.radius for d in detections if d.refined]
    if len(fit_radii) >= 3:
        r_fit = float(np.median(fit_radii))
        if 0.7 * r_use <= r_fit <= 1.3 * r_use:
            detections = [
                d if d.refined else Detection(d.color, d.pos, r_fit, d.score,
                                              refined=False, from_cluster=d.from_cluster,
                                              label=d.label)
                for d in detections
            ]
            r_use = r_fit

    if solid_blobs:
        # 相切球堆在中小分辨率下是一整块实心区域，分水岭切不出单球 —— 直接按三角
        # 晶格模板把这堆球"摆"回去，再让外圈球用射线拟合拉回亚像素。
        red_mask = palette_mask(hsv, "红球")
        d_px = tf.mm_to_px(params.table.ball_diameter)
        max_red = params.vision.max_balls_per_color.get("红球", 15)
        pad = int(math.ceil(2.4 * r_use))
        for comp_idx, (x0, y0, x1, y1) in solid_blobs:
            blob_mask = labels[y0:y1, x0:x1] == comp_idx
            win_hsv = hsv[y0:y1, x0:x1]
            win_felt = feltness[y0:y1, x0:x1]
            k_blob = max(2, int(round(int(blob_mask.sum()) / a1)))
            blob_full = np.zeros(hsv.shape[:2], dtype=np.uint8)
            blob_full[y0:y1, x0:x1] = blob_mask.astype(np.uint8) * 255
            sites = _fit_pack_lattice(
                blob_full, red_mask, (x0, y0, x1, y1), k_blob, r_use, d_px, tf, params
            )
            pack_fitted = pack_fitted or len(sites) >= 3
            # 晶格拟合是对整堆球的整体解算，位置比"分块质心"可靠得多。先清掉晶格
            # 球盘范围内的"非实测"检测（实心球堆边缘的球，掩膜是月牙，质心会往球堆
            # 内侧偏好几像素），它们如果留着会把 15 个名额占满。
            for px in sites:
                for d in list(detections):
                    if geom.dist(d.pos, px) >= 0.8 * r_use:
                        continue
                    if d.refined and d.color == "红球":
                        continue      # 真正做过射线拟合的，位置可信
                    detections.remove(d)

            kept: list[Point] = []
            for px in sites:
                if sum(1 for d in detections if d.color == "红球") >= max_red:
                    break
                measured = next(
                    (
                        d
                        for d in detections
                        if d.color == "红球" and d.refined and geom.dist(d.pos, px) < 0.8 * r_use
                    ),
                    None,
                )
                if measured is not None:
                    kept.append(measured.pos)
                    continue
                center, radius, refined = px, r_use, False
                # 晶格只给了"球堆整体"该放在哪：外圈球的边缘还看得见，用射线拟合把它
                # 们拉到亚像素；内圈球的射线会直接穿进邻球（找不到台呢穿越点）被自动
                # 丢掉，保持晶格位置。
                if params.vision.subpixel_refine:
                    ix0 = max(int(px[0]) - pad, 0)
                    iy0 = max(int(px[1]) - pad, 0)
                    ix1 = min(int(px[0]) + pad + 1, h)
                    iy1 = min(int(px[1]) + pad + 1, h)
                    if ix1 - ix0 >= 5 and iy1 - iy0 >= 5:
                        win_f = feltness[iy0:iy1, ix0:ix1]
                        win_b = blob_full[iy0:iy1, ix0:ix1] > 0
                        # 内圈球的窗口里几乎全是球体（没有台呢），电平估计不可靠，
                        # 射线拟合会给出乱七八糟的圆心 —— 直接跳过，保持晶格位置
                        fit = None
                        if float((~win_b).mean()) >= 0.15:
                            fit = _refine_by_rays(
                                win_f, win_b, (px[0] - ix0, px[1] - iy0), r_use,
                                n_rays=params.vision.ball_edge_rays,
                            )
                        if fit is not None:
                            (fx, fy), fr, n_pts, _rms = fit
                            # 只接受"几乎没挪窝、半径也合理"的修正；球堆里可用边缘少，
                            # 拟合一旦跑偏就会把相邻两颗球并到一起
                            if (
                                n_pts >= 12
                                and 0.75 * r_use <= fr <= 1.30 * r_use
                                and math.hypot(fx - (px[0] - ix0), fy - (px[1] - iy0)) <= 0.45 * r_use
                            ):
                                center = (fx + ix0, fy + iy0)
                                radius, refined = fr, True
                detections.append(
                    Detection("红球", center, radius, 0.6 if refined else 0.55,
                              refined=refined, from_cluster=True, label=-3)
                )
                kept.append(center)

            # 贴着球堆的彩球（最常见的是粉球）：把晶格球盘挖掉后剩下的连通块，若面积
            # 像一颗球、颜色也纯，就当成一颗球收进来。粉球与球堆相切，掩膜上属于同
            # 一个连通域，分块那一步会把它当成"跨多球的碎块"扔掉。
            if kept and params.vision.pack_residual_ball:
                covered = np.zeros(blob_mask.shape, np.uint8)
                for c in kept:
                    cv2.circle(
                        covered,
                        (int(round(c[0] - x0)), int(round(c[1] - y0))),
                        max(int(round(0.92 * r_use)), 2),
                        1,
                        -1,
                    )
                resid = (blob_mask & (covered == 0)).astype(np.uint8)
                n2, lab2, st2, _c2 = cv2.connectedComponentsWithStats(resid, 8)
                for j in range(1, n2):
                    area_j = float(st2[j, cv2.CC_STAT_AREA])
                    if not (0.35 * a1 <= area_j <= 1.7 * a1):
                        continue
                    bw_j = int(st2[j, cv2.CC_STAT_WIDTH])
                    bh_j = int(st2[j, cv2.CC_STAT_HEIGHT])
                    if bw_j < 3 or bh_j < 3 or max(bw_j, bh_j) > 1.9 * min(bw_j, bh_j):
                        continue
                    ys2, xs2 = np.nonzero(lab2 == j)
                    ctr = (float(xs2.mean()) + x0, float(ys2.mean()) + y0)
                    if any(geom.dist(d.pos, ctr) < 0.5 * r_use for d in detections):
                        continue
                    det = _detect_cluster_piece(
                        win_hsv, win_felt, blob_mask, ys2, xs2,
                        (float(x0), float(y0)), r_use, felt, params,
                    )
                    if det is not None and det.color != "红球":
                        detections.append(det)

    detections = _filter_detections(detections, r_use, surface, params, tf)
    max_red = params.vision.max_balls_per_color.get("红球", 15)
    # 已经按晶格整体拟合过球堆时，位置就是最终解，不再做"按当前检测点反推晶格再
    # 吸附"的后处理 —— 那些偏心的分块质心会把反推出来的晶格拉偏。
    if not pack_fitted and sum(1 for d in detections if d.color == "红球") >= 6:
        detections = _snap_red_rack(detections, tf, params)
        if sum(1 for d in detections if d.color == "红球") < max_red:
            detections = _complete_red_pack(
                detections, palette_mask(hsv, "红球"), tf, params, r_use
            )
    return detections


def _component_window(
    stats: np.ndarray, idx: int, shape: tuple[int, int], pad: int = 2
) -> tuple[int, int, int, int] | None:
    """连通域的外接矩形（略微外扩），用于把逐球计算限制在小窗口里。"""
    h, w = shape
    x = int(stats[idx, cv2.CC_STAT_LEFT])
    y = int(stats[idx, cv2.CC_STAT_TOP])
    bw = int(stats[idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + bw + pad, w), min(y + bh + pad, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- #
# 单球
# --------------------------------------------------------------------------- #
def _detect_single(
    win_hsv: np.ndarray,
    win_felt: np.ndarray,
    win_mask: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    origin: Point,
    r_use: float,
    felt: tuple[int, int, int],
    params: Params,
) -> Detection | None:
    vp = params.vision
    lc = (float(xs.mean()), float(ys.mean()))
    color, conf = _classify_core(win_hsv, win_mask, lc, r_use, felt)
    if color is None:
        return None

    # 形状检查：太不圆的多半是阴影/库边碎片
    if _circularity(win_mask) < vp.ball_min_circularity * 0.8:
        return None
    if _color_fraction(win_hsv, ys, xs, color, felt) < 0.45:
        return None

    center = (lc[0] + origin[0], lc[1] + origin[1])
    radius = r_use
    refined = False
    score = conf
    if vp.subpixel_refine:
        fit = _refine_by_rays(win_felt, win_mask, lc, r_use, n_rays=vp.ball_edge_rays)
        if fit is not None:
            (cx, cy), r, n_pts, rms = fit
            if n_pts >= 8 and 0.55 * r_use <= r <= 1.5 * r_use:
                center = (cx + origin[0], cy + origin[1])
                radius, refined = r, True
                score *= geom.clamp(1.0 - rms / max(r_use, 1e-6) * 2.0, 0.4, 1.0)
    return Detection(color, center, radius, score, refined=refined, label=-1)


def _detect_cluster_piece(
    win_hsv: np.ndarray,
    win_felt: np.ndarray,
    win_mask: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    origin: Point,
    r_use: float,
    felt: tuple[int, int, int],
    params: Params,
) -> Detection | None:
    if xs.size < 0.35 * math.pi * r_use * r_use:
        return None
    lc = (float(xs.mean()), float(ys.mean()))
    color, conf = _classify_core(win_hsv, win_mask, lc, r_use, felt, piece=(ys, xs))
    if color is None:
        return None
    if _color_fraction(win_hsv, ys, xs, color, felt) < 0.40:
        return None
    center = (lc[0] + origin[0], lc[1] + origin[1])
    radius = r_use
    refined = False
    # 只用"贴着背景的那部分外缘"做拟合；球堆内部的球可用点不够 → 退回质心
    fit = _refine_by_rays(
        win_felt, win_mask, lc, r_use, n_rays=max(12, params.vision.ball_edge_rays // 2),
        piece_mask=(ys, xs),
    )
    if fit is not None:
        (cx, cy), r, n_pts, _rms = fit
        if n_pts >= 10 and 0.6 * r_use <= r <= 1.45 * r_use:
            center = (cx + origin[0], cy + origin[1])
            radius, refined = r, True
    return Detection(
        color, center, radius, conf * (1.0 if refined else 0.85),
        refined=refined, from_cluster=True,
    )


def _classify_core(
    win_hsv: np.ndarray,
    win_mask: np.ndarray,
    local_center: Point,
    r_use: float,
    felt: tuple[int, int, int],
    piece: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[str | None, float]:
    """取球心附近像素的中位色（色相用圆均值）做分类。窗口坐标。"""
    h, w = win_hsv.shape[:2]
    cx, cy = local_center
    if piece is not None:
        ys, xs = piece
        px = win_hsv[ys, xs].astype(np.float32)
        rr = (xs - cx) ** 2 + (ys - cy) ** 2
        sel = rr <= (0.62 * r_use) ** 2
        if int(sel.sum()) < 6:
            sel = rr <= (0.85 * r_use) ** 2
        px = px[sel]
    else:
        x0 = max(int(cx - r_use), 0)
        x1 = min(int(cx + r_use + 1), w)
        y0 = max(int(cy - r_use), 0)
        y1 = min(int(cy + r_use + 1), h)
        if x1 <= x0 or y1 <= y0:
            return None, 0.0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sub_mask = win_mask[y0:y1, x0:x1].astype(bool)
        rr = (xx - cx) ** 2 + (yy - cy) ** 2
        sel = sub_mask & (rr <= (0.62 * r_use) ** 2)
        if int(sel.sum()) < 6:
            sel = sub_mask & (rr <= (0.85 * r_use) ** 2)
        px = win_hsv[y0:y1, x0:x1][sel].astype(np.float32)
    if px.shape[0] < 4:
        return None, 0.0
    hue_rad = np.radians(px[:, 0] * 2.0)  # OpenCV H 0~179 → 0~358 度
    hx = float(np.cos(hue_rad).mean())
    hy = float(np.sin(hue_rad).mean())
    hue = (math.degrees(math.atan2(hy, hx)) % 360.0) / 2.0
    sat = float(np.median(px[:, 1]))
    val = float(np.median(px[:, 2]))
    return classify_hsv((hue, sat, val), felt)


def _color_fraction(
    win_hsv: np.ndarray, ys: np.ndarray, xs: np.ndarray, color: str, felt: tuple[int, int, int]
) -> float:
    """给定像素与该颜色的吻合比例（用于否决"高光/阴影冒充球"）。"""
    if xs.size == 0:
        return 0.0
    return color_consistency(win_hsv[ys, xs], color, felt)


def _pocket_discs(surface: Surface, params: Params, r_phys: float) -> list[tuple[float, float, float]]:
    """袋口排除盘的（中心 x, 中心 y, 半径），全局坐标。"""
    tf = surface.transform(params)
    out = []
    for name, pos in surface.pockets.items():
        aperture_mm = (
            params.table.corner_aperture if name in ("TL", "TR", "BR", "BL")
            else params.table.middle_aperture
        )
        out.append((float(pos[0]), float(pos[1]), max(r_phys * 1.6, tf.mm_to_px(aperture_mm) * 0.72)))
    return out


def _pocket_debris(
    centroid: Point,
    area: float,
    ball_area: float,
    discs: list[tuple[float, float, float]],
    params: Params,
) -> bool:
    """袋口处的深色块是否只是袋口/库边的碎片。

    袋口本身是靠近黑的洞，形状又贴着库边，很容易被当成黑球（实测就是这样：袋口残块
    的面积约为 2 颗球）。判据：离袋口足够近 **并且** 明显大于一颗球。真正悬在袋口的
    黑球面积仍是一颗球大小，不会被误杀。
    """
    vp = params.vision
    near = min(
        (math.hypot(centroid[0] - cx, centroid[1] - cy) / max(r, 1e-6)
         for cx, cy, r in discs),
        default=1e9,
    )
    if near > vp.pocket_debris_reach:
        return False
    return area > vp.pocket_debris_area * ball_area


def _mostly_in_pocket(
    win_mask: np.ndarray, origin: Point, discs: list[tuple[float, float, float]]
) -> bool:
    """连通域是否大部分落在袋口排除区里（袋口残留/库边碎片直接丢弃）。"""
    ys, xs = np.nonzero(win_mask)
    if xs.size == 0:
        return True
    gx = xs + origin[0]
    gy = ys + origin[1]
    inside = np.zeros(xs.shape, dtype=bool)
    for cx, cy, r in discs:
        inside |= (gx - cx) ** 2 + (gy - cy) ** 2 <= r * r
    return bool(inside.mean() > 0.5)


def _circularity(win_mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(
        win_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri <= 1e-6:
        return 0.0
    return float(4.0 * math.pi * area / (peri * peri))


# --------------------------------------------------------------------------- #
# 亚像素边缘圆拟合
# --------------------------------------------------------------------------- #
def _refine_by_rays(
    win_felt: np.ndarray,
    win_mask: np.ndarray,
    local_center: Point,
    r0: float,
    *,
    n_rays: int = 24,
    piece_mask: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Point, float, int, float] | None:
    """从球心向四周发射射线，找"台呢度"的中间电平穿越点，再拟合圆。

    返回 (圆心, 半径, 有效点数, 残差)；全部是窗口坐标。
    """
    h, w = win_felt.shape[:2]
    cx, cy = local_center

    # 分块 mask 只在窗口里出现，用一张小布尔图做成员判断，避免逐射线线性查找
    if piece_mask is not None:
        pk_ys, pk_xs = piece_mask
        piece_sel = np.zeros(win_felt.shape, dtype=bool)
        piece_sel[pk_ys, pk_xs] = True
    else:
        piece_sel = None

    # 电平：球内取中位，背景取窗口里非球像素的中位 → 边缘取两者中点
    if piece_sel is None:
        in_ys, in_xs = np.nonzero(win_mask)
        core_vals = win_felt[in_ys, in_xs]
    else:
        in_ys, in_xs = pk_ys, pk_xs
        core_vals = win_felt[pk_ys, pk_xs]
    # 只用圆心附近 0.6r 的像素定"球内电平"：球缘像素是过渡色，会把电平抬高，
    # 进而把量出来的边缘推外（实测会偏大 0.2~0.3 px）
    if core_vals.size:
        near = ((in_xs - cx) ** 2 + (in_ys - cy) ** 2) <= (0.6 * r0) ** 2
        if int(near.sum()) >= 8:
            core_vals = core_vals[near]
    core_level = float(np.median(core_vals)) if core_vals.size else 0.0
    bg_vals = win_felt[~win_mask]
    bg_level = float(np.median(bg_vals)) if bg_vals.size >= 12 else 1.0
    level = 0.5 * (core_level + bg_level)
    # 电平必须落在球内外之间，否则说明这片区域没有可用背景
    if not (min(core_level, bg_level) - 1e-3 < level < max(core_level, bg_level) + 1e-3):
        return None

    points: list[Point] = []
    ts = np.arange(max(r0 * 0.35, 1.5), r0 * 1.6, 0.25)
    if len(ts) < 4:
        return None
    angles = 2.0 * math.pi * np.arange(n_rays) / n_rays
    ca_all = np.cos(angles)
    sa_all = np.sin(angles)
    # 所有射线一次性双线性采样：逐条调用 sample_points 的 Python 开销是主要成本
    grid = sample_points(
        win_felt,
        cx + np.outer(ca_all, ts),
        cy + np.outer(sa_all, ts),
    )
    for i in range(n_rays):
        ca = float(ca_all[i])
        sa = float(sa_all[i])
        vals = grid[i]
        # 从球心往外走：球内"台呢度"低 → 台呢上高，因此找 level 的**上升**穿越
        edge_t = _first_rise(vals, ts, level)
        if edge_t is None:
            continue
        # 局部电平校正：球的立体阴影让**边缘处**的色调明显比球心暗，用球心电平会
        # 把边缘系统性推到外侧（实测偏大 0.3 px）。这里在初判位置的两侧各取一小段
        # 平台，用它们的中点重新定电平，再找一次穿越 —— 相当于"边缘 = 一半覆盖"。
        inner_v = _segment_median(vals, ts, edge_t - 3.0, edge_t - 1.0)
        outer_v = _segment_median(vals, ts, edge_t + 1.0, edge_t + 3.0)
        if inner_v is not None and outer_v is not None and abs(outer_v - inner_v) > 0.15:
            local = 0.5 * (inner_v + outer_v)
            edge_t = _first_rise(vals, ts, local) or edge_t
        if edge_t <= 0.35 * r0:
            continue
        ex = cx + edge_t * ca
        ey = cy + edge_t * sa
        if ex < 1 or ey < 1 or ex > w - 2 or ey > h - 2:
            continue
        # 内侧一点必须属于这颗球（避免量到旁边的球/库边）
        check_t = max(edge_t - 1.6, 1.0)
        ix = int(round(cx + check_t * ca))
        iy = int(round(cy + check_t * sa))
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        if piece_sel is not None:
            if not piece_sel[iy, ix]:
                continue
        elif not win_mask[iy, ix]:
            continue
        points.append((ex, ey))
    if len(points) < 8:
        return None
    fit = _robust_circle(points)
    if fit is None:
        return None
    (fx, fy, fr), rms = fit
    # 用新圆心再迭代一次
    points2: list[Point] = []
    for (px, py) in points:
        v = math.hypot(px - fx, py - fy)
        if v > 1e-6:
            points2.append((fx + (px - fx) / v * fr, fy + (py - fy) / v * fr))
    fit2 = _robust_circle(points2)
    if fit2 is not None:
        (fx, fy, fr), rms = fit2
    return (fx, fy), fr, len(points), rms


def _first_rise(vals: np.ndarray, ts: np.ndarray, level: float) -> float | None:
    """沿射线找 level 的第一次上升穿越（亚像素），返回半径位置。"""
    for j in range(len(ts) - 1):
        if vals[j] < level <= vals[j + 1]:
            return float(ts[j] + crossing_between(vals[j], vals[j + 1], level) * (ts[j + 1] - ts[j]))
    return None


def _segment_median(vals: np.ndarray, ts: np.ndarray, t0: float, t1: float) -> float | None:
    """取 [t0, t1] 区间内的中位值（用于估局部平台电平）。

    这里刻意手写排序取中位：`np.median` 在十几个元素的切片上也要走分位数的
    完整实现，一帧二十四条射线 × 两次调用会白白吃掉几十毫秒。
    """
    sel = (ts >= t0) & (ts <= t1)
    sub = vals[sel]
    n = int(sub.size)
    if n < 2:
        return None
    sub = np.sort(sub)
    return float(sub[n // 2])


def _robust_circle(points: list[Point]) -> tuple[tuple[float, float, float], float] | None:
    fit = geom.kasa_circle_fit(points)
    if fit is None:
        return None
    for _ in range(2):
        cx, cy, r = fit
        resid = [abs(math.hypot(x - cx, y - cy) - r) for x, y in points]
        med = float(np.median(resid))
        limit = max(2.5 * med, 0.6)
        keep = [p for p, d in zip(points, resid) if d <= limit]
        if len(keep) < 8 or len(keep) == len(points):
            break
        fit = geom.kasa_circle_fit(keep)
        if fit is None:
            return None
        points = keep
    rms = float(np.sqrt(np.mean([(math.hypot(x - fit[0], y - fit[1]) - fit[2]) ** 2 for x, y in points])))
    return fit, rms


# --------------------------------------------------------------------------- #
# 粘连分割
# --------------------------------------------------------------------------- #
def _split_cluster(mask: np.ndarray, k: int, r_use: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """把粘连块切成每球一块，返回每块的 (ys, xs) 索引数组。

    关键难点：球堆里的球是**相切**的，画面上球与球之间根本没有台呢缝隙，掩膜是一整
    块实心区域。这种情况下距离变换的局部极大值只剩边缘几个尖峰，只能切出几颗球。

    这里用"终极腐蚀"（ultimate erosion）取种子：把块按 0.65r 的圆盘腐蚀一次，
    每颗球的中心都会留下一个独立小圆斑（相切球的球心间距是 2r，腐蚀后的小斑直径
    只有 1.3r，永远互不相连），这些斑的中心就是种子。再在 ROI 内跑分水岭展开。

    相比"取距离变换极大值"，这个方法对相切/轻微重叠的球都稳，且不需要额外的
    峰检测参数。
    """
    ys_all, xs_all = np.nonzero(mask)
    if xs_all.size == 0:
        return []
    x0 = max(int(xs_all.min()) - 2, 0)
    y0 = max(int(ys_all.min()) - 2, 0)
    x1 = min(int(xs_all.max()) + 3, mask.shape[1])
    y1 = min(int(ys_all.max()) + 3, mask.shape[0])
    crop = mask[y0:y1, x0:x1].astype(np.uint8)
    dt = cv2.distanceTransform(crop, cv2.DIST_L2, 5)

    k_req = max(int(k), 1)
    er = int(round(0.65 * r_use))
    seeds: list[tuple[float, tuple[float, float]]] = []
    if er >= 1:
        ksize = 2 * er + 1
        core = cv2.erode(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
        n_core, _lab, _stats, cents = cv2.connectedComponentsWithStats(core, 8)
        for i in range(1, n_core):
            sx, sy = float(cents[i][0]), float(cents[i][1])
            if 0 <= int(round(sy)) < crop.shape[0] and 0 <= int(round(sx)) < crop.shape[1]:
                seeds.append((float(dt[int(round(sy)), int(round(sx))]), (sx, sy)))
    if not seeds:
        # 半径估得过大（球太小）时腐蚀会全空：退回"取最大值"以保证仍能切
        work = dt.copy()
        while len(seeds) < k_req:
            flat = work.reshape(-1)
            idx = int(np.argmax(flat))
            strength = float(flat[idx])
            if strength < max(0.4 * r_use, 1.2) and len(seeds) >= 2:
                break
            sy, sx = divmod(idx, work.shape[1])
            seeds.append((strength, (float(sx), float(sy))))
            cv2.circle(work, (int(sx), int(sy)), max(int(round(0.85 * r_use)), 1), 0.0, -1)
            if strength <= 1e-3:
                break
    if len(seeds) <= 1:
        return [(ys_all, xs_all)]

    # 块比"球数"多出的种子（相邻球的腐蚀斑偶尔粘连）只保留距离变换最强的几个
    if len(seeds) > k_req:
        seeds.sort(key=lambda s: -s[0])
        seeds = seeds[:k_req]

    markers = np.zeros(crop.shape, np.int32)
    for idx, (_s, (sx, sy)) in enumerate(seeds, start=1):
        markers[int(round(sy)), int(round(sx))] = idx
    img3 = cv2.cvtColor((crop * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ws = markers.copy()
    cv2.watershed(img3, ws)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(1, len(seeds) + 1):
        py, px = np.nonzero((ws == idx) & (crop > 0))
        if px.size >= 6:
            out.append((py + y0, px + x0))
    return out


# --------------------------------------------------------------------------- #
# 过滤 / 红球堆晶格拟合
# --------------------------------------------------------------------------- #
def _filter_detections(
    dets: list[Detection], r_use: float, surface: Surface, params: Params, tf
) -> list[Detection]:
    vp = params.vision
    out: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.score):
        lo, hi = vp.ball_radius_tol
        if not (lo * r_use <= d.radius <= hi * r_use):
            continue
        if not geom.point_in_polygon(d.pos, surface.inset_quad(max(r_use * 0.3, 1.5))):
            continue
        limit = vp.max_balls_per_color.get(d.color, 15)
        same = [o for o in out if o.color == d.color]
        if len(same) >= limit:
            continue
        if any(geom.dist(o.pos, d.pos) < 0.75 * r_use for o in same):
            continue
        out.append(d)
    return _dedupe_overlap(out, r_use)


def _dedupe_overlap(dets: list[Detection], r_use: float) -> list[Detection]:
    """不同颜色但几乎同位置（分类抖动导致的重复）时保留分高的。"""
    out: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.score):
        if any(geom.dist(o.pos, d.pos) < 0.55 * r_use for o in out):
            continue
        out.append(d)
    return out


def _snap_red_rack(dets: list[Detection], tf, params: Params) -> list[Detection]:
    """红球堆晶格拟合：球堆本来就在三角晶格上，拟合晶格比逐球拟合更稳。

    在**台面 mm 坐标**下做（行沿长边、每行沿短边），拟合 (x0, y0, 行距, 球距)
    四个参数；残差过大就不动（说明球堆已经散开，不适用晶格假设）。
    """
    reds = [d for d in dets if d.color == "红球" and d.from_cluster]
    if len(reds) < 6:
        return dets
    pts_mm = [tf.px_to_table(d.pos) for d in reds]
    model = _fit_triangular_lattice(pts_mm, params.table.ball_diameter)
    if model is None:
        return dets
    x0, y0, sx, dy, rows = model
    if not (0.55 * dy <= sx <= 1.05 * dy):
        return dets
    out: list[Detection] = []
    for d in dets:
        if d not in reds:
            out.append(d)
            continue
        p = tf.px_to_table(d.pos)
        best = None
        best_dist = 1e9
        for i in range(rows):
            span = i + 1
            for j in range(span):
                cand = (x0 + i * sx, y0 + (j - i / 2.0) * dy)
                dist = geom.dist(cand, p)
                if dist < best_dist:
                    best, best_dist = cand, dist
        if best is not None and best_dist < 0.45 * dy:
            out.append(
                Detection(
                    d.color,
                    tf.table_to_px(best),
                    d.radius,
                    d.score,
                    refined=d.refined,
                    from_cluster=True,
                    label=d.label,
                )
            )
        else:
            out.append(d)
    return out


def _fit_pack_lattice(
    blob_mask: np.ndarray,
    red_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    k_blob: int,
    r_use: float,
    d_px: float,
    tf,
    params: Params,
) -> list[Point]:
    """实心球堆的晶格模板拟合：直接解出"这堆球摆在哪儿"。

    中小分辨率下球堆是一整块实心区域（球相切 + 抗锯齿，球与球之间没有台呢缝隙），
    分水岭怎么切都切不出 15 颗球。但球堆的排布是死的三角晶格，而且球距**就是球
    直径**（相切），所以整个排列只差一个平移量。

    做法：把掩膜与"半径 d/2 的球盘"做一次滤波，得到每个像素"落在球盘里的比例"图
    cov；再用稀疏模板（晶格格点处为 1）与 cov 做相关——相关图上每个像素就是
    "把整堆球平移到那里"的得分，一次卷积扫遍所有平移。评分取覆盖率之和，最大处
    即球堆的真实位置，格点即球心。

    球距初值取"台面标定 + 物理球径"（像素级半径估计会偏大，拿它当球距会让整堆格点
    越走越偏），再在 ±2% 内搜一遍并在分数接近时优先取标定值。行数不按面积硬算
    （面积估计有 ±1 的误差），而是在估计值附近逐行试。

    注意：不要用"让球盘尽量填满球堆"这类目标——相切球堆里"把球缩小、格点全部缩进
    球堆内部"永远能得满分，那是退化解。覆盖率之和 + 标定球距才没有这个毛病。
    """
    h, w = blob_mask.shape[:2]
    if d_px < 3.0:
        return []
    x0, y0, x1, y1 = bbox
    pad = int(math.ceil(2.5 * d_px))
    rx0 = max(int(x0) - pad, 0)
    ry0 = max(int(y0) - pad, 0)
    rx1 = min(int(x1) + pad + 1, w)
    ry1 = min(int(y1) + pad + 1, h)
    blob_f = (blob_mask[ry0:ry1, rx0:rx1] > 0).astype(np.float32)
    red_f = (red_mask[ry0:ry1, rx0:rx1] > 0).astype(np.float32)
    if blob_f.shape[0] < 5 or blob_f.shape[1] < 5:
        return []

    rows_est = 2
    while rows_est * (rows_est + 1) // 2 < k_blob and rows_est < 6:
        rows_est += 1
    rows_all = list(range(max(2, rows_est - 1), min(6, rows_est + 1) + 1))

    cov_cache: dict[tuple[int, float], np.ndarray] = {}

    def coverage(radius: float, source: str) -> np.ndarray:
        key = (0 if source == "blob" else 1, round(radius, 3))
        if key not in cov_cache:
            src = blob_f if source == "blob" else red_f
            cov_cache[key] = _disc_coverage_map(src, radius)
        return cov_cache[key]

    blob_u8 = (blob_f > 0).astype(np.uint8)
    blob_area = int(blob_u8.sum())

    def xor_at(shift: tuple[float, float], off: np.ndarray, r_disc: float) -> int:
        """把一串球盘按给定平移盖上去，算"球堆掩膜 ⊕ 球盘并集"的面积。

        为什么要算并集：相关只能给出"各球盘覆盖了多少前景"，球盘之间重叠的部分会
        被重复计数，于是"多摆一行球"这种退化解也能拿高分。异或面积是真正的形状
        匹配度量，六行格点的外圈球一探出球堆，面积立刻涨上去。
        """
        canvas = np.zeros_like(blob_u8)
        rr = max(int(round(r_disc)), 1)
        for dx, dy in off:
            cx = int(round(shift[0] + dx))
            cy = int(round(shift[1] + dy))
            cv2.circle(canvas, (cx, cy), rr, 1, -1)
        union = int(canvas.sum())
        inter = int(np.count_nonzero(canvas & blob_u8))
        return blob_area + union - 2 * inter

    def best_for(scale: float, rows: int, orient: int):
        """给定球距/行数/朝向，用相关一次扫遍所有平移，返回（异或面积, 平移, 球距）。"""
        d = d_px * scale
        off = _lattice_offsets(rows, d, orient)
        min_x, max_x = float(off[:, 0].min()), float(off[:, 0].max())
        min_y, max_y = float(off[:, 1].min()), float(off[:, 1].max())
        kw = int(math.ceil(max_x - min_x)) + 1
        kh = int(math.ceil(max_y - min_y)) + 1
        tmpl = np.zeros((kh, kw), dtype=np.float32)
        for tx, ty in zip(off[:, 0] - min_x, off[:, 1] - min_y):
            tmpl[int(round(ty)), int(round(tx))] = 1.0
        resp = cv2.filter2D(
            coverage(0.5 * d, "blob"), -1, tmpl, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT
        )
        if resp.size == 0:
            return None
        idx = int(np.argmax(resp))
        iy, ix = divmod(idx, resp.shape[1])
        # 平移量先都用 ROI 局部坐标（覆盖率图也是局部的），最后收格点时再加偏移
        shift = (float(ix) - min_x, float(iy) - min_y)
        return xor_at(shift, off, 0.5 * d), shift, d

    def best_overall(scales, rows_choices):
        best = None
        for scale in scales:
            for rows in rows_choices:
                for orient in (1, -1):
                    got = best_for(scale, rows, orient)
                    if got is None:
                        continue
                    val, shift, d = got
                    if best is None or val < best[0]:   # 异或面积越小越好
                        best = (val, rows, orient, scale, shift, d)
        return best

    # 标定球距优先：其它球距只有明显更好时才改球距（阈值按球堆面积的一个零头算）
    cand = []
    for scale in (1.00, 0.99, 1.01, 0.98, 1.02):
        got = best_overall((scale,), rows_all)
        if got is not None:
            cand.append(got)
    if not cand:
        return []
    nominal = next((c for c in cand if abs(c[3] - 1.0) < 1e-9), None)
    top = min(c[0] for c in cand)
    if nominal is not None and nominal[0] <= top + 0.06 * blob_area:
        best = nominal
    else:
        best = min(cand, key=lambda c: c[0])
    _val, rows, orient, scale, (sx, sy), d = best

    # 亚像素平移：0.2px 邻域内直接评覆盖率和
    off = _lattice_offsets(rows, d, orient)
    cov = coverage(0.5 * d, "blob")

    def shift_score(px: float, py: float) -> float:
        vals = sample_points(
            cov,
            (px + off[:, 0]).astype(np.float32),
            (py + off[:, 1]).astype(np.float32),
        )
        return float(vals.sum())

    best_shift = (shift_score(sx, sy), sx, sy)
    for di in range(-5, 6):
        for dj in range(-5, 6):
            nx, ny = sx + di * 0.2, sy + dj * 0.2
            sc = shift_score(nx, ny)
            if sc > best_shift[0]:
                best_shift = (sc, nx, ny)
    _sc, sx, sy = best_shift

    # 收格点：覆盖率够高才算真球；再用红球掩膜把粘在球堆上的粉球挡掉
    r_ball = 0.5 * d
    cov_blob = coverage(r_ball, "blob")
    cov_red = coverage(r_ball, "red")
    keep: list[Point] = []
    for i in range(rows):
        for k in range(i + 1):
            lx = sx + orient * i * 0.8660254 * d      # ROI 局部坐标
            ly = sy + (k - i / 2.0) * d
            px, py = lx + rx0, ly + ry0                # 全图坐标
            if not (0 <= px < w and 0 <= py < h):
                continue
            v_blob = float(sample_points(cov_blob, np.array([lx], np.float32), np.array([ly], np.float32))[0])
            v_red = float(sample_points(cov_red, np.array([lx], np.float32), np.array([ly], np.float32))[0])
            if params.vision.pack_debug:
                print("     格点 (%.1f,%.1f) 局部(%.1f,%.1f) blob=%.3f red=%.3f" % (
                    px, py, lx, ly, v_blob, v_red))
            if v_blob >= params.vision.pack_fit_blob_min and v_red >= params.vision.pack_fit_red_min:
                keep.append((float(px), float(py)))
    if params.vision.pack_debug:
        print("   拟合结果: rows=%d orient=%+d scale=%.3f d=%.2f 平移(局部)=(%.2f,%.2f) 格点=%d" % (
            rows, orient, scale, d, sx, sy, len(keep)))
    if len(keep) < 3:
        return []
    return keep


def _lattice_offsets(rows: int, d: float, orient: int) -> np.ndarray:
    """三角晶格（行 i 有 i+1 个球）的格点偏移，单位像素。"""
    out = [
        (orient * i * 0.8660254 * d, (k - i / 2.0) * d)
        for i in range(rows)
        for k in range(i + 1)
    ]
    return np.array(out, dtype=np.float32)


def _disc_coverage_map(binary: np.ndarray, radius: float) -> np.ndarray:
    """每个像素处"半径 radius 的圆盘覆盖了多少前景"（0~1）。"""
    kr = int(math.ceil(radius))
    yy, xx = np.mgrid[-kr : kr + 1, -kr : kr + 1]
    kernel = ((xx * xx + yy * yy) <= radius * radius).astype(np.float32)
    kernel /= float(kernel.sum())
    return cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)


def _complete_red_pack(
    dets: list[Detection],
    red_mask: np.ndarray,
    tf,
    params: Params,
    r_use: float,
) -> list[Detection]:
    """红球堆的晶格补全：把没切出来的球按三角晶格补回去。

    为什么需要它：球堆里的球是相切的，画面上球与球之间没有台呢缝隙（分辨率越低越
    明显，1028×559 这种实际游戏分辨率下整堆是一块实心），分水岭无论怎么切都拿不到
    全部 15 颗。但球堆的排布是固定的三角晶格——拟合出行距/球距后，用"红色掩膜覆盖
    度"逐个筛格点，就能把漏掉的球补回来。

    补出来的球置信度打到 0.45，仅用于显示与瞄准，不参与需要高置信度的判断。
    """
    reds = [d for d in dets if d.color == "红球" and d.from_cluster]
    if len(reds) < 6:
        return dets
    pts = [tf.px_to_table(d.pos) for d in reds]
    model = _fit_triangular_lattice(pts, params.table.ball_diameter)
    if model is None:
        return dets
    x0, y0, sx, dy, _rows = model
    d_ball = params.table.ball_diameter
    if not (0.55 * d_ball <= dy <= 1.35 * d_ball) or not (0.45 * d_ball <= abs(sx) <= 1.15 * d_ball):
        return dets

    out = list(dets)
    median_r = float(np.median([d.radius for d in reds]))
    max_red = params.vision.max_balls_per_color.get("红球", 15)
    count_red = sum(1 for d in out if d.color == "红球")
    h, w = red_mask.shape[:2]
    px_per_mm = tf.px_per_mm
    for i in range(-6, 7):
        n = abs(i)
        for k in range(n + 1):
            if count_red >= max_red:
                return out
            site = (x0 + i * sx, y0 + (k - n / 2.0) * dy)
            px = tf.table_to_px(site)
            if not (1 <= px[0] < w - 1 and 1 <= px[1] < h - 1):
                continue
            if any(geom.dist(d.pos, px) < 0.45 * d_ball * px_per_mm for d in out):
                continue
            if _disc_coverage(red_mask, px, max(r_use * 0.55, 1.5)) < 0.82:
                continue
            out.append(
                Detection(
                    "红球", px, median_r, 0.45, refined=False, from_cluster=True, label=-2
                )
            )
            count_red += 1
    return out


def _disc_coverage(mask: np.ndarray, center: Point, radius: float) -> float:
    """圆盘内掩膜为真的比例（用于判断某个格点位置是不是真的有一颗球）。"""
    h, w = mask.shape[:2]
    x0 = max(int(math.floor(center[0] - radius)), 0)
    x1 = min(int(math.ceil(center[0] + radius)) + 1, w)
    y0 = max(int(math.floor(center[1] - radius)), 0)
    y1 = min(int(math.ceil(center[1] + radius)) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sel = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius * radius
    if not sel.any():
        return 0.0
    return float(mask[y0:y1, x0:x1][sel].mean() / 255.0)


def _fit_triangular_lattice(
    pts: list[Point], ball_d: float
) -> tuple[float, float, float, float, int] | None:
    """把点集拟合到"行沿 x、行内沿 y"的三角晶格：x = x0 + i·sx，y = y0 + (j - i/2)·d。"""
    xs = sorted(p[0] for p in pts)
    if len(xs) < 3:
        return None
    # 按 x 聚类成行（行间距 ≈ 0.866d ≫ 噪声）
    rows: list[list[Point]] = []
    for p in sorted(pts, key=lambda q: q[0]):
        if rows and abs(p[0] - np.mean([q[0] for q in rows[-1]])) < 0.45 * ball_d:
            rows[-1].append(p)
        else:
            rows.append([p])
    if not 2 <= len(rows) <= 6:
        return None
    row_x = [float(np.mean([q[0] for q in r])) for r in rows]
    idx = list(range(len(rows)))
    ax, bx = np.polyfit(idx, row_x, 1)
    sx = float(ax)
    x0 = float(bx)
    ys: list[float] = []
    js: list[float] = []
    for i, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda q: q[1])
        for j, p in enumerate(row_sorted):
            js.append(j - i / 2.0)
            ys.append(p[1])
    ay, by = np.polyfit(js, ys, 1)
    dy = float(ay)
    y0 = float(by)
    if dy <= 0 or sx <= 0:
        return None
    resid = []
    for i, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda q: q[1])
        for j, p in enumerate(row_sorted):
            pred = (x0 + i * sx, y0 + (j - i / 2.0) * dy)
            resid.append(geom.dist(pred, p))
    if float(np.mean(resid)) > 0.32 * ball_d:
        return None
    return x0, y0, sx, dy, len(rows)
