"""颜色工具：台呢色估计、HSV 距离、球色分类。

设计动机
--------
QQ 2D 桌球的台呢有各种皮肤（绿/蓝/红…），"绿球 vs 绿台呢"这种同色系问题在
其他皮肤上会变成"红球 vs 红台呢"。所以这里不写死"台呢是绿色"，而是：

1. 从**画面中心区域**找出最大的一块"平坦色"作为台呢色（排除近白/近黑，那是 UI 与高光）；
2. 之后所有颜色判定都以**与台呢的距离**为基准（球必须"明显不同于台呢"），
   而不是用绝对阈值。

HSV 为 OpenCV 约定：H∈[0,179]，S∈[0,255]，V∈[0,255]。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..params import VisionParams


def geom_clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)

FELT_FALLBACK: tuple[int, int, int] = (60, 130, 110)  # 兜底台呢色（绿呢）


# --------------------------------------------------------------------------- #
# 基础距离
# --------------------------------------------------------------------------- #
def hue_distance(h1: float, h2: float) -> float:
    """环形色相差（0~90）。"""
    d = abs(float(h1) - float(h2)) % 180.0
    return min(d, 180.0 - d)


def hsv_distance(
    a: tuple[float, float, float], b: tuple[float, float, float], w_hue: float = 1.0
) -> float:
    """归一化的 HSV 距离（0~1 量级），色相按环形处理。"""
    dh = hue_distance(a[0], b[0]) / 90.0 * w_hue
    ds = (a[1] - b[1]) / 255.0
    dv = (a[2] - b[2]) / 255.0
    return (dh * dh * 2.0 + ds * ds + dv * dv) ** 0.5


def felt_distance(
    hsv: np.ndarray, felt: tuple[int, int, int], params: VisionParams
) -> np.ndarray:
    """每个像素"不像台呢"的程度（float32，约 0~1）。

    用参数里的窗口做归一化，因此结果可直接和 0.5 之类的阈值比较。
    """
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    fh, fs, fv = int(felt[0]), int(felt[1]), int(felt[2])
    dh = np.abs(h - fh)
    dh = np.minimum(dh, 180 - dh).astype(np.float32) / max(params.felt_hue_window, 1)
    ds = np.abs(s - fs).astype(np.float32) / max(params.felt_sat_window, 1)
    dv = np.abs(v - fv).astype(np.float32) / max(params.felt_val_window, 1)
    return np.sqrt((dh * dh + ds * ds + dv * dv) / 3.0)


# --------------------------------------------------------------------------- #
# 台呢估计
# --------------------------------------------------------------------------- #
def estimate_felt(bgr: np.ndarray, params: VisionParams) -> tuple[int, int, int]:
    """估计台呢色：取画面中心区域中最常见的"平坦色"。

    做法：中心裁剪 → 粗量化 HSV 直方图 → 排除近白/近黑/低饱和桶 → 取峰值桶 →
    用该桶像素的中位数作为台呢色。台呢占画面比例很大，这个方法对绝大多数
    皮肤、光照都稳。
    """
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.22), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return FELT_FALLBACK
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh = (hsv[..., 0].astype(np.int32) // 6)
    ss = (hsv[..., 1].astype(np.int32) // 40)
    vv = (hsv[..., 2].astype(np.int32) // 40)
    key = (hh * 64 + ss * 8 + vv).ravel()
    hsv_flat = hsv.reshape(-1, 3)
    counts = np.bincount(key, minlength=64 * 64)
    # 逐桶剔除"不合格"的（不够饱和、太亮、太暗）—— 这些是 UI/高光/阴影
    order = np.argsort(counts)[::-1]
    for idx in order[:80]:
        if counts[idx] == 0:
            break
        vv_id = idx % 8
        ss_id = (idx // 8) % 8
        # 反量化到近似中心值判断
        s_center = ss_id * 40 + 20
        v_center = vv_id * 40 + 20
        if s_center < 30 or v_center < 30 or v_center > 245:
            continue
        sel = key == idx
        hsv_sel = hsv_flat[sel]
        if hsv_sel.shape[0] < 400:
            continue
        med = np.median(hsv_sel, axis=0)
        sat = float(med[1])
        if sat < params.felt_min_sat:
            continue
        return (int(med[0]), int(med[1]), int(med[2]))
    # 兜底：整幅图中位数（去掉极端值）
    mask = (hsv_flat[:, 1] > 20) & (hsv_flat[:, 2] > 25) & (hsv_flat[:, 2] < 250)
    if mask.sum() > 100:
        med = np.median(hsv_flat[mask], axis=0)
        return (int(med[0]), int(med[1]), int(med[2]))
    return FELT_FALLBACK


# --------------------------------------------------------------------------- #
# 色板与分类
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PaletteEntry:
    color: str
    hsv: tuple[int, int, int]   # 典型 HSV 中心
    note: str = ""


# 这些中心值只是"起点"，实际分类用 felt 相对距离 + 白/黑特判；
# 真实皮肤/光照下的偏差由 tools/probe_colors.py 复核后调整。
PALETTE: tuple[PaletteEntry, ...] = (
    PaletteEntry("红球", (2, 190, 170)),
    PaletteEntry("黄球", (28, 200, 220)),
    PaletteEntry("绿球", (60, 175, 130)),
    PaletteEntry("棕球", (12, 165, 110)),
    PaletteEntry("蓝球", (110, 175, 160)),
    PaletteEntry("粉球", (172, 90, 225)),
)
WHITE_HSV = (0, 18, 235)
BLACK_HSV = (0, 40, 45)


def classify_hsv(
    hsv: tuple[float, float, float], felt: tuple[int, int, int]
) -> tuple[str | None, float]:
    """把中位 HSV 归类到一种球色。

    返回 ``(颜色, 置信度)``；置信度过低或明显是台呢时返回 ``(None, 分数)``。
    白球/黑球用饱和度-明度特判，其余用与色板中心的 HSV 距离。
    """
    h, s, v = hsv
    # 台呢本身 → 不是球
    felt_score = hsv_distance(hsv, felt)
    if felt_score < 0.06 and s > 60:
        return None, felt_score

    # 白/黑用"相对台呢"的判据：游戏里球有明暗渐变，绝对阈值会随皮肤/光照失效
    felt_v = float(felt[2])
    if s < 45 and v > felt_v + 38:
        conf = min(1.0, (v - felt_v - 38) / 45.0 + 0.35) * min(1.0, (60 - s) / 60.0 + 0.35)
        return "白球", geom_clamp(conf, 0.35, 1.0)
    if s < 95 and v < felt_v * 0.58:
        conf = min(1.0, (felt_v * 0.58 - v) / max(felt_v * 0.35, 1.0) + 0.3)
        return "黑球", geom_clamp(conf, 0.35, 1.0)

    best: tuple[str | None, float] = (None, 1e9)
    for entry in PALETTE:
        d = hsv_distance((h, s, v), entry.hsv)
        if d < best[1]:
            best = (entry.color, d)
    color, d = best
    # 距离 d 越小越可信；>0.22 认为不可信
    if color is None or d > 0.22:
        return None, d
    return color, max(0.0, 1.0 - d / 0.22)


def color_consistency(
    hsv_values: np.ndarray, color: str, felt: tuple[int, int, int], limit: float = 0.30
) -> float:
    """一批像素里与目标颜色一致的比例（0~1）。

    用于否决"检出块的中心恰好落在一小块高光/阴影上"的情况——
    真正的球应该大部分像素都属于它被判定的颜色。
    """
    if hsv_values.size == 0:
        return 0.0
    px = hsv_values.reshape(-1, 3).astype(np.float32)
    if color == "白球":
        ok = (px[:, 1] < 60) & (px[:, 2] > float(felt[2]) + 20)
    elif color == "黑球":
        ok = (px[:, 2] < float(felt[2]) * 0.66) & (px[:, 1] < 130)
    else:
        entry = next((e for e in PALETTE if e.color == color), None)
        if entry is None:
            return 0.0
        h, s, v = entry.hsv
        dh = np.abs(px[:, 0] - h)
        dh = np.minimum(dh, 180 - dh)
        d = np.sqrt(
            (dh / 45.0) ** 2 * 2.0
            + ((px[:, 1] - s) / 120.0) ** 2
            + ((px[:, 2] - v) / 140.0) ** 2
        )
        ok = d < limit * 3.0
    return float(ok.mean())


def palette_mask(hsv: np.ndarray, color: str, tol: int = 26) -> np.ndarray:
    """给指定颜色生成粗掩膜（用于分水岭等需要颜色先验的场合）。"""
    entry = next((e for e in PALETTE if e.color == color), None)
    if entry is None:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    h, s, v = entry.hsv
    dh = np.abs(hsv[..., 0].astype(np.int16) - int(h))
    dh = np.minimum(dh, 180 - dh)
    mask = (
        (dh <= tol)
        & (np.abs(hsv[..., 1].astype(np.int16) - int(s)) <= 80)
        & (np.abs(hsv[..., 2].astype(np.int16) - int(v)) <= 90)
    )
    return mask.astype(np.uint8) * 255
