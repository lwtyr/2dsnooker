"""合成斯诺克台面：给测试与演示提供**精确真值**。

真实游戏截图没有像素级真值，所以"检测准不准"这件事只能靠合成场景定量验证：
先生成已知球位/台面的图像，再跑检测管线，比较检出结果与真值。
为了让合成图尽量接近游戏观感，这里做了抗锯齿（超采样）、台呢渐变/噪声、
球面径向阴影与高光。

注意：合成图再像也不能替代真实截图验收，它只保证"算法在无噪声/可控噪声下
达到什么精度"，真实场景请用 ``tools/inspect_frame.py`` 在真图上复核。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geom
from .geom import Point
from .params import Params
from .planner import Ball
from .table import TableModel, QuadTransform, red_pack_positions, standard_spots

# 球色（BGR），大致贴近游戏色板
BALL_BGR: dict[str, tuple[int, int, int]] = {
    "红球": (44, 44, 205),
    "黄球": (30, 205, 245),
    "绿球": (46, 168, 52),
    "棕球": (38, 78, 132),
    "蓝球": (188, 96, 36),
    "粉球": (156, 140, 246),
    "黑球": (30, 30, 34),
    "白球": (236, 236, 238),
}
FELT_BGR = (78, 122, 70)
CUSHION_BGR = (52, 78, 46)
POCKET_BGR = (18, 18, 18)


@dataclass
class SynthScene:
    """一张合成场景：图像 + 真值。"""

    image: np.ndarray
    model: TableModel
    cue: Ball
    balls: list[Ball]          # 台面上所有球（含白球）
    noise: float = 0.0
    occlusion: tuple[int, int, int, int] | None = None

    @property
    def all_balls(self) -> list[Ball]:
        return self.balls

    def truth_quad(self) -> list[Point]:
        """台面击球区四角的真值（图像像素坐标）。"""
        return list(self.model.transform.quad_px)

    def truth_px(self) -> list[tuple[str, Point, float]]:
        """(颜色, 像素坐标, 像素半径) 列表。"""
        out = []
        r = self.model.ball_radius_px()
        for b in self.balls:
            out.append((b.color, self.model.transform.table_to_px(b.pos), r))
        return out


def _draw_polygon(img: np.ndarray, poly: list[Point], color, alpha: float = 1.0) -> None:
    pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
    if alpha >= 1.0:
        cv2.fillPoly(img, [pts], color, lineType=cv2.LINE_AA)
    else:
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def _draw_ball(
    img: np.ndarray,
    center: Point,
    radius: float,
    color: tuple[int, int, int],
    supersample: int,
) -> None:
    """画一颗有立体感的球：径向阴影 + 高光。

    ``radius`` 是**当前画布**下的半径。球本身始终按 TILE_SS 倍超采样绘制再缩回，
    这样即使整场景用 ss=1 渲染，球缘也是亚像素准确的（否则 cv2.circle 的整数半径
    会让小球被画大 10%~20%，相切球堆直接糊成一块，视觉层的真值也跟着不准）。
    """
    ss = max(supersample, 1)
    cx, cy = center
    tile_ss = 3
    size = int(math.ceil((radius + 2.0) * 2.0 * tile_ss)) + 2
    tile = np.zeros((size, size, 3), dtype=np.uint8)
    tc = (size / 2.0, size / 2.0)
    rr = radius * tile_ss
    cv2.circle(tile, (int(tc[0]), int(tc[1])), int(round(rr)), color, -1, lineType=cv2.LINE_AA)
    yy, xx = np.mgrid[0:size, 0:size]
    dx = (xx - tc[0]) / max(rr, 1e-6)
    dy = (yy - tc[1]) / max(rr, 1e-6)
    d = np.sqrt(dx * dx + dy * dy)
    shade = 1.0 - 0.35 * np.clip(d, 0, 1) - 0.22 * np.clip((dx * 0.6 + dy * 0.8), 0, 1)
    shade = np.clip(shade, 0.35, 1.05)
    tile = np.clip(tile.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
    hx = int(tc[0] - rr * 0.34)
    hy = int(tc[1] - rr * 0.38)
    hr = max(int(rr * 0.26), 1)
    cv2.circle(tile, (hx, hy), hr, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (int(tc[0]), int(tc[1])), int(round(rr)), 255, -1, lineType=cv2.LINE_AA)
    # 缩回场景分辨率（拿回亚像素的球缘）
    out_size = max(int(math.ceil((radius + 2.0) * 2.0)), 3)
    tile = cv2.resize(tile, (out_size, out_size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (out_size, out_size), interpolation=cv2.INTER_AREA)

    x0 = int(round(cx - out_size / 2.0))
    y0 = int(round(cy - out_size / 2.0))
    h, w = img.shape[:2]
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + out_size, w), min(y0 + out_size, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    sub_img = img[sy0:sy1, sx0:sx1]
    sub_tile = tile[sy0 - y0: sy1 - y0, sx0 - x0: sx1 - x0]
    sub_mask = mask[sy0 - y0: sy1 - y0, sx0 - x0: sx1 - x0][..., None] > 0
    sub_img[sub_mask.repeat(3, axis=2)] = sub_tile[sub_mask.repeat(3, axis=2)]


def _postprocess(img: np.ndarray, supersample: int, noise: float, rng: np.random.Generator) -> np.ndarray:
    if supersample > 1:
        h, w = img.shape[:2]
        img = cv2.resize(img, (w // supersample, h // supersample), interpolation=cv2.INTER_AREA)
    if noise > 0:
        n = rng.normal(0.0, noise, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def build_scene(
    params: Params,
    *,
    width: int = 1600,
    height: int = 900,
    margin_x: int = 70,
    rack: bool = True,
    balls_mm: list[tuple[str, Point]] | None = None,
    cue_mm: Point | None = None,
    noise: float = 1.0,
    supersample: int = 2,
    occlusion: tuple[float, float, float, float] | None = None,
    seed: int = 0,
    with_ui: bool = False,
) -> SynthScene:
    """生成一张合成场景。

    ``balls_mm`` 指定彩球/红球的台面坐标；为空时按标准开局摆放（红球三角 + 彩球点位）。
    ``occlusion`` 用一个矩形（台面 mm 坐标 x, y, w, h）模拟弹窗遮挡。
    """
    rng = np.random.default_rng(seed)
    ss = max(supersample, 1)
    W, H = width * ss, height * ss
    img = np.full((H, W, 3), (36, 38, 44), dtype=np.uint8)

    t = params.table
    # 计算四边形：按台面长宽比放在图像中间
    avail_w = (width - 2 * margin_x) * ss
    ratio = t.play_width / t.play_length
    quad_w = avail_w
    quad_h = quad_w * ratio
    if quad_h > (height - 2 * (margin_x // 2)) * ss:
        quad_h = (height - 2 * (margin_x // 2)) * ss
        quad_w = quad_h / ratio
    x0 = (W - quad_w) / 2.0
    y0 = (H - quad_h) / 2.0
    quad_px = [(x0, y0), (x0 + quad_w, y0), (x0 + quad_w, y0 + quad_h), (x0, y0 + quad_h)]
    transform = QuadTransform(quad_px, t.play_length, t.play_width)
    model = TableModel(t, transform)

    # 库边（外框）
    cushion = 14 * ss
    outer = [
        (quad_px[0][0] - cushion, quad_px[0][1] - cushion),
        (quad_px[1][0] + cushion, quad_px[1][1] - cushion),
        (quad_px[2][0] + cushion, quad_px[2][1] + cushion),
        (quad_px[3][0] - cushion, quad_px[3][1] + cushion),
    ]
    _draw_polygon(img, outer, CUSHION_BGR)
    # 台呢
    _draw_polygon(img, quad_px, FELT_BGR)
    # 台呢渐变 + 纹理
    fh, fw = int(quad_h), int(quad_w)
    grad = np.linspace(1.03, 0.94, fh, dtype=np.float32)[:, None]
    sub = img[int(y0):int(y0) + fh, int(x0):int(x0) + fw].astype(np.float32)
    if sub.shape[0] == grad.shape[0] and sub.shape[1] == fw:
        sub *= grad[..., None]
        img[int(y0):int(y0) + fh, int(x0):int(x0) + fw] = np.clip(sub, 0, 255).astype(np.uint8)
    if noise > 0:
        tex = rng.normal(0.0, noise * 0.8, (fh, fw, 3)).astype(np.float32)
        sub = img[int(y0):int(y0) + fh, int(x0):int(x0) + fw].astype(np.float32) + tex
        img[int(y0):int(y0) + fh, int(x0):int(x0) + fw] = np.clip(sub, 0, 255).astype(np.uint8)

    # 袋口
    for pocket in model.pocket_list():
        c = transform.table_to_px(pocket.center)
        rr = transform.mm_to_px(pocket.aperture * 0.62)
        cv2.circle(img, (int(round(c[0])), int(round(c[1]))), int(round(rr)), POCKET_BGR, -1, lineType=cv2.LINE_AA)

    # 球
    spots = standard_spots(t)
    balls: list[Ball] = []
    if balls_mm is None:
        if rack:
            for p in red_pack_positions(t):
                balls.append(Ball("红球", p))
        for color, pos in spots.items():
            balls.append(Ball(color, pos))
    else:
        for color, pos in balls_mm:
            balls.append(Ball(color, pos))
    cue_pos = cue_mm if cue_mm is not None else (t.baulk_line - t.d_radius * 0.55, t.play_width / 2.0 + t.d_radius * 0.42)
    cue = Ball("白球", cue_pos)
    balls.append(cue)

    r_px = transform.mm_to_px(model.ball_radius)
    for ball in balls:
        _draw_ball(img, transform.table_to_px(ball.pos), r_px, BALL_BGR.get(ball.color, (200, 200, 200)), ss)

    # 模拟游戏 UI（可选）：底部力度条 + 顶部提示条
    if with_ui:
        cv2.rectangle(img, (0, int(H * 0.93)), (W, H), (60, 62, 70), -1)
        cv2.rectangle(img, (int(W * 0.06), int(H * 0.02)), (int(W * 0.5), int(H * 0.075)), (200, 200, 200), -1)

    # 遮挡
    occlusion_px = None
    if occlusion is not None:
        ox, oy, ow, oh = occlusion
        p0 = transform.table_to_px((ox, oy))
        p1 = transform.table_to_px((ox + ow, oy + oh))
        rect = (int(min(p0[0], p1[0])), int(min(p0[1], p1[1])), int(abs(p1[0] - p0[0])), int(abs(p1[1] - p0[1])))
        occlusion_px = rect
        x, y, w, h = rect
        cv2.rectangle(img, (x, y), (x + w, y + h), (238, 238, 240), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (120, 120, 128), 2)

    img = _postprocess(img, ss, noise, rng)
    # 图像已降采样回目标分辨率：把台面模型换算到最终图像坐标
    final_quad = [(x / ss, y / ss) for x, y in quad_px]
    model = TableModel(t, QuadTransform(final_quad, t.play_length, t.play_width))
    if occlusion_px is not None:
        occlusion_px = tuple(int(round(v / ss)) for v in occlusion_px)
    return SynthScene(image=img, model=model, cue=cue, balls=balls, noise=noise, occlusion=occlusion_px)


def open_play_scene(params: Params, *, seed: int = 7, **kwargs) -> SynthScene:
    """散开局面：红球散在台面上、彩球在点位（用于测试多球/遮挡/难度排序）。"""
    rng = np.random.default_rng(seed)
    t = params.table
    r = t.ball_diameter
    placed: list[tuple[str, Point]] = []
    for _ in range(9):
        for _attempt in range(200):
            p = (r * 2 + rng.uniform(0, t.play_length - 4 * r), r * 2 + rng.uniform(0, t.play_width - 4 * r))
            if all(geom.dist(p, q) > 2.6 * r for _, q in placed):
                placed.append(("红球", p))
                break
    for color, pos in standard_spots(t).items():
        placed.append((color, pos))
    return build_scene(params, balls_mm=placed, **kwargs)


def clearance_scene(params: Params, *, seed: int = 5, **kwargs) -> SynthScene:
    """清彩局面：台上只剩彩球（黄→黑的清台顺序用）。"""
    t = params.table
    spots = standard_spots(t)
    placed = [(c, spots[c]) for c in ("黄球", "绿球", "棕球", "蓝球", "粉球", "黑球")]
    return build_scene(params, balls_mm=placed, **kwargs)


SCENES = {
    "rack": "满盘红球堆（开球前，通常无直接进球路线）",
    "open": "散开局面（能看到进球路线）",
    "clearance": "清彩局面（只剩彩球）",
}


def build_named_scene(params: Params, name: str, **kwargs) -> SynthScene:
    if name == "rack":
        return build_scene(params, **kwargs)
    if name == "open":
        return open_play_scene(params, **kwargs)
    if name == "clearance":
        return clearance_scene(params, **kwargs)
    raise ValueError(f"未知合成场景: {name}（可选 {', '.join(SCENES)}）")
