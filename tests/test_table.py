"""台面模型与坐标变换测试。"""

from __future__ import annotations

import math

import pytest

from snookerlab import geom
from snookerlab.params import Params
from snookerlab.table import (
    QuadTransform,
    TableModel,
    default_pockets,
    order_quad,
    red_pack_positions,
    standard_spots,
)


@pytest.fixture
def params() -> Params:
    return Params()


def test_order_quad_shuffled_landscape():
    tl, tr, br, bl = (0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)
    shuffled = [br, tl, bl, tr]
    assert order_quad(shuffled) == pytest.approx([tl, tr, br, bl])


def test_order_quad_rotated_180():
    tl, tr, br, bl = (100.0, 50.0), (0.0, 50.0), (0.0, 0.0), (100.0, 0.0)
    ordered = order_quad([tl, tr, br, bl])
    # TL/TR/BR/BL 是图像视角定义，180° 旋转后起点仍是图像左上角
    assert ordered[0] == pytest.approx((0.0, 0.0))
    assert ordered[1] == pytest.approx((100.0, 0.0))
    assert ordered[2] == pytest.approx((100.0, 50.0))
    assert ordered[3] == pytest.approx((0.0, 50.0))


def test_order_quad_portrait():
    """竖放台面（长边竖直）：返回顺序仍要自洽——首点是最小角、对点在对角。"""
    tl, tr, br, bl = (0.0, 0.0), (50.0, 0.0), (50.0, 100.0), (0.0, 100.0)
    ordered = order_quad([bl, br, tr, tl])
    assert ordered[0] == pytest.approx(tl)
    assert ordered[2] == pytest.approx(br)          # 对角点
    assert ordered[1] in (tr, bl) and ordered[3] in (tr, bl)
    # 相邻边必须是"一长一短"，且逆时针/顺时针一致（图像坐标下叉积同号）
    def edge(a, b):
        return (b[0] - a[0], b[1] - a[1])

    e0, e1, e2, e3 = edge(*ordered[:2]), edge(*ordered[1:3]), edge(*ordered[2:4]), edge(*ordered[3:], ordered[0])
    long_set = {round(math.hypot(*e0)), round(math.hypot(*e2))}
    short_set = {round(math.hypot(*e1)), round(math.hypot(*e3))}
    assert 100 in long_set and 50 in short_set


def test_order_quad_mapping_consistent_for_portrait():
    """竖放台面的映射：长边沿图像竖直方向，四角映射闭合。"""
    ordered = order_quad([(0.0, 100.0), (50.0, 0.0), (0.0, 0.0), (50.0, 100.0)])
    tf = QuadTransform(ordered, 3569.0, 1788.0)
    p00 = tf.table_to_px((0.0, 0.0))
    p10 = tf.table_to_px((3569.0, 0.0))
    p01 = tf.table_to_px((0.0, 1788.0))
    assert p00 == pytest.approx((0.0, 0.0))
    assert geom.dist(p00, p10) == pytest.approx(100.0)   # 长边
    assert geom.dist(p00, p01) == pytest.approx(50.0)    # 短边
    # 反向映射闭合
    for p in [(0.0, 0.0), (1784.5, 894.0), (3569.0, 1788.0)]:
        assert tf.px_to_table(tf.table_to_px(p)) == pytest.approx(p, abs=1e-6)


def test_quad_transform_roundtrip():
    quad = [(40.0, 20.0), (1000.0, 26.0), (996.0, 500.0), (36.0, 494.0)]
    tf = QuadTransform(quad, 3569.0, 1778.0)
    for p in [(0.0, 0.0), (3569.0, 1778.0), (1234.5, 678.9), (3000.0, 100.0)]:
        back = tf.px_to_table(tf.table_to_px(p))
        assert back == pytest.approx(p, abs=1e-6)


def test_quad_transform_scale_and_standard():
    # 四边形长宽比与台面一致时，px_per_mm 精确等于长边缩放
    L, W = 3569.0, 1778.5
    h = 1000.0 * W / L
    quad = [(0.0, 0.0), (1000.0, 0.0), (1000.0, h), (0.0, h)]
    tf = QuadTransform(quad, L, W)
    assert tf.px_per_mm == pytest.approx(1000.0 / L, rel=1e-9)
    sx, sy = tf.table_to_standard((L, W))
    assert sx == pytest.approx(2000.0)
    assert sy == pytest.approx(2000.0 * W / L)


def test_pockets_geometry(params):
    pockets = default_pockets(params.table)
    assert set(pockets) == {"TL", "TM", "TR", "BR", "BM", "BL"}
    assert pockets["TL"].center[0] > 0 and pockets["TL"].center[1] > 0
    assert pockets["TM"].center[0] == pytest.approx(params.table.play_length / 2.0)
    assert pockets["TM"].center[1] < 40.0
    assert pockets["TR"].inward[0] < 0 and pockets["TR"].inward[1] > 0
    for p in pockets.values():
        assert geom.length(p.inward) == pytest.approx(1.0)


def test_spots_and_rack(params):
    spots = standard_spots(params.table)
    L, W = params.table.play_length, params.table.play_width
    assert spots["蓝球"] == pytest.approx((L / 2.0, W / 2.0))
    assert spots["粉球"][0] == pytest.approx(L * 0.75)
    assert spots["黑球"][0] == pytest.approx(L - params.table.black_spot_from_top)
    assert spots["黄球"][0] == pytest.approx(params.table.baulk_line)
    assert abs(spots["黄球"][1] - spots["绿球"][1]) == pytest.approx(2 * params.table.d_radius)

    rack = red_pack_positions(params.table)
    assert len(rack) == 15
    assert rack[0][0] > spots["粉球"][0]  # 顶点在粉球后方
    ys = [p[1] for p in rack]
    assert min(ys) < W / 2.0 < max(ys)
    # 相邻行间距 ≈ 球径 × sin60°（允许小间隙）
    row_x = sorted({round(p[0], 3) for p in rack})
    assert len(row_x) == 5
    gaps = [row_x[i + 1] - row_x[i] for i in range(4)]
    assert all(g == pytest.approx(gaps[0], rel=0.05) for g in gaps)


def test_table_model_helpers(params):
    L, W = params.table.play_length, params.table.play_width
    h = 1000.0 * W / L
    quad = [(0.0, 0.0), (1000.0, 0.0), (1000.0, h), (0.0, h)]
    model = TableModel(params.table, QuadTransform(quad, L, W))
    assert model.ball_radius_px() == pytest.approx(26.25 * 1000.0 / L, rel=1e-9)
    assert model.is_inside((100.0, 100.0))
    assert not model.is_inside((-50.0, 100.0), margin=10.0)
    corridor = model.pot_corridor(model.pockets["TM"])
    assert corridor == pytest.approx(params.table.middle_aperture / 2.0 - 26.25)
