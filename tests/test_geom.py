"""纯几何层测试。"""

from __future__ import annotations

import math

import pytest

from snookerlab import geom


def test_vector_ops():
    assert geom.dist((0, 0), (3, 4)) == pytest.approx(5.0)
    assert geom.unit((0, 0)) == (0.0, 0.0)
    assert geom.unit((10, 0)) == pytest.approx((1.0, 0.0))
    assert geom.cross((1, 0), (0, 1)) == pytest.approx(1.0)
    assert geom.angle_between_deg((1, 0), (0, 1)) == pytest.approx(90.0)
    assert geom.wrap180(370.0) == pytest.approx(10.0)
    assert geom.wrap180(-190.0) == pytest.approx(170.0)


def test_closest_point_and_blocked():
    q, d = geom.closest_point_on_segment((5, 3), (0, 0), (10, 0))
    assert q == pytest.approx((5, 0))
    assert d == pytest.approx(3.0)
    # 端点外的投影会被夹住
    q2, d2 = geom.closest_point_on_segment((-4, 0), (0, 0), (10, 0))
    assert q2 == pytest.approx((0, 0))
    assert d2 == pytest.approx(4.0)
    assert geom.segment_blocked((0, 0), (10, 0), (5, 1.0), 1.5)
    assert not geom.segment_blocked((0, 0), (10, 0), (5, 2.0), 1.5)


def test_reflection():
    # 关于 y=0 镜像
    assert geom.reflect_point((3, 5), (0, 0), (10, 0)) == pytest.approx((3, -5))
    # 关于 x=0 镜像
    assert geom.reflect_point((3, 5), (0, 0), (0, 10)) == pytest.approx((-3, 5))


def test_segment_intersection():
    hit = geom.segment_intersection((0, 0), (10, 10), (0, 10), (10, 0))
    assert hit is not None
    point, t, s = hit
    assert point == pytest.approx((5, 5))
    assert t == pytest.approx(0.5) and s == pytest.approx(0.5)
    assert geom.segment_intersection((0, 0), (1, 0), (0, 5), (1, 5)) is None  # 平行


def test_kasa_circle_fit():
    pts = []
    for i in range(36):
        a = math.radians(i * 10)
        pts.append((100 + 12 * math.cos(a), 60 + 12 * math.sin(a)))
    fit = geom.kasa_circle_fit(pts)
    assert fit is not None
    cx, cy, r = fit
    assert (cx, cy) == pytest.approx((100.0, 60.0), abs=1e-6)
    assert r == pytest.approx(12.0, abs=1e-6)
    assert geom.fit_circle_residual(pts, fit) < 1e-6


def test_kasa_rejects_degenerate():
    assert geom.kasa_circle_fit([(0, 0), (1, 1)]) is None
    assert geom.kasa_circle_fit([(0, 0), (1, 0), (2, 0)]) is None


def test_polygon_helpers():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert abs(geom.polygon_area(square)) == pytest.approx(100.0)
    assert geom.point_in_polygon((5, 5), square)
    assert not geom.point_in_polygon((15, 5), square)
    shrunk = geom.inset_polygon(square, 2.0)
    assert geom.point_in_polygon((5, 5), shrunk)
    assert not geom.point_in_polygon((0.5, 5), shrunk)
    assert geom.polyline_length([(0, 0), (3, 4), (3, 10)]) == pytest.approx(11.0)
