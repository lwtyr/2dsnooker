"""视觉层回归：合成场景上的台面/球/袋口/遮挡精度。

合成场景的好处是**真值精确已知**（球心、半径、台面四角都是渲染时定的），
所以这一组测试可以给出硬指标：球心误差、台面四角误差、误检/漏检数。
注意：阈值取得比实测结果宽松一档，避免渲染参数微调时测试变得脆弱。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from snookerlab import geom
from snookerlab.params import Params
from snookerlab.synth import build_scene, clearance_scene, open_play_scene
from snookerlab.vision import detect_balls, detect_surface


@pytest.fixture(scope="module")
def params() -> Params:
    return Params()


@pytest.fixture(scope="module")
def rack(params: Params):
    # 合成一次、多个测试复用（渲染比检测还慢）
    return build_scene(params, width=1200, height=675, supersample=1, noise=0.6, seed=3)


def _match(
    detections, truth, tol_ratio: float
) -> tuple[list[float], list[int]]:
    """按颜色贪心匹配，返回（匹配误差列表, 未匹配的真值下标）。"""
    used: set[int] = set()
    errs: list[float] = []
    misses: list[int] = []
    for ti, (color, pos, radius) in enumerate(truth):
        best, best_d = None, 1e9
        for di, det in enumerate(detections):
            if di in used or det.color != color:
                continue
            d = geom.dist(det.pos, pos)
            if d < best_d:
                best, best_d = di, d
        if best is not None and best_d <= tol_ratio * radius:
            used.add(best)
            errs.append(best_d)
        else:
            misses.append(ti)
    extras = [i for i in range(len(detections)) if i not in used]
    return errs, misses, extras  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# 台面
# --------------------------------------------------------------------------- #
def test_surface_matches_truth(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    assert surface is not None
    truth_quad = rack.truth_quad()
    errs = [geom.dist(a, b) for a, b in zip(surface.quad, truth_quad)]
    assert max(errs) < 4.0, f"台面四角误差过大: {errs}"
    assert surface.coverage > 0.90
    assert surface.blocked_ratio < 0.05
    assert len(surface.pockets) == 6


def test_felt_color_estimated(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    # 合成台呢是纯绿色系：色相应落在绿区，明度不能太低
    hue, sat, val = surface.felt_hsv
    assert 40 <= hue <= 90
    assert sat > 60 and val > 60


def test_pockets_near_truth(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    tf = surface.transform(params)
    for pocket in rack.model.pocket_list():
        truth_px = tf.table_to_px(pocket.center)
        got = surface.pockets[pocket.name]
        assert geom.dist(got, truth_px) < max(tf.mm_to_px(pocket.aperture), 6.0)


def test_occlusion_flagged(params: Params) -> None:
    scene = build_scene(
        params, width=900, height=520, supersample=1, noise=0.4,
        # 台面 mm 坐标 (x, y, w, h)：要盖住约四成台面才能越过遮挡阈值
        occlusion=(900.0, 250.0, 1900.0, 1300.0), seed=11,
    )
    surface = detect_surface(scene.image, params)
    assert surface is not None
    assert surface.blocked_ratio > params.vision.occlusion_block_ratio


# --------------------------------------------------------------------------- #
# 球
# --------------------------------------------------------------------------- #
def test_all_balls_detected(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    dets = detect_balls(rack.image, surface, params)
    truth = rack.truth_px()
    errs, misses, extras = _match(dets, truth, tol_ratio=0.6)
    assert not misses, f"漏检 {[truth[i][0] for i in misses]}"
    assert not extras, f"误检 {[dets[i].color for i in extras]}"


def test_ball_centers_subpixel(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    dets = detect_balls(rack.image, surface, params)
    truth = rack.truth_px()
    errs, _misses, _extras = _match(dets, truth, tol_ratio=0.6)
    radius = truth[0][2]
    assert np.mean(errs) < 0.30 * radius
    assert np.percentile(errs, 95) < 0.55 * radius


def test_ball_radius_close_to_truth(params: Params, rack) -> None:
    surface = detect_surface(rack.image, params)
    dets = detect_balls(rack.image, surface, params)
    truth = rack.truth_px()
    radius = truth[0][2]
    biases = []
    for _color, pos, r in truth:
        near = min(dets, key=lambda d: geom.dist(d.pos, pos))
        if geom.dist(near.pos, pos) < 0.6 * radius:
            biases.append(near.radius - r)
    assert biases
    # 球缘受渲染阴影影响会略微偏大（实测 +3% 上下），这里只卡在 12% 以内
    assert abs(float(np.median(biases))) < 0.12 * radius


def test_red_pack_count(params: Params, rack) -> None:
    """15 颗红球必须一颗不少——这是分水岭切分的关键回归。"""
    surface = detect_surface(rack.image, params)
    dets = detect_balls(rack.image, surface, params)
    assert sum(1 for d in dets if d.color == "红球") == 15


def test_detection_works_at_analysis_scale(params: Params, rack) -> None:
    """分析尺度（960 宽）下同样要能全检出——实时模式走的就是这条路。"""
    h, w = rack.image.shape[:2]
    scale = w / 960.0
    small = cv2.resize(rack.image, (960, int(round(h / scale))), interpolation=cv2.INTER_AREA)
    surface = detect_surface(small, params)
    dets = detect_balls(small, surface, params)
    assert len(dets) == 22
    assert sum(1 for d in dets if d.color == "红球") == 15
    assert sum(1 for d in dets if d.color == "白球") == 1


def test_open_scene_and_clearance_scene(params: Params) -> None:
    for builder, expected in ((open_play_scene, 9), (clearance_scene, 0)):
        scene = builder(params, width=1000, height=560, supersample=1, noise=0.4)
        surface = detect_surface(scene.image, params)
        dets = detect_balls(scene.image, surface, params)
        truth = scene.truth_px()
        _errs, misses, extras = _match(dets, truth, tol_ratio=0.6)
        assert not misses and not extras, f"{builder.__name__}: 漏检 {misses} 误检 {extras}"
        assert sum(1 for d in dets if d.color == "红球") == expected


def test_surface_tracker_lock(params: Params, rack) -> None:
    """连续帧上台面四角应稳定（EMA + 容差门限）。"""
    from snookerlab.vision import SurfaceTracker

    tracker = SurfaceTracker(params.vision)
    first = None
    for _ in range(6):
        s = tracker.update(detect_surface(rack.image, params))
        assert s is not None
        if first is None:
            first = s.quad
    drift = max(geom.dist(a, b) for a, b in zip(first, s.quad))
    assert drift < 1.0
