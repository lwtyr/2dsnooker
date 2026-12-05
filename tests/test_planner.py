"""路线规划测试：直球几何、镜像解、遮挡、排序、力度。"""

from __future__ import annotations

import math

import pytest

from snookerlab import geom
from snookerlab.params import Params
from snookerlab.planner import (
    Ball,
    _build_plan,
    best_plan,
    estimate_power,
    ghost_point,
    plan_for_target,
    plan_shots,
    safety_hint,
)
from snookerlab.table import QuadTransform, TableModel

L, W = 3569.0, 1778.0


@pytest.fixture
def model() -> TableModel:
    params = Params()
    quad = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 498.2), (0.0, 498.2)]
    return TableModel(params.table, QuadTransform(quad, L, W))


@pytest.fixture
def params() -> Params:
    return Params()


def _scene(cue_pos, target_pos, extra=(), target_color="红球"):
    cue = Ball("白球", cue_pos, det_id=0)
    target = Ball(target_color, target_pos, det_id=1)
    balls = [cue, target]
    for i, (color, pos) in enumerate(extra):
        balls.append(Ball(color, pos, det_id=10 + i))
    return cue, target, balls


def test_straight_pot_geometry(model, params):
    cue, target, balls = _scene((1784.5, 900.0), (1784.5, 300.0))
    plans = plan_for_target(model, cue, target, params.planner, balls)
    assert plans, "应有可行路线"
    tm_plans = [p for p in plans if p.pocket.name == "TM" and p.cushions == 0]
    assert tm_plans, "正对中袋的直球应存在"
    plan = tm_plans[0]
    assert plan.cut_deg == pytest.approx(0.0, abs=1e-6)
    r = model.ball_radius
    assert plan.ghost[1] == pytest.approx(300.0 + 2 * r)
    assert plan.contact[1] == pytest.approx(300.0 + r)
    assert plan.chance > 0.9
    # 直球路线的力度提示应是合理值
    assert 5.0 <= plan.power <= 100.0


def test_blocked_direct_forces_cushion(model, params):
    cue, target, balls = _scene(
        (1784.5, 900.0), (1784.5, 300.0), extra=[("绿球", (1784.5, 650.0))]
    )
    plans = plan_for_target(model, cue, target, params.planner, balls)
    straight = [p for p in plans if p.cushions == 0 and p.pocket.name == "TM"]
    assert not straight, "被挡住的直球不应出现"
    cushion = [p for p in plans if p.cushions == 1]
    assert cushion, "应存在一库路线"


def test_mirror_law_single_cushion(model, params):
    """一库路线必须满足反射定律，且总路程 = 母球到镜像鬼球的直线距离。"""
    cue, target, balls = _scene(
        (1784.5, 900.0), (1784.5, 300.0), extra=[("绿球", (1784.5, 650.0))]
    )
    plans = plan_for_target(model, cue, target, params.planner, balls)
    one_cushion = [p for p in plans if p.cushions == 1 and p.pocket.name == "TM"]
    assert one_cushion
    plan = one_cushion[0]
    p1 = plan.cue_route[1]
    incoming = geom.unit(geom.sub(p1, cue.pos))
    outgoing = geom.unit(geom.sub(plan.ghost, p1))
    # 判断反弹点在哪条库边，然后验证镜像关系
    if abs(p1[0]) < 1e-6:
        expect = (-incoming[0], incoming[1])
    elif abs(p1[0] - L) < 1e-6:
        expect = (-incoming[0], incoming[1])
    elif abs(p1[1]) < 1e-6:
        expect = (incoming[0], -incoming[1])
    else:
        expect = (incoming[0], -incoming[1])
    assert outgoing == pytest.approx(expect, abs=1e-9)
    # 路程 = 直线到镜像点
    if abs(p1[0]) < 1e-6:
        unfolded = (-plan.ghost[0], plan.ghost[1])
    elif abs(p1[0] - L) < 1e-6:
        unfolded = (2 * L - plan.ghost[0], plan.ghost[1])
    elif abs(p1[1]) < 1e-6:
        unfolded = (plan.ghost[0], -plan.ghost[1])
    else:
        unfolded = (plan.ghost[0], 2 * W - plan.ghost[1])
    assert plan.cue_travel == pytest.approx(geom.dist(cue.pos, unfolded), rel=1e-9)


def test_two_cushion_unfolding(model, params):
    """两库路线：两个反弹点都满足反射定律，总路程 = 母球到双重镜像点。"""
    cue, target, balls = _scene((400.0, 1500.0), (2600.0, 1300.0))
    found = []
    for rail_seq in [("L", "T"), ("T", "L"), ("B", "R"), ("R", "B"), ("L", "B"), ("B", "L")]:
        for pocket in model.pocket_list():
            plan = _build_plan(model, cue, target, pocket, params.planner, balls, rail_seq)
            if plan is not None:
                found.append(plan)
    assert found, "应能构造出两库路线"
    for plan in found:
        assert len(plan.cue_route) == 4
        p1, p2 = plan.cue_route[1], plan.cue_route[2]
        # 第一反弹点：入射（母球→p1）与出射（p1→p2）满足镜面关系
        incoming1 = geom.unit(geom.sub(p1, cue.pos))
        outgoing1 = geom.unit(geom.sub(p2, p1))
        if abs(p1[0]) < 1e-6 or abs(p1[0] - L) < 1e-6:
            expect1 = (-incoming1[0], incoming1[1])
        else:
            expect1 = (incoming1[0], -incoming1[1])
        assert outgoing1 == pytest.approx(expect1, abs=1e-9)
        # 第二反弹点
        incoming2 = outgoing1
        outgoing2 = geom.unit(geom.sub(plan.ghost, p2))
        if abs(p2[0]) < 1e-6 or abs(p2[0] - L) < 1e-6:
            expect2 = (-incoming2[0], incoming2[1])
        else:
            expect2 = (incoming2[0], -incoming2[1])
        assert outgoing2 == pytest.approx(expect2, abs=1e-9)


def test_bounce_point_not_in_pocket_mouth(model, params):
    """中袋正上方反弹是无效的：反弹点落在袋口范围内必须被拒绝。"""
    cue, target, balls = _scene((1784.5, 900.0), (1784.5, 300.0))
    plan = _build_plan(model, cue, target, model.pockets["TM"], params.planner, balls, ("T",))
    assert plan is None


def test_chance_decreases_with_cut_angle(model, params):
    """同一颗目标球、同一个袋口，只改变母球位置制造切角差异。"""
    target = Ball("红球", (2500.0, 889.0), det_id=1)
    pocket = model.pockets["TR"]
    u = geom.unit(geom.sub(pocket.center, target.pos))
    # 直球：母球在目标球正后方
    cue_a = Ball("白球", geom.sub(target.pos, geom.mul(u, 652.5)), det_id=0)
    # 大角度：把母球绕目标球旋转 45°
    rot = (u[0] * math.cos(math.radians(45)) - u[1] * math.sin(math.radians(45)),
           u[0] * math.sin(math.radians(45)) + u[1] * math.cos(math.radians(45)))
    cue_b = Ball("白球", geom.sub(target.pos, geom.mul(rot, 652.5)), det_id=0)

    plan_a = [p for p in plan_for_target(model, cue_a, target, params.planner, [cue_a, target])
              if p.pocket.name == "TR" and p.cushions == 0][0]
    plan_b = [p for p in plan_for_target(model, cue_b, target, params.planner, [cue_b, target])
              if p.pocket.name == "TR" and p.cushions == 0][0]
    assert plan_a.cut_deg == pytest.approx(0.0, abs=0.5)
    # 切角在"鬼球"处度量，与"绕目标球旋转 45°"略有差异，这里只约束量级
    assert 40.0 < plan_b.cut_deg < 55.0
    assert plan_a.chance > plan_b.chance


def test_near_impossible_cut_is_dropped(model, params):
    """切角接近 90° 的球不应作为进球路线输出。"""
    cue = Ball("白球", (100.0, 100.0), det_id=0)
    target = Ball("红球", (1784.5, 400.0), det_id=1)
    plans = plan_for_target(model, cue, target, params.planner, [cue, target])
    for p in plans:
        assert p.cut_deg <= 88.0


def test_power_monotonic_in_distance(params):
    near = estimate_power(200.0, 200.0, 0.0, params.planner)
    far = estimate_power(2500.0, 2000.0, 0.0, params.planner)
    assert far > near
    assert 1.0 <= near <= 100.0 and 1.0 <= far <= 100.0


def test_best_plan_ranking(model, params):
    cue = Ball("白球", (1784.5, 1000.0), det_id=0)
    easy = Ball("红球", (1784.5, 400.0), det_id=1)
    hard = Ball("红球", (3200.0, 1700.0), det_id=2)
    balls = [cue, easy, hard]
    plans = plan_shots(model, cue, [easy, hard], balls, params.planner)
    assert plans
    assert all(plans[i].chance >= plans[i + 1].chance - 1e-9 for i in range(len(plans) - 1))
    top = best_plan(plans, params.planner)
    assert top is not None
    assert top.chance >= plans[0].chance - 1e-9


def test_safety_hint_when_no_pot(model, params):
    """所有红球都被挡死时给出防守提示（最外层红球的碰撞点）。"""
    cue = Ball("白球", (200.0, 889.0), det_id=0)
    red = Ball("红球", (2100.0, 889.0), det_id=1)
    wall = [Ball("蓝球", (1150.0, y), det_id=100 + i) for i, y in enumerate(
        [200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0])]
    balls = [cue, red, *wall]
    hint = safety_hint(model, cue, [red], balls)
    assert hint is not None
    assert geom.dist(hint, red.pos) == pytest.approx(2 * model.ball_radius, rel=1e-6)


def test_ghost_and_contact_consistency(model, params):
    cue, target, balls = _scene((1000.0, 900.0), (2200.0, 900.0))
    plans = plan_for_target(model, cue, target, params.planner, balls)
    assert plans
    for p in plans[:3]:
        r = model.ball_radius
        assert geom.dist(p.ghost, p.target.pos) == pytest.approx(2 * r, rel=1e-6)
        assert geom.dist(p.contact, p.target.pos) == pytest.approx(r, rel=1e-6)
        # 接触点、目标球心、袋口共线，且接触点在"背离袋口"的一侧
        u1 = geom.unit(geom.sub(p.pocket.center, p.target.pos))
        u2 = geom.unit(geom.sub(p.contact, p.target.pos))
        assert geom.angle_between_deg(u1, u2) == pytest.approx(180.0, abs=0.5)
