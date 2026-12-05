"""进球路线规划：直球 / 一库 / 两库，按成功率排序。

核心思路（"折叠法 / unfolding"）
-------------------------------
一库路线用镜像反射求解析解：把目标球（更准确说是"鬼球"位置）关于库边镜像，
母球到镜像点的直线与库边的交点就是自然反弹点——镜像变换天然保证入射角=反射角，
不需要迭代搜索，也不会有数值误差。

链路顺序永远是：母球 → (库边反弹点…) → 鬼球 → 目标球 → 袋口。
只有母球一段参与反弹，目标球始终是"鬼球→袋口"的直线（这与真实两球碰撞一致）。

成功率是**启发式**，不是物理仿真：由"袋口容错角 × 入射角余量 × 切角/库数惩罚"
经误差函数换算而来，参数在 :class:`~snookerlab.params.PlannerParams` 里可调。
它的用途是**排序与提示**，不应被当成真实进球概率。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import geom
from .geom import Point
from .params import PlannerParams
from .table import TableModel, Pocket

# 库边代号 → 所在直线 mm
RAIL_TOP = "T"
RAIL_BOTTOM = "B"
RAIL_LEFT = "L"
RAIL_RIGHT = "R"
ALL_RAILS = (RAIL_TOP, RAIL_BOTTOM, RAIL_LEFT, RAIL_RIGHT)


@dataclass(frozen=True)
class Ball:
    """一颗球（台面坐标 mm）。``radius`` 为 0 时用台面默认球半径。"""

    color: str
    pos: Point
    radius: float = 0.0
    det_id: int = -1

    def radius_of(self, model: TableModel) -> float:
        return self.radius if self.radius > 0 else model.ball_radius


@dataclass
class ShotPlan:
    """一条候选路线。坐标全部为台面 mm。"""

    target: Ball
    pocket: Pocket
    cushions: int
    ghost: Point
    contact: Point             # 目标球上的实际接触点
    aim_dir: Point             # 母球击打方向（单位向量）
    cue_route: list[Point]     # 母球路径节点：母球 → 反弹点… → 鬼球
    object_route: list[Point]  # 目标球路径：[目标球心, 袋口瞄准点]
    cut_deg: float
    cue_travel: float
    object_travel: float
    chance: float
    power: float
    reasons: list[str] = field(default_factory=list)

    @property
    def target_color(self) -> str:
        return self.target.color

    def describe(self) -> str:
        return (
            f"{self.target.color} → {self.pocket.name}"
            f" 切角{self.cut_deg:4.1f}° 力度{self.power:3.0f}"
            f" 成功率{self.chance * 100:4.1f}%"
            + (f" ({self.cushions}库)" if self.cushions else "")
        )


# --------------------------------------------------------------------------- #
# 基础几何
# --------------------------------------------------------------------------- #
def ghost_point(target: Ball, pocket: Pocket, radius: float) -> Point:
    """鬼球球心：目标球心沿"目标→袋口"反方向退 2r。"""
    u = geom.unit(geom.sub(pocket.center, target.pos))
    return geom.sub(target.pos, geom.mul(u, 2.0 * radius))


def contact_point(target: Ball, pocket: Pocket, radius: float) -> Point:
    """目标球上的接触点：球心沿进袋方向前移 r。"""
    u = geom.unit(geom.sub(pocket.center, target.pos))
    return geom.sub(target.pos, geom.mul(u, radius))


def reflect_across_rail(p: Point, rail: str, model: TableModel) -> Point:
    """把点关于某条库边直线镜像。"""
    L, W = model.length, model.width
    if rail == RAIL_TOP:
        return (p[0], -p[1])
    if rail == RAIL_BOTTOM:
        return (p[0], 2.0 * W - p[1])
    if rail == RAIL_LEFT:
        return (-p[0], p[1])
    if rail == RAIL_RIGHT:
        return (2.0 * L - p[0], p[1])
    raise ValueError(f"未知库边 {rail!r}")


def _rail_line(rail: str, model: TableModel) -> tuple[Point, Point]:
    L, W = model.length, model.width
    if rail == RAIL_TOP:
        return (0.0, 0.0), (L, 0.0)
    if rail == RAIL_BOTTOM:
        return (0.0, W), (L, W)
    if rail == RAIL_LEFT:
        return (0.0, 0.0), (0.0, W)
    return (L, 0.0), (L, W)


def _rail_axis(rail: str) -> int:
    """返回库边所在直线约束的坐标分量：0=x 固定，1=y 固定。"""
    return 1 if rail in (RAIL_TOP, RAIL_BOTTOM) else 0


def _rail_coord(rail: str, model: TableModel) -> float:
    if rail == RAIL_TOP:
        return 0.0
    if rail == RAIL_BOTTOM:
        return model.width
    if rail == RAIL_LEFT:
        return 0.0
    return model.length


def _rail_span(rail: str, model: TableModel) -> tuple[float, float]:
    """库边上的有效坐标范围（用于判断反弹点是否落在库边上）。"""
    lo = model.ball_radius
    hi = (model.length if rail in (RAIL_TOP, RAIL_BOTTOM) else model.width) - model.ball_radius
    return lo, hi


def _rail_hit_ok(point: Point, rail: str, model: TableModel, params: PlannerParams) -> bool:
    """反弹点必须落在库边有效范围内，且避开袋口。"""
    lo, hi = _rail_span(rail, model)
    along = point[0] if rail in (RAIL_TOP, RAIL_BOTTOM) else point[1]
    if not (lo <= along <= hi):
        return False
    # 与库边上各袋口的距离
    for pocket in model.pocket_list():
        pc = pocket.corner
        on_rail = abs(pc[1] - _rail_coord(rail, model)) < 1e-6 if rail in (
            RAIL_TOP,
            RAIL_BOTTOM,
        ) else abs(pc[0] - _rail_coord(rail, model)) < 1e-6
        if not on_rail:
            continue
        d = geom.dist(point, pc)
        if d < pocket.aperture / 2.0 + model.ball_radius * 0.5 + params.pocket_mouth_margin:
            return False
    return True


def _clear_ctx(balls: Sequence[Ball]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把球列表压成数组，供 `_leg_clear` 一次性向量化判定。"""
    if not balls:
        empty = np.zeros(0, dtype=np.float64)
        return np.zeros((0, 2)), empty, np.zeros(0, dtype=np.int64)
    pts = np.array([b.pos for b in balls], dtype=np.float64)
    radii = np.array([b.radius for b in balls], dtype=np.float64)
    ids = np.array([b.det_id for b in balls], dtype=np.int64)
    return pts, radii, ids


def _leg_clear(
    ctx: tuple[np.ndarray, np.ndarray, np.ndarray],
    start: Point,
    end: Point,
    moving_radius: float,
    exclude: Sequence[int],
) -> bool:
    """母球球心从 start 走到 end 的过程中是否撞到别的球（按两球半径之和判定）。

    一次算完所有球到线段的距离（去掉排除的母球/目标球），和逐球调用
    `geom.segment_clearance` 相比少了 Python 层的循环开销 —— 规划器每帧要判
    几千次，这里是它的主要成本。
    """
    pts, radii, ids = ctx
    if pts.shape[0] == 0:
        return True
    ax, ay = start
    bx, by = end
    ex, ey = bx - ax, by - ay
    denom = ex * ex + ey * ey
    if denom < 1e-12:
        t = np.zeros(pts.shape[0])
    else:
        t = ((pts[:, 0] - ax) * ex + (pts[:, 1] - ay) * ey) / denom
        np.clip(t, 0.0, 1.0, out=t)
    dx = pts[:, 0] - (ax + t * ex)
    dy = pts[:, 1] - (ay + t * ey)
    d = np.sqrt(dx * dx + dy * dy)
    hits = d < (radii + moving_radius - 1e-6)
    if exclude:
        for det_id in exclude:
            hits &= ids != det_id
    return not bool(hits.any())


# --------------------------------------------------------------------------- #
# 成功率启发式
# --------------------------------------------------------------------------- #
def _pot_tolerance_deg(target: Ball, pocket: Pocket, model: TableModel) -> float:
    """出球方向可偏的最大角度：由袋口"可通过走廊"在半程距离上的张角决定。"""
    corridor = model.pot_corridor(pocket)
    d = geom.dist(target.pos, pocket.center)
    if d < 1e-6 or corridor <= 0.0:
        return 0.0
    return math.degrees(math.atan2(corridor, d))


def _entry_factor(target: Ball, pocket: Pocket, model: TableModel) -> float:
    """入射角余量：越贴近袋口正对方向（角袋为对角线）越好，斜着塞袋迅速变难。

    注意方向约定：``pocket.inward`` 指向台内，而球的进袋方向是**从台内进入袋口**，
    因此比较对象是"接近台内的来向"（target→pocket 的反方向）与 inward 的夹角。
    """
    approach = geom.unit(geom.sub(target.pos, pocket.center))  # 球来时相对袋口的方位
    entry_deg = geom.angle_between_deg(approach, pocket.inward)
    accept = (
        model.params.corner_accept_deg if pocket.is_corner else model.params.middle_accept_deg
    )
    if accept <= 0:
        return 1.0
    ratio = min(entry_deg / accept, 1.5)
    return max(1.0 - ratio * ratio, 0.0)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def estimate_chance(
    model: TableModel,
    target: Ball,
    pocket: Pocket,
    cut_deg: float,
    cue_travel: float,
    cushions: int,
    params: PlannerParams,
) -> float:
    """成功率启发式：袋口容错 → 切角放大 → 噪声阈值 → 库数惩罚。"""
    tol = _pot_tolerance_deg(target, pocket, model)
    entry = _entry_factor(target, pocket, model)
    # 切角把母球方向误差放大到出球方向误差上的比例是 cos(切角)
    cos_cut = max(math.cos(math.radians(cut_deg)), 0.15)
    aim_tol = math.radians(tol * entry) / cos_cut

    sigma = math.radians(params.aim_noise_deg + params.aim_noise_per_1000mm_deg * cue_travel / 1000.0)
    if sigma <= 1e-9:
        base = 1.0
    else:
        base = max(2.0 * _norm_cdf(aim_tol / sigma) - 1.0, 0.0)

    cut_factor = 1.0 - params.cut_penalty * (1.0 - math.cos(math.radians(cut_deg)))
    cushion_factor = (1.0 - params.cushion_penalty) ** cushions
    return geom.clamp(base * cut_factor * cushion_factor, 0.0, 1.0)


def estimate_power(
    cue_travel: float, object_travel: float, cut_deg: float, params: PlannerParams
) -> float:
    """力度提示（1~100 的经验刻度，不是物理量）。

    目标球要走的距离折算成"等效母球行程"（每 1mm 目标球行程约需 2.2mm 母球行程），
    再做饱和映射，避免远台直线给出爆表数值。
    """
    effective = cue_travel + 2.2 * object_travel
    norm = 1.0 - math.exp(-max(effective, 0.0) / 2600.0)
    cut_boost = 1.0 + 0.10 * (1.0 - math.cos(math.radians(cut_deg)))
    value = params.power_min + (params.power_max - params.power_min) * norm * cut_boost
    return geom.clamp(value, 1.0, 100.0)


# --------------------------------------------------------------------------- #
# 路线生成
# --------------------------------------------------------------------------- #
def _build_plan(
    model: TableModel,
    cue: Ball,
    target: Ball,
    pocket: Pocket,
    params: PlannerParams,
    balls: Sequence[Ball],
    rail_seq: tuple[str, ...],
    ctx: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> ShotPlan | None:
    """生成一条候选路线；不合法返回 None。"""
    r = target.radius_of(model)
    ghost = ghost_point(target, pocket, r)
    contact = contact_point(target, pocket, r)
    exclude = (cue.det_id, target.det_id)
    moving_r = cue.radius_of(model)
    if ctx is None:
        ctx = _clear_ctx(balls)

    # 母球路径（含反弹点）
    nodes: list[Point] = [cue.pos]
    if not rail_seq:
        nodes.append(ghost)
    else:
        unfold = ghost
        for rail in reversed(rail_seq):
            unfold = reflect_across_rail(unfold, rail, model)
        # 第一段：母球 → 镜像鬼球 的直线与第一条库边相交
        rail1 = rail_seq[0]
        hit = geom.segment_intersection(cue.pos, unfold, *_rail_line(rail1, model))
        if hit is None:
            return None
        p1, t, _ = hit
        if not (0.0 <= t <= 1.0) or not _rail_hit_ok(p1, rail1, model, params):
            return None
        nodes.append(p1)
        if len(rail_seq) == 2:
            rail2 = rail_seq[1]
            mirror_cue = cue.pos
            for rail in rail_seq[:1]:
                mirror_cue = reflect_across_rail(mirror_cue, rail, model)
            mirror_ghost2 = reflect_across_rail(ghost, rail2, model)
            hit2 = geom.segment_intersection(mirror_cue, mirror_ghost2, *_rail_line(rail2, model))
            if hit2 is None:
                return None
            p2, t2, _ = hit2
            if not (0.0 <= t2 <= 1.0) or not _rail_hit_ok(p2, rail2, model, params):
                return None
            if geom.dist(p1, p2) < r * 0.6:  # 两个反弹点挤在一起没有意义
                return None
            nodes.append(p2)
        nodes.append(ghost)

    # 便宜的几何门槛先过：台面范围、切角（两者都不需要扫描别的球）
    if not model.is_inside(ghost, margin=-r):
        return None
    if geom.dist(ghost, target.pos) < 1e-6:
        return None
    incoming = geom.unit(geom.sub(ghost, cue.pos if not rail_seq else nodes[-2]))
    line_of_centers = geom.unit(geom.sub(target.pos, ghost))
    cut_deg = geom.angle_between_deg(incoming, line_of_centers)
    if cut_deg > 88.0:
        return None

    # 净空检查（贵，放最后）：母球各段 + 目标球到袋口
    for i in range(len(nodes) - 1):
        if not _leg_clear(ctx, nodes[i], nodes[i + 1], moving_r, exclude):
            return None
    if not _leg_clear(ctx, target.pos, pocket.center, r, exclude):
        return None

    # 母球击打方向 = 朝向路径的第一个节点（直球就是鬼球，带库就是反弹点）
    aim_dir = geom.unit(geom.sub(nodes[1], cue.pos))
    cue_travel = geom.polyline_length(nodes)
    object_travel = geom.dist(target.pos, pocket.center)
    chance = estimate_chance(model, target, pocket, cut_deg, cue_travel, len(rail_seq), params)
    power = estimate_power(cue_travel, object_travel, cut_deg, params)

    reasons: list[str] = []
    if rail_seq:
        reasons.append(f"{len(rail_seq)}库解围")
    if cut_deg > 45.0:
        reasons.append("大角度切球")
    if chance < params.min_chance:
        return None

    return ShotPlan(
        target=target,
        pocket=pocket,
        cushions=len(rail_seq),
        ghost=ghost,
        contact=contact,
        aim_dir=aim_dir,
        cue_route=nodes,
        object_route=[target.pos, pocket.center],
        cut_deg=cut_deg,
        cue_travel=cue_travel,
        object_travel=object_travel,
        chance=chance,
        power=power,
        reasons=reasons,
    )


def plan_for_target(
    model: TableModel,
    cue: Ball,
    target: Ball,
    params: PlannerParams,
    balls: Sequence[Ball],
) -> list[ShotPlan]:
    """枚举某颗目标球的所有可行路线（直球优先，再一库、两库）。"""
    plans: list[ShotPlan] = []
    ctx = _clear_ctx(balls)
    for pocket in model.pocket_list():
        plan = _build_plan(model, cue, target, pocket, params, balls, (), ctx)
        if plan is not None:
            plans.append(plan)
    if params.max_cushions >= 1:
        rail_pairs: list[tuple[str, ...]] = [(r,) for r in ALL_RAILS]
        if params.max_cushions >= 2:
            for r1 in ALL_RAILS:
                for r2 in ALL_RAILS:
                    if r1 == r2:
                        continue
                    rail_pairs.append((r1, r2))
        for rail_seq in rail_pairs:
            for pocket in model.pocket_list():
                plan = _build_plan(model, cue, target, pocket, params, balls, rail_seq, ctx)
                if plan is not None:
                    plans.append(plan)
    plans.sort(key=lambda p: (-p.chance, p.cushions, p.cut_deg))
    return plans


def plan_shots(
    model: TableModel,
    cue: Ball,
    targets: Sequence[Ball],
    balls: Sequence[Ball],
    params: PlannerParams,
) -> list[ShotPlan]:
    """对所有候选目标球规划，返回按成功率排序的路线表（每颗球保留最优一条 + 备选）。"""
    all_plans: list[ShotPlan] = []
    for target in list(targets)[: params.max_targets_examined]:
        all_plans.extend(plan_for_target(model, cue, target, params, balls))
    all_plans.sort(key=lambda p: (-p.chance, p.cushions, p.cut_deg, p.cue_travel))
    return all_plans


def best_plan(plans: Sequence[ShotPlan], params: PlannerParams) -> ShotPlan | None:
    """在候选里挑最优：先看成功率，再偏好高分彩球（若开启）、少库、小切角。"""
    usable = [p for p in plans if p.chance >= params.min_chance]
    if not usable:
        return None

    values = {"红球": 1, "黄球": 2, "绿球": 3, "棕球": 4, "蓝球": 5, "粉球": 6, "黑球": 7}

    def sort_key(p: ShotPlan) -> tuple:
        value_pref = -values.get(p.target_color, 0) if params.prefer_color_value else 0
        return (-round(p.chance, 4), value_pref, p.cushions, p.cut_deg, p.cue_travel)

    return min(usable, key=sort_key)


def route_options(plans: Sequence[ShotPlan], limit: int = 3) -> list[ShotPlan]:
    """备选路线：优先不同袋口，其次不同目标球。"""
    out: list[ShotPlan] = []
    seen_pockets: set[str] = set()
    for p in plans:
        if p.pocket.name in seen_pockets:
            continue
        seen_pockets.add(p.pocket.name)
        out.append(p)
        if len(out) >= limit:
            break
    if len(out) < limit:
        for p in plans:
            if p not in out:
                out.append(p)
            if len(out) >= limit:
                break
    return out


def safety_hint(
    model: TableModel, cue: Ball, reds: Sequence[Ball], balls: Sequence[Ball]
) -> Point | None:
    """没有可行进球路线时的保守提示：母球直线方向上最外层红球的碰撞点。

    这是"撞散球堆/防守"的方向提示，屏幕上必须与进球路线**区分显示**，
    不能伪装成能进球的线。
    """
    if not reds:
        return None
    cue_to_reds = sorted(reds, key=lambda b: geom.dist(cue.pos, b.pos))
    for target in cue_to_reds:
        direction = geom.unit(geom.sub(target.pos, cue.pos))
        contact = geom.sub(target.pos, geom.mul(direction, 2.0 * model.ball_radius))
        if geom.dist(cue.pos, contact) < model.ball_radius:
            continue
        blocked = False
        for b in balls:
            if b.det_id in (cue.det_id, target.det_id):
                continue
            if geom.segment_blocked(cue.pos, contact, b.pos, 2.0 * model.ball_radius):
                blocked = True
                break
        if not blocked:
            return contact
    return None
