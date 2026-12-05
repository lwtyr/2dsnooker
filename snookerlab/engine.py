"""管线编排：一帧图像 → 台面/球位/规则/路线。

这一层是"决策中枢"，它决定：
* 这一帧能不能出线（遮挡、球在动、确认球太少 → 不出线，只更新状态）；
* 要打哪颗球（规则层的合法目标 + 玩家手动覆盖）；
* 用什么坐标（台面 mm）交给规划器。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geom
from .geom import Point
from .params import Params
from .planner import Ball, ShotPlan, best_plan, plan_shots, route_options, safety_hint
from .render import RenderInput
from .rules import Referee, RulesState
from .table import TableModel
from .vision import (
    Detection,
    SceneState,
    Surface,
    SurfaceTracker,
    Tracker,
    detect_balls,
    detect_surface,
)
from .vision.track import STATE_BLOCKED, STATE_READY

SHOTS_LOG = Path.home() / ".snookerlab" / "shots.jsonl"


@dataclass
class AnalysisResult:
    frame_index: int
    scale: float                  # 原图/分析图
    state: str
    note: str
    surface: Surface | None
    detections: list[Detection]
    scene: SceneState | None
    rules: RulesState | None
    model: TableModel | None
    plan: ShotPlan | None
    alternatives: list[ShotPlan]
    safety: Point | None
    timings: dict[str, float] = field(default_factory=dict)

    def analysis_frame(self) -> np.ndarray | None:
        return None


class Engine:
    """把视觉、跟踪、规则、规划串起来，并维护按键覆盖状态。"""

    def __init__(self, params: Params) -> None:
        self.params = params
        self.surface_tracker = SurfaceTracker()
        self.tracker = Tracker(params.tracker)
        self.referee = Referee(potted_frames=params.tracker.potted_frames)
        self.frame_index = 0
        self.manual_pocket: str | None = None
        self.forced_color: str | None = None
        self.only_cushions = False
        self._override_anchor: Point | None = None
        self._last_r_px = 8.0

    # ------------------------------------------------------------------ #
    def reset_detection(self) -> None:
        """重识别（C 键）：清空台面锁定与轨迹。"""
        self.surface_tracker.reset()
        self.tracker.reset()
        self.frame_index = 0

    def set_manual_pocket(self, name: str | None, cue: Point | None = None) -> None:
        self.manual_pocket = name
        if name is not None:
            self._override_anchor = cue

    def set_forced_color(self, color: str | None, cue: Point | None = None) -> None:
        self.forced_color = color
        if color is not None:
            self._override_anchor = cue

    # ------------------------------------------------------------------ #
    def process(self, frame: np.ndarray) -> AnalysisResult:
        vp = self.params.vision
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        scale = 1.0
        analysis = frame
        if w > vp.analysis_width:
            scale = w / float(vp.analysis_width)
            analysis = cv2.resize(
                frame, (vp.analysis_width, int(round(h / scale))), interpolation=cv2.INTER_AREA
            )
        t_resize = time.perf_counter() - t0

        t1 = time.perf_counter()
        surface_raw = detect_surface(analysis, self.params)
        surface = self.surface_tracker.update(surface_raw)
        t_surface = time.perf_counter() - t1

        blocked = True
        note = ""
        if surface is None:
            note = "未找到台面"
        elif surface.coverage < vp.min_surface_coverage:
            note = f"台面覆盖不足({surface.coverage:.2f})"
        elif surface.blocked_ratio > vp.occlusion_block_ratio:
            note = f"台面被遮挡({surface.blocked_ratio:.2f})"
        else:
            blocked = False
            note = surface.quality_note

        t2 = time.perf_counter()
        detections: list[Detection] = []
        if surface is not None:
            detections = detect_balls(analysis, surface, self.params)
        t_balls = time.perf_counter() - t2

        r_px = 7.0
        if surface is not None:
            tf = surface.transform(self.params)
            r_px = tf.mm_to_px(self.params.table.ball_diameter / 2.0)
        scene = self.tracker.update(
            detections, blocked=blocked, ball_radius_px=max(r_px, 2.0)
        )
        self._last_r_px = max(r_px, 2.0)
        self.frame_index += 1

        # 规则层始终更新（滞回需要连续帧），但只有"稳定且未遮挡"才出线
        rules_state = self.referee.update(scene.counts())
        cue = scene.cue()
        if cue is not None:
            self.referee.note_cue_move(cue.pos)
            self._reset_manual_on_shot(cue.pos)

        plan: ShotPlan | None = None
        alternatives: list[ShotPlan] = []
        safety: Point | None = None
        model: TableModel | None = None
        t3 = time.perf_counter()
        if not blocked and scene.state == STATE_READY and cue is not None and surface is not None:
            model = TableModel(self.params.table, surface.transform(self.params))
            balls, cue_ball = self._to_table_balls(scene, model)
            legal = list(rules_state.legal_colors)
            if self.forced_color:
                legal = [self.forced_color]
            targets = [b for b in balls if b.color in legal]
            plans = plan_shots(model, cue_ball, targets, balls, self.params.planner)
            if self.only_cushions:
                cushions = [p for p in plans if p.cushions >= 1]
                plans = cushions or plans
            if self.manual_pocket:
                pinned = [p for p in plans if p.pocket.name == self.manual_pocket]
                plans = pinned or plans
            plan = best_plan(plans, self.params.planner)
            alternatives = route_options([p for p in plans if p is not plan], limit=2)
            if plan is None:
                reds = [b for b in balls if b.color == "红球"]
                safety = safety_hint(model, cue_ball, reds, balls)
        t_plan = time.perf_counter() - t3

        if blocked:
            state = STATE_BLOCKED
        elif scene.state != STATE_READY:
            state = scene.state
        elif plan is not None:
            state = STATE_READY
        else:
            state = "no_plan"

        return AnalysisResult(
            frame_index=self.frame_index,
            scale=scale,
            state=state,
            note=note or scene.note,
            surface=surface,
            detections=detections,
            scene=scene,
            rules=rules_state,
            model=model,
            plan=plan,
            alternatives=alternatives,
            safety=safety,
            timings={
                "resize": round(t_resize * 1000, 1),
                "surface": round(t_surface * 1000, 1),
                "balls": round(t_balls * 1000, 1),
                "plan": round(t_plan * 1000, 1),
                "total": round((time.perf_counter() - t0) * 1000, 1),
            },
        )

    # ------------------------------------------------------------------ #
    def _to_table_balls(self, scene: SceneState, model: TableModel) -> tuple[list[Ball], Ball]:
        balls: list[Ball] = []
        cue_ball: Ball | None = None
        k = model.transform.px_to_mm(1.0)
        r_phys = model.ball_radius
        for i, tb in enumerate(scene.confirmed()):
            r_mm = geom.clamp(tb.radius * k, 0.7 * r_phys, 1.4 * r_phys)
            pos = model.transform.px_to_table(tb.pos)
            ball = Ball(tb.color, pos, radius=r_mm, det_id=i)
            if tb.color == "白球" and cue_ball is None:
                cue_ball = ball
            balls.append(ball)
        if cue_ball is None:  # 理论上一帧不出线，这里只是类型收尾
            cue_ball = Ball("白球", (model.length / 2.0, model.width / 2.0), det_id=-1)
        return balls, cue_ball

    def _reset_manual_on_shot(self, cue_px: Point) -> None:
        """母球明显位移 → 上杆已打完，手动选袋/选球自动失效。"""
        if self.manual_pocket is None and self.forced_color is None:
            return
        if self._override_anchor is None:
            self._override_anchor = cue_px
            return
        d = geom.dist(cue_px, self._override_anchor)
        # 位移超过约 1.2 个球径（在分析分辨率下）就认为已经打了一杆
        if d > 2.4 * self._last_r_px:
            self.manual_pocket = None
            self.forced_color = None
            self._override_anchor = None

    # ------------------------------------------------------------------ #
    def render_input(self, result: AnalysisResult) -> RenderInput:
        return RenderInput(
            surface=result.surface,
            detections=result.detections,
            scene=result.scene,
            plan=result.plan,
            alternatives=result.alternatives,
            safety=result.safety,
            model=result.model,
            rules=result.rules,
            state=result.state,
            note=result.note,
        )

    # ------------------------------------------------------------------ #
    def log_shot(self, kind: str, result: AnalysisResult) -> None:
        """按 F8/F9 记录一杆反馈（进球/丢球），供以后做参数标定。"""
        SHOTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kind": kind,
            "state": result.state,
            "frame": result.frame_index,
        }
        if result.plan is not None:
            p = result.plan
            entry["plan"] = {
                "target": p.target_color,
                "pocket": p.pocket.name,
                "cushions": p.cushions,
                "cut_deg": round(p.cut_deg, 2),
                "power": round(p.power, 1),
                "chance": round(p.chance, 4),
                "cue_travel_mm": round(p.cue_travel, 1),
                "ghost_mm": [round(p.ghost[0], 1), round(p.ghost[1], 1)],
                "contact_mm": [round(p.contact[0], 1), round(p.contact[1], 1)],
            }
        if result.scene is not None:
            entry["counts"] = result.scene.counts()
        with open(SHOTS_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
