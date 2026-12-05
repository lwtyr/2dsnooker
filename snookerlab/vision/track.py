"""跨帧跟踪：把逐帧检测整理成稳定的"场上球集 + 运动状态"。

要解决的问题
------------
* 单帧检测会抖（半径/圆心在 ±0.3px 级别跳），瞄准线跟着抖会很难受；
* 球在移动时不该出线（打的是运动中的球，算出来的线毫无意义）；
* 球的**消失**要区分"真的进袋了"和"被手/球杆/UI 挡了几帧"。

策略
----
* 同色最近邻关联（门限 = 球径 × gate_ratio），带线性速度预测；
* 每个轨迹保留最近 N 帧位置，输出**中位数**做平滑（比均值抗离群）；
* 连续命中 ``confirm_frames`` 帧才对外发布（避免一闪而过的假球）；
* 连续丢失 ``max_misses`` 帧才撤销（避免遮挡导致目标跳变）；
* 全场平均位移决定状态：``moving`` → ``settling`` → ``ready``；
  遮挡或球数异常时状态为 ``blocked``，上层据此暂停出线。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..geom import Point, dist
from ..params import TrackerParams
from .balls import Detection

STATE_MOVING = "moving"
STATE_SETTLING = "settling"
STATE_READY = "ready"
STATE_BLOCKED = "blocked"


@dataclass
class TrackedBall:
    color: str
    pos: Point
    radius: float
    velocity: Point = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    from_cluster: bool = False
    history: deque[Point] = field(default_factory=lambda: deque(maxlen=5))
    last_seen_frame: int = 0

    def predicted(self) -> Point:
        return (self.pos[0] + self.velocity[0], self.pos[1] + self.velocity[1])


@dataclass
class SceneState:
    """对外发布的场景状态。"""

    balls: list[TrackedBall]
    state: str
    motion: float
    frame_index: int
    note: str = ""

    def confirmed(self) -> list[TrackedBall]:
        return [b for b in self.balls if b.confirmed]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.confirmed():
            out[b.color] = out.get(b.color, 0) + 1
        return out

    def cue(self) -> TrackedBall | None:
        white = [b for b in self.confirmed() if b.color == "白球"]
        if not white:
            return None
        return max(white, key=lambda b: b.hits)


class Tracker:
    """轨迹管理器。"""

    def __init__(self, params: TrackerParams) -> None:
        self.params = params
        self.tracks: list[TrackedBall] = []
        self.frame_index = 0
        self._stable_frames = 0

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.tracks.clear()
        self.frame_index = 0
        self._stable_frames = 0

    def update(
        self,
        detections: list[Detection],
        *,
        blocked: bool = False,
        ball_radius_px: float = 7.0,
    ) -> SceneState:
        self.frame_index += 1
        p = self.params
        gate = max(p.gate_ratio * ball_radius_px * 2.0, 3.0)

        matched_det: set[int] = set()
        matched_track: set[int] = set()
        # 同色关联：先算所有候选对，按距离从小到大贪心
        pairs: list[tuple[float, int, int]] = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(detections):
                if d.color != t.color:
                    continue
                score = dist(d.pos, t.predicted())
                if score <= gate:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda x: x[0])
        for score, ti, di in pairs:
            if ti in matched_track or di in matched_det:
                continue
            matched_track.add(ti)
            matched_det.add(di)
            t = self.tracks[ti]
            d = detections[di]
            prev = t.pos
            t.history.append(d.pos)
            t.pos = _median_point(t.history)
            t.velocity = (d.pos[0] - prev[0], d.pos[1] - prev[1])
            t.radius = d.radius
            t.hits += 1
            t.misses = 0
            t.last_seen_frame = self.frame_index
            if t.hits >= p.confirm_frames:
                t.confirmed = True

        # 未匹配的轨迹：计丢失
        for ti, t in enumerate(self.tracks):
            if ti in matched_track:
                continue
            t.misses += 1
            t.velocity = (t.velocity[0] * 0.5, t.velocity[1] * 0.5)

        # 未匹配的检测：新轨迹
        for di, d in enumerate(detections):
            if di in matched_det:
                continue
            track = TrackedBall(
                color=d.color,
                pos=d.pos,
                radius=d.radius,
                from_cluster=d.from_cluster,
                last_seen_frame=self.frame_index,
            )
            track.history.append(d.pos)
            if p.confirm_frames <= 1:
                track.confirmed = True
            self.tracks.append(track)

        # 撤销长期丢失的轨迹
        self.tracks = [t for t in self.tracks if t.misses <= p.max_misses]

        # ------------------------------------------------------------------ #
        # 状态判定
        # ------------------------------------------------------------------ #
        confirmed = [t for t in self.tracks if t.confirmed]
        moving: list[float] = []
        for t in self.tracks:
            if t.hits >= 2:
                speed = float(np.hypot(t.velocity[0], t.velocity[1]))
                moving.append(speed)
        motion = float(np.median(moving)) if moving else 0.0

        note = ""
        if blocked:
            state = STATE_BLOCKED
            note = "台面被遮挡/看不清，暂停出线"
            self._stable_frames = 0
        elif len(confirmed) < 2:
            state = STATE_BLOCKED
            note = "确认的球太少"
            self._stable_frames = 0
        elif motion > p.motion_ratio * ball_radius_px:
            state = STATE_MOVING
            self._stable_frames = 0
        else:
            self._stable_frames += 1
            if self._stable_frames >= p.settle_frames:
                state = STATE_READY
            else:
                state = STATE_SETTLING

        return SceneState(
            balls=list(self.tracks),
            state=state,
            motion=motion,
            frame_index=self.frame_index,
            note=note,
        )


def _median_point(points: deque[Point] | list[Point]) -> Point:
    arr = np.array(points, dtype=np.float64)
    med = np.median(arr, axis=0)
    return (float(med[0]), float(med[1]))
