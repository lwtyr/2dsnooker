"""Shared aiming computation and fresh-cursor updates over immutable frame snapshots."""
from dataclasses import replace
import math
import time

from .models import FrameState, Point, VisionResult
from .physics import solve


def solve_from_vision(config: dict, vision: VisionResult, direction: Point | None = None):
    direction = vision.aim_direction if direction is None else direction
    if (vision.table is None or vision.cue_ball is None or direction is None or
            (vision.moving and config["window"]["hide_when_moving"])):
        return None
    options = config["physics"].copy()
    if config["vision"]["auto_scale_radius"]:
        scale = vision.table.inner_rect.w / config["vision"]["reference_table_width_px"]
        options["pocket_hit_tolerance_px"] *= scale
        options["deflection_line_length"] *= scale
    return solve(vision.table, vision.balls, direction, **options)


def refresh_mouse_aim(config: dict, state: FrameState, cursor_screen: Point,
                      *, now: float | None = None) -> FrameState:
    """Recompute geometry from this cursor without extending the captured frame's age."""
    now = time.perf_counter() if now is None else now
    if (not state.active or state.client_rect is None or state.vision is None or
            now - state.captured_at > config["window"]["max_frame_age_ms"] / 1000):
        return replace(state, solution=None, active=False)
    vision = state.vision
    if vision.cue_ball is None:
        return replace(state, solution=None)
    dx = cursor_screen[0] - state.client_rect.x - vision.cue_ball.x
    dy = cursor_screen[1] - state.client_rect.y - vision.cue_ball.y
    length = math.hypot(dx, dy)
    if not math.isfinite(length) or length <= 1e-6:
        return replace(state, solution=None)
    direction = (dx / length, dy / length)
    fresh_vision = replace(vision, aim_direction=direction)
    return replace(state, vision=fresh_vision,
                   solution=solve_from_vision(config, fresh_vision, direction))
