"""Fresh cursor geometry must not mutate or extend a captured scene snapshot."""
from dataclasses import replace
import math

import pytest

from snooker_vision_overlay.aim import refresh_mouse_aim, solve_from_vision
from snooker_vision_overlay.config import load_config
from snooker_vision_overlay.models import Ball, BallColor, FrameState, Rect, TableGeometry, VisionResult


def scene():
    cue = Ball(100, 150, 10, BallColor.CUE)
    target = Ball(300, 150, 10, BallColor.RED)
    vision = VisionResult(TableGeometry(Rect(0, 0, 600, 300)), [cue, target], cue, (0, 1), False, "Ready")
    return FrameState(Rect(-800, 40, 600, 300), vision, captured_at=10, active=True)


def test_cursor_refresh_changes_hit_without_waiting_for_new_detection():
    config, original = load_config(), scene()
    first = refresh_mouse_aim(config, original, (-300, 190), now=10.01)
    second = refresh_mouse_aim(config, original, (-700, 300), now=10.02)
    assert first.solution.target_ball is original.vision.balls[1]
    assert second.solution.target_ball is None
    assert first.vision.aim_direction == (1, 0)
    assert original.vision.aim_direction == (0, 1)
    assert original.solution is None
    assert first.captured_at == second.captured_at == original.captured_at


def test_fresh_cursor_does_not_revive_stale_frame_or_moving_balls():
    config, original = load_config(), scene()
    stale = refresh_mouse_aim(config, original, (-300, 190), now=11)
    assert not stale.active and stale.solution is None
    original.vision.moving = True
    paused = refresh_mouse_aim(config, original, (-300, 190), now=10.01)
    assert paused.solution is None
    assert paused.vision.moving


@pytest.mark.parametrize("cursor", [(-700, 190), (math.inf, 190), (math.nan, 190)])
def test_invalid_or_zero_cursor_clears_previous_trajectory(cursor):
    config, original = load_config(), scene()
    original.solution = solve_from_vision(config, original.vision, (1, 0))
    fresh = refresh_mouse_aim(config, original, cursor, now=10.01)
    assert fresh.solution is None
    assert original.solution is not None


def test_missing_cue_or_inactive_scene_has_no_prediction():
    config, original = load_config(), scene()
    absent = replace(original, vision=replace(original.vision, cue_ball=None))
    assert refresh_mouse_aim(config, absent, (-300, 190), now=10.01).solution is None
    inactive = replace(original, active=False)
    assert refresh_mouse_aim(config, inactive, (-300, 190), now=10.01).solution is None


def test_shared_geometry_scales_options_without_mutating_configuration():
    config, state = load_config(), scene()
    before = config["physics"].copy()
    result = solve_from_vision(config, state.vision, (1, 0))
    assert result.target_ball == state.vision.balls[1]
    assert result.ghost_ball_pos == pytest.approx((280, 150))
    assert config["physics"] == before
