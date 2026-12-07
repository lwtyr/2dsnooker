"""Synthetic tests isolated from the older snookerlab package and its fixtures."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

# Allow running this file by absolute path without installing either project.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from snooker_vision_overlay.models import BallColor, Rect
from snooker_vision_overlay.vision import VisionPipeline, hsv_mask


COLORS = {
    "white": (0, 0, 245), "red": (0, 235, 210), "yellow": (28, 230, 230),
    "green": (64, 245, 170), "brown": (16, 220, 115), "blue": (112, 225, 210),
    "pink": (158, 125, 235), "black": (0, 0, 25),
}


def bgr(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def scene(balls=(), *, table=(90, 65, 700, 350), size=(520, 880), radius=12,
          felt=(62, 180, 112), glints=False):
    """Configurable frame, ROI, felt, colors, radius and specular reflections."""
    image = np.full((*size, 3), 32, np.uint8)
    x, y, width, height = table
    cv2.rectangle(image, (x, y), (x + width - 1, y + height - 1), bgr(felt), -1)
    for name, bx, by in balls:
        color = COLORS[name] if isinstance(name, str) else name
        cv2.circle(image, (int(bx), int(by)), radius, bgr(color), -1)
        if glints and name != "white":
            cv2.circle(image, (int(bx) - 3, int(by) - 3), 3, (255, 255, 255), -1)
    return image


@pytest.fixture
def config():
    return {"vision": {
        "ball_radius_px": 12, "reference_table_width_px": 700,
        "auto_scale_radius": False, "table_margin_px": [2, 2, 2, 2],
        "table_rect": None, "table_min_area_ratio": .15,
        "jitter_deadzone_px": 1.5, "jitter_smoothing_px": 5,
        "jitter_alpha": .4, "motion_threshold_px": 5, "motion_settle_frames": 3,
    }}


def near(ball, point, tolerance=1.2):
    return math.dist(ball.center, point) <= tolerance


def test_offset_table_and_client_mouse_coordinates(config):
    image = scene([("white", 230, 190), ("red", 510, 270)])
    # An unrelated green HUD panel and white UI outside the table must not win.
    cv2.rectangle(image, (10, 8), (130, 30), bgr((60, 200, 180)), -1)
    cv2.rectangle(image, (600, 15), (810, 40), (255, 255, 255), -1)
    result = VisionPipeline(config).process(image, (330, 190))
    assert result.table.inner_rect == Rect(92, 67, 696, 346)
    assert len(result.balls) == 2
    assert near(result.cue_ball, (230, 190))
    assert result.aim_direction == pytest.approx((1, 0))
    assert not result.moving


def test_all_ball_colors_and_glints(config):
    balls = [(name, 160 + i * 72, 230) for i, name in enumerate(COLORS)]
    result = VisionPipeline(config).process(scene(balls, glints=True))
    assert len(result.balls) == len(balls)
    for name, x, y in balls:
        found = [b for b in result.balls if near(b, (x, y))]
        assert len(found) == 1, (name, result.balls)
        assert found[0].color.value == name
        assert found[0].confidence >= .65


@pytest.mark.parametrize("center", [(237, 216), (610, 310)])
def test_green_ball_within_felt_threshold(config, center):
    config["vision"].update(felt_saturation_tolerance=25, felt_value_tolerance=65)
    image = scene([((62, 202, 128), *center), ("white", 330, 180), ("red", 490, 230)])
    result = VisionPipeline(config).process(image, cursor=(700, 260))
    green = [ball for ball in result.balls if ball.color == BallColor.GREEN]
    assert len(result.balls) == 3
    assert len(green) == 1 and near(green[0], center)
    assert result.cue_ball is not None and result.aim_direction is not None


@pytest.mark.parametrize("saturation", [158, 202])
@pytest.mark.parametrize("shaded", [False, True])
def test_recover_green_ball_with_weak_or_partial_saturation_contrast(config, saturation, shaded):
    config["vision"].update(felt_saturation_tolerance=25, felt_value_tolerance=65)
    center = (237, 216)
    image = scene([((62, saturation, 128), *center), ("white", 330, 180)])
    if shaded:
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        ball = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= 12 ** 2
        image[ball & (xx <= center[0] - 5)] = bgr((62, 180, 92))
    result = VisionPipeline(config).process(image, cursor=(700, 260))
    green = [ball for ball in result.balls if ball.color == BallColor.GREEN]
    assert len(result.balls) == 2
    assert len(green) == 1 and near(green[0], center)
    assert result.cue_ball is not None and result.aim_direction is not None


@pytest.mark.parametrize("saturation", [158, 180, 202])
def test_green_markings_do_not_create_a_ball(config, saturation):
    config["vision"].update(felt_saturation_tolerance=25, felt_value_tolerance=65)
    image = scene([("white", 330, 180)])
    green = bgr((62, saturation, 128))
    cv2.rectangle(image, (180, 265), (197, 282), green, -1)
    cv2.line(image, (400, 280), (525, 280), green, 7)
    cv2.circle(image, (600, 240), 4, green, -1)
    cv2.circle(image, (680, 300), 12, bgr((62, 180, 84)), -1)
    result = VisionPipeline(config).process(image)
    assert len(result.balls) == 1
    assert result.cue_ball is not None


def test_contact_rack_separates_fifteen_red_balls(config):
    balls = [("white", 220, 240)]
    for row in range(5):
        for col in range(row + 1):
            balls.append(("red", 470 + round(row * 24 * math.sqrt(3) / 2),
                          240 + col * 24 - row * 12))
    result = VisionPipeline(config).process(scene(balls))
    red = [b for b in result.balls if b.color == BallColor.RED]
    assert len(red) == 15, [(b.x, b.y) for b in red]
    assert all(any(near(b, (x, y), 2) for b in red) for _, x, y in balls[1:])


def test_wrapped_red_range_and_circular_hue_core(config):
    config["vision"]["hsv_ranges"] = {"red": [[174, 100, 80], [5, 255, 255]]}
    image = scene([((179, 240, 210), 300, 220)])
    # Both sides of hue zero in one core must not average to cyan.
    yy, xx = np.indices(image.shape[:2])
    inside = ((xx - 300) ** 2 + (yy - 220) ** 2 <= 12 ** 2) & (xx >= 300)
    image[inside] = bgr((1, 240, 210))
    result = VisionPipeline(config).process(image)
    assert len(result.balls) == 1
    assert result.balls[0].color == BallColor.RED
    pixels = np.uint8([[[179, 200, 200], [1, 200, 200], [90, 200, 200]]])
    assert hsv_mask(pixels, config["vision"]["hsv_ranges"]["red"]).tolist() == [[255, 255, 0]]


def test_list_of_hsv_range_pairs(config):
    config["vision"]["hsv_ranges"] = {"red": [
        [[0, 100, 80], [5, 255, 255]], [[175, 100, 80], [179, 255, 255]],
    ]}
    result = VisionPipeline(config).process(scene([((178, 240, 210), 300, 220), ("red", 350, 220)]))
    assert [ball.color for ball in result.balls] == [BallColor.RED, BallColor.RED]


def test_white_ui_inside_table_is_not_the_cue(config):
    image = scene([("white", 260, 240), ("red", 470, 240)])
    cv2.rectangle(image, (540, 105), (725, 135), (255, 255, 255), -1)
    cv2.putText(image, "SCORE 100", (120, 130), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    result = VisionPipeline(config).process(image)
    assert near(result.cue_ball, (260, 240))
    assert sum(b.color == BallColor.CUE for b in result.balls) == 1


def test_radius_scaling_is_optional_and_uses_playable_width(config):
    config["vision"].update(auto_scale_radius=True, ball_radius_px=12,
                             reference_table_width_px=696)
    result = VisionPipeline(config).process(scene([("white", 230, 190)]))
    assert result.cue_ball.radius == pytest.approx(12)
    config["vision"]["reference_table_width_px"] = 1392
    small = VisionPipeline(config).process(scene([("white", 230, 190)], radius=6))
    assert small.cue_ball.radius == pytest.approx(6)
    config["vision"]["auto_scale_radius"] = False
    fixed = VisionPipeline(config).process(scene([("white", 230, 190)]))
    assert fixed.cue_ball.radius == pytest.approx(12)


def test_manual_roi_clipping_and_asymmetric_margins(config):
    config["vision"]["table_rect"] = [-10, 65, 800, 350]
    config["vision"]["table_margin_px"] = [3, 4, 5, 6]
    result = VisionPipeline(config).process(scene([("white", 230, 190)]))
    assert result.table.inner_rect == Rect(0, 68, 784, 343)
    assert near(result.cue_ball, (230, 190))


def test_temporal_deadzone_and_smoothing(config):
    pipeline = VisionPipeline(config)
    first = pipeline.process(scene([("white", 230, 190)]), (400, 190))
    deadzone = pipeline.process(scene([("white", 231, 190)]), (400, 190))
    smoothed = pipeline.process(scene([("white", 234, 190)]), (400, 190))
    assert deadzone.cue_ball.center == first.cue_ball.center
    assert smoothed.cue_ball.x == pytest.approx(231.6)
    assert not smoothed.moving


def test_motion_suppression_then_settle_without_permanent_freeze(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190), ("red", 500, 250)]), (650, 190))
    moved = scene([("white", 390, 190), ("red", 500, 250)])
    result = pipeline.process(moved, (650, 190))
    assert result.moving and result.aim_direction is None
    assert "moving" in result.status.lower()
    assert near(result.cue_ball, (390, 190))
    for _ in range(2):
        assert pipeline.process(moved, (650, 190)).moving
    settled = pipeline.process(moved, (650, 190))
    assert not settled.moving
    assert settled.aim_direction == pytest.approx((1, 0))


def test_transient_noncue_detections_do_not_pause_stationary_table(config):
    pipeline = VisionPipeline(config)
    balls = [("white", 230, 190), ("red", 500, 250)]
    cursor = (650, 190)
    pipeline.process(scene(balls), cursor)
    extra = pipeline.process(scene(balls + [("yellow", 430, 270)]), cursor)
    assert len(extra.balls) == 3
    assert not extra.moving and extra.aim_direction == pytest.approx((1, 0))
    missing = pipeline.process(scene(balls[:1]), cursor)
    assert len(missing.balls) == 1
    assert not missing.moving and missing.aim_direction == pytest.approx((1, 0))
    assert not pipeline.process(scene(balls), cursor).moving


def test_moved_table_geometry_clears_tracking_without_window_resize(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190)]))
    assert pipeline.process(scene([("white", 350, 190)])).moving
    recovered = pipeline.process(scene([("white", 320, 190)], table=(140, 65, 700, 350)), (650, 190))
    assert recovered.table.inner_rect == Rect(142, 67, 696, 346)
    assert near(recovered.cue_ball, (320, 190))
    assert not recovered.moving and recovered.aim_direction == pytest.approx((1, 0))


def test_combo_strokes_do_not_create_competing_black_balls(config):
    image = scene([("white", 230, 190), ("black", 630, 255)])
    # Ball-sized strokes on an oversized score graphic produce distance peaks.
    cv2.line(image, (380, 200), (465, 200), (0, 0, 0), 24)
    cv2.line(image, (465, 200), (465, 285), (0, 0, 0), 24)
    cv2.line(image, (465, 285), (380, 285), (0, 0, 0), 24)
    result = VisionPipeline(config).process(image, cursor=(650, 190))
    black = [b for b in result.balls if b.color == BallColor.BLACK]
    assert len(black) == 1
    assert near(black[0], (630, 255))


def test_continued_motion_restarts_settle_count(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190)]))
    assert pipeline.process(scene([("white", 250, 190)])).moving
    assert pipeline.process(scene([("white", 250, 190)])).moving
    assert pipeline.process(scene([("white", 275, 190)])).moving
    for _ in range(2):
        assert pipeline.process(scene([("white", 275, 190)])).moving
    assert not pipeline.process(scene([("white", 275, 190)])).moving


def test_slow_motion_accumulates_among_stationary_balls(config):
    pipeline = VisionPipeline(config)
    stationary = [("red", 500, 250), ("blue", 600, 300)]
    pipeline.process(scene([("white", 230, 190)] + stationary), (650, 190))
    assert not pipeline.process(scene([("white", 233, 190)] + stationary), (650, 190)).moving
    for x in (236, 239, 242, 245, 248):
        result = pipeline.process(scene([("white", x, 190)] + stationary), (650, 190))
        assert result.moving and result.aim_direction is None
    for _ in range(2):
        assert pipeline.process(scene([("white", 248, 190)] + stationary), (650, 190)).moving
    assert not pipeline.process(scene([("white", 248, 190)] + stationary), (650, 190)).moving


def test_decelerating_ball_does_not_settle_while_still_rolling(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190)]))
    assert pipeline.process(scene([("white", 240, 190)])).moving
    for x in (243, 246, 249, 252, 255):
        assert pipeline.process(scene([("white", x, 190)])).moving
    for _ in range(2):
        assert pipeline.process(scene([("white", 255, 190)])).moving
    assert not pipeline.process(scene([("white", 255, 190)])).moving


def test_one_to_one_class_aware_tracking(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 220, 200), ("red", 400, 230), ("red", 426, 230)]))
    result = pipeline.process(scene([("white", 220, 200), ("red", 402, 230), ("red", 428, 230)]))
    red = sorted((b for b in result.balls if b.color == BallColor.RED), key=lambda b: b.x)
    assert len(red) == 2
    assert [b.x for b in red] == pytest.approx([400.8, 426.8])
    assert red[1].x - red[0].x > 24
    assert result.cue_ball.color == BallColor.CUE


def test_reset_and_frame_resize_discard_table_and_temporal_state(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190)]))
    assert pipeline.process(scene([("white", 350, 190)])).moving
    pipeline.reset()
    fresh = pipeline.process(scene([("white", 350, 190)]))
    assert not fresh.moving
    missing = pipeline.process(np.zeros((120, 180, 3), np.uint8))
    assert missing.table is None and missing.balls == []
    smaller = pipeline.process(scene([("white", 140, 130)], table=(40, 30, 350, 200), size=(280, 440)))
    assert smaller.table.inner_rect == Rect(42, 32, 346, 196)
    assert not smaller.moving


def test_table_cache_expires_and_reset_clears_it(config):
    pipeline = VisionPipeline(config)
    frame = scene()
    assert pipeline.process(frame).table
    blank = np.zeros_like(frame)
    assert pipeline.process(blank).table is None
    assert pipeline._cached_rect is not None
    pipeline.reset()
    assert pipeline.process(blank).table is None
    assert pipeline._cached_rect is None
    pipeline.process(frame)
    for _ in range(3):
        assert pipeline.process(blank).table is None
        assert pipeline._cached_rect is not None
    assert pipeline.process(blank).table is None
    assert pipeline._cached_rect is None


def test_vision_cue_axis_points_from_stick_toward_ball(config):
    image = scene([("white", 340, 230), ("red", 530, 230)])
    cv2.line(image, (170, 230), (322, 230), (150, 200, 225), 5)
    cv2.line(image, (480, 140), (710, 140), (150, 200, 225), 4)
    result = VisionPipeline(config).process(image, mode="vision")
    assert near(result.cue_ball, (340, 230))
    assert result.aim_direction is not None
    assert result.aim_direction[0] > .99
    assert abs(result.aim_direction[1]) < .05


def test_diagonal_cue_axis_and_no_stick(config):
    balls = [("white", 360, 250), ("red", 560, 290)]
    image = scene(balls)
    cv2.line(image, (240, 130), (345, 235), (150, 200, 225), 5)
    result = VisionPipeline(config).process(image, mode="vision")
    assert result.aim_direction == pytest.approx((2 ** -.5, 2 ** -.5), abs=.04)
    assert VisionPipeline(config).process(scene(balls), mode="vision").aim_direction is None


def test_invalid_frame_and_mode_are_explicit(config):
    pipeline = VisionPipeline(config)
    with pytest.raises(ValueError):
        pipeline.process(np.zeros((50, 50), np.uint8))
    with pytest.raises(ValueError):
        pipeline.process(np.zeros((50, 50, 3), np.float32))
    with pytest.raises(ValueError):
        pipeline.process(scene(), mode="invalid")


def test_headless_calibrator_cli_preserves_config_and_emits_json(config, tmp_path):
    image_path = tmp_path / "synthetic.png"
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "analysis.json"
    cv2.imwrite(str(image_path), scene([("white", 230, 190), ("red", 500, 250)]))
    original = copy.deepcopy(config)
    original["overlay"] = {"opacity": .75}
    config_path.write_text(yaml.safe_dump(original), encoding="utf-8")
    completed = subprocess.run([
        sys.executable, "-m", "snooker_vision_overlay.calibrator", "--analyze", str(image_path),
        "--config", str(config_path), "--output", str(output_path),
    ], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["table_rect"] == [92, 67, 696, 346]
    assert len(report["balls"]) == 2
    assert report["cue_ball"] == pytest.approx([230, 190])
    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == original
    assert output_path.with_suffix(".png").is_file()


def test_signed_margins_expand_in_top_bottom_left_right_order(config):
    config["vision"]["table_margin_px"] = [-3, -4, -5, -6]
    result = VisionPipeline(config).process(scene([("white", 230, 190)]))
    assert result.table.inner_rect == Rect(85, 62, 711, 357)


def test_cached_table_revalidates_offset_changes_in_same_frame_size(config):
    pipeline = VisionPipeline(config)
    pipeline.process(scene([("white", 230, 190)]))
    result = pipeline.process(scene([("white", 250, 200)], table=(110, 75, 700, 350)))
    assert result.table.inner_rect == Rect(112, 77, 696, 346)
    assert near(result.cue_ball, (250, 200))


def test_square_white_ui_does_not_create_a_cue_ball(config):
    image = scene([("red", 470, 240)])
    cv2.rectangle(image, (600, 170), (622, 192), (255, 255, 255), -1)
    assert VisionPipeline(config).process(image).cue_ball is None


def test_preserved_full_rack_example_detects_twenty_two_balls():
    from snooker_vision_overlay.config import load_config
    example = Path(__file__).resolve().parents[1] / "examples" / "sample.png"
    config = load_config(example.with_suffix(".yaml"))
    result = VisionPipeline(config).process(cv2.imread(str(example)), mode="vision")
    assert len(result.balls) == 22
    assert sum(ball.color == BallColor.RED for ball in result.balls) == 15
    assert result.cue_ball is not None
    assert result.aim_direction is not None


def test_headless_helper_annotates_and_solves_cursor_aim(config, tmp_path):
    from snooker_vision_overlay.calibrator import analyze_image
    source = tmp_path / "sample.png"
    output = tmp_path / "annotated.png"
    image = scene([("white", 230, 190), ("red", 500, 190)])
    cv2.imwrite(str(source), image)
    assert analyze_image(source, config, output, cursor=(600, 190)) == 0
    report = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["aim_direction"] == pytest.approx([1, 0])
    assert report["solution"]["target_ball"]["color"] == "red"
    assert report["solution"]["ghost_ball_pos"] == pytest.approx([476, 190])
    assert report["detections"] == report["balls"]
    assert report["coordinate_space"] == "client_physical_pixels"
    assert not np.array_equal(cv2.imread(str(output)), image)
    with pytest.raises(ValueError, match="source image"):
        analyze_image(source, config, source, cursor=(600, 190))


def test_identical_frame_reuses_detection_but_updates_cursor_aim(config, monkeypatch):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 230, 190), ("red", 500, 250)])
    right = pipeline.process(image, (330, 190))
    down = pipeline.process(image.copy(), (230, 290))
    assert detector.call_count == 1
    assert right.aim_direction == pytest.approx((1, 0))
    assert down.aim_direction == pytest.approx((0, 1))


def test_identical_detection_cache_still_advances_motion_settling(config, monkeypatch):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    pipeline.process(scene([("white", 230, 190)]), (650, 190))
    moved = scene([("white", 350, 190)])
    assert pipeline.process(moved, (650, 190)).moving
    for _ in range(2):
        assert pipeline.process(moved.copy(), (650, 190)).moving
    settled = pipeline.process(moved.copy(), (650, 190))
    assert detector.call_count == 2
    assert not settled.moving
    assert settled.aim_direction == pytest.approx((1, 0))


@pytest.mark.parametrize("pixel", [(200, 300), (0, 0)])
def test_any_changed_pixel_forces_detection_and_replaces_last_cache(config, monkeypatch, pixel):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 230, 190)])
    pipeline.process(image)
    changed = image.copy()
    changed[pixel][0] ^= 1
    pipeline.process(changed)
    assert detector.call_count == 2
    pipeline.process(changed.copy())
    assert detector.call_count == 2
    # The cache holds only the immediately preceding detector frame.
    pipeline.process(image)
    assert detector.call_count == 3


def test_caller_can_overwrite_capture_buffer_without_aliasing_cache(config, monkeypatch):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 230, 190)])
    pipeline.process(image)
    image[:] = scene([("white", 350, 190)])
    moved = pipeline.process(image)
    assert detector.call_count == 2
    assert near(moved.cue_ball, (350, 190))
    assert moved.moving


def test_cached_foreground_supports_switching_from_mouse_to_cue_mode(config, monkeypatch):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 340, 230), ("red", 530, 230)])
    cv2.line(image, (170, 230), (322, 230), (150, 200, 225), 5)
    pipeline.process(image, cursor=(340, 330))
    for _ in range(2):
        result = pipeline.process(image.copy(), mode="cue")
        assert result.aim_direction == pytest.approx((1, 0), abs=.05)
    assert detector.call_count == 1


def test_detection_invalidation_preserves_table_and_tracking(config, monkeypatch):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 230, 190)])
    pipeline.process(image)
    previous_raw, previous_table = pipeline._raw_balls, pipeline._cached_rect
    pipeline.invalidate_detection_cache()
    assert pipeline._raw_balls is previous_raw
    assert pipeline._cached_rect is previous_table
    assert not pipeline.process(image).moving
    assert detector.call_count == 2
    pipeline.reset()
    pipeline.process(image)
    assert detector.call_count == 3


@pytest.mark.parametrize("key,value", [("table_margin_px", [3, 4, 5, 6]), ("ball_radius_px", 12.1)])
def test_detection_cache_checks_table_mapping_and_effective_radius(config, monkeypatch, key, value):
    pipeline = VisionPipeline(config)
    detector = Mock(wraps=pipeline._detect_balls)
    monkeypatch.setattr(pipeline, "_detect_balls", detector)
    image = scene([("white", 230, 190)])
    pipeline.process(image)
    pipeline.settings[key] = value
    pipeline.process(image)
    assert detector.call_count == 2


def test_shaded_cue_with_unilateral_shadow_and_square_ui(config):
    config["vision"]["hsv_ranges"] = {"cue_white": [[0, 0, 185], [179, 65, 255]]}
    image = scene([("red", 500, 250)])
    cv2.circle(image, (232, 192), 12, bgr((0, 10, 110)), -1)
    cv2.circle(image, (230, 190), 12, bgr((0, 15, 205)), -1)
    cv2.circle(image, (233, 187), 6, bgr((0, 5, 245)), -1)
    cv2.rectangle(image, (600, 170), (622, 192), (230, 230, 230), -1)
    result = VisionPipeline(config).process(image, (650, 190))
    assert result.cue_ball is not None
    assert near(result.cue_ball, (230, 190), 3)
    assert result.cue_ball.radius == 12
    assert result.aim_direction is not None


def test_animated_solid_banner_does_not_trigger_ball_motion(config):
    pipeline = VisionPipeline(config)
    for y in (280, 268, 256, 244):
        image = scene([("white", 230, 190), ("red", 600, 200)])
        cv2.rectangle(image, (400, y), (600, y + 29), bgr((64, 245, 170)), -1)
        result = pipeline.process(image, (650, 190))
        assert len(result.balls) == 2
        assert not result.moving
        assert result.aim_direction is not None


def test_saved_live_frames_shaded_cue_stays_ready_when_available():
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "out" / "diagnostic_live").glob("frame_*.png"))
    if len(paths) != 8:
        pytest.skip("Saved live diagnostic frames are not distributed with the tests")
    from snooker_vision_overlay.config import load_config
    config = load_config(root / "snooker_vision_overlay" / "config.yaml")
    config["vision"]["ball_radius_px"] = 13.7
    config["vision"]["hsv_ranges"]["cue_white"][0][2] = 185
    pipeline = VisionPipeline(config)
    for path in paths:
        result = pipeline.process(cv2.imread(str(path)), cursor=(700, 330))
        assert result.cue_ball is not None, path.name
        assert near(result.cue_ball, (300, 531)), path.name
        assert result.cue_ball.radius == pytest.approx(13.4671)
        assert len(result.balls) == 5, path.name
        assert not result.moving, path.name
        assert result.status == "Ready", path.name
        vector = np.asarray((700, 330)) - result.cue_ball.center
        assert result.aim_direction == pytest.approx(vector / np.linalg.norm(vector))


def shaded_cue(image, center, radius=12):
    """Neutral shaded body, with the bright lobe deliberately off center."""
    yy, xx = np.indices(image.shape[:2])
    dx, dy = xx - center[0], yy - center[1]
    disk = dx ** 2 + dy ** 2 <= radius ** 2
    hsv = np.zeros_like(image)
    hsv[:, :, 1] = 18
    hsv[:, :, 2] = np.clip(187.5 + (dx - dy) * 37.5 / (radius * 2 ** .5), 150, 225)
    image[disk] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[disk]
    cv2.circle(image, (center[0] + 3, center[1] - 3), 3, bgr((0, 5, 225)), -1)
    return image


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_shaded_cue_attached_neutral_stick_uses_body_center(config, direction):
    config["vision"]["hsv_ranges"] = {"cue_white": [[0, 0, 195], [179, 65, 255]]}
    center = (340, 240)
    image = scene([("red", 530, 230)])
    tip = tuple(center[i] + direction[i] * 8 for i in range(2))
    end = tuple(center[i] + direction[i] * 130 for i in range(2))
    cv2.line(image, tip, end, bgr((0, 15, 210)), 5)
    shaded_cue(image, center)
    result = VisionPipeline(config).process(image)
    assert result.cue_ball is not None
    assert near(result.cue_ball, center, 1)
    assert result.cue_ball.radius == 12
    assert len(result.balls) == 2
    assert any(ball.color == BallColor.RED for ball in result.balls)


def test_cue_detection_does_not_depend_on_foreground_distance_peak(config):
    center = (340, 240)
    image = shaded_cue(scene(), center)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    result = VisionPipeline(config)._detect_balls(hsv, np.zeros(image.shape[:2], np.uint8),
                                                Rect(0, 0, image.shape[1], image.shape[0]), 12)
    assert len(result) == 1
    assert result[0].color == BallColor.CUE
    assert near(result[0], center, 1)


@pytest.mark.parametrize("center", [(340, 240), (105, 240), (775, 240), (340, 80), (340, 400)])
def test_dim_shaded_cue_touching_red_or_near_cushion(config, center):
    image = scene([("red", center[0] + 24, center[1])]) if center == (340, 240) else scene()
    shaded_cue(image, center)
    result = VisionPipeline(config).process(image)
    assert result.cue_ball is not None
    assert near(result.cue_ball, center, 1)
    assert result.cue_ball.radius == 12
    if center == (340, 240):
        assert len(result.balls) == 2
        assert any(ball.color == BallColor.RED and near(ball, (364, 240)) for ball in result.balls)


@pytest.mark.parametrize("half_size", [9, 10, 11, 12, 13, 14])
def test_cue_sized_white_square_rejected_with_or_without_round_cue(config, half_size):
    image = scene([("red", 470, 240)])
    cv2.rectangle(image, (620 - half_size, 180 - half_size),
                  (620 + half_size, 180 + half_size), (245, 245, 245), -1)
    assert VisionPipeline(config).process(image).cue_ball is None
    shaded_cue(image, (260, 240))
    result = VisionPipeline(config).process(image)
    assert result.cue_ball is not None and near(result.cue_ball, (260, 240), 1)
    assert sum(ball.color == BallColor.CUE for ball in result.balls) == 1


@pytest.mark.parametrize("name", ["red", "yellow", "green", "brown", "blue", "pink", "black"])
@pytest.mark.parametrize("glint_radius", [3, 7, 10])
def test_colored_sphere_with_central_white_glint_never_becomes_cue(config, name, glint_radius):
    image = scene([(name, 350, 240)])
    cv2.circle(image, (350, 240), glint_radius, (245, 245, 245), -1)
    assert VisionPipeline(config).process(image).cue_ball is None


def test_cue_disappearance_and_same_buffer_cache_never_carry_old_identity(config):
    pipeline = VisionPipeline(config)
    image = shaded_cue(scene([("red", 530, 230)]), (340, 240))
    assert pipeline.process(image).cue_ball is not None
    image[:] = scene([("red", 530, 230)])
    # A tiny residual glint or a stick at the old center is not fresh ball evidence.
    cv2.circle(image, (340, 240), 3, (255, 255, 255), -1)
    cv2.line(image, (200, 240), (328, 240), (210, 210, 210), 5)
    for _ in range(4):
        result = pipeline.process(image)
        assert result.cue_ball is None
        assert all(ball.color != BallColor.CUE for ball in result.balls)
    image[:] = shaded_cue(scene([("red", 530, 230)]), (400, 240))
    assert near(pipeline.process(image).cue_ball, (400, 240), 1)


@pytest.mark.parametrize("directory,expected_count", [
    ("diagnostic_live2", 8), ("cue_diagnostic", 16), ("cue_diagnostic_extended", 42),
])
def test_saved_cue_replays_fit_neutral_body_without_history(directory, expected_count):
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "out" / directory).glob("frame_*.png"))
    if len(paths) != expected_count:
        pytest.skip("Saved live diagnostic frames are not distributed with the tests")
    from snooker_vision_overlay.config import load_config
    config = load_config(root / "snooker_vision_overlay" / "config.yaml")
    config["vision"]["ball_radius_px"] = 13.7
    for path in paths:
        # Independent pipelines prohibit a previous detection from masking a miss.
        image = cv2.imread(str(path))
        result = VisionPipeline(config).process(image)
        assert result.cue_ball is not None, path.name
        assert result.cue_ball.radius == pytest.approx(13.4671)
        assert sum(ball.color == BallColor.CUE for ball in result.balls) == 1
        # The target is an independently measurable full neutral component, not
        # the small bright glint or the union-foreground distance peak.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        neutral = cv2.inRange(hsv, (0, 0, 100), (179, 65, 255))
        contours, _ = cv2.findContours(neutral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bodies = [contour for contour in contours if 400 < cv2.contourArea(contour) < 600]
        assert any(math.dist(cv2.minEnclosingCircle(body)[0], result.cue_ball.center) < 2
                   for body in bodies), path.name
        assert not any(ball.color == BallColor.UNKNOWN and
                       math.dist(ball.center, result.cue_ball.center) < 15 for ball in result.balls)
