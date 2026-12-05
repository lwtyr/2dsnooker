"""Independent analytic image labels and regressions for object-center precision.

Only the renderer knows the truth. Pixel centers are integers; supersamples
cover [pixel-.5, pixel+.5), avoiding the common half-pixel label/resize bias.
Run with -s to see paired mean/p95 errors, saved-frame movement and timings.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from snooker_vision_overlay.models import Ball, BallColor, Rect
from snooker_vision_overlay.vision import VisionPipeline


ROOT = Path(__file__).resolve().parents[2]
COLORS = {
    "red": (0, 235, 210), "yellow": (28, 230, 230),
    "green": (64, 245, 170), "brown": (16, 220, 115),
    "blue": (112, 225, 210), "pink": (158, 125, 235),
    "black": (0, 0, 25), "white": (0, 10, 220),
}
FELT = (62, 180, 112)


def bgr(hsv):
    return cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0].astype(float)


def settings(radius=12, shape=(210, 550)):
    return {"vision": {"ball_radius_px": radius, "auto_scale_radius": False,
                       "table_rect": [0, 0, shape[1], shape[0]], "table_margin_px": 0,
                       "jitter_deadzone_px": 0, "jitter_smoothing_px": 0}}


def analytic_scene(labels, radius=12, *, shape=(210, 550), scale=10,
                   shaded=True, shadow=True, glint=True, lighting=0):
    """Area-integrate analytic disks, lighting and shadows, without cv2 circles.

    Labels are supplied in output pixel coordinates independently of detection.
    Rasterize small patches to keep high supersampling inexpensive.
    """
    image = np.empty((*shape, 3), np.uint8)
    image[:] = bgr(FELT)
    for name, cx, cy in labels:
        extent = math.ceil(radius * 2.1)
        x0, y0 = max(0, math.floor(cx) - extent), max(0, math.floor(cy) - extent)
        x1, y1 = min(shape[1], math.ceil(cx) + extent), min(shape[0], math.ceil(cy) + extent)
        yy = y0 + (np.arange((y1 - y0) * scale) + .5) / scale - .5
        xx = x0 + (np.arange((x1 - x0) * scale) + .5) / scale - .5
        dx, dy = xx[None, :] - cx, yy[:, None] - cy
        squared = dx ** 2 + dy ** 2
        disk = squared <= radius ** 2
        patch = np.repeat(np.repeat(image[y0:y1, x0:x1], scale, 0), scale, 1).astype(float)
        if shadow:
            cast = ((dx - radius * .16) / (radius * 1.04)) ** 2 + ((dy - radius * .12) / radius) ** 2 < 1
            patch[cast] = bgr(FELT) * .48
        if shaded:
            angle = lighting * 1.7
            slope = (dx * math.cos(angle) + dy * math.sin(angle)) / radius
            z = np.sqrt(np.maximum(0, 1 - squared / radius ** 2))
            illumination = .76 + .16 * slope + .13 * z
        else:
            illumination = np.ones_like(squared)
        body = bgr(COLORS[name]) * illumination[:, :, None]
        patch[disk] = body[disk]
        if glint:
            highlight = ((dx + radius * .27) ** 2 + (dy + radius * .28) ** 2 < (radius * .19) ** 2) & disk
            patch[highlight] = (240, 244, 248)
        averaged = patch.reshape(y1 - y0, scale, x1 - x0, scale, 3).mean(axis=(1, 3))
        image[y0:y1, x0:x1] = np.clip(np.rint(averaged), 0, 255).astype(np.uint8)
    return image


def paired(image, radius):
    config = settings(radius, image.shape[:2])
    old = VisionPipeline(config, refine_centers=False).process(image)
    new = VisionPipeline(config).process(image)
    return old, new


def errors(result, labels, radius):
    remaining = list(result.balls)
    distances = []
    for name, x, y in labels:
        matching = [b for b in remaining if b.color.value == name]
        assert matching, (name, result.balls)
        nearest = min(matching, key=lambda b: math.dist(b.center, (x, y)))
        remaining.remove(nearest)
        distances.append(math.dist(nearest.center, (x, y)))
        assert distances[-1] < radius * .75
        assert nearest.radius == radius
    assert not remaining, remaining
    return np.array(distances)


def metrics(tag, old, new):
    before, after = np.mean(old), np.mean(new)
    p95old, p95new = np.percentile(old, 95), np.percentile(new, 95)
    print(f"{tag}: n={len(old)} mean {before:.4f}->{after:.4f}px; p95 {p95old:.4f}->{p95new:.4f}px")
    return before, after, p95old, p95new


@pytest.mark.parametrize("scale", [8, 19, 32])
def test_analytic_renderer_has_no_half_pixel_label_bias(scale):
    truth = (35.23, 34.71)
    image = analytic_scene([("white", *truth)], 12, shape=(75, 75), scale=scale,
                           shaded=False, shadow=False, glint=False)
    # Integrated alpha centroid is an independent check of sample coordinates.
    alpha = np.linalg.norm(image.astype(float) - bgr(FELT), axis=2)
    yy, xx = np.indices(alpha.shape)
    center = ((xx * alpha).sum() / alpha.sum(), (yy * alpha).sum() / alpha.sum())
    assert math.dist(center, truth) < .025


@pytest.mark.parametrize("radius", [8, 12, 16])
def test_fractional_shaded_color_centers_improve_mean_and_p95(radius):
    old_errors, new_errors = [], []
    per_color = {name: ([], []) for name in COLORS if name != "white"}
    for phase in range(12):
        labels = [(name, 40 + i * 74 + ((phase * 7 + i * 3) % 19) / 19,
                   90 + ((phase * 11 + i * 5) % 23) / 23)
                  for i, name in enumerate(per_color)]
        image = analytic_scene(labels, radius, lighting=phase)
        old, new = paired(image, radius)
        before, after = errors(old, labels, radius), errors(new, labels, radius)
        old_errors.extend(before)
        new_errors.extend(after)
        for i, name in enumerate(per_color):
            per_color[name][0].append(before[i])
            per_color[name][1].append(after[i])
    before, after, p95old, p95new = metrics(f"shaded R={radius}", old_errors, new_errors)
    assert after < before * .7
    assert p95new < p95old * .8
    for name, (old_values, new_values) in per_color.items():
        metrics(f"  {name}", old_values, new_values)
        assert np.mean(new_values) <= np.mean(old_values) + .025
        assert np.percentile(new_values, 95) <= np.percentile(old_values, 95) + .06


@pytest.mark.parametrize("phase", [(.19, .73), (.57, .31), (.89, .47)])
def test_fractional_contact_rack_keeps_fifteen_centers_and_accuracy(phase):
    radius = 12
    labels = [("red", 210 + phase[0] + row * radius * math.sqrt(3),
               95 + phase[1] + (2 * col - row) * radius)
              for row in range(5) for col in range(row + 1)]
    image = analytic_scene(labels, radius, shadow=False)
    old, new = paired(image, radius)
    before, after = errors(old, labels, radius), errors(new, labels, radius)
    metrics(f"contact rack phase={phase}", before, after)
    assert len(new.balls) == len(old.balls) == 15
    assert after.mean() <= before.mean() + .015
    assert np.percentile(after, 95) <= np.percentile(before, 95) + .04
    assert max(min(math.dist(a.center, b.center) for b in new.balls)
               for a in old.balls) <= radius * .3


@pytest.mark.parametrize("name", ["red", "blue", "green", "black"])
@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_subpixel_near_cushion_keeps_detection_and_bounded_error(name, side):
    radius, shape = 12, (90, 100)
    centers = {"left": (12.18, 44.39), "right": (86.71, 44.39),
               "top": (44.39, 12.18), "bottom": (44.39, 76.71)}
    labels = [(name, *centers[side])]
    image = analytic_scene(labels, radius, shape=shape)
    old, new = paired(image, radius)
    before, after = errors(old, labels, radius), errors(new, labels, radius)
    assert after[0] <= before[0] + .08


@pytest.mark.parametrize("kind", ["felt", "short_arc", "glint", "black_shadow", "wrong_radius"])
def test_insufficient_or_ambiguous_evidence_returns_identical_ball(kind):
    radius, shape = 12, (100, 100)
    ball = Ball(50, 50, radius, BallColor.RED, .83)
    image = analytic_scene([], radius, shape=shape)
    if kind == "short_arc":
        image = analytic_scene([("red", 50.3, 50.2)], radius, shape=shape)
        image[:, 45:] = bgr(FELT)
    elif kind == "glint":
        image = analytic_scene([("white", 50.3, 50.2)], 3, shape=shape)
    elif kind == "black_shadow":
        ball = Ball(50, 50, radius, BallColor.BLACK, .83)
        cv2.ellipse(image, (53, 52), (18, 12), 0, 0, 360, tuple(bgr(FELT) * .3), -1)
    elif kind == "wrong_radius":
        image = analytic_scene([("red", 50.3, 50.2)], 17, shape=shape)
    pipeline = VisionPipeline(settings(radius, shape))
    refined = pipeline._refine_object_centers(cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
                                             [ball], Rect(0, 0, 100, 100), radius)
    assert refined[0] is ball


def test_baseline_switch_and_cache_preserve_cue_identity_and_metadata(monkeypatch):
    labels = [("white", 60.2, 90.7), ("red", 200.37, 90.69)]
    image = analytic_scene(labels)
    pipeline = VisionPipeline(settings())
    refiner = Mock(wraps=pipeline._refine_object_centers)
    monkeypatch.setattr(pipeline, "_refine_object_centers", refiner)
    first = pipeline.process(image, (400, 90))
    again = pipeline.process(image.copy(), (60, 180))
    assert refiner.call_count == 1
    assert first.cue_ball == again.cue_ball
    assert first.aim_direction != again.aim_direction
    old = VisionPipeline(settings(), refine_centers=False).process(image)
    assert first.cue_ball == old.cue_ball
    assert [(b.color, b.radius, b.confidence) for b in first.balls] == [
        (b.color, b.radius, b.confidence) for b in old.balls]
    pipeline.refine_centers = False
    pipeline.process(image)
    # A live baseline toggle invalidates detections even on an identical frame.
    assert pipeline._detection_cache[4] == tuple(old.balls)
    pipeline.refine_centers = True
    pipeline.process(image)
    assert refiner.call_count == 2


def test_fractional_center_gain_reduces_predicted_cut_angle_error():
    from snooker_vision_overlay.models import TableGeometry
    from snooker_vision_overlay.physics import solve

    radius = 12
    label = ("red", 200.37, 101.69)
    image = analytic_scene([label], radius)
    old, new = paired(image, radius)
    # Hold the cue and the calibrated radius exact to isolate target-center
    # error. For a horizontal incoming ray the known exit angle is asin(dy/2R).
    cue = Ball(60., 90., radius, BallColor.CUE)
    truth_angle = math.degrees(math.asin((label[2] - cue.y) / (2 * radius)))
    angle_errors = []
    for result in (old, new):
        solution = solve(TableGeometry(Rect(0, 0, 550, 210), []),
                         [cue, *result.balls], (1., 0.), max_bounces=0)
        outgoing = next(s for s in solution.segments if s.segment_type == "target_path")
        angle = math.degrees(math.atan2(outgoing.end[1] - outgoing.start[1],
                                       outgoing.end[0] - outgoing.start[0]))
        angle_errors.append(abs(angle - truth_angle))
    print(f"analytic cut-angle error: {angle_errors[0]:.4f}->{angle_errors[1]:.4f}deg")
    assert angle_errors[1] < .3
    assert angle_errors[1] < angle_errors[0] * .3


def test_saved_74_frames_preserve_cue_and_report_object_movement():
    from snooker_vision_overlay.config import load_config
    groups = {"diagnostic_live": 8, "diagnostic_live2": 8,
              "cue_diagnostic": 16, "cue_diagnostic_extended": 42}
    paths = []
    for directory, count in groups.items():
        frames = sorted((ROOT / "out" / directory).glob("frame_*.png"))
        if len(frames) != count:
            pytest.skip("74 saved frames are optional local replay fixtures")
        paths.extend(frames)
    config = load_config(ROOT / "snooker_vision_overlay" / "config.yaml")
    config["vision"]["ball_radius_px"] = 13.7
    movements, old_ms, new_ms = [], [], []
    for path in paths:
        image = cv2.imread(str(path))
        start = time.perf_counter()
        old = VisionPipeline(config, refine_centers=False).process(image)
        old_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        new = VisionPipeline(config).process(image)
        new_ms.append((time.perf_counter() - start) * 1000)
        assert old.cue_ball is not None and new.cue_ball == old.cue_ball, str(path)
        assert len(old.balls) == len(new.balls), str(path)
        # Match within class because subpixel changes can reorder equal-x balls.
        remaining = list(new.balls)
        for ball in old.balls:
            same_color = [b for b in remaining if b.color == ball.color]
            nearest = min(same_color, key=lambda b: math.dist(b.center, ball.center))
            remaining.remove(nearest)
            assert (nearest.radius, nearest.confidence) == (ball.radius, ball.confidence)
            movement = math.dist(nearest.center, ball.center)
            assert movement <= ball.radius * .3 + 1e-9
            if ball.color != BallColor.CUE:
                movements.append(movement)
    print(f"saved replay cue recall/equality: {len(paths)}/74; object centers n={len(movements)}, "
          f"changed={np.count_nonzero(movements)}, mean={np.mean(movements):.4f}, "
          f"p95={np.percentile(movements, 95):.4f}, max={max(movements):.4f}px "
          "(movement only; no object-center ground truth)")
    print(f"fresh replay latency mean {np.mean(old_ms):.3f}->{np.mean(new_ms):.3f}ms; "
          f"median {np.median(old_ms):.3f}->{np.median(new_ms):.3f}ms")
