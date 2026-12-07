"""Pure OpenCV detection in client physical pixels (no capture or GUI state).

``table_margin_px`` is ordered top, bottom, left, right; signed margins allow
inward or outward adjustments. HSV uses OpenCV's
0..179 hue scale; either one [lower, upper] pair or a list of pairs is accepted.
A lower hue greater than the upper hue describes a range crossing hue zero.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import cv2
import numpy as np

from .models import Ball, BallColor, Point, Rect, TableGeometry, VisionResult


DEFAULT_HSV_RANGES = {
    "table_green": [[35, 45, 35], [90, 255, 255]],
    "cue_white": [[0, 0, 165], [179, 65, 255]],
    "red": [[[0, 110, 60], [9, 255, 255]], [[170, 110, 60], [179, 255, 255]]],
    "yellow": [[20, 100, 100], [35, 255, 255]],
    "green": [[36, 75, 45], [89, 255, 255]],
    "brown": [[8, 90, 35], [25, 255, 180]],
    "blue": [[90, 90, 50], [135, 255, 255]],
    "pink": [[140, 40, 130], [175, 210, 255]],
    "black": [[0, 0, 0], [179, 255, 65]],
}


def hsv_range_pairs(value):
    """Normalize a configurable HSV range, including wrapped hue intervals."""
    if isinstance(value, Mapping):
        value = [value["lower"], value["upper"]]
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        return []
    if len(value) == 2 and all(
        isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3
        and all(np.isscalar(n) for n in v) for v in value
    ):
        return [(np.asarray(value[0], dtype=float), np.asarray(value[1], dtype=float))]
    pairs = []
    for item in value:
        pairs.extend(hsv_range_pairs(item))
    return pairs


def hsv_mask(hsv: np.ndarray, ranges) -> np.ndarray:
    """Return a uint8 mask; split wrapped hue ranges before calling inRange."""
    mask = np.zeros(hsv.shape[:-1], np.uint8)
    for lower, upper in hsv_range_pairs(ranges):
        lo = np.clip(lower, 0, [179, 255, 255]).astype(np.uint8)
        hi = np.clip(upper, 0, [179, 255, 255]).astype(np.uint8)
        if lo[0] <= hi[0]:
            part = cv2.inRange(hsv, lo, hi)
        else:
            part = cv2.bitwise_or(
                cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi),
                cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8)),
            )
        mask = cv2.bitwise_or(mask, part)
    return mask


class VisionPipeline:
    def __init__(self, config: dict, *, refine_centers: bool = True):
        # Disable for an otherwise identical, original distance-peak baseline.
        self.refine_centers = refine_centers
        angles = np.arange(64) * (2 * np.pi / 64)
        self._object_axes = np.column_stack((np.cos(angles), np.sin(angles)))
        self.config = config
        self.settings = config.get("vision", {})
        self.ranges = dict(DEFAULT_HSV_RANGES)
        self.ranges.update(self.settings.get("hsv_ranges", {}))
        custom = self.settings.get("hsv_ranges", {})
        for alias in ("white", "cue"):
            if alias in custom and "cue_white" not in custom:
                self.ranges["cue_white"] = custom[alias]
        self._compiled_ranges = {}
        for name, ranges in self.ranges.items():
            pairs = []
            for lower, upper in hsv_range_pairs(ranges):
                lo = np.clip(lower, 0, [179, 255, 255]).astype(np.uint8)
                hi = np.clip(upper, 0, [179, 255, 255]).astype(np.uint8)
                if lo[0] <= hi[0]:
                    pairs.append((lo, hi))
                else:
                    pairs.extend(((np.array([0, lo[1], lo[2]], np.uint8), hi),
                                  (lo, np.array([179, hi[1], hi[2]], np.uint8))))
            self._compiled_ranges[name] = pairs
        self.reset()

    def _mask(self, hsv, name):
        result = None
        for lower, upper in self._compiled_ranges.get(name, ()):
            part = cv2.inRange(hsv, lower, upper)
            result = part if result is None else cv2.bitwise_or(result, part)
        return result if result is not None else np.zeros(hsv.shape[:-1], np.uint8)

    def invalidate_detection_cache(self):
        """Force fresh image detection without resetting table or tracking state."""
        self._detection_cache = None

    def reset(self):
        """Forget table geometry, tracking, smoothing and settling history."""
        self.invalidate_detection_cache()
        self._frame_shape = None
        self._cached_rect = None
        self._cached_boundary_mask = None
        self._cache_misses = 0
        self._tracking_rect = None
        self._reset_tracks()

    def _reset_tracks(self):
        self._raw_balls = None
        self._motion_anchors = []
        self._filtered_balls = []
        self._moving = False
        self._stable_frames = 0

    def process(self, frame: np.ndarray, cursor: Point | None = None,
                mode: str = "mouse") -> VisionResult:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an H x W x 3 BGR ndarray")
        if frame.dtype != np.uint8 or not frame.size:
            raise ValueError("frame must be a nonempty uint8 BGR image")
        if mode not in ("mouse", "vision", "cue"):
            raise ValueError("mode must be 'mouse' or 'vision'")
        if frame.shape[:2] != self._frame_shape:
            self.reset()
            self._frame_shape = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        rect = self._find_table(hsv)
        if rect is None:
            self.invalidate_detection_cache()
            self._tracking_rect = None
            self._reset_tracks()
            return VisionResult(None, status="No table detected")
        if rect != self._tracking_rect:
            self._reset_tracks()
            self._tracking_rect = rect
        table = TableGeometry(rect, [
            (float(rect.x), float(rect.y)), (rect.x + rect.w / 2, float(rect.y)),
            (float(rect.right), float(rect.y)), (float(rect.x), float(rect.bottom)),
            (rect.x + rect.w / 2, float(rect.bottom)),
            (float(rect.right), float(rect.bottom)),
        ])
        radius = float(self.settings.get("ball_radius_px", 11.5))
        if self.settings.get("auto_scale_radius", True):
            reference = max(1., float(self.settings.get("reference_table_width_px", 1000)))
            radius *= rect.w / reference
        radius = max(1.5, radius)
        cache = self._detection_cache
        if (cache is not None and cache[1] == rect and cache[2] == radius
                and cache[5] == self.refine_centers
                and np.array_equal(frame, cache[0])):
            foreground, raw = cache[3], list(cache[4])
        else:
            roi = hsv[rect.y:rect.bottom, rect.x:rect.right]
            foreground = self._foreground(roi)
            raw = self._detect_balls(roi, foreground, rect, radius)
            # Never alias capture buffers: callers may overwrite the same array
            # for the next frame. Keep only the last detector input and output.
            self._detection_cache = (frame.copy(), rect, radius, foreground, tuple(raw),
                                     self.refine_centers)
        # Reused detections still advance settling/smoothing every frame. Aim
        # below is always recomputed, including when only the cursor changes.
        balls = self._track(raw, radius)
        cue = next((ball for ball in balls if ball.color == BallColor.CUE), None)
        direction = None
        if self._moving:
            status = "Balls moving; waiting to settle"
        elif cue is None:
            status = "No cue ball detected"
        else:
            if mode == "mouse" and cursor is not None:
                vector = np.asarray(cursor, float) - np.asarray(cue.center)
                norm = float(np.linalg.norm(vector))
                if np.isfinite(norm) and norm > 1e-6:
                    direction = tuple(float(v) for v in vector / norm)
            elif mode in ("vision", "cue"):
                direction = self._cue_direction(foreground, balls, cue, rect, radius)
            status = "Ready" if direction is not None else "No aim direction"
        return VisionResult(table, balls, cue, direction, self._moving, status)

    def _table_boundary_mask(self, hsv, rect):
        xs = np.linspace(rect.x + rect.w * .12, rect.right - rect.w * .12 - 1, 32).astype(int)
        ys = np.linspace(rect.y + rect.h * .12, rect.bottom - rect.h * .12 - 1, 24).astype(int)
        edges = [hsv[rect.y, xs], hsv[rect.bottom - 1, xs],
                 hsv[ys, rect.x], hsv[ys, rect.right - 1]]
        if rect.y > 0:
            edges.append(hsv[rect.y - 1, xs])
        if rect.bottom < hsv.shape[0]:
            edges.append(hsv[rect.bottom, xs])
        if rect.x > 0:
            edges.append(hsv[ys, rect.x - 1])
        if rect.right < hsv.shape[1]:
            edges.append(hsv[ys, rect.right])
        return self._mask(np.concatenate(edges).reshape(-1, 1, 3), "table_green")

    def _table_bounds_valid(self, hsv, rect):
        """Revalidate exact boundary evidence, including antialiased edges."""
        if self._cached_boundary_mask is None or not np.array_equal(
            self._table_boundary_mask(hsv, rect), self._cached_boundary_mask
        ):
            return False
        interior = hsv[rect.y:rect.bottom:max(1, rect.h // 24),
                       rect.x:rect.right:max(1, rect.w // 32)]
        return bool(np.mean(self._mask(np.ascontiguousarray(interior), "table_green") != 0) >= .25)

    def _find_table(self, hsv):
        height, width = hsv.shape[:2]
        manual = self.settings.get("table_rect")
        if manual is not None:
            if len(manual) != 4:
                raise ValueError("vision.table_rect must be [x, y, width, height]")
            x, y, w, h = (int(v) for v in manual)
            rect = Rect(x, y, w, h)
        elif self._cached_rect is not None and self._table_bounds_valid(hsv, self._cached_rect):
            rect = self._cached_rect
            self._cache_misses = 0
        else:
            mask = self._mask(hsv, "table_green")
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            minimum = float(self.settings.get("table_min_area_ratio", .15)) * width * height
            candidates = [c for c in contours if cv2.contourArea(c) >= minimum]
            if candidates:
                contour = max(candidates, key=cv2.contourArea)
                rect = Rect(*cv2.boundingRect(contour))
                self._cached_rect = rect
                self._cached_boundary_mask = self._table_boundary_mask(hsv, rect)
                self._cache_misses = 0
            else:
                self._cache_misses += 1
                if self._cached_rect is None or self._cache_misses > int(
                    self.settings.get("table_cache_frames", 3)
                ):
                    self._cached_rect = None
                    return None
                rect = self._cached_rect
                # A cache is only a geometric hint. Never report a playable
                # table on a room/menu screen after the felt has disappeared.
                visible_felt = mask[rect.y:rect.bottom, rect.x:rect.right]
                if not visible_felt.size or np.mean(visible_felt != 0) < .15:
                    return None
        margins = self.settings.get("table_margin_px", [2, 2, 2, 2])
        if isinstance(margins, (int, float)):
            margins = [margins] * 4
        if len(margins) != 4:
            raise ValueError("vision.table_margin_px must be [top, bottom, left, right]")
        top, bottom, left, right = (int(v) for v in margins)
        x0, y0 = max(0, rect.x + left), max(0, rect.y + top)
        x1, y1 = min(width, rect.right - right), min(height, rect.bottom - bottom)
        if x1 <= x0 or y1 <= y0:
            return None
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def _foreground(self, hsv):
        # Estimate from at most 4096 spatial samples. Full-table fancy indexing,
        # integer packing and median sorting used to dominate the frame budget.
        stride = max(1, int(math.ceil(math.sqrt(hsv.shape[0] * hsv.shape[1] / 4096))))
        sample = np.ascontiguousarray(hsv[::stride, ::stride])
        pixels = sample[self._mask(sample, "table_green") != 0]
        if len(pixels) < 10:
            return np.zeros(hsv.shape[:2], np.uint8)
        bins = pixels.astype(np.int32) // np.array([6, 24, 24])
        packed = bins[:, 0] * 121 + bins[:, 1] * 11 + bins[:, 2]
        dominant = int(np.bincount(packed).argmax())
        background = np.median(pixels[packed == dominant], axis=0)
        tolerances = np.array([
            self.settings.get("felt_hue_tolerance", 10),
            self.settings.get("felt_saturation_tolerance", 45),
            self.settings.get("felt_value_tolerance", 35),
        ], float)
        lower, upper = background - tolerances, background + tolerances
        lower[1:] = np.clip(lower[1:], 0, 255)
        upper[1:] = np.clip(upper[1:], 0, 255)
        if lower[0] < 0:
            lower[0] += 180
        if upper[0] > 179:
            upper[0] -= 180
        # inRange operates directly on uint8 and avoids several full-frame
        # float32 arrays, channel differences and Python boolean temporaries.
        background_mask = hsv_mask(hsv, [lower, upper])
        foreground = cv2.bitwise_not(background_mask)
        return cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def _detect_cue(self, hsv, rect, radius):
        """Find a neutral sphere independently of the felt/foreground union.

        Bright pixels seed confidence, never the radius or center. A relaxed
        body mask retains the shaded hemisphere; radial boundary fitting drops
        the few directions obscured by a stick, neighbor or cast shadow.
        Nothing from a preceding frame participates in this measurement.
        """
        pairs = self._compiled_ranges.get("cue_white", ())
        saturation = min(90, max(65, max((int(hi[1]) for _, hi in pairs), default=65)))
        bright_value = min((int(lo[2]) for lo, _ in pairs), default=185)
        body_value = max(80, min(100, bright_value - 65))
        neutral = cv2.inRange(hsv, (0, 0, body_value), (179, saturation, 255))
        # Work on neutral components only: long sticks and HUDs do not require
        # a second table-sized distance transform or any full-image Hough scan.
        contours, _ = cv2.findContours(neutral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        angles = np.arange(64) * (2 * np.pi / 64)
        axes = np.column_stack((np.cos(angles), np.sin(angles)))
        radial = np.arange(max(1., radius * .4), radius * 1.65 + .5, .5)
        height, width = neutral.shape
        proposals = []
        for contour in contours:
            bx, by, bw, bh = cv2.boundingRect(contour)
            if min(bw, bh) < radius * 1.25 or cv2.contourArea(contour) < radius ** 2 * 1.2:
                continue
            x0, y0 = max(0, bx - 1), max(0, by - 1)
            x1, y1 = min(width, bx + bw + 1), min(height, by + bh + 1)
            component = neutral[y0:y1, x0:x1]
            distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
            span = max(3, int(radius * 1.3) | 1)
            maxima = cv2.dilate(distance, np.ones((span, span), np.uint8))
            peaks = ((distance >= maxima - 1e-4) & (distance >= radius * .62)
                     & (distance <= radius * 1.3)).astype(np.uint8)
            regions, _ = cv2.findContours(peaks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for region in regions:
                center = region.reshape(-1, 2).mean(axis=0) + (x0, y0)
                if any(np.linalg.norm(center - prior) < radius for prior in proposals):
                    continue
                proposals.append(center)
        best = None
        for seed in proposals:
            center = seed.copy()
            fitted_radius = radius
            support = 0.
            for _ in range(2):
                samples = center + axes[:, None, :] * radial[None, :, None]
                xs = np.rint(samples[:, :, 0]).astype(int)
                ys = np.rint(samples[:, :, 1]).astype(int)
                valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
                occupied = neutral[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)] != 0
                # First exit from the body, rather than the outer end of a rod.
                exits = (~occupied) | (~valid)
                first = exits.argmax(axis=1)
                usable = exits.any(axis=1) & (first > 0) & valid[np.arange(len(axes)), first]
                edges = center + axes * (radial[first] - .25)[:, None]
                lengths = np.linalg.norm(edges - center, axis=1)
                usable &= (lengths >= radius * .62) & (lengths <= radius * 1.3)
                if np.count_nonzero(usable) < 40:
                    break
                points = edges[usable]
                # Iterative trimmed circle fit removes attached-stick directions
                # while retaining broad angular support from the actual sphere.
                for _ in range(3):
                    offset = points - center
                    matrix = np.column_stack((2 * offset, np.ones(len(points))))
                    fit = np.linalg.lstsq(matrix, np.sum(offset ** 2, axis=1), rcond=None)[0]
                    trial = center + fit[:2]
                    fitted_radius = math.sqrt(max(0., float(fit[2] + np.dot(fit[:2], fit[:2]))))
                    residual = np.abs(np.linalg.norm(points - trial, axis=1) - fitted_radius)
                    keep = residual <= max(.8, radius * .09)
                    center = trial
                    if np.count_nonzero(keep) < 32:
                        break
                    points = points[keep]
                residual = np.abs(np.linalg.norm(edges - center, axis=1) - fitted_radius)
                supported = usable & (residual <= max(.8, radius * .09))
                support = float(supported.mean())
            if (support < .84 or not radius * .72 <= fitted_radius <= radius * 1.18
                    or np.linalg.norm(center - seed) > radius * .35):
                continue
            # Circular edges must surround the center, rather than describe a
            # short arc of a white glint or two corners of a rectangular panel.
            quadrants = supported.reshape(4, 16).mean(axis=1)
            if np.min(quadrants) < .4:
                continue
            x, y = center
            extent = int(math.ceil(radius * 1.4))
            x0, x1 = max(0, int(x) - extent), min(width, int(x) + extent + 1)
            y0, y1 = max(0, int(y) - extent), min(height, int(y) + extent + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            rr = np.hypot(xx - x, yy - y)
            patch = hsv[y0:y1, x0:x1]
            body = neutral[y0:y1, x0:x1] != 0
            disk, core = rr <= radius * .9, rr <= radius * .5
            if not np.any(core) or not np.any(disk):
                continue
            disk_fraction, core_fraction = float(body[disk].mean()), float(body[core].mean())
            bright = self._mask(patch, "cue_white") != 0
            bright_fraction = float(bright[core].mean())
            # A colored sphere with a white reflection fails the broad neutral
            # disk, even when its central highlight satisfies cue_white.
            colored_fraction = float((patch[:, :, 1][disk] > saturation).mean())
            if (disk_fraction < .9 or core_fraction < .92 or bright_fraction < .12
                    or colored_fraction > .12):
                continue
            confidence = .35 * disk_fraction + .25 * core_fraction + .25 * support + .15 * bright_fraction
            ball = Ball(float(x + rect.x), float(y + rect.y), radius, BallColor.CUE,
                        float(np.clip(confidence, 0, 1)))
            if best is None or ball.confidence > best.confidence:
                best = ball
        return best

    def _detect_balls(self, hsv, foreground, rect, radius):
        cue = self._detect_cue(hsv, rect, radius)
        # Animated solid banners produce ball-sized distance peaks. A narrow
        # solidity/aspect gate preserves cue+stick shapes and contacting racks.
        components, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned = foreground
        for component in components:
            bx, by, bw, bh = cv2.boundingRect(component)
            area = cv2.contourArea(component)
            if (max(bw, bh) > radius * 6 and max(bw, bh) / max(1, min(bw, bh)) > 4
                    and np.count_nonzero(foreground[by:by + bh, bx:bx + bw]) / (bw * bh) > .88):
                red = self._mask(hsv[by:by + bh, bx:bx + bw], "red")
                if np.count_nonzero(red) < area * .5:
                    if cleaned is foreground:
                        cleaned = foreground.copy()
                    cv2.drawContours(cleaned, [component], -1, 0, -1)
        foreground = cleaned
        distance = cv2.distanceTransform(foreground, cv2.DIST_L2, 5)
        peak_span = max(3, int(round(radius * 1.3)) | 1)
        maxima = cv2.dilate(distance, np.ones((peak_span, peak_span), np.uint8))
        peaks = ((distance >= maxima - 1e-4) & (distance >= radius * .65)
                 & (distance <= radius * 1.65)).astype(np.uint8)
        contours, _ = cv2.findContours(peaks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for contour in contours:
            moment = cv2.moments(contour)
            if moment["m00"]:
                centers.append((moment["m10"] / moment["m00"], moment["m01"] / moment["m00"]))
            else:
                centers.append(tuple(contour.reshape(-1, 2).mean(axis=0)))
        ordered = sorted(centers, key=lambda p: -distance[int(p[1]), int(p[0])])
        candidates = []
        height, width = foreground.shape
        for x, y in ordered:
            # Do not split broad plateaus or count adjacent distance maxima twice.
            if any(math.hypot(x - b.x + rect.x, y - b.y + rect.y) < radius * 1.25
                   for b in candidates):
                continue
            if x < radius * .7 or y < radius * .7 or x > width - radius * .7 or y > height - radius * .7:
                continue
            extent = int(math.ceil(radius * 1.45))
            x0, x1 = max(0, int(x) - extent), min(width, int(x) + extent + 1)
            y0, y1 = max(0, int(y) - extent), min(height, int(y) + extent + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            rr = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
            patch = foreground[y0:y1, x0:x1] != 0
            disk = rr <= radius * .82
            ring = (rr >= radius * 1.2) & (rr <= radius * 1.42)
            coverage = float(patch[disk].mean()) if np.any(disk) else 0.
            surrounding = float(patch[ring].mean()) if np.any(ring) else 1.
            if coverage < .72:
                continue
            # Inner rack balls have six neighbors and very little visible felt
            # around their edges. Preserve those peaks while rejecting panels.
            if surrounding > .78:
                neighbors = sum(radius * 1.5 <= math.hypot(x - px, y - py) <= radius * 2.5
                                for px, py in ordered)
                if neighbors < 3:
                    continue
            core = hsv[y0:y1, x0:x1][rr <= radius * .62]
            color, confidence = self._classify(core)
            size_quality = min(1., float(distance[int(y), int(x)]) / radius)
            confidence *= .65 + .2 * size_quality + .15 * coverage
            # Cue identity is decided exclusively by the neutral-body verifier.
            if color == BallColor.CUE:
                continue
            candidates.append(Ball(float(x + rect.x), float(y + rect.y), radius,
                                   color, float(np.clip(confidence, 0, 1))))
        if sum(ball.color == BallColor.BLACK for ball in candidates) > 1:
            # An ordinary table has a single black ball. Check the circular
            # outline when an animation creates competing dark candidates.
            candidates = [ball for ball in candidates if ball.color != BallColor.BLACK
                          or self._is_black_ball(hsv, ball.x - rect.x, ball.y - rect.y, radius)]
        if cue is not None:
            candidates = [ball for ball in candidates if not (
                ball.color == BallColor.UNKNOWN and math.dist(ball.center, cue.center) < radius * 1.25)]
            candidates.append(cue)
        if not any(ball.color == BallColor.GREEN for ball in candidates):
            green = self._recover_green_ball(hsv, rect, radius, candidates)
            if green is not None:
                candidates.append(green)
        if self.refine_centers:
            # Refine after proposal selection: neither suppression, identity,
            # confidence nor the independently verified cue can change here.
            candidates = self._refine_object_centers(hsv, candidates, rect, radius)
        return sorted(candidates, key=lambda b: (b.color.value, b.x, b.y))

    def _recover_green_ball(self, hsv, rect, radius, balls):
        """Find a compact green body whose saturation is close to the felt."""
        if radius < 5:
            return None
        saturation = hsv[:, :, 1]
        kernel_size = 2 * math.ceil(1.25 * radius) + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        green_mask = self._mask(hsv, "green")
        axes = self._object_axes[::2]
        best = None
        # A sphere can be more or less saturated than the surrounding felt.
        # Keep both polarities separate so their rims cannot join into a blob.
        for operation, polarity in ((cv2.MORPH_TOPHAT, 1), (cv2.MORPH_BLACKHAT, -1)):
            contrast = cv2.morphologyEx(saturation, operation, kernel)
            _, seeds = cv2.threshold(contrast, 12, 255, cv2.THRESH_BINARY)
            seeds = cv2.bitwise_and(seeds, green_mask)
            contours, _ = cv2.findContours(seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if not .45 * math.pi * radius ** 2 <= area <= 1.35 * math.pi * radius ** 2:
                    continue
                (x, y), fitted_radius = cv2.minEnclosingCircle(contour)
                if not .78 * radius <= fitted_radius <= 1.2 * radius:
                    continue
                center = (x + rect.x, y + rect.y)
                if any(math.dist(center, ball.center) < radius * 1.35 for ball in balls):
                    continue

                # Verify the edge across several sectors. A shaded arc may fall
                # below the contrast threshold, but a square or stripe has few
                # directions with a boundary at the fitted radius.
                inner = np.rint((x, y) + axes * (.88 * fitted_radius)).astype(int)
                outer = np.rint((x, y) + axes * (1.12 * fitted_radius)).astype(int)
                valid = ((inner >= 0) & (inner < (rect.w, rect.h)) &
                         (outer >= 0) & (outer < (rect.w, rect.h))).all(axis=1)
                ix, iy = inner[valid].T
                ox, oy = outer[valid].T
                support = np.zeros(len(axes), dtype=bool)
                support[valid] = (seeds[iy, ix] != 0) & (seeds[oy, ox] == 0)
                if support.mean() < .6 or np.count_nonzero(support.reshape(4, -1).sum(axis=1) >= 2) < 3:
                    continue

                extent = math.ceil(radius * 1.6)
                x0, y0 = max(0, int(x) - extent), max(0, int(y) - extent)
                x1, y1 = min(rect.w, int(x) + extent + 1), min(rect.h, int(y) + extent + 1)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                distance = np.hypot(xx - x, yy - y)
                patch = hsv[y0:y1, x0:x1]
                ring = (distance >= radius * 1.15) & (distance <= radius * 1.55)
                felt = (self._mask(patch, "table_green") != 0) & ring
                if not ring.any() or felt.sum() < .7 * ring.sum():
                    continue
                core = distance <= radius * .6
                values = patch[:, :, 1]
                gap = polarity * (float(np.median(values[core])) - float(np.median(values[felt])))
                if gap < 13:
                    continue
                confidence = min(.9, .65 + gap / 200)
                candidate = Ball(*center, radius, BallColor.GREEN, confidence)
                if best is None or candidate.confidence > best.confidence:
                    best = candidate
        return best

    def _refine_object_centers(self, hsv, balls, rect, radius):
        """Measure local body edges; retain the seed whenever evidence is weak.

        The fitted image radius is a nuisance parameter with an expected-radius
        prior, never a replacement for the calibrated collision radius. Work is
        bounded to small patches and 64 rays per already detected object ball.
        """
        axes = self._object_axes
        radial = np.arange(radius * .5, radius * 1.5 + .25, .5)
        midpoints = (radial[:-1] + radial[1:]) * .5
        centers = np.array([(b.x - rect.x, b.y - rect.y) for b in balls]).reshape(-1, 2)
        result = []
        for index, ball in enumerate(balls):
            if ball.color in (BallColor.CUE, BallColor.UNKNOWN) or radius < 4:
                result.append(ball)
                continue
            seed = centers[index]
            extent = int(math.ceil(radius * 1.85))
            x0, y0 = np.maximum(0, np.floor(seed).astype(int) - extent)
            x1, y1 = np.minimum(hsv.shape[1::-1], np.ceil(seed).astype(int) + extent + 1)
            patch = np.ascontiguousarray(hsv[y0:y1, x0:x1])
            yy, xx = np.ogrid[y0:y1, x0:x1]
            rr = np.hypot(xx - seed[0], yy - seed[1])
            body = self._mask(patch, ball.color.value) != 0
            felt = self._mask(patch, "table_green") != 0
            outer = (rr > radius * 1.45) & (rr < radius * 1.8) & felt
            core = (rr < radius * .6) & body
            if outer.sum() < 20 or core.sum() < radius ** 2 * .2:
                result.append(ball)
                continue
            bgr = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR).astype(np.float32)
            background = np.median(bgr[outer], axis=0)
            prototype = np.median(bgr[core], axis=0)
            contrast = float(np.linalg.norm(prototype - background))
            if contrast < 35:
                result.append(ball)
                continue
            # The broad green range includes felt. Require color/body contrast,
            # not a green-mask contour of the entire table or a shaded felt blob.
            if ball.color == BallColor.GREEN:
                saturation_gap = float(np.median(patch[:, :, 1][core])) - float(
                    np.median(patch[:, :, 1][outer]))
                if saturation_gap < 25:
                    result.append(ball)
                    continue
                body &= (patch[:, :, 1] > np.median(patch[:, :, 1][outer]) + saturation_gap * .4)
                body &= np.linalg.norm(bgr - background, axis=2) > contrast * .35
            elif ball.color == BallColor.BLACK:
                # Dark felt and cast shadows satisfy the black value range.
                # Only a broadly neutral body can supply black sphere edges.
                body &= patch[:, :, 1] < 80
            maps = seed - (x0, y0) + axes[:, None, :] * radial[None, :, None]
            mx, my = maps[:, :, 0].astype(np.float32), maps[:, :, 1].astype(np.float32)
            occupied = cv2.remap(body.astype(np.float32), mx, my, cv2.INTER_LINEAR)
            samples = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR)
            exits = occupied < .5
            first = exits.argmax(axis=1)
            usable = exits.any(axis=1) & (first > 0)
            edge_r = radial[first] - .25
            usable &= (edge_r >= radius * .72) & (edge_r <= radius * 1.28)
            # Never use a clipped ROI/cushion as a sphere boundary.
            end = seed + axes * (edge_r + 2)[:, None]
            usable &= ((end[:, 0] >= 1) & (end[:, 0] < hsv.shape[1] - 1)
                       & (end[:, 1] >= 1) & (end[:, 1] < hsv.shape[0] - 1))
            neighbor_offsets = centers - seed
            nearby = np.sum(neighbor_offsets ** 2, axis=1) < (radius * 3.3) ** 2
            nearby[index] = False
            if np.any(nearby):
                # Discard contact directions before fitting, including same-
                # color rack neighbors whose masks form a single component.
                separation = end[:, None, :] - centers[nearby][None, :, :]
                usable &= np.all(np.sum(separation ** 2, axis=2) > (radius * 1.08) ** 2, axis=1)
            # A binary color threshold locates the edge, but does not measure its
            # fractional position. The centroid of the signed BGR edge gradient
            # integrates antialias coverage without a hue/value threshold bias.
            window = np.abs(midpoints[None, :] - edge_r[:, None]) <= 1.5
            before = np.clip(first - 4, 0, len(radial) - 1)
            after = np.clip(first + 4, 0, len(radial) - 1)
            inner, outside = samples[np.arange(len(axes)), before], samples[np.arange(len(axes)), after]
            vector = outside - inner
            strength = np.linalg.norm(vector, axis=1)
            usable &= (strength > max(25., contrast * .25))
            # Permit shaded felt outside a colored body, but reject glints,
            # differently colored neighbors and neutral cushion/shadow rims.
            level = (outside @ background) / max(float(background @ background), 1.)
            felt_error = np.linalg.norm(outside - level[:, None] * background, axis=1)
            usable &= (level > .3) & (level < 1.3) & (felt_error < max(14., contrast * .15))
            gradient = np.sum(np.diff(samples, axis=1) * vector[:, None, :], axis=2)
            weights = np.maximum(gradient, 0) * window
            mass = weights.sum(axis=1)
            usable &= mass > 1
            measured = (weights @ midpoints) / np.maximum(mass, 1)
            points = seed + axes * measured[:, None]
            minimum = 38 if ball.color in (BallColor.BLACK, BallColor.GREEN) else 32
            if usable.sum() < minimum:
                result.append(ball)
                continue
            center, fitted_radius = seed.copy(), radius
            supported = usable.copy()
            for _ in range(4):
                offsets = points[supported] - center
                lengths = np.linalg.norm(offsets, axis=1)
                residual = lengths - fitted_radius
                # Geometric circle fit with a weak radius prior, in pixel units.
                # Trim residual outliers instead of letting glints pull the fit.
                matrix = np.column_stack((offsets / lengths[:, None], np.ones(len(lengths))))
                matrix = np.vstack((matrix, [0., 0., 1.5]))
                rhs = np.append(residual, (radius - fitted_radius) * 1.5)
                delta = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
                center += delta[:2]
                fitted_radius += delta[2]
                errors = np.abs(np.linalg.norm(points - center, axis=1) - fitted_radius)
                supported = usable & (errors <= max(.35, radius * .045))
                if supported.sum() < minimum:
                    break
            # Broad, distributed arc support is essential for a well-conditioned
            # center. A short crescent, shadow rim or neighboring ball is unsafe.
            sectors = supported.reshape(8, -1).sum(axis=1)
            if (supported.sum() < minimum or np.count_nonzero(sectors >= 3) < 6
                    or not .08 <= np.linalg.norm(center - seed) <= radius * .3
                    or not radius * .86 <= fitted_radius <= radius * 1.14
                    or np.sqrt(np.mean(errors[supported] ** 2)) > max(.22, radius * .025)):
                result.append(ball)
                continue
            result.append(Ball(float(center[0] + rect.x), float(center[1] + rect.y),
                               ball.radius, ball.color, ball.confidence))
        return result

    def _is_black_ball(self, hsv, x, y, radius):
        """Check the circular outline when dark UI strokes resemble balls."""
        height, width = hsv.shape[:2]
        extent = int(math.ceil(radius * 1.6))
        x0, x1 = max(0, int(x) - extent), min(width, int(x) + extent + 1)
        y0, y1 = max(0, int(y) - extent), min(height, int(y) + extent + 1)
        if x1 - x0 < 2 * extent or y1 - y0 < 2 * extent:
            return True  # clipped by the ROI edge: keep existing behaviour
        value = hsv[y0:y1, x0:x1, 2].astype(np.float32)
        cx, cy = x - x0, y - y0
        steps = np.arange(0, radius * 1.6, .25)
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        xs = np.rint(cx + np.cos(angles)[:, None] * steps[None, :]).astype(int)
        ys = np.rint(cy + np.sin(angles)[:, None] * steps[None, :]).astype(int)
        valid = (xs >= 0) & (xs < x1 - x0) & (ys >= 0) & (ys < y1 - y0)
        bright = np.full(xs.shape, False)
        bright[valid] = value[ys[valid], xs[valid]] > 60
        has_bright = bright.any(axis=1)
        first = np.where(has_bright, bright.argmax(axis=1), len(steps) - 1)
        edge = steps[first] / radius
        # Compact glossy highlight: several directions brighten well inside
        # the body (real game: ~0.35–0.55R; synthetic: at the centre).
        highlight = (has_bright & (edge <= .62)).sum()
        # Round silhouette: most directions end near the ball radius. A flat
        # disc (synthetic fixtures, matte balls) relies on this alone.
        round_edge = ((edge >= .78) & (edge <= 1.25)).sum()
        return (highlight >= 2 and round_edge >= 10) or round_edge >= 20

    def _classify(self, pixels):
        if not len(pixels):
            return BallColor.UNKNOWN, .1
        white_fraction = float(np.mean(self._mask(pixels.reshape(-1, 1, 3), "cue_white") > 0))
        if white_fraction >= .72:
            return BallColor.CUE, white_fraction
        # Remove specular reflections before classifying colored ball cores.
        glints = (pixels[:, 1] < 45) & (pixels[:, 2] > 205)
        body = pixels[~glints]
        if len(body) < max(3, len(pixels) * .2):
            return BallColor.UNKNOWN, .25
        angles = body[:, 0].astype(float) * (2 * math.pi / 180)
        weights = np.maximum(body[:, 1].astype(float), 1)
        hue = math.atan2(float(np.sum(np.sin(angles) * weights)),
                         float(np.sum(np.cos(angles) * weights))) * 180 / (2 * math.pi) % 180
        representative = np.array([[[int(round(hue)) % 180,
                                    int(np.median(body[:, 1])),
                                    int(np.median(body[:, 2]))]]], np.uint8)
        best_color, best_score = BallColor.UNKNOWN, 0.
        h, s, v = (int(value) for value in representative[0, 0])
        for color in BallColor:
            if color in (BallColor.CUE, BallColor.UNKNOWN):
                continue
            central_match = any(
                lo[0] <= h <= hi[0] and lo[1] <= s <= hi[1] and lo[2] <= v <= hi[2]
                for lo, hi in self._compiled_ranges.get(color.value, ())
            )
            if not central_match:
                continue
            fraction = float(np.mean(self._mask(body.reshape(-1, 1, 3), color.value) > 0))
            score = .8 * fraction + .2
            if score > best_score:
                best_color, best_score = color, score
        if best_score < .45:
            return BallColor.UNKNOWN, .3
        return best_color, best_score

    def _track(self, raw, radius):
        previous = self._raw_balls
        matches = {}
        if previous is not None:
            distances = []
            gate = max(radius * 6, float(self.settings.get("motion_threshold_px", 5)) * 8)
            for i, old in enumerate(previous):
                for j, new in enumerate(raw):
                    if old.color != new.color:
                        continue
                    distance = math.hypot(old.x - new.x, old.y - new.y)
                    if distance <= gate:
                        distances.append((distance, i, j))
            used_old = set()
            for distance, i, j in sorted(distances):
                if i not in used_old and j not in matches:
                    used_old.add(i)
                    matches[j] = i
            threshold = float(self.settings.get("motion_threshold_px", 5))
            still_threshold = float(self.settings.get("motion_still_threshold_px", .75))
            steps = [math.hypot(raw[j].x - previous[i].x, raw[j].y - previous[i].y)
                     for j, i in matches.items()]
            accumulated = [math.dist(raw[j].center, self._motion_anchors[i])
                           for j, i in matches.items()]
            # A ball that moved further than the matching gate shows up as one
            # unmatched old detection and one unmatched new detection of the
            # same colour: that is fast motion. A lone extra or missing
            # detection (combo text, aim-guide dots, a flickering track) has
            # unmatched detections on one side only and is not motion, so a
            # single spurious frame can no longer keep the trajectory paused.
            unmatched_old = {ball.color for i, ball in enumerate(previous) if i not in used_old}
            unmatched_new = {ball.color for j, ball in enumerate(raw) if j not in matches}
            jumped = bool(unmatched_old & unmatched_new)
            cue_changed = (BallColor.CUE in unmatched_old) or (BallColor.CUE in unmatched_new)
            if self._moving:
                # While moving, only the frame-to-frame step decides whether
                # the ball has stopped; the anchor offset is the onset test.
                if jumped or cue_changed or not matches or any(step > still_threshold for step in steps):
                    self._stable_frames = 0
                else:
                    self._stable_frames += 1
                    if self._stable_frames >= max(1, int(self.settings.get("motion_settle_frames", 3))):
                        self._moving = False
            elif jumped or cue_changed or any(delta > threshold for delta in accumulated):
                self._moving = True
                self._stable_frames = 0
        anchors = [self._motion_anchors[matches[j]] if j in matches else ball.center
                   for j, ball in enumerate(raw)]
        if previous is None or (not self._moving and self._stable_frames > 0):
            anchors = [ball.center for ball in raw]
            self._stable_frames = 0
        self._motion_anchors = anchors
        filtered = []
        deadzone = max(0., float(self.settings.get("jitter_deadzone_px", 1.5)))
        smoothing = max(deadzone, float(self.settings.get("jitter_smoothing_px", 5)))
        alpha = float(np.clip(self.settings.get("jitter_alpha", .4), 0, 1))
        for j, ball in enumerate(raw):
            if j in matches:
                old = self._filtered_balls[matches[j]]
                delta = math.hypot(ball.x - old.x, ball.y - old.y)
                if delta <= deadzone:
                    ball = Ball(old.x, old.y, ball.radius, ball.color, ball.confidence)
                elif delta <= smoothing:
                    ball = Ball(old.x + alpha * (ball.x - old.x),
                                old.y + alpha * (ball.y - old.y),
                                ball.radius, ball.color, ball.confidence)
            filtered.append(ball)
        # Settling compares consecutive raw detections; motion onset also uses
        # stable raw anchors. Smoothed/frozen outputs must not drive settling.
        self._raw_balls = raw
        self._filtered_balls = filtered
        return filtered

    def _cue_direction(self, foreground, balls, cue, rect, radius):
        mask = foreground.copy()
        for ball in balls:
            cv2.circle(mask, (int(round(ball.x - rect.x)), int(round(ball.y - rect.y))),
                       int(math.ceil(radius * 1.35)), 0, -1)
        cue_pos = np.array([cue.x - rect.x, cue.y - rect.y], float)
        axes = []

        def consider(center, axis, length, quality):
            toward = cue_pos - center
            separation = float(np.linalg.norm(toward))
            if separation < radius * 1.5 or separation > radius * 25:
                return
            perpendicular = abs(float(toward[0] * axis[1] - toward[1] * axis[0]))
            tip_distance = abs(float(np.dot(toward, axis))) - length / 2
            if perpendicular > radius * .85 or tip_distance < -radius or tip_distance > radius * 9:
                return
            if np.dot(toward, axis) < 0:
                axis = -axis
            score = quality * length / (1 + perpendicular / radius + max(0, tip_distance) / (radius * 5))
            axes.append((score, axis))

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < radius * 3:
                continue
            ys, xs = np.nonzero(labels == label)
            points = np.column_stack((xs, ys)).astype(float)
            center = points.mean(axis=0)
            values, vectors = np.linalg.eigh(np.cov(points.T))
            if values[1] < 1 or values[1] / max(values[0], .1) < 12:
                continue
            axis = vectors[:, 1]
            projections = (points - center) @ axis
            length = float(np.ptp(projections))
            if length >= radius * 3:
                consider(center, axis, length, 1.25)
        edges = cv2.Canny(mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(10, int(radius * 2)),
                                minLineLength=radius * 3, maxLineGap=radius * 1.5)
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                vector = np.array([x2 - x1, y2 - y1], float)
                length = float(np.linalg.norm(vector))
                if length:
                    consider(np.array([(x1 + x2) / 2, (y1 + y2) / 2]), vector / length, length, 1.)
        if not axes:
            return None
        axis = max(axes, key=lambda item: item[0])[1]
        return float(axis[0]), float(axis[1])
