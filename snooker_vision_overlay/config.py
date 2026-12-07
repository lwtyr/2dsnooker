"""Configuration with defaults, validation and explicit physical-pixel units."""
from copy import deepcopy
import math
from pathlib import Path

import yaml

DEFAULT_CONFIG = {
    "window": {"title_keywords": ["斯诺克", "桌球"], "title": None,
               "target_fps": 45, "capture_backend": "auto", "require_foreground": True,
               "hide_when_moving": True, "max_frame_age_ms": 200,
               "window_scan_interval_ms": 0, "exclude_overlay_from_capture": True},
    "vision": {"ball_radius_px": 11.5, "reference_table_width_px": 1000,
               "auto_scale_radius": True, "table_rect": None,
               "table_margin_px": [2, 2, 2, 2], "table_min_area_ratio": 0.15,
               "jitter_deadzone_px": 0.35, "jitter_smoothing_px": 3.0,
               "jitter_alpha": 0.6, "motion_threshold_px": 5.0,
               "motion_still_threshold_px": 0.75,
               "motion_settle_frames": 3, "table_cache_frames": 3,
               "felt_hue_tolerance": 10, "felt_saturation_tolerance": 45,
               "felt_value_tolerance": 35,
               "hsv_ranges": {
                   "table_green": [[35, 60, 35], [90, 255, 245]],
                   "cue_white": [[0, 0, 195], [179, 65, 255]],
                   "red": [[[0, 110, 65], [10, 255, 255]], [[170, 110, 65], [179, 255, 255]]],
                   "yellow": [[20, 110, 90], [34, 255, 255]],
                   "green": [[35, 90, 45], [85, 255, 255]],
                   "brown": [[8, 90, 35], [22, 255, 180]],
                   "blue": [[95, 90, 50], [130, 255, 255]],
                   "pink": [[140, 55, 100], [169, 255, 255]],
                   "black": [[0, 0, 0], [179, 255, 55]]}},
    "physics": {"max_bounces": 2, "pocket_hit_tolerance_px": 18.0,
                "deflection_line_length": 120.0},
    "overlay": {"show_debug_info": False, "line_width": 1.8, "opacity": 0.85,
                "show_hud": False},
}
DEFAULT_PATH = Path(__file__).with_name("config.yaml")


def _merge(base, changes):
    for key, value in changes.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a mapping")
            _merge(base[key], value)
        else:
            base[key] = value


def validate_config(config):
    w, v, p, o = (config[k] for k in ("window", "vision", "physics", "overlay"))
    for name, value, low, high in [
        ("target_fps", w["target_fps"], 1, 240),
        ("max_frame_age_ms", w["max_frame_age_ms"], 20, 5000),
        ("window_scan_interval_ms", w["window_scan_interval_ms"], 0, 5000),
        ("ball_radius_px", v["ball_radius_px"], 2, 200),
        ("reference_table_width_px", v["reference_table_width_px"], 50, 16000),
        ("table_min_area_ratio", v["table_min_area_ratio"], .01, 1),
        ("jitter_deadzone_px", v["jitter_deadzone_px"], 0, 100),
        ("jitter_smoothing_px", v["jitter_smoothing_px"], 0, 100),
        ("jitter_alpha", v["jitter_alpha"], 0, 1),
        ("motion_threshold_px", v["motion_threshold_px"], .1, 1000),
        ("motion_still_threshold_px", v["motion_still_threshold_px"], 0, 10),
        ("motion_settle_frames", v["motion_settle_frames"], 1, 120),
        ("table_cache_frames", v["table_cache_frames"], 0, 30),
        ("felt_hue_tolerance", v["felt_hue_tolerance"], 1, 90),
        ("felt_saturation_tolerance", v["felt_saturation_tolerance"], 1, 255),
        ("felt_value_tolerance", v["felt_value_tolerance"], 1, 255),
        ("max_bounces", p["max_bounces"], 0, 20),
        ("pocket_hit_tolerance_px", p["pocket_hit_tolerance_px"], 1, 200),
        ("deflection_line_length", p["deflection_line_length"], 0, 2000),
        ("opacity", o["opacity"], .05, 1),
        ("line_width", o["line_width"], .1, 20),
    ]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    for name, value in [("max_bounces", p["max_bounces"]), ("motion_settle_frames", v["motion_settle_frames"])]:
        if not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if not isinstance(w["title_keywords"], list) or not all(isinstance(x, str) and x.strip() for x in w["title_keywords"]):
        raise ValueError("title_keywords must contain nonempty strings")
    if w["title"] is not None and (not isinstance(w["title"], str) or not w["title"].strip()):
        raise ValueError("title must be a nonempty string or null")
    if w["capture_backend"] not in ("auto", "dxcam", "mss", "gdi"):
        raise ValueError("capture_backend must be auto, dxcam, mss or gdi")
    for group, names in [(w, ("require_foreground", "hide_when_moving",
                              "exclude_overlay_from_capture")),
                         (v, ("auto_scale_radius",)), (o, ("show_debug_info", "show_hud"))]:
        for name in names:
            if not isinstance(group[name], bool):
                raise ValueError(f"{name} must be true or false")
    margins = v["table_margin_px"]
    if not isinstance(margins, list) or len(margins) != 4 or any(not isinstance(x, int) or abs(x) > 1000 for x in margins):
        raise ValueError("table_margin_px must be four integer pixels")
    rect = v["table_rect"]
    if rect is not None and (not isinstance(rect, list) or len(rect) != 4 or
                             any(not isinstance(x, int) for x in rect) or
                             min(rect[:2]) < 0 or min(rect[2:]) <= 0):
        raise ValueError("table_rect must be [x, y, width, height] in client pixels")
    for color, ranges in v["hsv_ranges"].items():
        if not isinstance(ranges, list) or not ranges:
            raise ValueError(f"Invalid HSV ranges: {color}")
        pairs = [ranges] if len(ranges) == 2 and isinstance(ranges[0], list) and len(ranges[0]) == 3 and isinstance(ranges[0][0], (float, int)) else ranges
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(row, list) or len(row) != 3 for row in pair):
                raise ValueError(f"Invalid HSV pair: {color}")
            for row in pair:
                if any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= limit for x, limit in zip(row, (179, 255, 255))):
                    raise ValueError(f"Invalid HSV limits: {color}")
            if any(pair[0][index] > pair[1][index] for index in (1, 2)):
                raise ValueError(f"HSV lower S/V bound exceeds upper bound: {color}")
    return config


def load_config(path=None):
    config = deepcopy(DEFAULT_CONFIG)
    source = Path(path) if path else DEFAULT_PATH
    if source.exists():
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
        if data is not None and not isinstance(data, dict):
            raise ValueError("Configuration must be a YAML mapping")
        _merge(config, data or {})
    elif path:
        raise FileNotFoundError(source)
    return validate_config(config)


def save_config(config, path):
    validate_config(config)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(target)
