"""Interactive HSV/geometry calibration without OpenCV HighGUI.

GUI:      python -m snooker_vision_overlay.calibrator image.png --config config.yaml --output tuned.yaml
Headless: python -m snooker_vision_overlay.calibrator --analyze image.png --output analysis.json

PySide6 is imported only by the GUI entry point. Headless output saves JSON
and an annotated image sidecar; GUI Save writes the complete configuration as
YAML, preserving unrelated settings.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

from .vision import DEFAULT_HSV_RANGES, VisionPipeline, hsv_range_pairs


_FALLBACK_CONFIG = {"vision": {
    "ball_radius_px": 11.5, "reference_table_width_px": 1000,
    "auto_scale_radius": True, "table_margin_px": [2, 2, 2, 2],
    "table_rect": None, "table_min_area_ratio": .15,
    "hsv_ranges": DEFAULT_HSV_RANGES,
    "jitter_deadzone_px": 1.5, "jitter_smoothing_px": 5,
    "jitter_alpha": .4, "motion_threshold_px": 5, "motion_settle_frames": 3,
}}


def _merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_calibration_config(path=None):
    """Use the application's loader when available, with a standalone fallback."""
    try:
        from .config import DEFAULT_CONFIG, load_config
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.config":
            raise
        defaults = _FALLBACK_CONFIG
        if path:
            with Path(path).open("r", encoding="utf-8") as stream:
                loaded = yaml.safe_load(stream) or {}
            if not isinstance(loaded, dict):
                raise ValueError("Configuration must be a YAML mapping")
            return _merge(defaults, loaded)
        return copy.deepcopy(defaults)
    if path:
        return load_config(path)
    return copy.deepcopy(DEFAULT_CONFIG)


def _read_image(path):
    # imdecode supports Windows paths containing non-ASCII characters.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def _result_dict(result):
    table = result.table.inner_rect if result.table else None
    return {
        "table_rect": [table.x, table.y, table.w, table.h] if table else None,
        "balls": [{"x": b.x, "y": b.y, "radius": b.radius,
                   "color": b.color.value, "confidence": b.confidence} for b in result.balls],
        "cue_ball": list(result.cue_ball.center) if result.cue_ball else None,
        "aim_direction": list(result.aim_direction) if result.aim_direction else None,
        "moving": result.moving, "status": result.status,
    }


def _overlay(image, result):
    canvas = image.copy()
    if result.table:
        rect = result.table.inner_rect
        cv2.rectangle(canvas, (rect.x, rect.y), (rect.right - 1, rect.bottom - 1), (0, 255, 255), 2)
    for ball in result.balls:
        center = (int(round(ball.x)), int(round(ball.y)))
        cv2.circle(canvas, center, int(round(ball.radius)), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, center, (0, 0, 0), cv2.MARKER_CROSS, 6, 1)
        cv2.putText(canvas, f"{ball.color.value} {ball.confidence:.2f}",
                    (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (255, 255, 255), 1, cv2.LINE_AA)
    if result.cue_ball and result.aim_direction:
        start = np.asarray(result.cue_ball.center)
        end = start + np.asarray(result.aim_direction) * 150
        cv2.arrowedLine(canvas, tuple(start.astype(int)), tuple(end.astype(int)), (0, 255, 255), 2)
    return canvas


def analyze_image(image_path, config, output_path, cursor=None) -> int:
    """Save an annotated image and JSON sidecar; return a CLI exit status.

    An image output path writes JSON beside it. A .json output path writes a
    .png beside it. Passing None prints JSON to stdout without writing files.
    Cursor coordinates are client physical pixels and enable the physics solver.
    """
    image = _read_image(image_path)
    result = VisionPipeline(config).process(image, cursor=cursor,
                                            mode="mouse" if cursor is not None else "vision")
    report = _result_dict(result)
    report["image_size"] = [image.shape[1], image.shape[0]]
    report["coordinate_space"] = "client_physical_pixels"
    report["detections"] = report["balls"]
    solution = None
    if result.table and result.aim_direction and result.cue_ball:
        from .physics import solve
        settings = config.get("physics", {})
        solution = solve(result.table, result.balls, result.aim_direction,
                         max_bounces=settings.get("max_bounces", 2),
                         pocket_hit_tolerance_px=settings.get("pocket_hit_tolerance_px", 18.),
                         deflection_line_length=settings.get("deflection_line_length", 120.))
    report["solution"] = asdict(solution) if solution else None
    text = json.dumps(report, indent=2, allow_nan=False,
                      default=lambda value: value.value if isinstance(value, Enum) else str(value))
    if output_path is None:
        print(text)
        return 0
    output = Path(output_path)
    if output.suffix.lower() == ".json":
        json_path, image_output = output, output.with_suffix(".png")
    elif output.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
        json_path, image_output = output.with_suffix(".json"), output
    else:
        raise ValueError("Analysis output must end in .json or an image extension such as .png")
    source = Path(image_path).resolve()
    if image_output.resolve() == source or json_path.resolve() == source:
        raise ValueError("Analysis output must differ from the source image")
    canvas = _overlay(image, result)
    if solution:
        colors = {"cue": (0, 255, 255), "target": (0, 220, 0), "deflection": (255, 120, 0)}
        for segment in solution.segments:
            cv2.line(canvas, tuple(int(round(v)) for v in segment.start),
                     tuple(int(round(v)) for v in segment.end),
                     colors.get(segment.segment_type, (255, 255, 0)), 2, cv2.LINE_AA)
        if solution.ghost_ball_pos:
            cv2.circle(canvas, tuple(int(round(v)) for v in solution.ghost_ball_pos),
                       int(round(result.cue_ball.radius)), (255, 255, 255), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(image_output.suffix, canvas)
    if not ok:
        raise ValueError(f"Cannot encode analysis image: {image_output}")
    image_output.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(image_output))
    json_path.write_text(text + "\n", encoding="utf-8")
    print(f"Annotated image: {image_output}\nAnalysis JSON: {json_path}")
    return 0


def _run_gui(image, config, output, seconds=None):
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as exc:
        raise RuntimeError("The interactive calibrator requires PySide6; install it or use --analyze IMAGE") from exc

    class ImageView(QtWidgets.QLabel):
        inspected = QtCore.Signal(int, int)
        selected = QtCore.Signal(int, int, int, int)

        def __init__(self):
            super().__init__()
            self.setMouseTracking(True)
            self.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
            self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
            self.setMinimumSize(320, 240)
            self._source = None
            self._scale = 1.
            self._drag = None
            self._rubber = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Shape.Rectangle, self)

        def show_image(self, bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._source = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                        QtGui.QImage.Format.Format_RGB888).copy()
            self._resize_image()

        def _resize_image(self):
            if self._source is not None:
                pixmap = QtGui.QPixmap.fromImage(self._source).scaled(
                    self.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                    QtCore.Qt.TransformationMode.SmoothTransformation)
                self._scale = pixmap.width() / self._source.width()
                self.setPixmap(pixmap)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._resize_image()

        def _point(self, position):
            return int(position.x() / self._scale), int(position.y() / self._scale)

        def mouseMoveEvent(self, event):
            x, y = self._point(event.position())
            self.inspected.emit(x, y)
            if self._drag is not None:
                self._rubber.setGeometry(QtCore.QRect(self._drag, event.position().toPoint()).normalized())

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self._drag = event.position().toPoint()
                self._rubber.setGeometry(QtCore.QRect(self._drag, QtCore.QSize()))
                self._rubber.show()

        def mouseReleaseEvent(self, event):
            if self._drag is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
                x0, y0 = self._point(self._drag)
                x1, y1 = self._point(event.position())
                self._drag = None
                self._rubber.hide()
                height, width = image.shape[:2]
                x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
                y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
                if x1 - x0 >= 10 and y1 - y0 >= 10:
                    self.selected.emit(x0, y0, x1 - x0, y1 - y0)

    class Calibrator(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.config = _merge(_FALLBACK_CONFIG, config)
            self.output = Path(output) if output else None
            self.hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            self.setWindowTitle("Snooker vision calibration")
            self.resize(1280, 800)
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            layout = QtWidgets.QHBoxLayout(central)
            self.view = ImageView()
            layout.addWidget(self.view, 1)
            panel = QtWidgets.QWidget()
            panel.setMaximumWidth(380)
            form = QtWidgets.QFormLayout(panel)
            layout.addWidget(panel)
            self.radius = QtWidgets.QDoubleSpinBox()
            self.radius.setRange(2, 200)
            self.radius.setDecimals(2)
            self.radius.setValue(self.config["vision"]["ball_radius_px"])
            form.addRow("Reference ball radius (px)", self.radius)
            self.reference = QtWidgets.QDoubleSpinBox()
            self.reference.setRange(50, 16000)
            self.reference.setValue(self.config["vision"]["reference_table_width_px"])
            form.addRow("Reference table width (px)", self.reference)
            self.auto = QtWidgets.QCheckBox("Scale radius with table width")
            self.auto.setChecked(self.config["vision"]["auto_scale_radius"])
            form.addRow(self.auto)
            self.margins = []
            margins = self.config["vision"]["table_margin_px"]
            if isinstance(margins, (int, float)):
                margins = [margins] * 4
            for name, value in zip(("Top", "Bottom", "Left", "Right"), margins):
                spin = QtWidgets.QSpinBox()
                spin.setRange(-1000, 1000)
                spin.setValue(int(value))
                self.margins.append(spin)
                form.addRow(f"{name} margin (px)", spin)
            self.roi = QtWidgets.QLineEdit()
            self.roi.setPlaceholderText("auto, or x,y,width,height")
            manual = self.config["vision"].get("table_rect")
            self.roi.setText(",".join(str(v) for v in manual) if manual else "auto")
            form.addRow("Table ROI (drag image)", self.roi)
            automatic = QtWidgets.QPushButton("Detect table automatically")
            automatic.clicked.connect(lambda: (self.roi.setText("auto"), self.refresh()))
            form.addRow(automatic)
            self.color = QtWidgets.QComboBox()
            self.color.addItems(list(DEFAULT_HSV_RANGES))
            form.addRow("HSV color", self.color)
            self.ranges = QtWidgets.QPlainTextEdit()
            self.ranges.setMaximumHeight(150)
            self.ranges.setToolTip("JSON: [[h,s,v],[h,s,v]], or a list of range pairs. H: 0..179. Lower H > upper H wraps at zero.")
            form.addRow("HSV range pair(s)", self.ranges)
            apply_hsv = QtWidgets.QPushButton("Apply HSV ranges")
            apply_hsv.clicked.connect(self.apply_hsv)
            form.addRow(apply_hsv)
            self.inspect = QtWidgets.QLabel("Move over image to inspect HSV")
            self.inspect.setWordWrap(True)
            form.addRow(self.inspect)
            self.message = QtWidgets.QLabel()
            self.message.setWordWrap(True)
            form.addRow(self.message)
            save = QtWidgets.QPushButton("Save YAML configuration")
            save.clicked.connect(self.save)
            form.addRow(save)
            note = QtWidgets.QLabel("Yellow: playable ROI. Cyan: detected balls. Drag to select the felt rectangle before margins. HSV uses the original image.")
            note.setWordWrap(True)
            form.addRow(note)
            self.color.currentTextChanged.connect(self.show_ranges)
            self.view.inspected.connect(self.inspect_pixel)
            self.view.selected.connect(self.select_roi)
            self.radius.valueChanged.connect(self.refresh)
            self.reference.valueChanged.connect(self.refresh)
            self.auto.toggled.connect(self.refresh)
            for spin in self.margins:
                spin.valueChanged.connect(self.refresh)
            self.roi.editingFinished.connect(self.refresh)
            self.show_ranges()
            self.refresh()

        def show_ranges(self, *_):
            value = self.config["vision"]["hsv_ranges"][self.color.currentText()]
            self.ranges.setPlainText(json.dumps(value))

        def apply_hsv(self):
            try:
                value = json.loads(self.ranges.toPlainText())
                pairs = hsv_range_pairs(value)
                if not pairs:
                    raise ValueError("At least one HSV range pair is required")
                for lower, upper in pairs:
                    for bound in (lower, upper):
                        if not np.isfinite(bound).all() or np.any(bound < 0) or np.any(bound > [179, 255, 255]):
                            raise ValueError("HSV limits must be H 0..179, S/V 0..255")
                    if np.any(lower[1:] > upper[1:]):
                        raise ValueError("Lower saturation/value must not exceed upper")
                self.config["vision"]["hsv_ranges"][self.color.currentText()] = value
                self.refresh()
            except (ValueError, TypeError, KeyError) as exc:
                self.message.setText(f"Invalid HSV ranges: {exc}")

        def update_config(self):
            settings = self.config["vision"]
            settings["ball_radius_px"] = self.radius.value()
            settings["reference_table_width_px"] = self.reference.value()
            settings["auto_scale_radius"] = self.auto.isChecked()
            settings["table_margin_px"] = [spin.value() for spin in self.margins]
            text = self.roi.text().strip()
            manual = None if text.lower() in ("", "auto", "null") else [int(v.strip()) for v in text.split(",")]
            if manual is not None and (len(manual) != 4 or min(manual[:2]) < 0 or manual[2] <= 0 or manual[3] <= 0):
                raise ValueError("ROI must be nonnegative x,y and positive width,height")
            settings["table_rect"] = manual

        def refresh(self, *_):
            try:
                self.update_config()
                result = VisionPipeline(self.config).process(image, mode="vision")
                self.view.show_image(_overlay(image, result))
                self.message.setText(f"{result.status}; {len(result.balls)} balls")
            except (ValueError, TypeError, cv2.error) as exc:
                self.message.setText(str(exc))

        def inspect_pixel(self, x, y):
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                h, s, v = (int(n) for n in self.hsv[y, x])
                self.inspect.setText(f"Client ({x}, {y})  HSV ({h}, {s}, {v})")

        def select_roi(self, x, y, width, height):
            self.roi.setText(f"{x},{y},{width},{height}")
            self.refresh()

        def save(self):
            try:
                self.update_config()
                path = self.output
                if path is None:
                    filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save calibration", "config.yaml", "YAML (*.yaml *.yml)")
                    if not filename:
                        return
                    path = Path(filename)
                try:
                    from .config import save_config
                except ModuleNotFoundError as exc:
                    if exc.name != f"{__package__}.config":
                        raise
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(path.suffix + ".tmp")
                    temporary.write_text(yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True), encoding="utf-8")
                    temporary.replace(path)
                else:
                    save_config(self.config, path)
                self.output = path
                self.message.setText(f"Saved {path}")
            except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
                self.message.setText(f"Save failed: {exc}")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = Calibrator()
    window.show()
    if seconds is not None:
        QtCore.QTimer.singleShot(max(1, int(seconds * 1000)), window.close)
    return app.exec()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", help="Image to open in the PySide6 calibrator")
    parser.add_argument("--analyze", metavar="IMAGE", help="Analyze an image and emit JSON without a GUI")
    parser.add_argument("--config", metavar="PATH", help="Input YAML configuration")
    parser.add_argument("--output", metavar="PATH", help="Output YAML in GUI mode, annotated image or JSON (+ sidecar) in headless mode")
    parser.add_argument("--cursor", nargs=2, type=float, metavar=("X", "Y"), help="Client physical pixels; enables headless mouse aiming and solving")
    parser.add_argument("--seconds", type=float, help="Close the GUI automatically after this many seconds")
    args = parser.parse_args(argv)
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be a finite positive duration")
    if bool(args.image) == bool(args.analyze):
        parser.error("provide either an image for the GUI, or --analyze IMAGE")
    try:
        config = load_calibration_config(args.config)
        if args.analyze:
            return analyze_image(args.analyze, config, args.output,
                                 cursor=tuple(args.cursor) if args.cursor else None)
        image = _read_image(args.image)
        return _run_gui(image, config, args.output, seconds=args.seconds)
    except (OSError, ValueError, RuntimeError, cv2.error, yaml.YAMLError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
