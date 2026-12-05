"""Runtime contracts without desktop capture, hooks, or native overlay windows.

Run with ``python -m pytest snooker_vision_overlay/tests/test_runtime.py``.
Optional dependencies are skipped per fixture so configuration/DPI tests remain
usable without OpenCV or Qt. Capture and Windows APIs are replaced with mocks;
only Qt's offscreen renderer is exercised.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import importlib
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Must precede QApplication creation; never connect these tests to the desktop.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from snooker_vision_overlay.models import (
    AimSolution, FrameState, RaySegment, Rect, TableGeometry, VisionResult,
)


def stub_module(monkeypatch, name, **attributes):
    module = SimpleNamespace(**attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def config_module():
    pytest.importorskip("yaml")
    return importlib.import_module("snooker_vision_overlay.config")


@pytest.fixture
def config(config_module):
    return deepcopy(config_module.DEFAULT_CONFIG)


@pytest.fixture
def capture_module():
    pytest.importorskip("numpy")
    return importlib.import_module("snooker_vision_overlay.capture")


@pytest.fixture
def worker_module(monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("PySide6.QtCore")
    # Construction now imports DXcam for process-wide discovery. Never load its
    # real COM factory, even when the test only exercises a synchronous run().
    stub_module(monkeypatch, "dxcam")
    stub_module(monkeypatch, "pythoncom", CoInitialize=Mock(), CoUninitialize=Mock())
    stub_module(monkeypatch, "win32api")
    stub_module(monkeypatch, "win32gui")
    return importlib.import_module("snooker_vision_overlay.worker")


@pytest.fixture(scope="session")
def qt_app():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    existing = widgets.QApplication.instance()
    if existing is not None and existing.platformName() != "offscreen":
        pytest.skip("An existing QApplication uses a desktop platform")
    app = existing or widgets.QApplication(["runtime-tests", "-platform", "offscreen"])
    yield app


def test_partial_yaml_deep_merge_and_loaded_config_are_independent(config_module, tmp_path):
    source = tmp_path / "partial.yaml"
    source.write_text("window:\n  target_fps: 60\nvision:\n  hsv_ranges:\n    cue_white: [[0, 0, 210], [179, 45, 255]]\n", encoding="utf-8")
    original = deepcopy(config_module.DEFAULT_CONFIG)
    first = config_module.load_config(source)
    second = config_module.load_config(source)
    assert first["window"]["target_fps"] == 60
    assert first["window"]["require_foreground"] is True
    assert first["vision"]["hsv_ranges"]["red"] == original["vision"]["hsv_ranges"]["red"]
    assert first["vision"]["hsv_ranges"]["cue_white"][0][2] == 210
    first["vision"]["hsv_ranges"]["red"][0][0][0] = 99
    first["window"]["title_keywords"].append("mutated")
    assert config_module.DEFAULT_CONFIG == original
    assert second["vision"]["hsv_ranges"] == {
        **original["vision"]["hsv_ranges"], "cue_white": [[0, 0, 210], [179, 45, 255]],
    }
    assert second["window"]["title_keywords"] == original["window"]["title_keywords"]


@pytest.mark.parametrize("document", [
    "[]", "false", "window: []", "unknown: 1",
    "vision:\n  hsv_ranges:\n    ultraviolet: [[0, 0, 0], [179, 255, 255]]",
])
def test_load_rejects_invalid_structure_or_unknown_nested_keys(config_module, tmp_path, document):
    source = tmp_path / "invalid.yaml"
    source.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError):
        config_module.load_config(source)


@pytest.mark.parametrize("section,key,value", [
    ("window", "target_fps", True), ("window", "target_fps", float("nan")),
    ("window", "max_frame_age_ms", float("inf")), ("window", "target_fps", 0),
    ("window", "require_foreground", 1), ("window", "title_keywords", [""]),
    ("window", "title", "  "), ("window", "capture_backend", "typo"),
    ("vision", "motion_settle_frames", 1.5), ("physics", "max_bounces", 2.5),
    ("overlay", "opacity", 1.01), ("overlay", "line_width", 0),
    ("vision", "table_rect", [-1, 0, 100, 100]),
    ("vision", "table_rect", [0, 0, 100, 0]),
    ("vision", "table_margin_px", [1, 2, 3]),
    ("vision", "hsv_ranges", {"red": [[180, 0, 0], [180, 255, 255]]}),
    ("vision", "hsv_ranges", {"red": [[0, 150, 0], [9, 100, 255]]}),
    ("vision", "hsv_ranges", {"red": [[0, 0, float("nan")], [179, 255, 255]]}),
])
def test_validation_rejects_values_that_break_runtime_contracts(config_module, config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValueError):
        config_module.validate_config(config)


def test_invalid_save_preserves_existing_file_and_valid_save_roundtrips(config_module, config, tmp_path):
    destination = tmp_path / "nested" / "config.yaml"
    config["window"]["title"] = "斯诺克 自定义"
    config_module.save_config(config, destination)
    assert config_module.load_config(destination) == config
    before = destination.read_bytes()
    config["window"]["target_fps"] = 0
    with pytest.raises(ValueError):
        config_module.save_config(config, destination)
    assert destination.read_bytes() == before
    assert not destination.with_suffix(".yaml.tmp").exists()


def test_latest_mailbox_drops_old_frames_instead_of_retaining_backlog(worker_module):
    mailbox = worker_module.LatestState()
    assert not mailbox.read().active
    references = []
    for index in range(500):
        state = FrameState(status=str(index), active=True)
        references.append(weakref.ref(state))
        mailbox.publish(state)
    gc.collect()
    assert sum(ref() is not None for ref in references) == 1
    assert mailbox.read() is state
    invalid = FrameState(status="Target unfocused")
    mailbox.publish(invalid)
    assert mailbox.read() is invalid
    assert not mailbox.read().active


def test_latest_mailbox_concurrent_reader_sees_complete_publications(worker_module):
    mailbox = worker_module.LatestState()
    start = threading.Barrier(2)
    finished = threading.Event()
    failures = []

    def producer():
        try:
            start.wait(timeout=5)
            for index in range(1, 3001):
                mailbox.publish(FrameState(status=str(index), fps=index, latency_ms=-index))
        except BaseException as exc:
            failures.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    start.wait(timeout=5)
    while not finished.is_set():
        state = mailbox.read()
        if state.fps:
            assert int(state.status) == state.fps == -state.latency_ms
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not failures
    assert mailbox.read().fps == 3000


@pytest.fixture
def fake_mss(monkeypatch, capture_module):
    import numpy as np
    pixels = np.arange(4 * 3 * 4, dtype=np.uint8).reshape(3, 4, 4)
    handle = SimpleNamespace(grab=Mock(return_value=pixels), close=Mock())
    factory = Mock(return_value=handle)
    stub_module(monkeypatch, "mss", mss=factory)
    return SimpleNamespace(pixels=pixels, handle=handle, factory=factory)


def test_mss_uses_physical_negative_origin_returns_owned_bgr_and_closes_once(capture_module, fake_mss, monkeypatch):
    # Explicit MSS must never initialize Windows or DXGI APIs.
    stub_module(monkeypatch, "win32api", MonitorFromPoint=Mock(side_effect=AssertionError("native monitor call")))
    capturer = capture_module.ScreenCapturer("mss")
    rect = Rect(-1400, -100, 4, 3)
    result = capturer.grab(rect)
    fake_mss.handle.grab.assert_called_once_with({"left": -1400, "top": -100, "width": 4, "height": 3})
    import numpy as np
    np.testing.assert_array_equal(result, fake_mss.pixels[:, :, :3])
    assert result.flags.c_contiguous
    assert not np.shares_memory(result, fake_mss.pixels)
    fake_mss.pixels[:] = 0
    assert result.any()
    capturer.close()
    capturer.close()
    fake_mss.handle.close.assert_called_once()
    fake_mss.factory.assert_called_once()


def test_empty_capture_region_does_not_initialize_backends(capture_module, fake_mss):
    capturer = capture_module.ScreenCapturer("auto")
    assert capturer.grab(Rect(0, 0, 0, 3)) is None
    assert capturer.grab(Rect(0, 0, 4, -1)) is None
    fake_mss.factory.assert_not_called()


@pytest.mark.parametrize("failure", [None, RuntimeError("DXGI device lost")], ids=["unchanged-desktop", "device-lost"])
def test_dxcam_none_or_error_gets_fresh_mss_instead_of_reusing_frame(capture_module, fake_mss, failure):
    camera = SimpleNamespace(grab=Mock(return_value=None, side_effect=failure), release=Mock())
    capturer = capture_module.ScreenCapturer()
    capturer._dx = camera
    capturer._display = (-1920, 0, 0, 1080)
    capturer.backend = "dxcam"
    result = capturer.grab(Rect(-1500, 40, 4, 3))
    camera.grab.assert_called_once_with(region=(420, 40, 424, 43))
    fake_mss.handle.grab.assert_called_once()
    assert result.shape == (3, 4, 3)
    assert capturer.backend == "mss"
    if failure:
        camera.release.assert_called_once()
        assert capturer._dx is None
    else:
        camera.release.assert_not_called()
    capturer.close()
    camera.release.assert_called_once()
    fake_mss.handle.close.assert_called_once()


def test_cross_monitor_capture_releases_dxgi_and_uses_absolute_mss_region(capture_module, fake_mss, monkeypatch):
    stub_module(monkeypatch, "win32api", MonitorFromPoint=Mock(return_value=1),
                GetMonitorInfo=Mock(return_value={"Monitor": (-1920, 0, 0, 1080)}))
    camera = SimpleNamespace(grab=Mock(), release=Mock())
    capturer = capture_module.ScreenCapturer()
    capturer._dx = camera
    capturer._display = (-1920, 0, 0, 1080)
    capturer.grab(Rect(-2, 40, 4, 3))
    camera.release.assert_called_once()
    camera.grab.assert_not_called()
    fake_mss.handle.grab.assert_called_once_with({"left": -2, "top": 40, "width": 4, "height": 3})
    capturer.close()


def test_dxcam_factory_can_select_matching_physical_monitor(capture_module, fake_mss, monkeypatch):
    coordinates = SimpleNamespace(left=-1920, top=0, right=0, bottom=1080)
    output = SimpleNamespace(desc=SimpleNamespace(DesktopCoordinates=coordinates))
    camera = SimpleNamespace(grab=Mock(return_value=fake_mss.pixels[:, :, :3]), release=Mock())
    create = Mock(return_value=camera)
    stub_module(monkeypatch, "win32api", MonitorFromPoint=Mock(return_value=9),
                GetMonitorInfo=Mock(return_value={"Monitor": (-1920, 0, 0, 1080)}))
    stub_module(monkeypatch, "dxcam", __factory=SimpleNamespace(outputs=[[], [output]]),
                device_info=Mock(return_value="device"), output_info=Mock(return_value="output"), create=create)
    capturer = capture_module.ScreenCapturer("auto")
    try:
        capturer.grab(Rect(-1500, 40, 4, 3))
        create.assert_called_once_with(device_idx=1, output_idx=0, output_color="BGR")
        assert capturer.backend == "dxcam"
        fake_mss.factory.assert_not_called()
    finally:
        capturer.close()


def test_monitor_lookup_failure_still_allows_mss_capture(capture_module, fake_mss, monkeypatch):
    stub_module(monkeypatch, "win32api", MonitorFromPoint=Mock(side_effect=OSError("display disconnected")))
    capturer = capture_module.ScreenCapturer("auto")
    try:
        assert capturer.grab(Rect(0, 0, 4, 3)).shape == (3, 4, 3)
        assert capturer.backend == "mss"
    finally:
        capturer.close()


def test_minimized_selected_window_does_not_switch_to_matching_launcher(capture_module, config, monkeypatch):
    game = capture_module.WindowInfo(7, "斯诺克 game", Rect(100, 200, 800, 400), True)
    launcher = capture_module.WindowInfo(8, "斯诺克 launcher", Rect(0, 0, 400, 300), True)
    windows = Mock(side_effect=[[game], [launcher], [game, launcher]])
    monkeypatch.setattr(capture_module, "list_windows", windows)
    native = stub_module(monkeypatch, "win32gui", IsWindow=Mock(return_value=True),
                         IsIconic=Mock(side_effect=[True]))
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is game
    assert tracker.poll() is None
    assert tracker.hwnd == 7
    assert tracker.poll() is game
    native.IsIconic.assert_called_once_with(7)


def test_closed_target_is_cleared_and_reopened_window_is_selected(capture_module, config, monkeypatch):
    old = capture_module.WindowInfo(101, "斯诺克 game", Rect(100, 200, 800, 400), True)
    new = capture_module.WindowInfo(202, "斯诺克 game", Rect(120, 220, 800, 400), True)
    monkeypatch.setattr(capture_module, "list_windows", Mock(side_effect=[[old], [], [new]]))
    native = stub_module(monkeypatch, "win32gui",
                         IsWindow=Mock(side_effect=[True, False]),
                         IsIconic=Mock(return_value=False))
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is old
    assert tracker.poll() is None
    assert tracker.hwnd is None
    assert tracker.status == "No matching game window"
    assert tracker.poll() is new
    assert tracker.hwnd == new.hwnd
    assert tracker.generation == 1
    native.IsWindow.assert_any_call(old.hwnd)


def test_replacement_window_wins_over_destroyed_stale_handle(capture_module, config, monkeypatch):
    old = capture_module.WindowInfo(101, "斯诺克 game", Rect(100, 200, 800, 400), True)
    new = capture_module.WindowInfo(202, "斯诺克 game", Rect(120, 220, 800, 400), True)
    monkeypatch.setattr(capture_module, "list_windows", Mock(side_effect=[[old], [new]]))
    stub_module(monkeypatch, "win32gui", IsWindow=Mock(side_effect=[True, False]),
                IsIconic=Mock(return_value=False))
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is old
    assert tracker.poll() is new
    assert tracker.hwnd == new.hwnd
    assert tracker.generation == 1


def test_tracker_mark_lost_forces_same_handle_reopen_generation(capture_module, config, monkeypatch):
    game = capture_module.WindowInfo(7, "斯诺克 game", Rect(100, 200, 800, 400), True)
    monkeypatch.setattr(capture_module, "list_windows", lambda: [game])
    stub_module(monkeypatch, "win32gui", IsWindow=Mock(return_value=True),
                IsIconic=Mock(return_value=False))
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is game
    assert tracker.generation == 0
    tracker.mark_lost()
    assert tracker.poll() is game
    assert tracker.generation == 1


@pytest.mark.parametrize("minimized", [False, True])
def test_reopened_owned_table_replaces_cached_lobby(capture_module, config, monkeypatch, minimized):
    rect = Rect(100, 200, 800, 400)
    lobby = capture_module.WindowInfo(8, "斯诺克 launcher", rect, False)
    reopened = capture_module.WindowInfo(9, lobby.title, rect, True, inherited_title=True)
    windows = Mock(side_effect=[[lobby], [reopened] if minimized else [lobby, reopened]])
    monkeypatch.setattr(capture_module, "list_windows", windows)
    stub_module(monkeypatch, "win32gui", IsWindow=Mock(return_value=True),
                IsIconic=Mock(return_value=minimized))
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is lobby
    tracker.mark_lost()
    assert tracker.poll() is reopened
    assert tracker.hwnd == reopened.hwnd
    assert tracker.status == "Ready"
    assert tracker.generation == 1


def test_ambiguous_unfocused_targets_are_not_arbitrarily_selected(capture_module, config, monkeypatch):
    windows = [capture_module.WindowInfo(i, "斯诺克", Rect(0, 0, 800, 400), False) for i in (7, 8)]
    stub_module(monkeypatch, "win32gui")
    monkeypatch.setattr(capture_module, "list_windows", lambda: windows)
    tracker = capture_module.WindowTracker(config)
    assert tracker.poll() is None
    assert tracker.hwnd is None


@pytest.fixture
def overlay(monkeypatch, qt_app, config):
    module = importlib.import_module("snooker_vision_overlay.overlay")
    # Bypass native style/affinity setup; no HWND is passed to a Windows API.
    def initialize(self):
        self.capture_excluded = True
    monkeypatch.setattr(module.OverlayWindow, "_initialize_native", initialize)
    native = stub_module(monkeypatch, "win32gui", SetWindowPos=Mock())
    stub_module(monkeypatch, "win32con", HWND_TOPMOST=-1, SWP_NOACTIVATE=16, SWP_SHOWWINDOW=64)
    config["overlay"]["show_hud"] = False
    window = module.OverlayWindow(config)
    window.resize(240, 140)
    clock = SimpleNamespace(perf_counter=lambda: 100.0)
    monkeypatch.setattr(module, "time", clock)
    yield SimpleNamespace(window=window, native=native, module=module, app=qt_app)
    window.close()
    window.deleteLater()
    qt_app.processEvents()


def fresh_state(**changes):
    state = FrameState(client_rect=Rect(-1000, -200, 480, 280), captured_at=99.99, active=True,
                       solution=AimSolution(segments=[RaySegment((80, 100), (360, 100), "cue")]))
    for key, value in changes.items():
        setattr(state, key, value)
    return state


@pytest.mark.parametrize("invalid", ["stale", "inactive", "missing-rect", "disabled", "capture-unexcluded", "none"])
def test_new_invalid_state_hides_previously_visible_overlay(overlay, invalid):
    window = overlay.window
    window.present(fresh_state())
    assert window.isVisible()
    state, enabled = fresh_state(), True
    if invalid == "stale":
        state.captured_at = 99.0
    elif invalid == "inactive":
        state.active = False
    elif invalid == "missing-rect":
        state.client_rect = None
    elif invalid == "disabled":
        enabled = False
    elif invalid == "capture-unexcluded":
        window.capture_excluded = False
    elif invalid == "none":
        state = None
    overlay.native.SetWindowPos.reset_mock()
    window.present(state, enabled)
    assert window.isHidden()
    assert window.state is state
    overlay.native.SetWindowPos.assert_not_called()


def test_overlay_native_position_uses_physical_pixels_and_demo_opt_in(overlay):
    window = overlay.window
    state = fresh_state()
    window.capture_excluded = False
    window.present(state, allow_unexcluded=True)
    assert window.isVisible()
    args = overlay.native.SetWindowPos.call_args.args
    assert args[2:6] == (-1000, -200, 480, 280)
    window.present(state)
    assert window.isHidden()


@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0])
def test_overlay_render_maps_physical_trajectories_to_logical_pixels(overlay, monkeypatch, ratio):
    from PySide6.QtGui import QImage
    window = overlay.window
    monkeypatch.setattr(window, "devicePixelRatioF", lambda: ratio)
    window.state = fresh_state()
    image = QImage(480, 280, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    window.resize(480, 280)
    window.render(image)
    # Read the actual rendered alpha bounds, rather than mocking QPainter calls.
    lit = [(x, y) for y in range(image.height()) for x in range(image.width())
           if image.pixelColor(x, y).alpha() > 0]
    assert lit, "fresh trajectories should produce visible pixels"
    xs, ys = zip(*lit)
    assert min(xs) == pytest.approx(80 / ratio, abs=2)
    assert max(xs) == pytest.approx(360 / ratio, abs=2)
    assert min(ys) == pytest.approx(100 / ratio, abs=2)
    assert max(ys) == pytest.approx(100 / ratio, abs=2)
    # A paint queued before expiry must not draw the expired trajectory.
    window.state.captured_at = 99.0
    image.fill(0)
    window.render(image)
    assert all(image.pixelColor(x, y).alpha() == 0
               for y in range(image.height()) for x in range(image.width()))


@pytest.mark.parametrize("invalidation", ["none", "moved", "resized", "minimized", "focus-lost", "no-capture", "processing-error"])
def test_worker_rechecks_target_and_always_releases_capture(worker_module, config, monkeypatch, invalidation):
    rect = Rect(-900, 40, 800, 400)
    info = SimpleNamespace(hwnd=7, rect=rect, foreground=True)
    tracker = SimpleNamespace(poll=Mock(return_value=info))
    table = TableGeometry(Rect(0, 0, 800, 400))
    result = VisionResult(table=table, status="ready")
    pipeline = SimpleNamespace(reset=Mock(), process=Mock(return_value=result))
    if invalidation == "processing-error":
        pipeline.process.side_effect = RuntimeError("synthetic processing failure")
    capturer = SimpleNamespace(grab=Mock(return_value=None if invalidation == "no-capture" else object()),
                               close=Mock(), backend="mock")
    monkeypatch.setattr(worker_module, "WindowTracker", lambda _: tracker)
    monkeypatch.setattr(worker_module, "VisionPipeline", lambda _: pipeline)
    monkeypatch.setattr(worker_module, "ScreenCapturer", lambda _: capturer)
    stub_module(monkeypatch, "win32api", GetCursorPos=Mock(return_value=(-800, 140)))
    stub_module(monkeypatch, "win32gui",
                GetClientRect=Mock(return_value=(0, 0, 801 if invalidation == "resized" else 800, 400)),
                ClientToScreen=Mock(return_value=(-899 if invalidation == "moved" else -900, 40)),
                IsIconic=Mock(return_value=invalidation == "minimized"),
                GetForegroundWindow=Mock(return_value=8 if invalidation == "focus-lost" else 7))
    states = []
    worker = None

    def publish(state):
        states.append(state)
        worker.stop()  # Deterministic single iteration; no event loop or native thread.

    worker = worker_module.VisionWorker(config, SimpleNamespace(publish=publish))
    worker.run()
    assert len(states) == 2
    assert states[0].active is (invalidation == "none")
    assert not states[-1].active
    assert states[-1].status == "Stopped"
    assert capturer.close.called
    if invalidation == "no-capture":
        pipeline.process.assert_not_called()
        assert states[0].vision is None
    elif invalidation == "processing-error":
        assert states[0].status == "synthetic processing failure"
        assert states[0].vision is None
    else:
        assert pipeline.process.call_args.kwargs["cursor"] == (100, 100)
        assert states[0].client_rect == rect
        assert states[0].vision is result


def test_worker_target_loss_replaces_active_state_and_resets_tracking(worker_module, config, monkeypatch):
    monkeypatch.setattr(worker_module, "WindowTracker", lambda _: SimpleNamespace(poll=lambda: None))
    pipeline = SimpleNamespace(reset=Mock())
    capture = SimpleNamespace(grab=Mock(), close=Mock())
    monkeypatch.setattr(worker_module, "VisionPipeline", lambda _: pipeline)
    monkeypatch.setattr(worker_module, "ScreenCapturer", lambda _: capture)
    stub_module(monkeypatch, "win32api")
    stub_module(monkeypatch, "win32gui")
    mailbox = worker_module.LatestState()
    mailbox.publish(fresh_state())
    states = []
    worker = None

    def publish(state):
        mailbox.publish(state)
        states.append(mailbox.read())
        worker.stop()

    worker = worker_module.VisionWorker(config, SimpleNamespace(publish=publish))
    worker.run()
    assert all(not state.active and state.vision is None for state in states)
    assert "Target missing" in states[0].status
    pipeline.reset.assert_called_once()
    capture.grab.assert_not_called()
    capture.close.assert_called_once()


@pytest.mark.parametrize("transition", ["direct", "missing", "capture-gap", "manual-reset"])
def test_worker_recovers_with_fresh_frame_after_table_transition(worker_module, config, monkeypatch, transition):
    rect = Rect(10, 20, 800, 400)
    old = SimpleNamespace(hwnd=7, rect=rect, foreground=True)
    new = SimpleNamespace(hwnd=8 if transition in ("direct", "missing") else 7,
                          rect=rect, foreground=True)
    windows = [old, None, new] if transition == "missing" else [old, new]
    frames = [object(), None, object()] if transition == "capture-gap" else [object(), object()]
    if transition == "capture-gap":
        windows.insert(1, old)
    tracker = SimpleNamespace(poll=Mock(side_effect=windows), reset=Mock(), generation=0)
    monkeypatch.setattr(worker_module, "WindowTracker", lambda _: tracker)
    table = TableGeometry(Rect(0, 0, 800, 400))
    first, second = VisionResult(table, status="old"), VisionResult(table, status="new")
    pipeline = SimpleNamespace(reset=Mock(), process=Mock(side_effect=[first, second]))
    capturer = SimpleNamespace(grab=Mock(side_effect=frames), close=Mock(), backend="mock")
    monkeypatch.setattr(worker_module, "VisionPipeline", lambda _: pipeline)
    monkeypatch.setattr(worker_module, "ScreenCapturer", lambda _: capturer)
    stub_module(monkeypatch, "win32api", GetCursorPos=Mock(return_value=(100, 100)))
    stub_module(monkeypatch, "win32gui", GetClientRect=Mock(return_value=(0, 0, 800, 400)),
                ClientToScreen=Mock(return_value=(10, 20)), IsIconic=Mock(return_value=False),
                GetForegroundWindow=Mock(side_effect=[old.hwnd, new.hwnd]))
    states = []

    def publish(state):
        states.append(state)
        if state.vision is first and transition == "manual-reset":
            worker.reset()
        if state.vision is second or len(states) >= 5:
            worker.stop()

    worker = worker_module.VisionWorker(config, SimpleNamespace(publish=publish))
    monkeypatch.setattr(worker._stop, "wait", Mock(return_value=False))
    worker.run()
    assert [state.active for state in states] == [True, False, True, False]
    assert states[0].hwnd == old.hwnd and states[0].vision is first
    assert states[1].vision is None and states[1].solution is None
    assert states[2].hwnd == new.hwnd and states[2].vision is second
    assert pipeline.reset.call_count == (3 if transition == "missing" else 2)
    assert capturer.grab.call_count == len(frames)
    assert tracker.reset.call_count == (1 if transition == "manual-reset" else 0)


def test_worker_recovers_after_capture_error_and_discards_old_detection(worker_module, config, monkeypatch):
    rect = Rect(10, 20, 800, 400)
    info = SimpleNamespace(hwnd=7, rect=rect, foreground=True)
    monkeypatch.setattr(worker_module, "WindowTracker", lambda _: SimpleNamespace(poll=lambda: info))
    result = VisionResult(TableGeometry(Rect(0, 0, 800, 400)), status="recovered")
    pipeline = SimpleNamespace(reset=Mock(), process=Mock(return_value=result))
    capturer = SimpleNamespace(grab=Mock(side_effect=[OSError("capture interrupted"), object()]),
                               close=Mock(), backend="mock")
    monkeypatch.setattr(worker_module, "VisionPipeline", lambda _: pipeline)
    monkeypatch.setattr(worker_module, "ScreenCapturer", lambda _: capturer)
    stub_module(monkeypatch, "win32api", GetCursorPos=Mock(return_value=(100, 100)))
    stub_module(monkeypatch, "win32gui", GetClientRect=Mock(return_value=(0, 0, 800, 400)),
                ClientToScreen=Mock(return_value=(10, 20)), IsIconic=Mock(return_value=False),
                GetForegroundWindow=Mock(return_value=7))
    states = []
    worker = None

    def publish(state):
        states.append(state)
        if len(states) >= 2:
            worker.stop()

    worker = worker_module.VisionWorker(config, SimpleNamespace(publish=publish))
    # Exercise the recovery loop synchronously without real-time sleeps.
    monkeypatch.setattr(worker._stop, "wait", Mock(return_value=False))
    worker.run()
    assert len(states) == 3
    assert not states[0].active and states[0].vision is None
    assert states[0].status == "capture interrupted"
    assert states[1].active and states[1].vision is result
    assert states[2].status == "Stopped" and not states[2].active
    assert capturer.grab.call_count == 2
    assert capturer.close.call_count == 2  # Failed iteration, then final shutdown.
    sys.modules["pythoncom"].CoInitialize.assert_called_once_with()
    sys.modules["pythoncom"].CoUninitialize.assert_called_once_with()
    assert pipeline.reset.call_count == 2  # Initial target and error recovery.
    pipeline.process.assert_called_once()


@pytest.mark.parametrize("failure_stage", [
    None, "WindowTracker", "VisionPipeline", "ScreenCapturer", "capture-close", "terminal-publish",
], ids=["clean-stop", "tracker-init", "pipeline-init", "capturer-init", "close-error", "mailbox-error"])
def test_worker_balances_com_even_when_startup_or_shutdown_fails(worker_module, config, monkeypatch, failure_stage):
    com = sys.modules["pythoncom"]
    events = []
    com.CoInitialize.side_effect = lambda: events.append("com-init")
    com.CoUninitialize.side_effect = lambda: events.append("com-uninit")
    pipeline = SimpleNamespace(reset=Mock())
    capturer = SimpleNamespace(close=Mock())
    error = RuntimeError(f"synthetic {failure_stage} failure")

    def close():
        events.append("capture-close")
        if failure_stage == "capture-close":
            raise error

    capturer.close.side_effect = close
    constructors = {}
    for name, result in [("WindowTracker", SimpleNamespace()), ("VisionPipeline", pipeline),
                         ("ScreenCapturer", capturer)]:
        def construct(*args, name=name, result=result):
            events.append(name)
            if failure_stage == name:
                raise error
            return result
        constructors[name] = Mock(side_effect=construct)
        monkeypatch.setattr(worker_module, name, constructors[name])
    states = []

    def publish(state):
        events.append("publish")
        if failure_stage == "terminal-publish":
            raise error
        states.append(state)

    worker = worker_module.VisionWorker(config, SimpleNamespace(publish=publish))
    worker.stop()  # Startup/teardown only; no capture or QThread is started.
    if failure_stage == "terminal-publish":
        # A broken mailbox can reject both the terminal state and error report.
        with pytest.raises(RuntimeError, match="synthetic terminal-publish"):
            worker.run()
    else:
        worker.run()
    com.CoInitialize.assert_called_once_with()
    com.CoUninitialize.assert_called_once_with()
    assert events[0] == "com-init"
    assert events[-1] == "com-uninit"
    if failure_stage in (None, "capture-close", "terminal-publish"):
        capturer.close.assert_called_once_with()
        assert events.index("capture-close") < events.index("com-uninit")
    else:
        capturer.close.assert_not_called()
        failed_index = ["WindowTracker", "VisionPipeline", "ScreenCapturer"].index(failure_stage)
        for later_name in ["WindowTracker", "VisionPipeline", "ScreenCapturer"][failed_index + 1:]:
            constructors[later_name].assert_not_called()
    if failure_stage != "terminal-publish":
        assert len(states) == 1
        assert not states[0].active
        if failure_stage is None:
            assert states[0].status == "Stopped"
        else:
            assert "Worker failed:" in states[0].status
            assert str(error) in states[0].status


def test_worker_failed_com_initialization_is_not_uninitialized(worker_module, config, monkeypatch):
    com = sys.modules["pythoncom"]
    com.CoInitialize.side_effect = RuntimeError("COM apartment unavailable")
    tracker = Mock()
    monkeypatch.setattr(worker_module, "WindowTracker", tracker)
    mailbox = SimpleNamespace(publish=Mock())
    worker = worker_module.VisionWorker(config, mailbox)
    with pytest.raises(RuntimeError, match="COM apartment unavailable"):
        worker.run()
    com.CoInitialize.assert_called_once_with()
    com.CoUninitialize.assert_not_called()
    tracker.assert_not_called()
    mailbox.publish.assert_not_called()


@pytest.mark.parametrize("mode", ["v2", "legacy", "existing", "unavailable", "nonwindows"])
def test_dpi_fallback_chain_without_calling_windows(monkeypatch, mode):
    module = importlib.import_module("snooker_vision_overlay.dpi")
    user32 = SimpleNamespace(
        SetProcessDpiAwarenessContext=Mock(return_value=mode == "v2"),
        GetThreadDpiAwarenessContext=Mock(return_value=123),
        GetAwarenessFromDpiAwarenessContext=Mock(return_value=2 if mode == "existing" else 1),
    )
    shcore = SimpleNamespace(SetProcessDpiAwareness=Mock(return_value=0 if mode == "legacy" else -1))
    monkeypatch.setattr(module, "ctypes", SimpleNamespace(windll=SimpleNamespace(user32=user32, shcore=shcore),
                                                        c_void_p=object, c_bool=bool))
    # c_void_p must accept the negative DPI context handle.
    module.ctypes.c_void_p = lambda value: value
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux" if mode == "nonwindows" else "win32"))
    if mode == "unavailable":
        with pytest.raises(RuntimeError, match="DPI awareness"):
            module.initialize_dpi()
    else:
        assert module.initialize_dpi() == {
            "v2": "per-monitor-v2", "legacy": "per-monitor",
            "existing": "per-monitor-existing", "nonwindows": "unsupported",
        }[mode]
    if mode in ("v2", "nonwindows"):
        shcore.SetProcessDpiAwareness.assert_not_called()
    if mode == "nonwindows":
        user32.SetProcessDpiAwarenessContext.assert_not_called()


def test_offline_cli_does_not_initialize_dpi_or_launch_gui(config_module, monkeypatch, tmp_path):
    module = importlib.import_module("snooker_vision_overlay.__main__")
    analyze = Mock(return_value=0)
    stub_module(monkeypatch, "snooker_vision_overlay.calibrator", analyze_image=analyze)
    monkeypatch.setattr(module, "initialize_dpi", Mock(side_effect=AssertionError("DPI touched in offline mode")))
    monkeypatch.setattr(module, "run_gui", Mock(side_effect=AssertionError("GUI launched in offline mode")))
    source, output = tmp_path / "input.png", tmp_path / "result.png"
    assert module.main(["--image", str(source), "--output", str(output), "--cursor", "12.5", "30"]) == 0
    assert analyze.call_args.args[0] == source
    assert analyze.call_args.args[2] == output
    assert analyze.call_args.kwargs["cursor"] == (12.5, 30.0)
