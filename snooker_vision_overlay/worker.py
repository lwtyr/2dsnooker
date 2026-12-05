"""Bounded latest-result mailbox and capture/vision worker."""
import logging
import threading
import time

from PySide6.QtCore import QThread

from .aim import solve_from_vision
from .capture import ScreenCapturer, WindowTracker
from .models import FrameState
from .vision import VisionPipeline

log = logging.getLogger(__name__)


class LatestState:
    def __init__(self):
        self._lock = threading.Lock()
        self._state = FrameState()

    def publish(self, state):
        with self._lock:
            self._state = state

    def read(self):
        with self._lock:
            return self._state


class VisionWorker(QThread):
    def __init__(self, config, mailbox):
        super().__init__()
        self.config, self.mailbox = config, mailbox
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._mode_lock = threading.Lock()
        self._mode = "mouse"
        # DXcam owns process-wide COM device objects. Discover them on the GUI
        # thread so their finalizers do not outlive a temporary worker apartment.
        if config["window"]["capture_backend"] != "mss":
            try:
                import dxcam  # noqa: F401
            except Exception:
                log.warning("DXcam discovery unavailable; capture will use MSS", exc_info=True)

    def stop(self):
        self._stop.set()

    def reset(self):
        self._reset.set()

    @property
    def aim_mode(self):
        with self._mode_lock:
            return self._mode

    def toggle_mode(self):
        with self._mode_lock:
            self._mode = "cue" if self._mode == "mouse" else "mouse"
            return self._mode

    def run(self):
        import pythoncom
        pythoncom.CoInitialize()
        try:
            self._run_initialized()
        except Exception as exc:
            log.exception("Worker initialization failed")
            self.mailbox.publish(FrameState(status=f"Worker failed: {exc}"))
        finally:
            pythoncom.CoUninitialize()

    def _run_initialized(self):
        import win32api
        import win32gui
        tracker = WindowTracker(self.config)
        pipeline = VisionPipeline(self.config)
        capturer = ScreenCapturer(self.config["window"]["capture_backend"])
        interval = 1 / self.config["window"]["target_fps"]
        previous = None
        last_identity = None
        error_count = 0
        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                try:
                    if self._reset.is_set():
                        self._reset.clear()
                        tracker.reset()
                        self.mailbox.publish(FrameState(status="Waiting for game window"))
                        last_identity = None
                        previous = None
                    info = tracker.poll()
                    if info is None or (self.config["window"]["require_foreground"] and not info.foreground):
                        reason = (getattr(tracker, "status", "No matching game window") if info is None else "Target is unfocused")
                        self.mailbox.publish(FrameState(status=f"Target missing: {reason}"))
                        pipeline.reset()
                        last_identity = None
                        previous = None
                        self._stop.wait(.15)
                        continue
                    identity = (info.hwnd, info.rect.w, info.rect.h, getattr(tracker, "generation", 0))
                    if identity != last_identity:
                        if last_identity is not None:
                            self.mailbox.publish(FrameState(status="Waiting for game window"))
                        pipeline.reset()
                        last_identity = identity
                        previous = None
                    frame = capturer.grab(info.rect)
                    if frame is None:
                        self.mailbox.publish(FrameState(status="No fresh capture"))
                        last_identity = None
                        previous = None
                        self._stop.wait(interval)
                        continue
                    cursor = win32api.GetCursorPos()
                    cursor = (cursor[0]-info.rect.x, cursor[1]-info.rect.y)
                    with self._mode_lock:
                        mode = self._mode
                    result = pipeline.process(frame, cursor=cursor, mode=mode)
                    solution = solve_from_vision(self.config, result)
                    finished = time.perf_counter()
                    # Recheck after processing: a move, resize or focus switch invalidates this result.
                    rect = win32gui.GetClientRect(info.hwnd)
                    origin = win32gui.ClientToScreen(info.hwnd, (0, 0))
                    unchanged = (origin == (info.rect.x, info.rect.y) and rect[2:] == (info.rect.w, info.rect.h)
                                 and not win32gui.IsIconic(info.hwnd))
                    focused = not self.config["window"]["require_foreground"] or win32gui.GetForegroundWindow() == info.hwnd
                    if (not unchanged or not focused) and hasattr(tracker, "mark_lost"):
                        tracker.mark_lost()
                    state = FrameState(client_rect=info.rect, vision=result, solution=solution,
                                       fps=1/(finished-previous) if previous else 0,
                                       latency_ms=(finished-started)*1000, status=result.status,
                                       backend=capturer.backend, captured_at=started,
                                       active=bool(unchanged and focused and result.table), hwnd=info.hwnd)
                    self.mailbox.publish(state)
                    previous = finished
                    error_count = 0
                except Exception as exc:
                    error_count += 1
                    if error_count == 1 or error_count % 100 == 0:
                        log.exception("Capture/vision iteration failed")
                    self.mailbox.publish(FrameState(status=str(exc)))
                    pipeline.reset()
                    capturer.close()
                    self._stop.wait(.25)
                self._stop.wait(max(0, interval - (time.perf_counter()-started)))
        finally:
            capturer.close()
            self.mailbox.publish(FrameState(status="Stopped"))
