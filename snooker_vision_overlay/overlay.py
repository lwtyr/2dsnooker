"""Transparent Qt overlay; drawing coordinates remain client physical pixels."""
import ctypes
import logging
import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

log = logging.getLogger(__name__)


class OverlayWindow(QWidget):
    def __init__(self, config):
        super().__init__()
        self.config = config["overlay"]
        self.max_age = config["window"]["max_frame_age_ms"] / 1000
        self.state = None
        self._placed = None
        self.capture_excluded = False
        self._exclusion_pending = False
        # Monotonic paint counter: lets smoke tests prove the layer actually
        # drew something, so a zero capture diff cannot be mistaken for success.
        self.paints = 0
        self.debug = self.config["show_debug_info"]
        self.setWindowTitle("Table Study Layer")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                            Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput |
                            Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowOpacity(self.config["opacity"])
        self._initialize_native()

    def _initialize_native(self):
        import win32con
        import win32gui
        hwnd = int(self.winId())
        style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE,
                              style | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT |
                              win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW)
        if not self.config.get("exclude_overlay_from_capture", True):
            # WDA_EXCLUDEFROMCAPTURE is a queryable window flag: any process that
            # enumerates top-level windows can read it and see a deliberate
            # "do not record me" surface. Keep it off while the capture backend
            # already excludes layered windows; arm it on demand if we fall back
            # to a backend that does not (MSS composites layered windows).
            self.capture_excluded = True
            self._exclusion_pending = True
            log.info("Overlay capture exclusion deferred to the capture backend")
            return
        self.capture_excluded = self._apply_capture_exclusion()
        if not self.capture_excluded:
            log.error("Windows capture exclusion unavailable; live overlay disabled to prevent visual feedback")

    def _apply_capture_exclusion(self):
        import ctypes
        hwnd = int(self.winId())
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.SetWindowDisplayAffinity.restype = ctypes.c_bool
        user32.GetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        user32.GetWindowDisplayAffinity.restype = ctypes.c_bool
        affinity = ctypes.c_uint()
        success = user32.SetWindowDisplayAffinity(hwnd, 0x11)
        verified = user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity))
        return bool(success and verified and affinity.value == 0x11)

    def enable_capture_exclusion(self):
        """Apply WDA_EXCLUDEFROMCAPTURE now that the capture backend needs it."""
        if not self._exclusion_pending:
            return self.capture_excluded
        self._exclusion_pending = False
        self.capture_excluded = self._apply_capture_exclusion()
        if self.capture_excluded:
            log.info("Capture exclusion enabled for a compositing capture backend")
        else:
            log.error("Capture exclusion unavailable after backend fallback; overlay disabled")
        return self.capture_excluded

    def present(self, state, enabled=True, *, allow_unexcluded=False):
        self.state = state
        valid = (enabled and state and state.active and state.client_rect and
                 time.perf_counter() - state.captured_at <= self.max_age and
                 (self.capture_excluded or allow_unexcluded))
        if not valid:
            self.hide()
            self._placed = None
            return
        import win32con
        import win32gui
        rect = state.client_rect
        # Native SetWindowPos consumes physical pixels, including negative monitor origins.
        # Let Qt create/show its geometry before applying native physical bounds.
        # Calling show() afterwards can restore Qt's initial 640x480 logical size.
        if not self.isVisible():
            self.show()
            self._placed = None
        target = (rect.x, rect.y, rect.w, rect.h)
        if self._placed != target:
            win32gui.SetWindowPos(int(self.winId()), win32con.HWND_TOPMOST,
                                  rect.x, rect.y, rect.w, rect.h,
                                  win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)
            self._placed = target
        self.update()

    def paintEvent(self, event):
        state = self.state
        if not state or not state.active or time.perf_counter() - state.captured_at > self.max_age:
            return
        self.paints += 1
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(1 / self.devicePixelRatioF(), 1 / self.devicePixelRatioF())
        vision, solution = state.vision, state.solution
        width = self.config["line_width"]

        def pen(color, line_width=width, dashed=False):
            value = QPen(QColor(color), line_width)
            if dashed:
                value.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(value)

        if vision and vision.table and self.debug:
            rect = vision.table.inner_rect
            pen("#7086ff9b", 1)
            painter.drawRect(QRectF(rect.x, rect.y, rect.w, rect.h))
            for x, y in vision.table.pockets:
                painter.drawEllipse(QPointF(x, y), 5, 5)
            for ball in vision.balls:
                pen("#ff80f0ff", 1)
                painter.drawEllipse(QPointF(ball.x, ball.y), ball.radius, ball.radius)
                painter.drawText(QPointF(ball.x + ball.radius, ball.y), ball.color.value)
        if solution:
            for segment in solution.segments:
                if segment.segment_type == "target_path":
                    pen("#ff71ff8b" if solution.is_pocketed_hint else "#ff4ee9f5", 2)
                elif segment.segment_type == "cue_deflection":
                    pen("#e6ffa34d", width, True)
                else:
                    pen("#b4ffffff", width)
                painter.drawLine(QPointF(*segment.start), QPointF(*segment.end))
            if solution.ghost_ball_pos and solution.cue_ball:
                pen("#d0ffffff", 1.2, True)
                painter.drawEllipse(QPointF(*solution.ghost_ball_pos), solution.cue_ball.radius, solution.cue_ball.radius)
        if self.config["show_hud"]:
            x, y = (vision.table.inner_rect.x + 12, vision.table.inner_rect.y + 22) if vision and vision.table else (12, 22)
            angle = f"Cut: {solution.cut_angle_deg:.1f}°  " if solution and solution.cut_angle_deg is not None else ""
            text = f"{angle}{state.fps:.0f} FPS  {state.latency_ms:.1f} ms  {state.backend}"
            if solution and solution.cue_scratch_hint:
                text += "  CUE SCRATCH"
            elif state.status:
                text += f"  {state.status}"
            painter.fillRect(QRectF(x-5, y-17, min(len(text)*8+10, state.client_rect.w-x), 23), QColor("#a0000000"))
            pen("#ffffffff", 1)
            painter.drawText(QPointF(x, y), text)
        painter.end()
