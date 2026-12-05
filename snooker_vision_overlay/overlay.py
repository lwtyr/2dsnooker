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
        self.capture_excluded = False
        self.debug = self.config["show_debug_info"]
        self.setWindowTitle("Snooker Vision Overlay")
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
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.SetWindowDisplayAffinity.restype = ctypes.c_bool
        user32.GetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        user32.GetWindowDisplayAffinity.restype = ctypes.c_bool
        affinity = ctypes.c_uint()
        success = user32.SetWindowDisplayAffinity(hwnd, 0x11)
        verified = user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity))
        self.capture_excluded = bool(success and verified and affinity.value == 0x11)
        if not self.capture_excluded:
            log.error("Windows capture exclusion unavailable; live overlay disabled to prevent visual feedback")

    def present(self, state, enabled=True, *, allow_unexcluded=False):
        self.state = state
        valid = (enabled and state and state.active and state.client_rect and
                 time.perf_counter() - state.captured_at <= self.max_age and
                 (self.capture_excluded or allow_unexcluded))
        if not valid:
            self.hide()
            return
        import win32con
        import win32gui
        rect = state.client_rect
        # Native SetWindowPos consumes physical pixels, including negative monitor origins.
        # Let Qt create/show its geometry before applying native physical bounds.
        # Calling show() afterwards can restore Qt's initial 640x480 logical size.
        self.show()
        win32gui.SetWindowPos(int(self.winId()), win32con.HWND_TOPMOST,
                              rect.x, rect.y, rect.w, rect.h,
                              win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)
        self.update()

    def paintEvent(self, event):
        state = self.state
        if not state or not state.active or time.perf_counter() - state.captured_at > self.max_age:
            return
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
