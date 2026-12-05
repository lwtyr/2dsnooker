"""Window tracking and worker-owned capture. All regions are physical screen pixels."""
from dataclasses import dataclass
import logging
import os

import numpy as np

from .models import Rect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    rect: Rect
    foreground: bool


def list_windows():
    import win32gui
    import win32process
    found = []

    def inspect_window(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        if win32process.GetWindowThreadProcessId(hwnd)[1] == os.getpid():
            return
        title = win32gui.GetWindowText(hwnd)
        if not title:
            # QQ's actual table is an untitled owned dialog. Its launcher has
            # the caption but an invalid client area. Match the owner's caption
            # while capturing/tracking the dialog's own physical client area.
            process_id = win32process.GetWindowThreadProcessId(hwnd)[1]
            owner = win32gui.GetWindow(hwnd, 4)  # GW_OWNER
            visited = {hwnd}
            while owner and owner not in visited:
                visited.add(owner)
                if win32process.GetWindowThreadProcessId(owner)[1] != process_id:
                    break
                title = win32gui.GetWindowText(owner)
                if title:
                    break
                owner = win32gui.GetWindow(owner, 4)
            if not title:
                return
        try:
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            x, y = win32gui.ClientToScreen(hwnd, (left, top))
            if right > left and bottom > top:
                found.append(WindowInfo(hwnd, title, Rect(x, y, right-left, bottom-top),
                                        win32gui.GetForegroundWindow() == hwnd))
        except Exception:
            log.debug("Window disappeared during enumeration", exc_info=True)
    def visit(hwnd, unused):
        try:
            inspect_window(hwnd, unused)
        except Exception:
            log.debug("Window owner disappeared during enumeration", exc_info=True)

    win32gui.EnumWindows(visit, None)
    return found


class WindowTracker:
    def __init__(self, config):
        self.config = config["window"]
        self.hwnd = None
        self.status = "No matching game window"
        self.generation = 0
        self._was_missing = False
        self._has_selected = False
        self._was_unfocused = False

    def mark_lost(self):
        """Force the next matching window to start a new lifecycle."""
        if self.hwnd:
            self._was_missing = True

    def poll(self):
        import win32gui
        windows = list_windows()
        title = self.config["title"]
        matches = [w for w in windows if (title.casefold() in w.title.casefold() if title else
                   any(key.casefold() in w.title.casefold() for key in self.config["title_keywords"]))]
        current_exists = bool(self.hwnd and win32gui.IsWindow(self.hwnd))
        current_match = next((w for w in matches if w.hwnd == self.hwnd), None) if current_exists else None

        # A selected minimized table must not jump to its launcher. Do this
        # before foreground replacement; the table may be temporarily absent
        # from EnumWindows while it is being restored.
        if current_exists and current_match is None and win32gui.IsIconic(self.hwnd):
            self._was_missing = True
            self.status = "Target is minimized"
            return None

        focused = [w for w in matches if w.foreground]
        if current_match:
            if self._was_missing:
                if self._has_selected:
                    self.generation += 1
                self._was_missing = False
                self.status = "Ready" if current_match.foreground else "Target is unfocused"
                return current_match
            # QQ can keep a same-title launcher alive while a newly opened
            # table gets a different HWND. The sole foreground candidate is
            # the only safe replacement for a non-minimized cached window.
            if (not win32gui.IsIconic(self.hwnd) and len(focused) == 1 and
                    focused[0].hwnd != self.hwnd):
                self.hwnd = focused[0].hwnd
                self.generation += 1
                self._was_missing = False
                self.status = "Ready"
                return focused[0]
            self.status = "Ready" if current_match.foreground else "Target is unfocused"
            return current_match

        # The previous HWND is gone or no longer a valid match. A later
        # selection starts a new lifecycle even if Windows recycles the same
        # numeric handle.
        self.hwnd = None
        if len(focused) == 1:
            self.hwnd = focused[0].hwnd
            if self._has_selected:
                self.generation += 1
            self._has_selected = True
            self._was_missing = False
            self.status = "Ready"
            return focused[0]
        if len(matches) == 1:
            self.hwnd = matches[0].hwnd
            if self._has_selected:
                self.generation += 1
            self._has_selected = True
            self._was_missing = False
            self.status = "Ready" if matches[0].foreground else "Target is unfocused"
            return matches[0]

        self._was_missing = True
        if not matches:
            self.status = "No matching game window"
            return None
        self.status = "Multiple matching windows"
        return None


class ScreenCapturer:
    def __init__(self, backend="auto"):
        self.requested = backend
        self.backend = "mss"
        self._mss = None
        self._dx = None
        self._display = None
        self._dx_failed = backend == "mss"
        self._none_since = None

    def _initialize_dx(self, rect):
        if self._dx_failed:
            return
        try:
            import win32api
            monitor = win32api.MonitorFromPoint((rect.x, rect.y), 2)
            info = win32api.GetMonitorInfo(monitor)
            left, top, right, bottom = info["Monitor"]
            if not (left <= rect.x and top <= rect.y and rect.right <= right and rect.bottom <= bottom):
                return
            import dxcam
            # Resolve by DesktopCoordinates, rather than assuming monitor enumeration order.
            from dxcam import device_info, output_info
            log.debug("DXGI devices: %s; outputs: %s", device_info(), output_info())
            factory = getattr(dxcam, "__factory")
            selected = None
            for device_index, outputs in enumerate(factory.outputs):
                for output_index, output in enumerate(outputs):
                    desc = output.desc
                    coords = desc.DesktopCoordinates
                    if (coords.left, coords.top, coords.right, coords.bottom) == (left, top, right, bottom):
                        selected = (device_index, output_index)
                        break
            if selected is None:
                raise RuntimeError("Could not match DXGI output to physical display")
            self._dx = dxcam.create(device_idx=selected[0], output_idx=selected[1], output_color="BGR")
            self._display = (left, top, right, bottom)
            self.backend = "dxcam"
        except Exception:
            log.warning("DXGI unavailable; falling back to MSS", exc_info=True)
            self._dx_failed = True

    def grab(self, rect):
        if rect.w <= 0 or rect.h <= 0:
            return None
        if self._dx and not (self._display[0] <= rect.x and self._display[1] <= rect.y and
                             rect.right <= self._display[2] and rect.bottom <= self._display[3]):
            self._release_dx()
        if not self._dx:
            self._initialize_dx(rect)
        if self._dx:
            try:
                left, top, _, _ = self._display
                frame = self._dx.grab(region=(rect.x-left, rect.y-top, rect.right-left, rect.bottom-top))
                if frame is not None:
                    self.backend = "dxcam"
                    return frame
                # Refresh through MSS on unchanged desktop frames; never reuse stale detections.
            except Exception:
                log.warning("DXGI capture failed; using MSS", exc_info=True)
                self._release_dx()
                self._dx_failed = True
        if self._mss is None:
            import mss
            self._mss = mss.mss()
        self.backend = "mss"
        frame = self._mss.grab({"left": rect.x, "top": rect.y, "width": rect.w, "height": rect.h})
        return np.asarray(frame)[:, :, :3].copy()

    def _release_dx(self):
        if self._dx:
            try:
                self._dx.release()
            except Exception:
                log.debug("DXGI release failed", exc_info=True)
        self._dx = None
        self._display = None

    def close(self):
        self._release_dx()
        if self._mss:
            self._mss.close()
            self._mss = None
