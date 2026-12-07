"""Window tracking and worker-owned capture. All regions are physical screen pixels."""
from dataclasses import dataclass, replace
import logging
import os
import sys
import time

import numpy as np

from .models import Rect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    rect: Rect
    foreground: bool
    inherited_title: bool = False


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
        inherited_title = not title
        if inherited_title:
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
                                        win32gui.GetForegroundWindow() == hwnd, inherited_title))
        except Exception:
            log.debug("Window disappeared during enumeration", exc_info=True)
    def visit(hwnd, unused):
        try:
            inspect_window(hwnd, unused)
        except Exception:
            log.debug("Window owner disappeared during enumeration", exc_info=True)

    win32gui.EnumWindows(visit, None)
    return found


def _is_window(gui, hwnd):
    probe = getattr(gui, "IsWindow", None)
    return True if probe is None else bool(probe(hwnd))


def _foreground(gui):
    getter = getattr(gui, "GetForegroundWindow", None)
    return getter() if getter is not None else None


def _relabel(info, foreground):
    """Copy a window record with a freshly observed foreground flag.

    ``foreground is None`` means the caller could not observe focus, so the
    record keeps the value captured during enumeration.
    """
    if foreground is None:
        return info
    is_foreground = getattr(info, "hwnd", None) == foreground
    if isinstance(info, WindowInfo):
        return replace(info, foreground=is_foreground)
    try:
        info.foreground = is_foreground
    except AttributeError:  # pragma: no cover - immutable foreign record
        pass
    return info


class WindowTracker:
    def __init__(self, config):
        self.config = config["window"]
        self.hwnd = None
        self.status = "No matching game window"
        self.generation = 0
        self._was_missing = False
        self._has_selected = False
        # Re-enumerating every frame puts a full EnumWindows sweep on the
        # 45 Hz path; the cache keeps that sweep off the steady-state loop.
        # 0 disables the cache (used by the unit tests).
        self._scan_interval = max(0.0, float(self.config.get("window_scan_interval_ms", 0))) / 1000.0
        self._scanned = None
        self._scanned_at = 0.0

    def reset(self):
        self.mark_lost()
        self.hwnd = None
        self.status = "No matching game window"

    def mark_lost(self):
        """Force the next matching window to start a new lifecycle."""
        if self.hwnd:
            self._was_missing = True
        self._scanned = None

    def _scan(self, gui):
        """Cached enumeration with a per-call foreground relabel.

        Liveness of the selected handle stays in ``poll`` so the per-frame cost
        is one focus query plus one cache lookup instead of a full sweep.
        """
        now = time.monotonic()
        expired = (self._scanned is None or self._scan_interval <= 0
                   or now - self._scanned_at >= self._scan_interval)
        if expired:
            self._scanned = list_windows()
            self._scanned_at = now
        foreground = _foreground(gui)
        return [_relabel(info, foreground) for info in self._scanned]

    def poll(self):
        import win32gui
        windows = self._scan(win32gui)
        title = self.config["title"]
        matches = [w for w in windows if (title.casefold() in w.title.casefold() if title else
                   any(key.casefold() in w.title.casefold() for key in self.config["title_keywords"]))]
        current_exists = bool(self.hwnd and win32gui.IsWindow(self.hwnd))
        current_match = next((w for w in matches if w.hwnd == self.hwnd), None) if current_exists else None

        focused = [w for w in matches if w.foreground]
        # Keep a minimized table selected unless a new foreground dialog
        # inherits the game's title. A titled lobby alone cannot take over.
        owned_replacement = len(focused) == 1 and focused[0].inherited_title
        if (current_exists and current_match is None and not owned_replacement
                and win32gui.IsIconic(self.hwnd)):
            self._was_missing = True
            self.status = "Target is minimized"
            return None
        if current_match:
            # A reopened table can share the launcher's title. Rebind to the
            # foreground table even if the previous frame marked the launcher lost.
            replacement = len(focused) == 1 and focused[0].hwnd != self.hwnd
            if replacement or self._was_missing:
                self.generation += 1
                self._was_missing = False
            selected = focused[0] if replacement else current_match
            self.hwnd = selected.hwnd
            self.status = "Ready" if selected.foreground else "Target is unfocused"
            return selected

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


class _GdiCapture:
    """Screen capture via GDI BitBlt without CAPTUREBLT.

    SRCCOPY alone does not composite layered windows, so the overlay never
    lands in our own frames. That removes the need for
    WDA_EXCLUDEFROMCAPTURE, which is a readable flag on a top-level window and
    therefore an advantage only if nothing else already keeps us out.
    """

    SRCCOPY = 0x00CC0020

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self._ctypes = ctypes
        self._wintypes = wintypes
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        g32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._u32, self._g32 = u32, g32

        u32.GetDC.argtypes = [wintypes.HWND]
        u32.GetDC.restype = wintypes.HDC
        u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        u32.ReleaseDC.restype = ctypes.c_int
        g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        g32.CreateCompatibleDC.restype = wintypes.HDC
        g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
        g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
        g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        g32.SelectObject.restype = wintypes.HGDIOBJ
        g32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int,
                               wintypes.DWORD]
        g32.BitBlt.restype = wintypes.BOOL
        g32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                                  wintypes.UINT, ctypes.c_void_p,
                                  ctypes.c_void_p, wintypes.UINT]
        g32.GetDIBits.restype = ctypes.c_int
        g32.DeleteDC.argtypes = [wintypes.HDC]
        g32.DeleteDC.restype = ctypes.c_int
        g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        g32.DeleteObject.restype = ctypes.c_int

        self._state = None      # (mem_dc, bitmap, w, h, buffer, bmi)

        class _BMIH(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long),
                        ("biHeight", ctypes.c_long), ("biPlanes", wintypes.WORD),
                        ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                        ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD),
                        ("biClrImportant", wintypes.DWORD)]
        self._bmi_type = _BMIH

    def _ensure(self, hdc, width, height):
        ctypes = self._ctypes
        state = self._state
        if state is not None and state[2] == width and state[3] == height:
            return state
        self._release_state()
        mem_dc = self._g32.CreateCompatibleDC(hdc)
        bitmap = self._g32.CreateCompatibleBitmap(hdc, width, height)
        if not mem_dc or not bitmap:
            if mem_dc:
                self._g32.DeleteDC(mem_dc)
            if bitmap:
                self._g32.DeleteObject(bitmap)
            raise OSError("CreateCompatibleDC/CreateCompatibleBitmap failed")
        buffer = ctypes.create_string_buffer(width * height * 4)
        bmi = self._bmi_type()
        bmi.biSize = ctypes.sizeof(self._bmi_type)
        bmi.biWidth = width
        bmi.biHeight = -height        # negative: top-down rows, no flip
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0         # BI_RGB
        self._state = (mem_dc, bitmap, width, height, buffer, bmi)
        return self._state

    def _release_state(self):
        state, self._state = self._state, None
        if state is None:
            return
        mem_dc, bitmap = state[0], state[1]
        if mem_dc:
            self._g32.DeleteDC(mem_dc)
        if bitmap:
            self._g32.DeleteObject(bitmap)

    def grab(self, rect):
        hdc = self._u32.GetDC(None)
        if not hdc:
            raise OSError("GetDC(None) failed")
        try:
            mem_dc, bitmap, width, height, buffer, bmi = self._ensure(hdc, rect.w, rect.h)
            previous = self._g32.SelectObject(mem_dc, bitmap)
            try:
                if not self._g32.BitBlt(mem_dc, 0, 0, width, height, hdc,
                                        rect.x, rect.y, self.SRCCOPY):
                    raise OSError("BitBlt failed")
            finally:
                self._g32.SelectObject(mem_dc, previous)
            if self._g32.GetDIBits(mem_dc, bitmap, 0, height, buffer,
                                   self._ctypes.byref(bmi), 0) <= 0:
                raise OSError("GetDIBits failed")
        finally:
            self._u32.ReleaseDC(None, hdc)
        bgra = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
        return np.ascontiguousarray(bgra[:, :, :3])

    def close(self):
        self._release_state()


class ScreenCapturer:
    def __init__(self, backend="auto"):
        self.requested = backend
        self.backend = "mss"
        self._mss = None
        self._dx = None
        self._display = None
        self._dx_failed = backend == "mss"
        self._none_since = None
        self._gdi = None
        # GDI is opt-in: "auto" keeps its documented DXGI-then-MSS order.
        self._gdi_failed = backend != "gdi" or sys.platform != "win32"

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

    def _initialize_gdi(self):
        try:
            self._gdi = _GdiCapture()
        except Exception:
            log.warning("GDI capture unavailable; falling back to MSS", exc_info=True)
            self._gdi = None
            self._gdi_failed = True

    def grab(self, rect):
        if rect.w <= 0 or rect.h <= 0:
            return None
        if self._gdi is None and not self._gdi_failed:
            self._initialize_gdi()
        if self._gdi is not None:
            try:
                frame = self._gdi.grab(rect)
                self.backend = "gdi"
                return frame
            except Exception:
                log.warning("GDI capture failed; falling back to MSS", exc_info=True)
                self._gdi.close()
                self._gdi = None
                self._gdi_failed = True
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
        if self._gdi is not None:
            self._gdi.close()
            self._gdi = None
        if self._mss:
            self._mss.close()
            self._mss = None
