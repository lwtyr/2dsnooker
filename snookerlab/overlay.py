"""悬浮层：Windows 分层窗口（UpdateLayeredWindow）+ 全局热键轮询。

要点
----
* 窗口是 ``WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE``
  的弹出窗，覆盖在游戏上方；开启穿透后鼠标事件全部落回游戏（``WS_EX_TRANSPARENT``）。
* 每帧把 PIL RGBA 预乘 alpha 后写入 DIB，再 ``UpdateLayeredWindow`` —— 这是分层窗口
  唯一正确且不闪烁的更新方式。
* 热键用 ``GetAsyncKeyState`` 的"按下沿"（0x0001）轮询，避免注册热键抢占游戏按键。
* 非 Windows 平台提供 NullOverlay（只记录状态），保证同一套代码能在 CI/无头环境跑。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

IS_WINDOWS = os.name == "nt"

# 虚拟键码
VK = {
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34, "5": 0x35, "6": 0x36,
    "g": 0x47, "r": 0x52, "x": 0x58, "t": 0x54, "c": 0x43, "q": 0x51, "w": 0x57,
    "v": 0x56, "p": 0x50, "f8": 0x77, "f9": 0x78, "esc": 0x1B,
}

HOTKEY_HELP = (
    "1-6 选袋口 · 0 自动 · G 点选目标球 · Q 本杆打彩球 · W 强制红球 · "
    "P 库边解围 · V 鬼球开关 · R 重识别 · X 穿透开关 · T 隐藏 · F8 记进球 · F9 记丢球 · Esc 退出"
)


class NullOverlay:
    """无窗口实现（WSL/CI）：记录状态，供无头运行。"""

    def __init__(self, *args, **kwargs) -> None:
        self.click_through = True
        self.visible = True
        self._events: list[str] = []

    def render(self, rgba: np.ndarray) -> None:
        return None

    def poll_events(self) -> list[str]:
        out = self._events
        self._events = []
        return out

    def push_event(self, ev: str) -> None:
        self._events.append(ev)

    def cursor_pos(self) -> tuple[int, int] | None:
        return None

    def destroy(self) -> None:
        return None


if IS_WINDOWS:  # pragma: no cover - 只在 Windows 上编译
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    WS_POPUP = 0x80000000
    GWL_EXSTYLE = -20
    ULW_ALPHA = 0x00000002
    AC_SRC_OVER = 0x00
    AC_SRC_ALPHA = 0x01
    HWND_TOPMOST = -1
    SWP_NOMOVE = 0x0002
    SWP_NOSIZE = 0x0001
    SWP_NOACTIVATE = 0x0010
    SW_HIDE = 0
    SW_SHOWNOACTIVATE = 4

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_byte),
            ("BlendFlags", ctypes.c_byte),
            ("SourceConstantAlpha", ctypes.c_byte),
            ("AlphaFormat", ctypes.c_byte),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    class LayeredOverlay:
        """分层窗口悬浮层。"""

        def __init__(
            self,
            x: int,
            y: int,
            w: int,
            h: int,
            *,
            click_through: bool = True,
        ) -> None:
            self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
            self.click_through = click_through
            self.visible = True
            ex_style = (
                WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_POPUP
            )
            if click_through:
                ex_style |= WS_EX_TRANSPARENT
            self._cls_name = "SnookerLabOverlay"
            self._register_class()
            self.hwnd = user32.CreateWindowExW(
                ex_style, self._cls_name, "snookerlab", WS_POPUP,
                self.x, self.y, self.w, self.h, None, None, None, None,
            )
            if not self.hwnd:
                raise RuntimeError("创建悬浮层窗口失败")
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, self.x, self.y, self.w, self.h,
                                SWP_NOACTIVATE)
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            self._screen_dc = user32.GetDC(0)
            self._mem_dc = gdi32.CreateCompatibleDC(self._screen_dc)
            self._bmp = None
            self._old = None
            self._ptr = None
            self._size = (self.w, self.h)

        # ------------------------------------------------------------ #
        def _register_class(self) -> None:
            wc = wintypes.WNDCLASSW()
            wc.lpfnWndProc = user32.DefWindowProcW
            wc.hInstance = None
            wc.lpszClassName = self._cls_name
            wc.hCursor = None
            wc.hbrBackground = None
            user32.RegisterClassW(ctypes.byref(wc))

        def _ensure(self, w: int, h: int) -> None:
            if self._size == (w, h) and self._bmp:
                return
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            ptr = ctypes.c_void_p()
            if self._bmp:
                gdi32.SelectObject(self._mem_dc, self._old)
                gdi32.DeleteObject(self._bmp)
            self._bmp = gdi32.CreateDIBSection(
                self._screen_dc, ctypes.byref(bmi), 0, ctypes.byref(ptr), None, 0
            )
            self._old = gdi32.SelectObject(self._mem_dc, self._bmp)
            self._ptr = ptr
            self._size = (w, h)

        def move(self, x: int, y: int, w: int, h: int) -> None:
            self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, self.x, self.y, self.w, self.h,
                                SWP_NOACTIVATE)

        def render(self, rgba: np.ndarray) -> None:
            """rgba: HxWx4 uint8（非预乘）。"""
            h, w = rgba.shape[:2]
            self._ensure(w, h)
            # 预乘 alpha
            arr = rgba.astype(np.uint16)
            alpha = arr[..., 3:4]
            prem = (arr[:, :, :3] * alpha // 255).astype(np.uint8)
            bgra = np.dstack([prem[:, :, 2], prem[:, :, 1], prem[:, :, 0], rgba[..., 3]]).copy()
            buf = ctypes.cast(self._ptr, ctypes.POINTER(ctypes.c_ubyte * (w * h * 4)))
            ctypes.memmove(buf, bgra.ctypes.data, w * h * 4)
            blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
            pos = wintypes.POINT(self.x, self.y)
            size = wintypes.SIZE(self.w, self.h)
            src = wintypes.POINT(0, 0)
            user32.UpdateLayeredWindow(
                self.hwnd, self._screen_dc, ctypes.byref(pos), ctypes.byref(size),
                self._mem_dc, ctypes.byref(src), 0, ctypes.byref(blend), ULW_ALPHA,
            )

        # ------------------------------------------------------------ #
        def set_click_through(self, on: bool) -> None:
            self.click_through = on
            ex = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
            ex = (ex | WS_EX_TRANSPARENT) if on else (ex & ~WS_EX_TRANSPARENT)
            user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE, ex)
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

        def set_visible(self, on: bool) -> None:
            self.visible = on
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE if on else SW_HIDE)

        def poll_events(self) -> list[str]:
            out: list[str] = []
            for name, vk in VK.items():
                if user32.GetAsyncKeyState(vk) & 0x0001:
                    out.append(name)
            return out

        def cursor_pos(self) -> tuple[int, int]:
            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            return (int(pt.x), int(pt.y))

        def destroy(self) -> None:
            try:
                if self._bmp:
                    gdi32.SelectObject(self._mem_dc, self._old)
                    gdi32.DeleteObject(self._bmp)
                gdi32.DeleteDC(self._mem_dc)
                user32.ReleaseDC(0, self._screen_dc)
                user32.DestroyWindow(self.hwnd)
            except Exception:
                pass


def create_overlay(
    x: int, y: int, w: int, h: int, *, click_through: bool = True
) -> "LayeredOverlay | NullOverlay":
    if IS_WINDOWS:
        return LayeredOverlay(x, y, w, h, click_through=click_through)
    return NullOverlay()


def save_layer_preview(rgba: np.ndarray, path: str) -> None:
    """把图层存成 PNG（无头环境的替代可视化）。"""
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(path, bgra)
