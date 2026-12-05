"""帧来源：屏幕捕获（Windows GDI / PIL）与图片、合成场景。

Windows 路径用 ctypes 直接调 GDI：``CreateDIBSection`` + ``BitBlt(SRCCOPY)``，
比 ``GetDIBits`` 少一次整屏拷贝；DC/位图按区域大小缓存，尺寸不变就不重建。
其它平台（如 WSL/Linux）只提供文件与合成来源，方便离线回归。
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Callable

import cv2
import numpy as np

from .params import Params

IS_WINDOWS = os.name == "nt"


class FrameSource(ABC):
    """帧源接口。"""

    name = "source"

    def __init__(self, region: tuple[int, int, int, int] | None = None) -> None:
        self.region = region

    @abstractmethod
    def grab(self) -> np.ndarray | None:
        ...

    def close(self) -> None:
        return None

    @property
    def size(self) -> tuple[int, int] | None:
        return None


# --------------------------------------------------------------------------- #
# 图片文件
# --------------------------------------------------------------------------- #
class ImageFileSource(FrameSource):
    """把张图片当"视频源"反复返回（离线调试用）。"""

    name = "file"

    def __init__(self, path: str, region: tuple[int, int, int, int] | None = None) -> None:
        super().__init__(region)
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"读不到图片: {path}")
        if region is not None:
            x, y, w, h = region
            img = img[y:y + h, x:x + w]
        self._img = img

    def grab(self) -> np.ndarray | None:
        return self._img.copy()

    @property
    def size(self) -> tuple[int, int]:
        h, w = self._img.shape[:2]
        return (w, h)


class VideoSource(FrameSource):
    """视频/摄像头（可选依赖 cv2.VideoCapture），用于离线回放。"""

    name = "video"

    def __init__(self, path: str | int, region=None) -> None:
        super().__init__(region)
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"打不开视频源: {path}")
        self._loop = isinstance(path, str)
        self._last: np.ndarray | None = None

    def grab(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                return self._last
        if self.region is not None:
            x, y, w, h = self.region
            frame = frame[y:y + h, x:x + w]
        self._last = frame
        return frame

    def close(self) -> None:
        self._cap.release()


# --------------------------------------------------------------------------- #
# Windows GDI 屏幕捕获
# --------------------------------------------------------------------------- #
if IS_WINDOWS:  # pragma: no cover - 只在 Windows 上编译
    import ctypes
    from ctypes import wintypes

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

    class GdiScreenSource(FrameSource):
        """整屏/指定矩形捕获（BitBlt SRCCOPY，不带分层窗口）。"""

        name = "gdi"
        SRCCOPY = 0x00CC0020
        DIB_RGB_COLORS = 0

        def __init__(self, region: tuple[int, int, int, int] | None = None) -> None:
            super().__init__(region)
            self.user32 = ctypes.windll.user32
            self.gdi32 = ctypes.windll.gdi32
            self.screen_dc = self.user32.GetDC(0)
            self.mem_dc = self.gdi32.CreateCompatibleDC(self.screen_dc)
            self._bmp = None
            self._old = None
            self._ptr = None
            self._shape: tuple[int, int] | None = None
            self._argtypes()

        def _argtypes(self) -> None:
            self.gdi32.CreateDIBSection.restype = wintypes.HBITMAP
            self.gdi32.SelectObject.restype = wintypes.HGDIOBJ

        def _region(self) -> tuple[int, int, int, int]:
            if self.region is not None:
                return self.region
            w = self.user32.GetSystemMetrics(0)
            h = self.user32.GetSystemMetrics(1)
            return (0, 0, int(w), int(h))

        def _ensure(self, w: int, h: int) -> None:
            if self._shape == (w, h):
                return
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # 负数 = 自上而下
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0
            ptr = ctypes.c_void_p()
            if self._bmp:
                self.gdi32.SelectObject(self.mem_dc, self._old)
                self.gdi32.DeleteObject(self._bmp)
            self._bmp = self.gdi32.CreateDIBSection(
                self.screen_dc, ctypes.byref(bmi), self.DIB_RGB_COLORS, ctypes.byref(ptr), None, 0
            )
            if not self._bmp:
                raise RuntimeError("CreateDIBSection 失败")
            self._old = self.gdi32.SelectObject(self.mem_dc, self._bmp)
            self._ptr = ptr
            self._shape = (w, h)

        def grab(self) -> np.ndarray | None:
            x, y, w, h = self._region()
            if w <= 0 or h <= 0:
                return None
            self._ensure(w, h)
            if not self.gdi32.BitBlt(self.mem_dc, 0, 0, w, h, self.screen_dc, x, y, self.SRCCOPY):
                return None
            buf = ctypes.cast(self._ptr, ctypes.POINTER(ctypes.c_ubyte * (w * h * 4)))
            arr = np.frombuffer(buf.contents, dtype=np.uint8).reshape(h, w, 4)
            return arr[:, :, :3].copy()  # BGRA → BGR

        @property
        def size(self) -> tuple[int, int]:
            _x, _y, w, h = self._region()
            return (w, h)

        def close(self) -> None:
            try:
                if self._bmp:
                    self.gdi32.SelectObject(self.mem_dc, self._old)
                    self.gdi32.DeleteObject(self._bmp)
                self.gdi32.DeleteDC(self.mem_dc)
                self.user32.ReleaseDC(0, self.screen_dc)
            except Exception:
                pass

    def find_window_rect(title_substr: str) -> tuple[int, int, int, int] | None:
        """按标题子串找窗口矩形（用于自动对准游戏窗口）。"""
        result: list[tuple[int, int, int, int]] = []
        user32 = ctypes.windll.user32

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd, _lparam):
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_substr.lower() in buf.value.lower():
                rect = wintypes.RECT()
                user32.GetClientRect(hwnd, ctypes.byref(rect))
                pt = wintypes.POINT(0, 0)
                user32.ClientToScreen(hwnd, ctypes.byref(pt))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 100 and h > 100:
                    result.append((pt.x, pt.y, w, h))
            return True

        user32.EnumWindows(_cb, 0)
        return result[0] if result else None
else:  # pragma: no cover
    GdiScreenSource = None  # type: ignore[assignment]

    def find_window_rect(title_substr: str):  # type: ignore[misc]
        return None


class PilGrabSource(FrameSource):
    """PIL.ImageGrab 兜底（Windows/macOS）。"""

    name = "pil"

    def grab(self) -> np.ndarray | None:
        try:
            from PIL import ImageGrab
        except Exception:
            return None
        try:
            img = ImageGrab.grab(bbox=self.region, all_screens=True) if self.region else ImageGrab.grab(all_screens=True)
        except TypeError:
            img = ImageGrab.grab(bbox=self.region)
        except Exception:
            return None
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# 合成来源
# --------------------------------------------------------------------------- #
class SynthSource(FrameSource):
    """合成场景生成器：``--demo`` 用，可在无 GUI 环境验证整条管线。"""

    name = "synth"

    def __init__(
        self,
        params: Params,
        factory: Callable[[Params, int], "object"] | None = None,
    ) -> None:
        super().__init__(None)
        self.params = params
        self.frame_index = 0
        self._factory = factory

    def grab(self) -> np.ndarray:
        from .synth import build_scene

        self.frame_index += 1
        scene = build_scene(self.params, seed=self.frame_index)
        return scene.image

    @property
    def size(self) -> tuple[int, int]:
        return (1600, 900)


# --------------------------------------------------------------------------- #
def open_source(
    kind: str,
    params: Params,
    *,
    path: str | None = None,
    region: tuple[int, int, int, int] | None = None,
) -> FrameSource:
    """按类型打开帧源；``auto`` 优先 GDI，其次 PIL，最后报错。"""
    if kind in ("auto", "screen"):
        if IS_WINDOWS and GdiScreenSource is not None:
            return GdiScreenSource(region)
        src = PilGrabSource(region)
        if not IS_WINDOWS:
            raise RuntimeError("当前平台没有屏幕捕获能力，请用 --frame 指定图片或 --demo 用合成场景")
        return src
    if kind == "file":
        if not path:
            raise ValueError("file 来源需要 --frame PATH")
        return ImageFileSource(path, region)
    if kind == "video":
        if not path:
            raise ValueError("video 来源需要路径")
        return VideoSource(path, region)
    if kind == "synth":
        return SynthSource(params)
    raise ValueError(f"未知来源: {kind}")
