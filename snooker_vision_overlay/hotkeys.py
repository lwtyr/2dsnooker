"""Global hotkeys by polling ``GetAsyncKeyState`` on a dedicated thread.

Why not a hook: a ``WH_KEYBOARD_LL`` hook (what ``pynput`` installs for
``GlobalHotKeys``) is system-wide, cross-process and resident for the whole
session. Any other process can observe that its own input path is being
filtered by a callback living in an unsigned ``python.exe`` module, which is
indistinguishable from a keylogger. This module never installs a hook and
never synthesises input: keys are sampled on an edge basis, so the only
observable behaviour is ordinary key-state queries.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading

log = logging.getLogger(__name__)

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_Q = 0x51
VK_F8, VK_F9, VK_F10, VK_F11 = 0x77, 0x78, 0x79, 0x7A

PM_NOREMOVE = 0x0000

_SIMPLE = ((VK_F8, "toggle"), (VK_F9, "reset"), (VK_F10, "mode"), (VK_F11, "debug"))
_QUIT = (VK_CONTROL, VK_SHIFT, VK_Q)


class _MSG(ctypes.Structure):
    _fields_ = [("hwnd", ctypes.c_void_p), ("message", ctypes.c_uint),
                ("wParam", ctypes.c_size_t), ("lParam", ctypes.c_ssize_t),
                ("time", ctypes.c_uint), ("pt_x", ctypes.c_long),
                ("pt_y", ctypes.c_long), ("lPrivate", ctypes.c_uint)]


class HotkeyPoller:
    """Edge-triggered hotkeys without hooks or input synthesis."""

    def __init__(self, emit, poll_interval=0.03):
        self._emit = emit
        self._interval = max(0.005, float(poll_interval))
        self._stop = threading.Event()
        self._thread = None
        self._user32 = None
        self.available = False

    def start(self):
        if sys.platform != "win32":
            log.info("Global hotkeys unavailable off Windows; use the tray menu")
            return
        try:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            self._user32.GetAsyncKeyState.restype = ctypes.c_short
            self._user32.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), ctypes.c_void_p,
                                                 ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
            self._user32.PeekMessageW.restype = ctypes.c_int
        except OSError:
            log.warning("user32 unavailable; hotkeys fall back to the tray menu", exc_info=True)
            return
        self._thread = threading.Thread(target=self._run, name="hotkey-poll", daemon=True)
        self._thread.start()
        self.available = True

    def _run(self):
        # GetAsyncKeyState only reports reliably for a thread that owns a message
        # queue. PeekMessage with PM_NOREMOVE creates one without pumping it.
        message = _MSG()
        self._user32.PeekMessageW(ctypes.byref(message), None, 0, 0, PM_NOREMOVE)
        previous = {}
        while not self._stop.is_set():
            for vk, command in _SIMPLE:
                self._edge(vk, command, previous)
            self._combo(previous)
            self._stop.wait(self._interval)

    def _down(self, vk):
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def _combo(self, previous):
        active = all(self._down(vk) for vk in _QUIT)
        if active and not previous.get("quit"):
            self._safe_emit("quit")
        previous["quit"] = active

    def _edge(self, vk, command, previous):
        down = self._down(vk)
        if down and not previous.get(vk):
            self._safe_emit(command)
        previous[vk] = down

    def _safe_emit(self, command):
        try:
            self._emit(command)
        except Exception:
            log.exception("Hotkey dispatch failed for %s", command)

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)