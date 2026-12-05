"""Windows DPI setup; call before importing Qt or capture libraries."""
import ctypes
import sys


def initialize_dpi() -> str:
    if sys.platform != "win32":
        return "unsupported"
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "per-monitor-v2"
    except AttributeError:
        pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return "per-monitor"
    except (AttributeError, OSError):
        pass
    # Qt may already have enabled awareness. Verify instead of silently accepting virtualization.
    try:
        user32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        if user32.GetAwarenessFromDpiAwarenessContext(user32.GetThreadDpiAwarenessContext()) == 2:
            return "per-monitor-existing"
    except AttributeError:
        pass
    raise RuntimeError("Per-monitor DPI awareness could not be enabled. Restart in a fresh process.")
