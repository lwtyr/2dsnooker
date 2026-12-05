"""Regression for status messages when no trajectory can be displayed."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from snooker_vision_overlay.config import load_config
from snooker_vision_overlay.models import FrameState
from snooker_vision_overlay.status import StatusWindow


def test_status_explains_missing_target_and_hidden_overlay():
    app = QApplication.instance() or QApplication([])
    window = StatusWindow(load_config())
    window.update_state(FrameState(status="Target missing: Target is minimized"))
    assert "最小化" in window.status.text()
    window.update_state(FrameState(status="No cue ball detected"))
    assert "白球" in window.status.text()
    window.update_state(FrameState(status="Ready"), enabled=False)
    assert "F8" in window.status.text()
    window.update_state(FrameState(status="Ready"), capture_excluded=False)
    assert "截图排除失败" in window.status.text()
    window.close()
    app.processEvents()
