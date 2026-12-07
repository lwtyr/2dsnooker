"""Window enumeration cache: one sweep per interval, focus relabeled per call."""
from __future__ import annotations

from copy import deepcopy
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture
def capture():
    pytest.importorskip("numpy")
    return importlib.import_module("snooker_vision_overlay.capture")


def tracker_for(capture, scan_ms):
    from snooker_vision_overlay.config import DEFAULT_CONFIG
    config = deepcopy(DEFAULT_CONFIG)
    config["window"]["window_scan_interval_ms"] = scan_ms
    return capture.WindowTracker(config)


def gui(foreground=7):
    return SimpleNamespace(IsWindow=Mock(return_value=True),
                           GetForegroundWindow=Mock(return_value=foreground))


def game(capture, foreground=True):
    return capture.WindowInfo(7, "斯诺克 game", capture.Rect(10, 20, 800, 400), foreground)


def test_zero_interval_enumerates_on_every_call(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 0)
    tracker._scan(gui())
    tracker._scan(gui())
    assert lister.call_count == 2


def test_cache_reuses_enumeration_within_interval(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 500)
    for _ in range(5):
        tracker._scan(gui())
    assert lister.call_count == 1


def test_cache_still_relabels_foreground_each_call(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 500)
    first = tracker._scan(gui(foreground=7))[0]
    assert first.foreground is True
    second = tracker._scan(gui(foreground=9))[0]
    assert second.foreground is False
    assert lister.call_count == 1


def test_mark_lost_forces_a_rescan(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 500)
    tracker._scan(gui())
    tracker.mark_lost()
    tracker._scan(gui())
    assert lister.call_count == 2


def test_expired_interval_rescans(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 500)
    tracker._scan(gui())
    tracker._scanned_at -= 10.0          # pretend the interval elapsed
    tracker._scan(gui())
    assert lister.call_count == 2


def test_unreadable_focus_keeps_the_enumerated_flag(capture, monkeypatch):
    lister = Mock(return_value=[game(capture, foreground=True)])
    monkeypatch.setattr(capture, "list_windows", lister)
    tracker = tracker_for(capture, 500)
    blind = SimpleNamespace()            # no GetForegroundWindow surface
    assert tracker._scan(blind)[0].foreground is True


def test_poll_uses_the_cached_listing(capture, monkeypatch):
    lister = Mock(return_value=[game(capture)])
    monkeypatch.setattr(capture, "list_windows", lister)
    monkeypatch.setitem(sys.modules, "win32gui", SimpleNamespace(IsWindow=Mock(return_value=True)))
    tracker = tracker_for(capture, 500)
    assert tracker.poll() is not None
    assert tracker.poll() is not None
    assert lister.call_count == 1