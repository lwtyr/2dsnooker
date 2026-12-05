"""Owned-window discovery using mocked Windows APIs; no desktop access."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from snooker_vision_overlay.models import Rect


QQ_TITLE = "QQGame-桌Q(2D桌球)角色版"
GAME_PID = 200


def window(*, title="", owner=0, pid=GAME_PID,
           client=(0, 0, 1024, 738), origin=(0, 0)):
    return SimpleNamespace(title=title, owner=owner, pid=pid,
                           client=client, origin=origin)


@pytest.fixture
def mock_windows(monkeypatch):
    pytest.importorskip("numpy")
    capture = importlib.import_module("snooker_vision_overlay.capture")
    monkeypatch.setattr(capture.os, "getpid", Mock(return_value=999))

    def install(windows, *, foreground=0, enumerated=None):
        owner_reads = []

        def get_owner(hwnd, relation):
            assert relation == 4  # GW_OWNER, not parent/adjacent-window traversal.
            owner_reads.append(hwnd)
            # Fail a cycle regression promptly instead of hanging the test run.
            assert len(owner_reads) <= len(windows) + 1, "Owner traversal did not terminate"
            return windows[hwnd].owner

        def client_to_screen(hwnd, point):
            x, y = windows[hwnd].origin
            return x + point[0], y + point[1]

        def enumerate_windows(callback, context):
            for hwnd in windows if enumerated is None else enumerated:
                callback(hwnd, context)

        gui = SimpleNamespace(
            EnumWindows=Mock(side_effect=enumerate_windows),
            IsWindowVisible=Mock(return_value=True),
            IsIconic=Mock(return_value=False),
            GetWindowText=Mock(side_effect=lambda hwnd: windows[hwnd].title),
            GetWindow=Mock(side_effect=get_owner),
            GetClientRect=Mock(side_effect=lambda hwnd: windows[hwnd].client),
            ClientToScreen=Mock(side_effect=client_to_screen),
            GetForegroundWindow=Mock(return_value=foreground),
        )
        process = SimpleNamespace(
            GetWindowThreadProcessId=Mock(side_effect=lambda hwnd: (1, windows[hwnd].pid)),
        )
        monkeypatch.setitem(sys.modules, "win32gui", gui)
        monkeypatch.setitem(sys.modules, "win32process", process)
        return SimpleNamespace(capture=capture, gui=gui, process=process)

    return install


@pytest.mark.parametrize("through_untitled_owner", [False, True], ids=["direct-owner", "owner-chain"])
@pytest.mark.parametrize("foreground", [10, 30, 99], ids=["table-focused", "owner-focused", "other-focused"])
def test_same_process_caption_preserves_table_identity_geometry_and_focus(
        mock_windows, through_untitled_owner, foreground):
    windows = {
        10: window(owner=20 if through_untitled_owner else 30,
                   client=(3, 5, 1027, 743), origin=(-1200, 80)),
        30: window(title=QQ_TITLE, client=(0, 0, 1024, -3), origin=(500, 600)),
    }
    if through_untitled_owner:
        windows[20] = window(owner=30)
    api = mock_windows(windows, foreground=foreground, enumerated=[30, 10])

    assert api.capture.list_windows() == [
        api.capture.WindowInfo(10, QQ_TITLE, Rect(-1197, 85, 1024, 738), foreground == 10,
                               inherited_title=True),
    ]
    assert call(10, 4) in api.gui.GetWindow.call_args_list
    if through_untitled_owner:
        assert call(20, 4) in api.gui.GetWindow.call_args_list
    api.gui.ClientToScreen.assert_any_call(10, (3, 5))


@pytest.mark.parametrize("self_owned", [False, True], ids=["two-window-cycle", "self-cycle"])
def test_untitled_owner_cycle_terminates_without_a_candidate(mock_windows, self_owned):
    windows = {10: window(owner=10 if self_owned else 20)}
    if not self_owned:
        windows[20] = window(owner=10)
    api = mock_windows(windows, enumerated=[10])

    assert api.capture.list_windows() == []
    assert api.gui.GetWindow.call_args_list == ([call(10, 4)] if self_owned else [call(10, 4), call(20, 4)])
    api.gui.GetClientRect.assert_not_called()


@pytest.mark.parametrize("foreign_owner_titled", [False, True], ids=["foreign-intermediate", "foreign-caption"])
def test_caption_cannot_cross_a_process_boundary(mock_windows, foreign_owner_titled):
    api = mock_windows({
        10: window(owner=20),
        20: window(title=QQ_TITLE if foreign_owner_titled else "", owner=30, pid=300),
        30: window(title=QQ_TITLE),
    }, enumerated=[10])

    assert api.capture.list_windows() == []
    api.process.GetWindowThreadProcessId.assert_any_call(20)
    api.gui.GetWindowText.assert_called_once_with(10)
    api.gui.GetWindow.assert_called_once_with(10, 4)
    api.gui.GetClientRect.assert_not_called()


def test_titled_launcher_with_negative_client_height_is_excluded(mock_windows):
    api = mock_windows({30: window(title=QQ_TITLE, client=(0, 0, 1024, -3))}, foreground=30)

    assert api.capture.list_windows() == []
    api.gui.GetClientRect.assert_called_once_with(30)
    api.gui.GetWindow.assert_not_called()


def test_untitled_window_without_owner_is_excluded(mock_windows):
    api = mock_windows({10: window()}, foreground=10)

    assert api.capture.list_windows() == []
    api.gui.GetWindow.assert_called_once_with(10, 4)
    api.gui.GetClientRect.assert_not_called()
