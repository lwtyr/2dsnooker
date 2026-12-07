"""Hotkey polling: edge detection with no hook and no synthetic input."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class FakeUser32:
    """Stands in for the GetAsyncKeyState surface the poller uses."""

    def __init__(self, pressed=None):
        self.pressed = dict(pressed or {})

    def GetAsyncKeyState(self, vk):
        return 0x8000 if self.pressed.get(vk) else 0


@pytest.fixture
def hotkeys_module():
    return importlib.import_module("snooker_vision_overlay.hotkeys")


def build(module, pressed):
    emitted = []
    poller = module.HotkeyPoller(emitted.append)
    poller._user32 = FakeUser32(pressed)
    return poller, emitted


def test_key_press_emits_once_and_holding_does_not_repeat(hotkeys_module):
    poller, emitted = build(hotkeys_module, {hotkeys_module.VK_F8: True})
    previous = {}
    for _ in range(5):
        poller._edge(hotkeys_module.VK_F8, "toggle", previous)
    assert emitted == ["toggle"]


def test_release_then_press_emits_again(hotkeys_module):
    poller, emitted = build(hotkeys_module, {hotkeys_module.VK_F9: True})
    pressed = poller._user32.pressed
    previous = {}
    poller._edge(hotkeys_module.VK_F9, "reset", previous)
    pressed[hotkeys_module.VK_F9] = False
    poller._edge(hotkeys_module.VK_F9, "reset", previous)
    pressed[hotkeys_module.VK_F9] = True
    poller._edge(hotkeys_module.VK_F9, "reset", previous)
    assert emitted == ["reset", "reset"]


def test_combo_requires_all_modifiers_and_fires_on_edge_only(hotkeys_module):
    poller, emitted = build(hotkeys_module,
                            {hotkeys_module.VK_CONTROL: True, hotkeys_module.VK_SHIFT: True})
    pressed = poller._user32.pressed
    previous = {}
    poller._combo(previous)                 # Ctrl+Shift without Q: no quit
    assert emitted == []
    pressed[hotkeys_module.VK_Q] = True
    poller._combo(previous)                 # edge: quit
    poller._combo(previous)                 # held: no repeat
    assert emitted == ["quit"]
    pressed[hotkeys_module.VK_SHIFT] = False
    poller._combo(previous)                 # broken: becomes False
    pressed[hotkeys_module.VK_SHIFT] = True
    poller._combo(previous)                 # re-armed: quit again
    assert emitted == ["quit", "quit"]


def test_emit_failure_is_contained(hotkeys_module):
    boom = Mock(side_effect=RuntimeError("handler exploded"))
    poller = hotkeys_module.HotkeyPoller(boom)
    poller._user32 = FakeUser32({hotkeys_module.VK_F10: True})
    previous = {}
    poller._edge(hotkeys_module.VK_F10, "mode", previous)
    poller._edge(hotkeys_module.VK_F10, "mode", previous)
    assert boom.call_count == 1
    assert previous[hotkeys_module.VK_F10] is True


def test_start_is_a_noop_off_windows(hotkeys_module, monkeypatch):
    monkeypatch.setattr(hotkeys_module.sys, "platform", "linux")
    poller = hotkeys_module.HotkeyPoller(lambda command: None)
    poller.start()
    assert poller.available is False
    poller.stop()
    poller.join(timeout=1)


def test_no_hook_or_input_synthesis_is_referenced(hotkeys_module):
    source = Path(hotkeys_module.__file__).read_text(encoding="utf-8")
    for forbidden in ("SetWindowsHookEx", "SendInput", "keybd_event", "mouse_event"):
        assert forbidden not in source, forbidden