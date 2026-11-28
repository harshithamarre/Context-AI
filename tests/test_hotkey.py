import sys
import pytest

from app.hotkey import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    VK_CONTROL,
    VK_SHIFT,
    GlobalHotkey,
    HotkeyCombo,
    _is_combo_held,
    parse_hotkey,
)


def test_default_shortcut():
    combo = parse_hotkey("ctrl+shift+space")
    assert combo.modifiers == MOD_CONTROL | MOD_SHIFT
    assert combo.vk == 0x20
    assert combo.display == "Ctrl+Shift+Space"


@pytest.mark.parametrize(
    "text,mods,vk",
    [
        ("Ctrl + Alt + A", MOD_CONTROL | MOD_ALT, ord("A")),
        ("win+shift+f12", MOD_WIN | MOD_SHIFT, 0x7B),
        ("control+9", MOD_CONTROL, ord("9")),
        ("alt+enter", MOD_ALT, 0x0D),
    ],
)
def test_valid_shortcuts(text, mods, vk):
    combo = parse_hotkey(text)
    assert combo.modifiers == mods and combo.vk == vk


@pytest.mark.parametrize("text", ["", "space", "a", "ctrl+", "ctrl+shift", "hyper+a", "ctrl+f99", "ctrl+é", "ctrl+shift+nope"])
def test_invalid_shortcuts(text):
    with pytest.raises(ValueError):
        parse_hotkey(text)


def test_hold_detection_logic():
    combo = HotkeyCombo(MOD_CONTROL | MOD_SHIFT, 0x20, "Ctrl+Shift+Space")

    class FakeUser32:
        def __init__(self, down_vks):
            self.down_vks = set(down_vks)

        def GetAsyncKeyState(self, vk):
            return -32768 if vk in self.down_vks else 0

    assert _is_combo_held(FakeUser32({VK_CONTROL, VK_SHIFT, 0x20}), combo) is True
    assert _is_combo_held(FakeUser32({VK_CONTROL, VK_SHIFT}), combo) is False
    assert _is_combo_held(FakeUser32({VK_CONTROL, 0x20}), combo) is False


def test_start_reports_failure_for_bad_text(qapp):
    hk = GlobalHotkey()
    seen = []
    hk.registration_failed.connect(seen.append)
    assert hk.start("nonsense") is False
    assert seen and "Invalid" in seen[0]


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows behaviour")
def test_non_windows_degrades_gracefully(qapp):
    hk = GlobalHotkey()
    seen = []
    hk.registration_failed.connect(seen.append)
    assert hk.start("ctrl+shift+space") is False
    assert "Windows" in seen[0]
    hk.stop()  # must not raise


@pytest.mark.skipif(sys.platform != "win32", reason="needs the Win32 API")
def test_register_and_unregister_on_windows(qapp):
    hk = GlobalHotkey()
    assert hk.start("ctrl+alt+shift+f11") is True
    assert hk.is_active
    hk.stop()
    assert not hk.is_active