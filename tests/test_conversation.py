from core.conversation import ConversationManager
from core.screen_capture import ImagePayload


def test_history_is_trimmed_to_max_turns():
    c = ConversationManager(max_turns=2)
    for i in range(5):
        c.commit_exchange(f"q{i}", f"a{i}")
    history = c.history()
    assert [m.text for m in history] == ["q3", "a3", "q4", "a4"]
    assert [m.role for m in history] == ["user", "assistant", "user", "assistant"]
    assert c.turn_count == 2


def test_screenshot_kept_in_memory_and_cleared():
    c = ConversationManager()
    c.set_screenshot(ImagePayload(b"x", "image/png", 1, 1), "Monitor 1")
    assert c.screenshot and c.screenshot_description == "Monitor 1"
    c.commit_exchange("q", "a")
    c.clear_history()
    assert c.turn_count == 0 and c.screenshot is not None
    c.clear()
    assert c.screenshot is None


def test_zero_history_keeps_nothing():
    c = ConversationManager(max_turns=0)
    c.commit_exchange("q", "a")
    assert c.history() == []
