from zalo_grok.core.models import ChatMessage
from zalo_grok.core.store import ConversationStore


def test_add_and_get_order_and_chat_isolation():
    store = ConversationStore(":memory:")
    try:
        store.add_message("chat_1", "user", "hi")
        store.add_message("chat_1", "assistant", "hello")
        store.add_message("chat_2", "user", "other chat")

        assert store.get_recent_messages("chat_1") == [
            ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content="hello"),
        ]
        assert store.get_recent_messages("chat_2") == [
            ChatMessage(role="user", content="other chat"),
        ]
    finally:
        store.close()


def test_max_messages_sliding_window():
    store = ConversationStore(":memory:")
    try:
        for i in range(5):
            store.add_message("chat_1", "user", f"msg-{i}")

        assert store.get_recent_messages("chat_1", max_messages=3) == [
            ChatMessage(role="user", content="msg-2"),
            ChatMessage(role="user", content="msg-3"),
            ChatMessage(role="user", content="msg-4"),
        ]
    finally:
        store.close()


def test_max_chars_trims_oldest_but_keeps_newest():
    store = ConversationStore(":memory:")
    try:
        store.add_message("chat_1", "user", "a" * 60)
        store.add_message("chat_1", "assistant", "b" * 60)
        store.add_message("chat_1", "user", "c" * 60)

        assert store.get_recent_messages("chat_1", max_chars=120) == [
            ChatMessage(role="assistant", content="b" * 60),
            ChatMessage(role="user", content="c" * 60),
        ]

        # Even if the newest message alone exceeds max_chars, keep it.
        store.add_message("chat_1", "assistant", "d" * 200)
        assert store.get_recent_messages("chat_1", max_chars=100) == [
            ChatMessage(role="assistant", content="d" * 200),
        ]
    finally:
        store.close()


def test_clear_chat_only_clears_target_chat():
    store = ConversationStore(":memory:")
    try:
        store.add_message("chat_1", "user", "hi")
        store.add_message("chat_2", "user", "keep me")

        store.clear_chat("chat_1")
        assert store.get_recent_messages("chat_1") == []
        assert store.get_recent_messages("chat_2") == [
            ChatMessage(role="user", content="keep me"),
        ]
    finally:
        store.close()


def test_persists_across_restart(tmp_path):
    db_file = str(tmp_path / "data" / "bot.db")

    store1 = ConversationStore(db_file)
    store1.add_message("chat_1", "user", "My name is Binh")
    store1.add_message("chat_1", "assistant", "Nice to meet you, Binh!")
    store1.close()

    store2 = ConversationStore(db_file)
    try:
        assert store2.get_recent_messages("chat_1") == [
            ChatMessage(role="user", content="My name is Binh"),
            ChatMessage(role="assistant", content="Nice to meet you, Binh!"),
        ]
    finally:
        store2.close()


def test_window_compaction_persists_and_preserves_raw_messages(tmp_path):
    db_file = str(tmp_path / "data" / "bot.db")
    store = ConversationStore(db_file)
    try:
        store.add_message("chat_1", "user", "old-1")
        store.add_message("chat_1", "assistant", "old-2")
        store.add_message("chat_1", "user", "recent-1")
        store.add_message("chat_1", "assistant", "recent-2")

        summary, rows = store.get_window("chat_1")
        assert summary == ""
        assert [m.content for _, m in rows] == [
            "old-1",
            "old-2",
            "recent-1",
            "recent-2",
        ]

        # Compact starting at "recent-1" (row index 2).
        recent_start_id = rows[2][0]
        store.save_compaction("chat_1", "User discussed old topics.", recent_start_id)
    finally:
        store.close()

    # Reopen DB to verify chat_state persists across restart.
    store2 = ConversationStore(db_file)
    try:
        summary2, rows2 = store2.get_window("chat_1")
        assert summary2 == "User discussed old topics."
        assert [m.content for _, m in rows2] == ["recent-1", "recent-2"]

        # Updating compaction overwrites the same chat_state row cleanly.
        store2.save_compaction("chat_1", "Updated summary.", rows2[1][0])
        summary3, rows3 = store2.get_window("chat_1")
        assert summary3 == "Updated summary."
        assert [m.content for _, m in rows3] == ["recent-2"]

        # clear_chat wipes both messages and chat_state.
        store2.clear_chat("chat_1")
        assert store2.get_window("chat_1") == ("", [])
    finally:
        store2.close()
