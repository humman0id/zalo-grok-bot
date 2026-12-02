import sqlite3
from pathlib import Path

from zalo_grok.core.models import ChatMessage


class ConversationStore:
    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
			CREATE TABLE IF NOT EXISTS messages (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				chat_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL
			)
			"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_message_chat ON messages (chat_id, id)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_message(self, chat_id: str, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
            (chat_id, role, content),
        )
        self._conn.commit()

    def get_recent_messages(
        self, chat_id: str, max_messages: int = 20, max_chars: int = 12000
    ) -> list[ChatMessage]:
        rows = self._conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, max_messages),
        ).fetchall()
        selected: list[ChatMessage] = []
        total_chars = 0
        for role, content in rows:
            if selected and total_chars + len(content) > max_chars:
                break
            selected.append(ChatMessage(role=role, content=content))
            total_chars += len(content)
        selected.reverse()
        return selected

    def clear_chat(self, chat_id: str) -> None:
        self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        self._conn.commit()
