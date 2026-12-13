"""Encrypted per-user OAuth token and CSRF state storage in SQLite.

Tokens are encrypted at rest using Fernet (AES-128-CBC + HMAC-SHA256) so raw
access/refresh tokens never sit in plaintext inside bot.db.
"""

import json
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from zalo_grok.errors import AuthError, ConfigError


@dataclass(frozen=True)
class OAuthToken:
    user_id: str
    provider: str
    access_token: str
    refresh_token: str
    expires_at: float
    scope: str = ""


class OAuthStore:
    def __init__(self, db_path: str, encryption_key: str) -> None:
        try:
            self._fernet = Fernet(encryption_key.encode("utf-8"))
        except Exception as exc:
            raise ConfigError(
                "Invalid OAUTH_ENCRYPTION_KEY (expected Fernet key)"
            ) from exc

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS oauth_tokens (
                user_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                encrypted_blob TEXT NOT NULL,
                expires_at REAL NOT NULL,
                scope TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL,
                PRIMARY KEY (user_id, provider)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS oauth_states (
                state TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def create_state(
        self,
        user_id: str,
        provider: str,
        ttl_s: float = 600.0,
    ) -> str:
        now = time.time()
        state = secrets.token_urlsafe(32)
        with self._conn:
            self._conn.execute("DELETE FROM oauth_states WHERE expires_at < ?", (now,))
            self._conn.execute(
                "INSERT INTO oauth_states (state, user_id, provider, expires_at) VALUES (?, ?, ?, ?)",
                (state, user_id, provider, now + ttl_s),
            )
        return state

    def consume_state(self, state: str, provider: str) -> str | None:
        now = time.time()
        with self._conn:
            row = self._conn.execute(
                "SELECT user_id, provider, expires_at FROM oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
        user_id, row_provider, expires_at = row
        if row_provider != provider or expires_at < now:
            return None
        return str(user_id)

    def save_token(self, token: OAuthToken) -> None:
        payload = json.dumps(
            {
                "access_token": token.access_token,
                "refresh_token": token.refresh_token,
            }
        ).encode("utf-8")
        encrypted = self._fernet.encrypt(payload).decode("ascii")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO oauth_tokens (user_id, provider, encrypted_blob, expires_at, scope, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, provider) DO UPDATE SET
                    encrypted_blob = excluded.encrypted_blob,
                    expires_at = excluded.expires_at,
                    scope = excluded.scope,
                    updated_at = excluded.updated_at
                """,
                (
                    token.user_id,
                    token.provider,
                    encrypted,
                    token.expires_at,
                    token.scope,
                    time.time(),
                ),
            )

    def get_token(self, user_id: str, provider: str) -> OAuthToken | None:
        row = self._conn.execute(
            "SELECT encrypted_blob, expires_at, scope FROM oauth_tokens WHERE user_id = ? AND provider = ?",
            (user_id, provider),
        ).fetchone()
        if row is None:
            return None
        encrypted_blob, expires_at, scope = row
        try:
            decrypted = self._fernet.decrypt(encrypted_blob.encode("ascii"))
            data = json.loads(decrypted.decode("utf-8"))
        except (InvalidToken, ValueError) as exc:
            raise AuthError("Failed to decrypt stored OAuth token") from exc
        return OAuthToken(
            user_id=user_id,
            provider=provider,
            access_token=str(data.get("access_token") or ""),
            refresh_token=str(data.get("refresh_token") or ""),
            expires_at=float(expires_at),
            scope=str(scope or ""),
        )

    def has_token(self, user_id: str, provider: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM oauth_tokens WHERE user_id = ? AND provider = ?",
            (user_id, provider),
        ).fetchone()
        return row is not None

    def delete_token(self, user_id: str, provider: str) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM oauth_tokens WHERE user_id = ? AND provider = ?",
                (user_id, provider),
            )
        return cur.rowcount > 0
