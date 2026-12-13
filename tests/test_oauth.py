import asyncio
import sqlite3
import time
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage, LLMResponse, ToolContext, ToolSpec
from zalo_grok.core.oauth import OAuthStore, OAuthToken
from zalo_grok.core.store import ConversationStore
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import AuthError, ConfigError, ToolError
from zalo_grok.tools.google_oauth import GoogleOAuthClient
from zalo_grok.tools.google_workspace import GoogleWorkspaceToolSource
from zalo_grok.transport.oauth_server import create_oauth_app


class DummyLLM:
    async def generate(self, messages, tools=None) -> LLMResponse:
        return LLMResponse(text="ok", elapsed_s=0.1)


class FakeUserOAuthSource:
    def list_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="drive_search",
                description="Search Google Drive",
                parameters={"type": "object", "properties": {}},
                scope="user_oauth",
                always_loaded=False,
            )
        ]

    async def call(self, name, arguments, ctx) -> str:
        return f"files for {ctx.user_id}"


def _make_oauth(tmp_path) -> tuple[OAuthStore, GoogleOAuthClient]:
    key = Fernet.generate_key().decode()
    store = OAuthStore(str(tmp_path / "bot.db"), key)
    client = GoogleOAuthClient(
        store=store,
        client_id="cid-123",
        client_secret="csec-456",
        public_base_url="https://bot.example.com",
        scopes="https://www.googleapis.com/auth/drive.readonly",
    )
    return store, client


def test_oauth_store_encrypts_tokens_at_rest_and_consumes_state_once(tmp_path):
    key = Fernet.generate_key().decode()
    db_path = str(tmp_path / "bot.db")
    store = OAuthStore(db_path, key)
    try:
        state = store.create_state("user-1", "google", ttl_s=60.0)
        assert store.consume_state(state, "google") == "user-1"
        assert store.consume_state(state, "google") is None  # single-use

        expired = store.create_state("user-1", "google", ttl_s=-1.0)
        assert store.consume_state(expired, "google") is None

        store.save_token(
            OAuthToken(
                user_id="user-1",
                provider="google",
                access_token="ya29.secret-access",
                refresh_token="1//secret-refresh",
                expires_at=time.time() + 3600,
                scope="drive.readonly",
            )
        )
        # Verify raw SQLite row does NOT contain plaintext tokens
        raw_conn = sqlite3.connect(db_path)
        blob = raw_conn.execute(
            "SELECT encrypted_blob FROM oauth_tokens WHERE user_id = ?", ("user-1",)
        ).fetchone()[0]
        raw_conn.close()
        assert "ya29.secret-access" not in blob
        assert "1//secret-refresh" not in blob

        loaded = store.get_token("user-1", "google")
        assert loaded is not None
        assert loaded.access_token == "ya29.secret-access"
        assert loaded.refresh_token == "1//secret-refresh"
        assert store.has_token("user-1", "google") is True
        assert store.delete_token("user-1", "google") is True
        assert store.has_token("user-1", "google") is False
    finally:
        store.close()


def test_oauth_store_rejects_bad_fernet_key(tmp_path):
    with pytest.raises(ConfigError, match="OAUTH_ENCRYPTION_KEY"):
        OAuthStore(str(tmp_path / "bot.db"), "not-a-valid-key")


def test_google_oauth_exchange_refresh_and_per_user_headers(tmp_path):
    store, client = _make_oauth(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        body = parse_qs(request.content.decode())
        if body.get("grant_type") == ["authorization_code"]:
            return httpx.Response(
                200,
                json={
                    "access_token": "tok-initial",
                    "refresh_token": "ref-1",
                    "expires_in": 10,  # already within refresh skew
                },
            )
        if body.get("grant_type") == ["refresh_token"]:
            assert body.get("refresh_token") == ["ref-1"]
            return httpx.Response(
                200,
                json={"access_token": "tok-refreshed", "expires_in": 3600},
            )
        return httpx.Response(400)

    async def scenario() -> None:
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            url = client.build_connect_url("u1")
            state = parse_qs(urlparse(url).query)["state"][0]
            uid = await client.exchange_code("code-abc", state)
            assert uid == "u1"

            # Replaying the same state fails
            with pytest.raises(AuthError):
                await client.exchange_code("code-abc", state)

            # Token expires within skew -> auto-refreshes and returns Bearer header
            headers = await client.auth_headers(ToolContext("u1", "c1", False))
            assert headers == {"Authorization": "Bearer tok-refreshed"}

            # Unconnected user & group chats are blocked cleanly
            with pytest.raises(ToolError, match="/connect google"):
                await client.auth_headers(ToolContext("u2", "c2", False))
            with pytest.raises(ToolError, match="private DMs"):
                await client.auth_headers(ToolContext("u1", "g1", True))
        finally:
            await client.close()
            store.close()

    asyncio.run(scenario())


def test_fastapi_oauth_endpoints_health_and_callback(tmp_path):
    store, client = _make_oauth(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "tok-web",
                "refresh_token": "ref-web",
                "expires_in": 3600,
            },
        )

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_oauth_app(client)
    try:
        with TestClient(app) as tc:
            assert tc.get("/health").json() == {"status": "ok"}
            assert tc.get("/auth/google/start?user_id=u42").status_code == 404

            url = client.build_connect_url("u42")
            state = parse_qs(urlparse(url).query)["state"][0]

            cb = tc.get(f"/auth/google/callback?code=good&state={state}")
            assert cb.status_code == 200
            assert "Google Connected" in cb.text
            assert client.is_connected("u42") is True

            # Replay rejected
            replay = tc.get(f"/auth/google/callback?code=good&state={state}")
            assert replay.status_code == 400

            denied = tc.get("/auth/google/callback?error=access_denied")
            assert denied.status_code == 400
    finally:
        asyncio.run(client.close())
        store.close()


def test_chat_connect_disconnect_commands_and_registry_isolation(tmp_path):
    store, oauth = _make_oauth(tmp_path)
    chat_store = ConversationStore(str(tmp_path / "chat.db"))
    dedupe = MessageDeduplicator(20)
    registry = ToolRegistry(
        [FakeUserOAuthSource()],
        is_user_connected=oauth.is_connected,
    )
    try:
        # Before connecting, user_oauth tool is hidden from user u1
        assert registry.on_demand_specs(ToolContext("u1", "c1", False)) == []

        # Group /connect google is refused
        grp = asyncio.run(
            handle_message(
                IncomingMessage("m1", "g1", "u1", True, "/connect google"),
                dedupe,
                DummyLLM(),
                chat_store,
                tools=registry,
                oauth_manager=oauth,
            )
        )
        assert grp is not None and "private DM" in grp.text

        # DM /connect google returns Google auth link
        dm = asyncio.run(
            handle_message(
                IncomingMessage("m2", "c1", "u1", False, "/connect google"),
                dedupe,
                DummyLLM(),
                chat_store,
                tools=registry,
                oauth_manager=oauth,
            )
        )
        assert (
            dm is not None and "https://accounts.google.com/o/oauth2/v2/auth" in dm.text
        )

        # Simulate u1 completing OAuth -> u1 sees drive_search, u2 still does NOT
        store.save_token(OAuthToken("u1", "google", "a", "r", time.time() + 3600))
        assert [
            s.name for s in registry.on_demand_specs(ToolContext("u1", "c1", False))
        ] == ["drive_search"]
        assert registry.on_demand_specs(ToolContext("u2", "c2", False)) == []
        assert registry.on_demand_specs(ToolContext("u1", "g1", True)) == []

        # /disconnect google revokes access
        disc = asyncio.run(
            handle_message(
                IncomingMessage("m3", "c1", "u1", False, "/disconnect google"),
                dedupe,
                DummyLLM(),
                chat_store,
                tools=registry,
                oauth_manager=oauth,
            )
        )
        assert disc is not None and "disconnected" in disc.text.lower()
        assert registry.on_demand_specs(ToolContext("u1", "c1", False)) == []
    finally:
        asyncio.run(oauth.close())
        store.close()
        chat_store.close()


def test_google_workspace_tools_drive_calendar_and_gmail(tmp_path):
    store, oauth = _make_oauth(tmp_path)
    store.save_token(OAuthToken("u1", "google", "tok-u1", "ref-u1", time.time() + 3600))
    ws = GoogleWorkspaceToolSource(oauth)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer tok-u1"
        if (
            request.url.host == "www.googleapis.com"
            and "/drive/v3/files" in request.url.path
        ):
            return httpx.Response(
                200,
                json={
                    "files": [
                        {
                            "id": "f1",
                            "name": "Triton Notes.pdf",
                            "mimeType": "application/pdf",
                            "modifiedTime": "2026-12-13T01:00:00Z",
                            "webViewLink": "https://drive.google.com/file/d/f1",
                        }
                    ]
                },
            )
        if (
            request.url.host == "www.googleapis.com"
            and "/calendar/v3/" in request.url.path
        ):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "summary": "AI Lab Interview",
                            "start": {"dateTime": "2026-12-14T09:00:00+07:00"},
                            "end": {"dateTime": "2026-12-14T10:00:00+07:00"},
                            "location": "Room 302",
                        }
                    ]
                },
            )
        if request.url.host == "gmail.googleapis.com" and request.url.path.endswith(
            "/messages"
        ):
            return httpx.Response(200, json={"messages": [{"id": "msg-1"}]})
        if request.url.host == "gmail.googleapis.com" and request.url.path.endswith(
            "/messages/msg-1"
        ):
            return httpx.Response(
                200,
                json={
                    "snippet": "Your A100 cluster access is approved.",
                    "payload": {
                        "headers": [
                            {"name": "From", "value": "prof@uni.edu"},
                            {"name": "Subject", "value": "AI Lab Update"},
                            {
                                "name": "Date",
                                "value": "Sun, 13 Dec 2026 09:00:00 +0700",
                            },
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async def scenario() -> tuple[str, str, str]:
        ws._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ctx = ToolContext("u1", "c1", False)
        try:
            assert [s.name for s in ws.list_specs()] == [
                "drive_search",
                "calendar_list_events",
                "gmail_search",
            ]
            drive = await ws.call("drive_search", {"query": "Triton"}, ctx)
            cal = await ws.call("calendar_list_events", {"days_ahead": 7}, ctx)
            mail = await ws.call("gmail_search", {"query": "AI Lab"}, ctx)
            with pytest.raises(ToolError, match="/connect google"):
                await ws.call(
                    "gmail_search", {"query": "x"}, ToolContext("u2", "c2", False)
                )
            return drive, cal, mail
        finally:
            await ws.close()
            await oauth.close()
            store.close()

    drive, cal, mail = asyncio.run(scenario())
    assert "Triton Notes.pdf" in drive
    assert "AI Lab Interview" in cal and "Room 302" in cal
    assert "AI Lab Update" in mail and "prof@uni.edu" in mail
