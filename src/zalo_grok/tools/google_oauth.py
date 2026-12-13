"""Google OAuth 2.0 client for per-user Workspace MCP authentication."""

import logging
import time
from urllib.parse import urlencode

import httpx

from zalo_grok.core.models import ToolContext
from zalo_grok.core.oauth import OAuthStore, OAuthToken
from zalo_grok.errors import AuthError, ToolError

logger = logging.getLogger(__name__)

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
PROVIDER = "google"
REFRESH_SKEW_S = 60.0


class GoogleOAuthClient:
    def __init__(
        self,
        store: OAuthStore,
        client_id: str,
        client_secret: str,
        public_base_url: str,
        scopes: str,
        timeout_s: float = 15.0,
    ) -> None:
        self._store = store
        self._client_id = client_id.strip()
        self._client_secret = client_secret.strip()
        self._redirect_uri = f"{public_base_url.rstrip('/')}/auth/google/callback"
        self._scopes = scopes.strip()
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def close(self) -> None:
        await self._client.aclose()

    def build_connect_url(self, user_id: str) -> str:
        state = self._store.create_state(user_id=user_id, provider=PROVIDER)
        params = urlencode(
            {
                "client_id": self._client_id,
                "redirect_uri": self._redirect_uri,
                "response_type": "code",
                "scope": self._scopes,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
            }
        )
        return f"{GOOGLE_AUTH_URL}?{params}"

    async def exchange_code(self, code: str, state: str) -> str:
        user_id = self._store.consume_state(state=state, provider=PROVIDER)
        if user_id is None:
            raise AuthError(
                "Invalid or expired OAuth state. Run /connect google again."
            )
        try:
            res = await self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "redirect_uri": self._redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
        except httpx.HTTPError as exc:
            raise AuthError(f"Google token exchange network error: {exc}") from None

        if res.status_code != 200:
            raise AuthError(f"Google token exchange failed (HTTP {res.status_code})")
        try:
            data = res.json()
        except ValueError:
            raise AuthError("Google token exchange returned invalid JSON") from None

        access_token = str(data.get("access_token") or "").strip()
        if not access_token:
            raise AuthError("Google token exchange missing access_token")

        existing = self._store.get_token(user_id, PROVIDER)
        refresh_token = str(
            data.get("refresh_token")
            or (existing.refresh_token if existing is not None else "")
        ).strip()
        expires_in = float(data.get("expires_in") or 3600)
        scope = str(data.get("scope") or self._scopes)
        self._store.save_token(
            OAuthToken(
                user_id=user_id,
                provider=PROVIDER,
                access_token=access_token,
                refresh_token=refresh_token,
                expires_at=time.time() + expires_in,
                scope=scope,
            )
        )
        logger.info("Google OAuth connected for user_id=%s", user_id)
        return user_id

    async def get_valid_access_token(self, user_id: str) -> str | None:
        token = self._store.get_token(user_id, PROVIDER)
        if token is None:
            return None
        if token.expires_at > time.time() + REFRESH_SKEW_S:
            return token.access_token
        if not token.refresh_token:
            raise AuthError(
                "Google token expired and has no refresh token. Run /connect google again."
            )
        try:
            res = await self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": token.refresh_token,
                    "grant_type": "refresh_token",
                },
            )
        except httpx.HTTPError as exc:
            raise AuthError(f"Google token refresh network error: {exc}") from None

        if res.status_code != 200:
            raise AuthError(
                f"Google token refresh failed (HTTP {res.status_code}). Run /connect google again."
            )
        try:
            data = res.json()
        except ValueError:
            raise AuthError("Google token refresh returned invalid JSON") from None

        new_access = str(data.get("access_token") or "").strip()
        if not new_access:
            raise AuthError("Google token refresh missing access_token")
        expires_in = float(data.get("expires_in") or 3600)
        self._store.save_token(
            OAuthToken(
                user_id=user_id,
                provider=PROVIDER,
                access_token=new_access,
                refresh_token=str(data.get("refresh_token") or token.refresh_token),
                expires_at=time.time() + expires_in,
                scope=str(data.get("scope") or token.scope),
            )
        )
        return new_access

    def is_connected(self, user_id: str) -> bool:
        return self._store.has_token(user_id, PROVIDER)

    def disconnect(self, user_id: str) -> bool:
        removed = self._store.delete_token(user_id, PROVIDER)
        if removed:
            logger.info("Google OAuth disconnected for user_id=%s", user_id)
        return removed

    async def auth_headers(self, ctx: ToolContext) -> dict[str, str]:
        if ctx.is_group:
            raise ToolError("Google OAuth tools are only available in private DMs.")
        try:
            access_token = await self.get_valid_access_token(ctx.user_id)
        except AuthError as exc:
            raise ToolError(str(exc)) from None
        if not access_token:
            raise ToolError(
                "Google account not connected. Send /connect google in a DM first."
            )
        return {"Authorization": f"Bearer {access_token}"}
