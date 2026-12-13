"""FastAPI callback and health server for Stage 2 Google OAuth."""

import html
import logging

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from zalo_grok.errors import AuthError
from zalo_grok.tools.google_oauth import GoogleOAuthClient

logger = logging.getLogger(__name__)


def _page(title: str, body: str, status_code: int = 200) -> HTMLResponse:
    safe_title = html.escape(title)
    safe_body = html.escape(body)
    return HTMLResponse(
        content=(
            f"<!doctype html><html><head><title>{safe_title}</title></head>"
            f"<body><h2>{safe_title}</h2><p>{safe_body}</p></body></html>"
        ),
        status_code=status_code,
    )


def create_oauth_app(google_oauth: GoogleOAuthClient) -> FastAPI:
    app = FastAPI(title="zalo-grok-oauth", docs_url=None, redoc_url=None)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/auth/google/callback", response_class=HTMLResponse)
    async def auth_google_callback(
        code: str = Query(default=""),
        state: str = Query(default=""),
        error: str = Query(default=""),
    ) -> HTMLResponse:
        if error:
            logger.warning("Google OAuth callback returned error=%s", error)
            return _page(
                "Connection cancelled",
                f"Google returned: {error}. You can retry with /connect google.",
                status_code=400,
            )
        if not code or not state:
            return _page(
                "Invalid callback",
                "Missing code or state parameter. Run /connect google again.",
                status_code=400,
            )
        try:
            await google_oauth.exchange_code(code=code, state=state)
        except AuthError as exc:
            logger.warning("Google OAuth exchange failed: %s", exc)
            return _page("Connection failed", str(exc), status_code=400)
        return _page(
            "Google Connected",
            "Your Google account is connected. You can close this tab and return to Zalo.",
            status_code=200,
        )

    return app
