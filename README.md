# Zalo Grok Bot

[![CI](https://github.com/humman0id/zalo-grok-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/humman0id/zalo-grok-bot/actions/workflows/ci.yml)

A personal Grok-style AI assistant for the **Zalo Bot Platform** (`bot.zaloplatforms.com`), engineered for **zero-code-change inference portability** across self-hosted open-weight models (`Inkling 2 Mini` via `llama-server` on Google Colab, local MLX/vLLM) and cloud OpenAI-compatible APIs — with KV prefix-cache hardening (`8% → 96%` cache hit rate), progressive MCP tool loading, multimodal vision, and encrypted multi-user Google OAuth.

Built with Python 3.13, `uv`, `httpx`, `openai`, `mcp`, `Pillow`, `FastAPI`, `cryptography`, `pydantic-settings`, and built-in SQLite (WAL mode).

---

## Demo

End-to-end walkthrough (split-screen Zalo + live server logs): MCP server boot & `96%` KV prefix caching → multi-user Google OAuth (Calendar + Gmail via `load_tools`) → Firecrawl MCP URL scraping & `v2/search` citations → in-memory multimodal vision → `/compact` memory recall → group-chat security isolation & `[DisplayName]` speaker attribution.

https://github.com/user-attachments/assets/be33a167-b302-403b-b4f1-8de007fd0b03

---

## Architecture

All transport, inference, media, OAuth, and MCP adapters point **inward** toward `core/` via `typing.Protocol` interfaces and dependency injection — `core/` never imports `openai`, `httpx`, `mcp`, `Pillow`, or Zalo payload logic.

```text
  Zalo Bot Platform (getUpdates / sendMessage)      Local Terminal CLI       FastAPI OAuth Server
                     │                                      │                (/health, /auth/google/callback)
          transport/zalo.py                              cli.py                         │
    (text + photo parse, @mention, split_text)              │                 transport/oauth_server.py
                     │                                      │                           │
          asyncio.Queue(maxsize=10)                         │                           │
        (single-worker backpressure)                        │                           ▼
                     └───────────────┬──────────────────────┘                  core/oauth.py (Fernet)
                                     ▼
                         core/chat.py (handle_message)
      ┌──────────────┬───────────────┼───────────────┬──────────────────┐
      ▼              ▼               ▼               ▼                  ▼
core/dedupe.py  core/store.py  core/prompts.py  core/tools.py      Protocols
(bounded LRU)   (SQLite WAL +  (byte-static     (ToolRegistry +    ├── llm/client.py (AsyncOpenAI + vision)
                compaction)    KV-cacheable)    load_tools meta)   ├── tools/media.py (in-memory Pillow)
                                                     │             └── tools/google_oauth.py
                                    ┌────────────────┼────────────────┐
                                    ▼                ▼                ▼
                             tools/clock.py   tools/search.py   tools/mcp.py
                             (get_time)       (Firecrawl v2)    (stdio + streamable_http)
```

---

## Key Engineering Decisions

| Area | Implementation | Why |
| --- | --- | --- |
| **Inference Portability** | OpenAI-compatible `LLMClient` configured strictly via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Swaps between self-hosted Colab GGUF (`Inkling 2 Mini`, `~20 tok/s`), local mock servers, and cloud APIs (`~100–230 tok/s`) with **zero code changes**. |
| **KV Prefix Cache Hardening** | Byte-static `build_system_prompt()` (time moved to `ClockToolSource`) + 50% tail-preserving auto-compaction (`chat_state` in SQLite, `/compact`) | Eliminated per-minute system-prompt cache invalidation and rolling-window front-eviction thrashing — live prefix cache hit rate jumped from **`8%` → `95–96%`**. |
| **Progressive MCP Tool Engine** | `ToolRegistry` + `load_tools` meta-tool + `MCPToolSource` (`stdio` & `streamable_http`, `allowed_tools` allowlists, `public`/`owner_only`/`user_oauth` scopes) | Keeps normal chat turns lean (MCP tool schemas are loaded on demand only when needed), isolates destructive/local servers to owner DMs, and fails gracefully if an MCP server fails to boot. |
| **Direct Firecrawl Search** | `WebSearchToolSource` calling `POST https://api.firecrawl.dev/v2/search` directly over `httpx` | Keeps `web_search` `always_loaded=True` with snippet-only results (`10s` timeout, `1` transient retry, `<web_results>` untrusted-data framing) while keeping full-page scraping (`firecrawl_scrape`) on-demand via MCP. |
| **In-Memory Multimodal Vision** | `HttpImageFetcher` (`tools/media.py`) streaming with a `5 MB` cap → `Pillow` EXIF-rotate & resize to `1024px` JPEG in `io.BytesIO` | Zero files ever written to disk, bounded VRAM on Colab/local VLMs, and SQLite stores only `[Image attached]` + caption so base64 never bloats `bot.db` or busts prefix caching. |
| **Multi-User Google OAuth** | Fernet-encrypted `oauth_tokens` + single-use 10-min CSRF `oauth_states` in SQLite, FastAPI callback server, DM-only `/connect google` & `/disconnect google` | Zero plaintext tokens at rest; `ToolRegistry` hides `user_oauth` tools from unconnected users and groups; `MCPToolSource` injects per-user `Authorization: Bearer` headers on isolated per-call `streamable_http` sessions. |
| **Single-GPU Backpressure & Resilience** | Single-worker `asyncio.Queue(maxsize=10)`, compact `[Tools called: ...]` SQLite provenance receipt, `<transcript>`-framed compaction, budget-exhaustion final-answer prompt | Protects `--parallel 1` GPU servers, prevents "Tool Amnesia" retractions without saving raw web dumps, prevents summarizer self-hijack, and stops raw tool-syntax leaks when tool steps hit their cap. |

---

## Project Layout

```text
src/zalo_grok/
├── config/
│   ├── logging.py          # Centralized logging (silences httpx/httpcore URL token leaks)
│   └── settings.py         # Fail-fast typed pydantic-settings configuration
├── core/
│   ├── chat.py             # Orchestration, protocols, progressive load_tools, auto-compaction, slash commands
│   ├── dedupe.py           # Bounded in-memory message_id deduplicator
│   ├── echo.py             # Minimal echo handler from M1 baseline
│   ├── models.py           # Frozen dataclasses (Incoming/Outgoing, ChatMessage, ToolCall/Spec/Context)
│   ├── oauth.py            # Fernet-encrypted SQLite OAuthStore + single-use CSRF state store
│   ├── prompts.py          # Static KV-cacheable system prompt, persona loader, <web_results> formatter
│   ├── store.py            # SQLite WAL conversation store + chat_state compaction window
│   └── tools.py            # ToolSource protocol & ToolRegistry (scoping, truncation, framing)
├── llm/
│   └── client.py           # Async OpenAI-compatible client (multimodal, tools, cached-token telemetry)
├── tools/
│   ├── clock.py            # Built-in get_time tool (IANA timezones, Asia/Ho_Chi_Minh default)
│   ├── google_oauth.py     # Google OAuth 2.0 exchange, auto-refresh, and per-user Bearer headers
│   ├── google_workspace.py # Built-in read-only Drive, Calendar & Gmail tools (scope=user_oauth)
│   ├── mcp.py              # MCP 2.x client (stdio + streamable_http, per-user OAuth headers, graceful boot)
│   ├── media.py            # Zero-disk in-memory image downloader & Pillow 1024px JPEG encoder
│   └── search.py           # Async Firecrawl v2/search client + WebSearchToolSource
├── transport/
│   ├── oauth_server.py     # FastAPI /health & /auth/google/callback server
│   └── zalo.py             # Async Zalo Bot Platform client, photo/text parser, @mention stripper, chunker
├── cli.py                  # Local terminal chat transport (uv run zalo_grok_cli)
├── errors.py               # Domain exception hierarchy (BotError -> Config/Transport/Auth/LLM/Tool/Search)
└── main.py                 # Async poller + single-worker queue + optional OAuth server (uv run zalo_grok)

prompts/
└── persona.md              # Editable assistant persona
mcp_servers.example.json    # Example MCP server config (copy to gitignored mcp_servers.json)
tests/                      # 99 deterministic tests (in-memory SQLite, mocked HTTP, real stdio MCP fixture)
```

---

## Quick Start (2 Minutes)

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/). All advanced features (web search, vision, MCP, Google OAuth) are **opt-in** — the bot boots cleanly with just 4 required env vars.

```bash
cp .env.example .env
# Fill in BOT_TOKEN, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL in .env
uv sync
```

### Run in terminal mode (no Zalo polling required)
```bash
uv run zalo_grok_cli
```

### Run the Zalo Bot Platform daemon
```bash
uv run zalo_grok
```

**Built-in chat commands:**
- `/reset` — clear conversation history and compaction summary for the current chat
- `/compact` — manually summarize older turns while preserving the recent 50% tail verbatim
- `/connect google` / `/disconnect google` — link or unlink a user's Google account (DM-only, when OAuth is configured)

---

## Optional Features

### 1. Live Web Search (Firecrawl `v2/search`)
Set `SEARCH_API_KEY` in `.env` to your Firecrawl API key. Leave it blank to disable `web_search` cleanly.

### 2. Multimodal Photo Vision
Set `VISION_ENABLED=true` in `.env` when using a vision-capable model. Photos sent on Zalo (`CHAT_PHOTO`) are resized in memory (`<= 1024px` JPEG, `5 MB` cap, zero disk writes); stickers (`CHAT_STICKER`) are ignored silently. Leave `VISION_ENABLED=false` for text-only backends.

### 3. MCP Servers (`mcp_servers.json`)
Copy the example config and add your Zalo `user_id` (visible in `LOG_LEVEL=DEBUG` logs) to `OWNER_USER_IDS` for `owner_only` tools:

```bash
cp mcp_servers.example.json mcp_servers.json
```

`mcp_servers.json` is gitignored so local paths and MCP server API keys stay private. Supports `"transport": "stdio"` (e.g., `@modelcontextprotocol/server-filesystem`, `firecrawl-mcp`) and `"transport": "streamable_http"`. Set `"max_retries": 0` for any server exposing write tools.

### 4. Multi-User Google Workspace OAuth (`/connect google`)
Allows any Zalo user to connect their own Google account in DM without sharing credentials:

1. **Expose a public HTTPS callback URL** pointing at port `8080` so phones/other devices can reach `/auth/google/callback`:
   - Free static URL with no domain needed via [`ngrok`](https://ngrok.com/): claim your 1 free static domain in the ngrok dashboard and run:
     ```bash
     ngrok http --url=<your-static-domain>.ngrok-free.dev 8080
     ```
   - Or use a Named Cloudflare Tunnel / VPS domain (`https://bot.yourdomain.com`).
2. **Create a Web OAuth Client in Google Cloud Console:**
   - Enable **Google Drive API**, **Google Calendar API**, and **Gmail API** in APIs & Services → Library.
   - Add your Gmail (and any testers' Gmails) under **OAuth Consent Screen → Test users**.
   - Add `https://<your-public-domain>/auth/google/callback` under **Authorized redirect URIs**.
3. **Generate a Fernet encryption key and fill `.env`:**
   ```bash
   uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
   ```env
   GOOGLE_CLIENT_ID=...
   GOOGLE_CLIENT_SECRET=...
   OAUTH_PUBLIC_BASE_URL=https://<your-public-domain>
   OAUTH_ENCRYPTION_KEY=<generated_key>
   ```
4. Boot `uv run zalo_grok` and DM `/connect google` — once connected, `drive_search`, `calendar_list_events`, and `gmail_search` (plus any `"scope": "user_oauth"` `streamable_http` MCP servers) unlock automatically for your DM via `load_tools`.

---

## Development & Verification

All 99 tests run locally with zero external network calls (in-memory SQLite, `httpx.MockTransport`, FastAPI `TestClient`, and a real local Python stdio MCP fixture server):

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```
