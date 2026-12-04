# Zalo Grok Bot

[![CI](https://github.com/humman0id/zalo-grok-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/humman0id/zalo-grok-bot/actions/workflows/ci.yml)

A personal Grok-style AI assistant for the **Zalo Bot Platform** (`bot.zaloplatforms.com`), engineered for **zero-code-change inference portability** across self-hosted open-weight models (starting with `Inkling 2 Mini` via `llama-server` on Google Colab) and cloud OpenAI-compatible APIs.

Built with Python 3.13, `uv`, `httpx`, `openai`, `pydantic-settings`, and built-in SQLite (WAL mode).

---

## Architecture

All transport, inference, and search adapters point **inward** toward `core/` via `typing.Protocol` interfaces and dependency injection — `core/` never imports `openai`, `httpx`, or Zalo payload logic.

```text
  Zalo Bot Platform (getUpdates / sendMessage)      Local Terminal CLI
                     │                                      │
          transport/zalo.py                              cli.py
    (parse, @mention strip, split_text)                     │
                     │                                      │
          asyncio.Queue(maxsize=10)                         │
        (single-worker backpressure)                        │
                     └───────────────┬──────────────────────┘
                                     ▼
                         core/chat.py (handle_message)
                ┌──────────────┬─────┴──────┬───────────────┐
                ▼              ▼            ▼               ▼
         core/dedupe.py  core/store.py  core/prompts.py   Protocols
         (bounded LRU)   (SQLite WAL)   (persona + time)  (DI boundary)
                                                            ├── llm/client.py (AsyncOpenAI)
                                                            └── tools/search.py (Tavily)
```

---

## Key Engineering Decisions

| Area | Implementation | Why |
| --- | --- | --- |
| **Inference Portability** | OpenAI-compatible `LLMClient` configured strictly via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Swapped between self-hosted Colab GGUF (`Inkling 2 Mini`, `~20 tok/s`), local mock servers, and DeepSeek API (`~40–109 tok/s`) with **zero code changes**. |
| **Single-GPU Backpressure** | Producer-consumer `asyncio.Queue(maxsize=10)` with a single worker (`concurrency=1`) | Keeps Zalo polling responsive during slow inference while protecting `--parallel 1` local/Colab GPU servers from OOM or slot collisions. |
| **Bounded Conversation Memory** | SQLite WAL `ConversationStore` indexed on `(chat_id, id)`, sliding window (`20` msgs / `12,000` chars), `/reset` | Atomic crash-safe persistence with predictable prefill latency; stores only user prompts and final replies (never system prompts or raw search dumps). |
| **Guarded Tool-Calling Loop** | OpenAI `tools=[web_search]` + Tavily over `httpx.AsyncClient` (`SearchProvider` protocol) | Bounded `max_tool_steps=2` (forces final `tools=None` pass), 10s timeout + 1 transient retry (no retry on `4xx`), 500-char snippet cap, `<web_results>` untrusted-data framing, and graceful fallback on `SearchError`. |
| **Zalo Platform Hardening** | Live `/getMe` bot-name lookup, anywhere-in-message `@mention` stripping, `split_text(2000)`, silenced `httpx` logs | Respects Zalo's 2,000-char `sendMessage` cap without truncating stored memory, handles real group `@mention` placement, and prevents `BOT_TOKEN` URL leaks in logs. |
| **Editable Persona & Time** | `prompts/persona.md` (`PERSONA_PATH` with built-in fallback) + dynamic `Asia/Ho_Chi_Minh` weekday/timestamp | Fast persona iteration via `uv run zalo_grok_cli` without touching Python code. |

---

## Project Layout

```text
src/zalo_grok/
├── config/
│   ├── logging.py      # Centralized logging (silences httpx/httpcore URL token leaks)
│   └── settings.py     # Fail-fast typed pydantic-settings configuration
├── core/
│   ├── chat.py         # Orchestration, Generator/SearchProvider protocols, bounded tool loop
│   ├── dedupe.py       # Bounded in-memory message_id deduplicator
│   ├── echo.py         # Minimal echo handler from M1 baseline
│   ├── models.py       # Frozen dataclasses (Incoming/Outgoing, ChatMessage, ToolCall, SearchResult)
│   ├── prompts.py      # Persona loader, live timestamp system prompt, <web_results> formatter
│   └── store.py        # SQLite WAL conversation store with sliding window
├── llm/
│   └── client.py       # Async OpenAI-compatible wrapper with tool-call serialization & tok/s logging
├── tools/
│   └── search.py       # Async Tavily REST client (10s timeout, 1 retry on 5xx/network, 500-char cap)
├── transport/
│   └── zalo.py         # Async Zalo Bot Platform client, defensive parser, @mention stripper, chunker
├── cli.py              # Local terminal chat transport (uv run zalo_grok_cli)
├── errors.py           # Domain exception hierarchy (BotError -> Config/Transport/Auth/LLM/Search)
└── main.py             # Async poller + single-worker queue entrypoint (uv run zalo_grok)

prompts/
└── persona.md          # Editable assistant persona

tests/                  # 41 fast deterministic unit tests (zero network calls)
```

---

## Quickstart

### 1. Install dependencies
Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/).

```bash
cp .env.example .env
# Edit .env with your BOT_TOKEN, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (and optional SEARCH_API_KEY)
uv sync
```

### 2. Run locally in terminal mode (no Zalo polling required)
```bash
uv run zalo_grok_cli
```
Commands: `/reset` clears conversation memory; `/quit` or `/exit` exits.

### 3. Run the Zalo Bot Platform daemon
```bash
uv run zalo_grok
```
- Supports private DMs and group `@mention` chats (bot display name is fetched automatically via `/getMe` on startup).
- Send `/reset` in any chat to clear that chat's SQLite history.
- Leave `SEARCH_API_KEY` empty to run cleanly with web search disabled.

---

## Development & Verification

All 41 unit tests use in-memory SQLite and mocked transports (`httpx.MockTransport` / scripted fakes) and finish in `<0.2s` with zero external network calls:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```
