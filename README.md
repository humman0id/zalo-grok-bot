# Zalo Grok Bot

Personal Grok-style AI assistant for Zalo (Zalo Bot Platform + portable OpenAI-compatible open-weight inference, starting with Inkling 2 Mini on Google Colab).

> Project milestones, architecture decisions, and session logs live outside this Git repo in `../guide/`.

Local Setup:
```bash
cp .env.example .env
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```
