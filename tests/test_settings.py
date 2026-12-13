import pytest

from zalo_grok.config.settings import load_settings
from zalo_grok.errors import ConfigError


def _set_required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_TOKEN", "placeholder")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "inkling-2-mini")


def test_default_values(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKEN", raising=False)
    monkeypatch.delenv("MAX_TOOL_STEPS", raising=False)
    monkeypatch.delenv("MAX_TOOL_OUTPUT_CHARS", raising=False)
    _set_required_env(monkeypatch)

    settings = load_settings()
    assert settings.app_env == "dev"
    assert settings.log_level == "INFO"
    assert settings.llm_timeout_s == 60.0
    assert settings.llm_max_token == 4000
    assert settings.max_tool_steps == 5
    assert settings.max_tool_output_chars == 40000


def test_valid_env_var(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _set_required_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = load_settings()
    assert settings.app_env == "prod"
    assert settings.log_level == "DEBUG"


def test_invalid_log_level(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _set_required_env(monkeypatch)
    monkeypatch.setenv("LOG_LEVEL", "banana")
    with pytest.raises(ConfigError):
        load_settings()


@pytest.mark.parametrize(
    ("env_key", "bad_value"),
    [("MAX_TOOL_STEPS", "0"), ("MAX_TOOL_OUTPUT_CHARS", "50")],
)
def test_invalid_tool_budget_settings(monkeypatch, tmp_path, env_key, bad_value):
    monkeypatch.chdir(tmp_path)
    _set_required_env(monkeypatch)
    monkeypatch.setenv(env_key, bad_value)
    with pytest.raises(ConfigError):
        load_settings()


@pytest.mark.parametrize(
    "missing_key",
    ["BOT_TOKEN", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"],
)
def test_missing_required_var(monkeypatch, tmp_path, missing_key):
    monkeypatch.chdir(tmp_path)
    _set_required_env(monkeypatch)
    monkeypatch.delenv(missing_key, raising=False)
    with pytest.raises(ConfigError):
        load_settings()
