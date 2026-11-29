import pytest

from zalo_grok.config.settings import load_settings
from zalo_grok.errors import ConfigError


def test_default_values(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.setenv("BOT_TOKEN", "placeholder")
    assert load_settings().app_env == "dev"
    assert load_settings().log_level == "INFO"


def test_valid_env_var(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("BOT_TOKEN", "placeholder")
    assert load_settings().app_env == "prod"
    assert load_settings().log_level == "DEBUG"


def test_invalid_log_level(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOG_LEVEL", "banana")
    monkeypatch.setenv("BOT_TOKEN", "placeholder")
    with pytest.raises(ConfigError):
        load_settings()


def test_missing_bot_token(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BOT_TOKEN", raising=False)
    with pytest.raises(ConfigError):
        load_settings()
