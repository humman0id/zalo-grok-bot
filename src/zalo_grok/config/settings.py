from typing import Literal

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from zalo_grok.errors import ConfigError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_env: Literal["dev", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    bot_token: SecretStr
    llm_base_url: str
    llm_api_key: SecretStr
    llm_model: str
    llm_timeout_s: float = 60.0
    llm_max_token: int = 4000
    db_path: str = "data/bot.db"
    search_api_key: SecretStr | None = None
    search_base_url: str | None = None
    persona_path: str = "prompts/persona.md"
    show_stats: bool = True
    compact_max_chars: int = 24000
    mcp_config_path: str = "mcp_servers.json"
    owner_user_ids: str = ""
    max_tool_steps: int = 5


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigError("Invalid configuration") from exc
