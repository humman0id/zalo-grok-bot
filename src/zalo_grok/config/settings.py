from typing import Literal

from pydantic import Field, SecretStr, ValidationError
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
    persona_path: str = "prompts/persona.md"
    show_stats: bool = True
    compact_max_chars: int = 24000
    mcp_config_path: str = "mcp_servers.json"
    owner_user_ids: str = ""
    max_tool_steps: int = Field(default=5, ge=1)
    max_tool_output_chars: int = Field(default=40000, ge=100)
    vision_enabled: bool = False
    google_client_id: str = ""
    google_client_secret: SecretStr | None = None
    oauth_public_base_url: str = ""
    oauth_encryption_key: SecretStr | None = None
    oauth_host: str = "127.0.0.1"
    oauth_port: int = Field(default=8080, ge=1, le=65535)
    google_oauth_scopes: str = (
        "https://www.googleapis.com/auth/drive.readonly "
        "https://www.googleapis.com/auth/calendar.readonly "
        "https://www.googleapis.com/auth/gmail.readonly"
    )

    def oauth_configured(self) -> bool:
        return bool(
            self.google_client_id.strip()
            and self.google_client_secret is not None
            and self.google_client_secret.get_secret_value().strip()
            and self.oauth_public_base_url.strip()
            and self.oauth_encryption_key is not None
            and self.oauth_encryption_key.get_secret_value().strip()
        )


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigError("Invalid configuration") from exc
