"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for Hindsight Cloud, Groq LLM, and local SQLite ledger."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hindsight_url: str = Field(default="https://api.hindsight.vectorize.io")
    hindsight_api_key: SecretStr = Field(default=SecretStr(""))
    bank_id: str = Field(default="incident-memory-agent")

    llm_api_key: SecretStr = Field(default=SecretStr(""))
    llm_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_model: str = Field(default="openai/gpt-oss-120b")

    ledger_db_path: str = Field(default="data/ledger.db")

    min_semantic_score: float = Field(default=0.72)
    min_keyword_score: float = Field(default=8.0)

    api_key: SecretStr = Field(default=SecretStr(""))
    cors_origins: str = Field(default="http://localhost:8501,http://127.0.0.1:8501")
    rate_limit: str = Field(default="60/minute")

    @field_validator("ledger_db_path")
    @classmethod
    def anchor_ledger_db_path(cls, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            return str((PROJECT_ROOT / path).resolve())
        return str(path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
