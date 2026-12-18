"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Hindsight Cloud, Groq LLM, and local SQLite ledger."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hindsight_url: str = Field(default="https://api.hindsight.vectorize.io")
    hindsight_api_key: str = Field(default="")
    bank_id: str = Field(default="incident-memory-agent")

    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_model: str = Field(default="openai/gpt-oss-120b")

    ledger_db_path: str = Field(default="data/ledger.db")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
