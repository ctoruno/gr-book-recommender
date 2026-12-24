"""Settings, read from `.env` locally and from environment variables in production."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment variables win over `.env`, and blank values count as unset."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GRBOOKREC_",
        env_ignore_empty=True,
        extra="ignore",
    )

    data_dir: Path = Path("data")
