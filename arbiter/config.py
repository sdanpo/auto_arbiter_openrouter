from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml_defaults() -> dict:
    yaml_path = Path(__file__).parent.parent / "config.yaml"
    if yaml_path.exists():
        with yaml_path.open() as f:
            return yaml.safe_load(f) or {}
    return {}


_yaml = _load_yaml_defaults()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str = Field(default="")  # Not required — proxy uses Claude Code's auth
    openrouter_api_key: str = Field(default="")

    anthropic_model: str = Field(default=_yaml.get("anthropic_model", "claude-sonnet-4-6"))
    openrouter_model: str = Field(default=_yaml.get("openrouter_model", "anthropic/claude-sonnet-4-6"))

    listen_host: str = Field(default=_yaml.get("listen_host", "127.0.0.1"))
    listen_port: int = Field(default=_yaml.get("listen_port", 8080))

    proactive_threshold: float = Field(default=_yaml.get("proactive_threshold", 0.05))
    recovery_hysteresis_seconds: int = Field(default=_yaml.get("recovery_hysteresis_seconds", 30))

    state_file: str = Field(default=_yaml.get("state_file", "~/.auto_arbiter_state.json"))
    debug_log: bool = Field(default=_yaml.get("debug_log", False))

    @property
    def state_file_path(self) -> Path:
        return Path(self.state_file).expanduser()


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
