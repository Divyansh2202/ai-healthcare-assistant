"""Settings and runtime-overridable LLM configuration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    """Per-request LLM configuration.

    The brief requires these to be configurable at runtime, so every field is
    overridable on a single /chat call without redeploying. Defaults come from
    the environment (see Settings.default_llm_config).
    """

    model_config = {"extra": "forbid"}

    model: str = Field(default="gemini-3.5-flash")
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, ge=1, le=65536)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    # 0 disables reasoning. Measured on this workload: leaving it on cost 189
    # thinking tokens to produce a 7-token reply and pushed TTFT past 13s on
    # some models. Intake questions do not need reasoning; the summary call
    # may, so this is per-request.
    thinking_budget: int | None = Field(default=0, ge=0, le=24576)
    # Structured output is only ever applied to calls that have NO tools
    # attached -- see llm/gemini.py for why.
    response_schema: dict[str, Any] | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""

    database_url: str = "postgresql+psycopg://healthcare:healthcare@localhost:5432/healthcare"
    redis_url: str = "redis://localhost:6379/0"

    # Model defaults (overridable per request)
    llm_model: str = "gemini-3.5-flash"
    # Tried in order when the primary returns 503/UNAVAILABLE. The 3.x models
    # shed load under demand spikes; without this a demo dies on a transient.
    llm_fallback_models: str = "gemini-3.6-flash,gemini-3-flash-preview,gemini-flash-latest"
    llm_temperature: float = 0.4
    llm_max_output_tokens: int = 2048
    llm_frequency_penalty: float | None = None
    llm_thinking_budget: int | None = 0
    # Explicit provider-side caching of the system prompt + tool schemas.
    # Silently unavailable on free-tier keys; the app degrades to sending the
    # prefix inline. Set false to skip the probe entirely.
    prefix_cache_enabled: bool = True

    # Agent ceilings. Without these one bad turn can loop the bill upward.
    max_agent_steps: int = 8
    max_tool_calls_per_turn: int = 10

    # Memory
    working_memory_ttl_seconds: int = 1800
    # Messages, not turns -- one exchange with tool calls is 4+ messages, so
    # this is roughly a dozen exchanges. It was named history_max_turns, which
    # overstated the retained conversation by about 4x.
    history_max_messages: int = 40

    # Tracing is optional. With no keys the app runs identically, just untraced.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    # Langfuse's own docs use LANGFUSE_BASE_URL; accept either spelling rather
    # than silently ignoring the one a reviewer copies from their dashboard.
    langfuse_base_url: str = ""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def langfuse_url(self) -> str:
        return self.langfuse_base_url or self.langfuse_host

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    def default_llm_config(self) -> LLMConfig:
        return LLMConfig(
            model=self.llm_model,
            temperature=self.llm_temperature,
            max_output_tokens=self.llm_max_output_tokens,
            frequency_penalty=self.llm_frequency_penalty,
            thinking_budget=self.llm_thinking_budget,
        )


settings = Settings()
