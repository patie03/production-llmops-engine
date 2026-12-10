"""Typed settings & environment validation (pydantic-settings).

Every value can come from the environment or a local .env file.
Secrets are SecretStr, so they never show up in logs, reprs or error messages.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM -------------------------------------------------------------
    openai_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    # USD per 1M tokens (gpt-4o-mini list price). Used for per-request cost attribution.
    llm_input_cost_per_1m: float = 0.15
    llm_output_cost_per_1m: float = 0.60

    # --- Redis semantic cache --------------------------------------------
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    semantic_cache_threshold: float = Field(default=0.95, description="cosine SIMILARITY needed for a hit")
    cache_ttl_seconds: int = 86_400
    cache_index_name: str = "llmops:cache-idx"
    cache_key_prefix: str = "llmops:cache:"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str | None = None  # where the ONNX model is stored (baked into the Docker image)

    # --- Langfuse tracing --------------------------------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "https://cloud.langfuse.com"

    app_env: str = "local"

    @field_validator("semantic_cache_threshold")
    @classmethod
    def _threshold_is_a_similarity(cls, v: float) -> float:
        # A value like 0.05 almost certainly means someone passed a DISTANCE by mistake.
        if not 0.5 <= v <= 1.0:
            raise ValueError("SEMANTIC_CACHE_THRESHOLD is a cosine SIMILARITY in [0.5, 1.0], e.g. 0.95")
        return v

    @field_validator("langfuse_host", "langfuse_public_key")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip().rstrip("/")

    @property
    def max_cosine_distance(self) -> float:
        """RediSearch returns COSINE *distance* = 1 - similarity. Hit iff distance <= this."""
        return round(1.0 - self.semantic_cache_threshold, 6)

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key.get_secret_value().strip())

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
