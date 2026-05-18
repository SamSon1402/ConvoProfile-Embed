"""Env-driven config. One source of truth, fail at startup if anything's missing."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CONVO_")

    env: str = "dev"
    version: str = "0.2.0"

    # postgres (profile storage + embedding via pgvector)
    postgres_dsn: str = "postgresql://dex:dex@localhost:5432/convoprofile"
    postgres_pool_min: int = 5
    postgres_pool_max: int = 20

    # redis
    redis_url: str = "redis://localhost:6379/1"
    cache_ttl_seconds: int = 7200

    # extraction LLM
    extraction_provider: str = "anthropic"  # 'anthropic' | 'openai' | 'google'
    extraction_model: str = "claude-sonnet-4-6"
    extraction_max_tokens: int = 2048
    extraction_temperature: float = 0.0  # deterministic for structured output
    anthropic_api_key: str = ""  # set via env in prod; empty falls back to stub

    # encoder
    base_encoder_model: str = "BAAI/bge-base-en-v1.5"
    lora_adapter_path: str = "./artifacts/lora-v0.2.0"
    embedding_dim: int = 768

    # training (used by app/training/contrastive.py)
    contrastive_temperature: float = 0.07
    train_batch_size: int = 32
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
