"""Configuration and model pricing metadata for ServiceMate."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


# Published / reference pricing (USD per 1M tokens) used for Task 5 monthly cost estimation.
# Free-tier keys cost $0 during dev; these rates model production cost at scale.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-flash-lite-latest": {"input": 0.075, "output": 0.30},
    "gemini-flash-latest": {"input": 0.15, "output": 0.60},
    "gemini-3.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.5-flash-lite": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.75},
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "qwen/qwen3.8-27b": {"input": 0.15, "output": 0.60},
    "mock-primary": {"input": 0.15, "output": 0.60},
    "mock-fast": {"input": 0.05, "output": 0.08},
}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    provider: str = os.getenv("SERVICEMATE_PROVIDER", "groq").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model_primary: str = os.getenv("GEMINI_MODEL_PRIMARY", "gemini-flash-lite-latest")
    gemini_model_fast: str = os.getenv("GEMINI_MODEL_FAST", "gemini-flash-lite-latest")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model_primary: str = os.getenv("GROQ_MODEL_PRIMARY", "openai/gpt-oss-120b")
    groq_model_fast: str = os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    lmstudio_base_url: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    lmstudio_model_primary: str = os.getenv("LMSTUDIO_MODEL_PRIMARY", "auto")
    lmstudio_model_fast: str = os.getenv("LMSTUDIO_MODEL_FAST", "auto")
    db_path: Path = PROJECT_ROOT / os.getenv("SERVICEMATE_DB_PATH", "data/servicemate.db")
    log_path: Path = PROJECT_ROOT / os.getenv("SERVICEMATE_LOG_PATH", "logs/servicemate_runs.jsonl")
    token_budget: int = int(os.getenv("SERVICEMATE_TOKEN_BUDGET", "4000"))
    reserved_output_tokens: int = int(os.getenv("SERVICEMATE_RESERVED_OUTPUT_TOKENS", "500"))
    max_rpm: int = int(os.getenv("SERVICEMATE_MAX_RPM", "25"))


def get_settings() -> Settings:
    """Return fresh settings instance reflecting current environment."""
    return Settings(
        provider=os.getenv("SERVICEMATE_PROVIDER", "groq").lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model_primary=os.getenv("GEMINI_MODEL_PRIMARY", "gemini-flash-lite-latest"),
        gemini_model_fast=os.getenv("GEMINI_MODEL_FAST", "gemini-flash-lite-latest"),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model_primary=os.getenv("GROQ_MODEL_PRIMARY", "openai/gpt-oss-120b"),
        groq_model_fast=os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b"),
        lmstudio_base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        lmstudio_model_primary=os.getenv("LMSTUDIO_MODEL_PRIMARY", "auto"),
        lmstudio_model_fast=os.getenv("LMSTUDIO_MODEL_FAST", "auto"),
        db_path=PROJECT_ROOT / os.getenv("SERVICEMATE_DB_PATH", "data/servicemate.db"),
        log_path=PROJECT_ROOT / os.getenv("SERVICEMATE_LOG_PATH", "logs/servicemate_runs.jsonl"),
        token_budget=int(os.getenv("SERVICEMATE_TOKEN_BUDGET", "4000")),
        reserved_output_tokens=int(os.getenv("SERVICEMATE_RESERVED_OUTPUT_TOKENS", "500")),
        max_rpm=int(os.getenv("SERVICEMATE_MAX_RPM", "25")),
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost from measured tokens and model pricing table."""
    rates = MODEL_PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
    return round(
        (input_tokens / 1_000_000.0) * rates["input"]
        + (output_tokens / 1_000_000.0) * rates["output"],
        8,
    )
