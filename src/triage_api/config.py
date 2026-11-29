from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    """Environment-driven runtime configuration with zero hardcoded secrets."""

    llm_provider: str = "mock"
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = ""
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_timeout_seconds: float = 15.0
    llm_temperature: float = 0.0
    min_judge_confidence: float = 0.65
    database_url: str = "sqlite:///./triage_audit.db"
    cost_per_1m_prompt_tokens: float = 0.15
    cost_per_1m_completion_tokens: float = 0.60

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "mock").strip().lower(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "15.0")),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            min_judge_confidence=float(os.getenv("MIN_JUDGE_CONFIDENCE", "0.65")),
            database_url=os.getenv("DATABASE_URL", "sqlite:///./triage_audit.db"),
            cost_per_1m_prompt_tokens=float(os.getenv("COST_PER_1M_PROMPT_TOKENS", "0.15")),
            cost_per_1m_completion_tokens=float(
                os.getenv("COST_PER_1M_COMPLETION_TOKENS", "0.60")
            ),
        )

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        prompt_cost = (prompt_tokens / 1_000_000.0) * self.cost_per_1m_prompt_tokens
        completion_cost = (completion_tokens / 1_000_000.0) * self.cost_per_1m_completion_tokens
        return round(prompt_cost + completion_cost, 8)
