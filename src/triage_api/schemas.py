from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class IntentCategory(StrEnum):
    BILLING = "billing"
    TECHNICAL_SUPPORT = "technical_support"
    SECURITY_INCIDENT = "security_incident"
    SALES_INQUIRY = "sales_inquiry"
    GENERAL_QUESTION = "general_question"


class PriorityLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ActionRoute(StrEnum):
    AUTOMATED_AGENT = "automated_agent"
    SPECIALIST_QUEUE = "specialist_queue"
    HUMAN_ESCALATION = "human_escalation"
    SECURITY_DESK = "security_desk"


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(..., min_length=1, max_length=4000)


class TriageRequest(BaseModel):
    conversation_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["conv-blip-9842"],
    )
    channel: str = Field(default="whatsapp", max_length=64, examples=["whatsapp", "webchat"])
    customer_tier: Literal["free", "pro", "enterprise"] = "pro"
    messages: list[ConversationTurn] = Field(..., min_length=1, max_length=30)


class JudgeVerdict(BaseModel):
    """Structured output contract enforced on LLM-as-a-Judge responses."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    intent: IntentCategory
    priority: PriorityLevel
    route: ActionRoute
    confidence: float = Field(..., ge=0.0, le=1.0)
    decisive_signals: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("decisive_signals", "signals"),
    )
    rationale: str = Field(..., min_length=3, max_length=1000)


class TriageDecisionResponse(BaseModel):
    id: int
    conversation_id: str
    channel: str
    customer_tier: str
    intent: IntentCategory
    priority: PriorityLevel
    route: ActionRoute
    confidence: float
    decisive_signals: list[str]
    rationale: str
    model_name: str
    fallback_used: bool
    fallback_reason: str | None
    guardrail_triggered: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    created_at: datetime


class RouteDistributionItem(BaseModel):
    route: str
    count: int
    share_pct: float


class AnalyticsOverviewResponse(BaseModel):
    total_evaluations: int
    fallback_count: int
    fallback_rate_pct: float
    guardrail_override_count: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    total_estimated_cost_usd: float
    route_distribution: list[RouteDistributionItem]


class ModelAnalyticsRow(BaseModel):
    model_name: str
    evaluations: int
    avg_latency_ms: float
    avg_confidence: float
    fallback_rate_pct: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
