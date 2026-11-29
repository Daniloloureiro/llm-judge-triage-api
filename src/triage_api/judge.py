from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from pydantic import ValidationError

from triage_api.config import Settings
from triage_api.schemas import (
    ActionRoute,
    IntentCategory,
    JudgeVerdict,
    PriorityLevel,
    TriageRequest,
)

JUDGE_SYSTEM_PROMPT = """You are an enterprise LLM-as-a-Judge responsible for triaging customer conversations.
Analyze the conversation context, channel, and customer tier, and return ONLY a valid JSON object matching this exact schema:
{
  "intent": "billing" | "technical_support" | "security_incident" | "sales_inquiry" | "general_question",
  "priority": "low" | "medium" | "high" | "critical",
  "route": "automated_agent" | "specialist_queue" | "human_escalation" | "security_desk",
  "confidence": <float between 0.0 and 1.0>,
  "decisive_signals": [<short snake_case evidence strings>],
  "rationale": "<concise technical justification in 1-2 sentences>"
}
Do not wrap the JSON in markdown fences or add extra commentary."""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RawJudgeExecution:
    verdict: JudgeVerdict
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class JudgeExecutionError(RuntimeError):
    """Raised when an upstream LLM endpoint times out, fails HTTP, or violates the JSON schema."""


class BaseLLMJudge(ABC):
    @abstractmethod
    async def evaluate(self, request: TriageRequest) -> RawJudgeExecution:
        raise NotImplementedError


def parse_judge_json(raw_text: str) -> JudgeVerdict:
    cleaned = _FENCE_RE.sub("", raw_text.strip())
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JudgeExecutionError(f"Invalid JSON returned by LLM: {exc}") from exc

    if not isinstance(payload, dict):
        raise JudgeExecutionError("Expected JSON object at root of LLM response")

    try:
        return JudgeVerdict.model_validate(payload)
    except ValidationError as exc:
        raise JudgeExecutionError(f"Schema validation failed: {exc.errors()[0]['msg']}") from exc


class DeterministicHeuristicJudge(BaseLLMJudge):
    """Rule-based deterministic judge used both for zero-key local evaluation and HA fallback."""

    model_name = "deterministic-heuristic-v1"

    async def evaluate(self, request: TriageRequest) -> RawJudgeExecution:
        t0 = time.perf_counter()
        text = " ".join(m.content.lower() for m in request.messages if m.role == "user")
        signals: list[str] = [f"tier_{request.customer_tier}"]

        if any(k in text for k in ("hacked", "breach", "phishing", "leaked", "fraude", "invadida")):
            intent = IntentCategory.SECURITY_INCIDENT
            priority = PriorityLevel.CRITICAL
            route = ActionRoute.SECURITY_DESK
            confidence = 0.94
            signals.append("security_keyword_match")
            rationale = "Detected security-compromise indicators requiring immediate security desk review."
        elif any(k in text for k in ("invoice", "refund", "charge", "boleto", "fatura", "pix", "billing")):
            intent = IntentCategory.BILLING
            priority = PriorityLevel.HIGH if request.customer_tier == "enterprise" else PriorityLevel.MEDIUM
            route = ActionRoute.SPECIALIST_QUEUE if "refund" in text or "estorno" in text else ActionRoute.AUTOMATED_AGENT
            confidence = 0.86
            signals.append("billing_keyword_match")
            rationale = "Identified billing or payment inquiry suitable for structured financial workflow."
        elif any(k in text for k in ("500", "timeout", "api", "webhook", "bug", "outage", "erro", "offline")):
            intent = IntentCategory.TECHNICAL_SUPPORT
            priority = PriorityLevel.CRITICAL if "outage" in text else PriorityLevel.HIGH
            route = ActionRoute.SPECIALIST_QUEUE
            confidence = 0.88
            signals.append("technical_symptom_match")
            rationale = "Detected API/service degradation symptoms requiring engineering support queue."
        elif any(k in text for k in ("pricing", "plan", "quote", "enterprise", "demo", "contratar")):
            intent = IntentCategory.SALES_INQUIRY
            priority = PriorityLevel.MEDIUM
            route = ActionRoute.SPECIALIST_QUEUE
            confidence = 0.84
            signals.append("commercial_intent_match")
            rationale = "Commercial expansion or pricing inquiry routed to sales specialist queue."
        else:
            intent = IntentCategory.GENERAL_QUESTION
            priority = PriorityLevel.LOW
            route = ActionRoute.AUTOMATED_AGENT
            confidence = 0.79
            signals.append("standard_faq_pattern")
            rationale = "General informational request safely handled by automated conversational agent."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RawJudgeExecution(
            verdict=JudgeVerdict(
                intent=intent,
                priority=priority,
                route=route,
                confidence=confidence,
                decisive_signals=signals,
                rationale=rationale,
            ),
            model_name=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
        )


class OpenAICompatibleJudge(BaseLLMJudge):
    """Async client compatible with vLLM, Gemini OpenAI API, Ollama, and OpenAI /chat/completions."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._external_client = http_client

    def _build_user_payload(self, request: TriageRequest) -> str:
        serialized = {
            "conversation_id": request.conversation_id,
            "channel": request.channel,
            "customer_tier": request.customer_tier,
            "messages": [m.model_dump() for m in request.messages],
        }
        return json.dumps(serialized, ensure_ascii=False)

    async def evaluate(self, request: TriageRequest) -> RawJudgeExecution:
        headers = {"Content-Type": "application/json"}
        if self.settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"

        body = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_payload(request)},
            ],
        }

        url = f"{self.settings.openai_base_url}/chat/completions"
        t0 = time.perf_counter()

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    url, json=body, headers=headers, timeout=self.settings.llm_timeout_seconds
                )
            else:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise JudgeExecutionError(f"Upstream LLM request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise JudgeExecutionError(f"Malformed OpenAI-compatible payload: {exc}") from exc

        verdict = parse_judge_json(content)
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        return RawJudgeExecution(
            verdict=verdict,
            model_name=str(data.get("model") or self.settings.llm_model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
