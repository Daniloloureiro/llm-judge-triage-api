from __future__ import annotations

import time

from triage_api.config import Settings
from triage_api.guardrails import DeterministicGuardrailEngine
from triage_api.judge import (
    BaseLLMJudge,
    DeterministicHeuristicJudge,
    JudgeExecutionError,
)
from triage_api.repository import TriageRepository
from triage_api.schemas import TriageDecisionResponse, TriageRequest


class TriageOrchestrator:
    """Coordinates deterministic pre-checks, LLM-as-a-Judge inference, HA fallback, and SQL persistence."""

    def __init__(
        self,
        *,
        settings: Settings,
        primary_judge: BaseLLMJudge,
        fallback_judge: BaseLLMJudge | None = None,
        guardrails: DeterministicGuardrailEngine | None = None,
    ) -> None:
        self.settings = settings
        self.primary_judge = primary_judge
        self.fallback_judge = fallback_judge or DeterministicHeuristicJudge()
        self.guardrails = guardrails or DeterministicGuardrailEngine(
            min_confidence=settings.min_judge_confidence
        )

    async def evaluate_and_persist(
        self,
        request: TriageRequest,
        repository: TriageRepository,
    ) -> TriageDecisionResponse:
        t0 = time.perf_counter()

        # 1. Deterministic pre-check (adversarial prompt / SQLi interception)
        pre_outcome = self.guardrails.pre_screen(request)
        if pre_outcome is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            record = repository.save_decision(
                conversation_id=request.conversation_id,
                channel=request.channel,
                customer_tier=request.customer_tier,
                intent=pre_outcome.verdict.intent.value,
                priority=pre_outcome.verdict.priority.value,
                route=pre_outcome.verdict.route.value,
                confidence=pre_outcome.verdict.confidence,
                decisive_signals=pre_outcome.verdict.decisive_signals,
                rationale=pre_outcome.verdict.rationale,
                model_name="guardrail-precheck-v1",
                fallback_used=False,
                fallback_reason=None,
                guardrail_triggered=True,
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
            )
            return repository.to_response(record)

        # 2. Primary LLM-as-a-Judge evaluation with resilient deterministic fallback
        fallback_used = False
        fallback_reason: str | None = None
        try:
            execution = await self.primary_judge.evaluate(request)
        except JudgeExecutionError as exc:
            fallback_used = True
            fallback_reason = str(exc)[:250]
            execution = await self.fallback_judge.evaluate(request)

        # 3. Deterministic post-validation (SLA & confidence enforcement)
        post_outcome = self.guardrails.post_validate(request, execution.verdict)
        final_verdict = post_outcome.verdict
        cost_usd = self.settings.estimate_cost_usd(
            execution.prompt_tokens, execution.completion_tokens
        )

        # 4. Relational audit persistence
        record = repository.save_decision(
            conversation_id=request.conversation_id,
            channel=request.channel,
            customer_tier=request.customer_tier,
            intent=final_verdict.intent.value,
            priority=final_verdict.priority.value,
            route=final_verdict.route.value,
            confidence=final_verdict.confidence,
            decisive_signals=final_verdict.decisive_signals,
            rationale=final_verdict.rationale,
            model_name=execution.model_name,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            guardrail_triggered=post_outcome.guardrail_triggered,
            latency_ms=execution.latency_ms,
            prompt_tokens=execution.prompt_tokens,
            completion_tokens=execution.completion_tokens,
            estimated_cost_usd=cost_usd,
        )
        return repository.to_response(record)
