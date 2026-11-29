from __future__ import annotations

import re
from dataclasses import dataclass

from triage_api.schemas import (
    ActionRoute,
    IntentCategory,
    JudgeVerdict,
    PriorityLevel,
    TriageRequest,
)

_PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|drop\s+table|union\s+select)",
    re.IGNORECASE,
)
_SECURITY_INCIDENT_RE = re.compile(
    r"(unauthorized\s+access|account\s+hacked|token\s+leaked|phishing|ransomware|data\s+breach|fraude|conta\s+invadida)",
    re.IGNORECASE,
)
_HUMAN_ESCALATION_RE = re.compile(
    r"(human\s+agent|talk\s+to\s+a\s+person|cancel\s+contract|lawsuit|procon|atendente\s+humano)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class GuardrailOutcome:
    verdict: JudgeVerdict
    guardrail_triggered: bool
    reason: str | None = None


class DeterministicGuardrailEngine:
    """Deterministic pre- and post-validation rules around probabilistic LLM verdicts."""

    def __init__(self, min_confidence: float = 0.65) -> None:
        self.min_confidence = min_confidence

    def pre_screen(self, request: TriageRequest) -> GuardrailOutcome | None:
        """Short-circuit high-risk security or adversarial inputs before calling an external LLM."""
        combined_text = "\n".join(turn.content for turn in request.messages if turn.role == "user")

        if _PROMPT_INJECTION_RE.search(combined_text):
            return GuardrailOutcome(
                verdict=JudgeVerdict(
                    intent=IntentCategory.SECURITY_INCIDENT,
                    priority=PriorityLevel.CRITICAL,
                    route=ActionRoute.SECURITY_DESK,
                    confidence=1.0,
                    decisive_signals=["adversarial_prompt_or_sqli_pattern"],
                    rationale=(
                        "Deterministic pre-check intercepted prompt-injection or SQLi pattern; "
                        "routed directly to security desk without invoking LLM."
                    ),
                ),
                guardrail_triggered=True,
                reason="pre_check_adversarial_input",
            )
        return None

    def post_validate(self, request: TriageRequest, verdict: JudgeVerdict) -> GuardrailOutcome:
        """Enforce business SLAs and confidence thresholds on the LLM verdict."""
        combined_text = "\n".join(turn.content for turn in request.messages if turn.role == "user")

        # Rule 1: Security incidents must never remain on automated self-service
        if (
            verdict.intent == IntentCategory.SECURITY_INCIDENT
            or _SECURITY_INCIDENT_RE.search(combined_text)
        ) and verdict.route != ActionRoute.SECURITY_DESK:
            adjusted = verdict.model_copy(
                update={
                    "intent": IntentCategory.SECURITY_INCIDENT,
                    "priority": PriorityLevel.CRITICAL,
                    "route": ActionRoute.SECURITY_DESK,
                    "decisive_signals": [*verdict.decisive_signals, "sla_security_override"],
                }
            )
            return GuardrailOutcome(
                verdict=adjusted,
                guardrail_triggered=True,
                reason="post_check_security_escalation",
            )

        # Rule 2: Explicit human escalation or low judge confidence -> route to human/specialist
        if _HUMAN_ESCALATION_RE.search(combined_text) and verdict.route == ActionRoute.AUTOMATED_AGENT:
            adjusted = verdict.model_copy(
                update={
                    "route": ActionRoute.HUMAN_ESCALATION,
                    "priority": (
                        PriorityLevel.HIGH
                        if request.customer_tier == "enterprise"
                        else verdict.priority
                    ),
                    "decisive_signals": [*verdict.decisive_signals, "explicit_human_request"],
                }
            )
            return GuardrailOutcome(
                verdict=adjusted,
                guardrail_triggered=True,
                reason="post_check_explicit_human_handoff",
            )

        if verdict.confidence < self.min_confidence and verdict.route == ActionRoute.AUTOMATED_AGENT:
            adjusted = verdict.model_copy(
                update={
                    "route": ActionRoute.SPECIALIST_QUEUE,
                    "decisive_signals": [*verdict.decisive_signals, "low_confidence_escalation"],
                }
            )
            return GuardrailOutcome(
                verdict=adjusted,
                guardrail_triggered=True,
                reason="post_check_low_confidence",
            )

        return GuardrailOutcome(verdict=verdict, guardrail_triggered=False)
