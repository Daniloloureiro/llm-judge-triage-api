from __future__ import annotations

import json
import math

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from triage_api.database import DecisionRecord
from triage_api.schemas import (
    AnalyticsOverviewResponse,
    ModelAnalyticsRow,
    RouteDistributionItem,
    TriageDecisionResponse,
)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(sorted_values[lower], 3)
    weight = rank - lower
    interpolated = sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    return round(interpolated, 3)


class TriageRepository:
    """Data-access and analytical SQL queries for triage audit telemetry."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_decision(
        self,
        *,
        conversation_id: str,
        channel: str,
        customer_tier: str,
        intent: str,
        priority: str,
        route: str,
        confidence: float,
        decisive_signals: list[str],
        rationale: str,
        model_name: str,
        fallback_used: bool,
        fallback_reason: str | None,
        guardrail_triggered: bool,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
    ) -> DecisionRecord:
        record = DecisionRecord(
            conversation_id=conversation_id,
            channel=channel,
            customer_tier=customer_tier,
            intent=intent,
            priority=priority,
            route=route,
            confidence=confidence,
            decisive_signals_json=json.dumps(decisive_signals),
            rationale=rationale,
            model_name=model_name,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            guardrail_triggered=guardrail_triggered,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    @staticmethod
    def to_response(record: DecisionRecord) -> TriageDecisionResponse:
        return TriageDecisionResponse(
            id=record.id,
            conversation_id=record.conversation_id,
            channel=record.channel,
            customer_tier=record.customer_tier,
            intent=record.intent,
            priority=record.priority,
            route=record.route,
            confidence=record.confidence,
            decisive_signals=record.decisive_signals,
            rationale=record.rationale,
            model_name=record.model_name,
            fallback_used=record.fallback_used,
            fallback_reason=record.fallback_reason,
            guardrail_triggered=record.guardrail_triggered,
            latency_ms=record.latency_ms,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
            created_at=record.created_at,
        )

    def list_recent(self, limit: int = 20, route: str | None = None) -> list[TriageDecisionResponse]:
        stmt = select(DecisionRecord).order_by(DecisionRecord.id.desc()).limit(limit)
        if route:
            stmt = stmt.where(DecisionRecord.route == route)
        rows = self.session.scalars(stmt).all()
        return [self.to_response(r) for r in rows]

    def get_by_id(self, decision_id: int) -> TriageDecisionResponse | None:
        record = self.session.get(DecisionRecord, decision_id)
        return self.to_response(record) if record else None

    def get_overview_analytics(self) -> AnalyticsOverviewResponse:
        summary_sql = text(
            """
            SELECT
                COUNT(*) AS total_evaluations,
                COALESCE(SUM(CASE WHEN fallback_used THEN 1 ELSE 0 END), 0) AS fallback_count,
                COALESCE(SUM(CASE WHEN guardrail_triggered THEN 1 ELSE 0 END), 0) AS guardrail_count,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd
            FROM triage_decisions
            """
        )
        row = self.session.execute(summary_sql).mappings().one()
        total = int(row["total_evaluations"])
        fallback_count = int(row["fallback_count"])
        fallback_rate = round((fallback_count / total) * 100.0, 2) if total > 0 else 0.0

        latencies = list(
            self.session.scalars(
                select(DecisionRecord.latency_ms).order_by(DecisionRecord.latency_ms.asc())
            ).all()
        )

        route_sql = text(
            """
            SELECT route, COUNT(*) AS cnt
            FROM triage_decisions
            GROUP BY route
            ORDER BY cnt DESC, route ASC
            """
        )
        route_rows = self.session.execute(route_sql).mappings().all()
        distribution = [
            RouteDistributionItem(
                route=str(r["route"]),
                count=int(r["cnt"]),
                share_pct=round((int(r["cnt"]) / total) * 100.0, 2) if total > 0 else 0.0,
            )
            for r in route_rows
        ]

        return AnalyticsOverviewResponse(
            total_evaluations=total,
            fallback_count=fallback_count,
            fallback_rate_pct=fallback_rate,
            guardrail_override_count=int(row["guardrail_count"]),
            avg_latency_ms=round(float(row["avg_latency_ms"]), 3),
            p50_latency_ms=_percentile(latencies, 50.0),
            p95_latency_ms=_percentile(latencies, 95.0),
            total_tokens=int(row["total_tokens"]),
            total_estimated_cost_usd=round(float(row["total_cost_usd"]), 8),
            route_distribution=distribution,
        )

    def get_model_analytics(self) -> list[ModelAnalyticsRow]:
        sql = text(
            """
            SELECT
                model_name,
                COUNT(*) AS evaluations,
                AVG(latency_ms) AS avg_latency_ms,
                AVG(confidence) AS avg_confidence,
                (SUM(CASE WHEN fallback_used THEN 1.0 ELSE 0.0 END) / COUNT(*)) * 100.0 AS fallback_rate_pct,
                SUM(prompt_tokens) AS total_prompt_tokens,
                SUM(completion_tokens) AS total_completion_tokens,
                SUM(estimated_cost_usd) AS total_cost_usd
            FROM triage_decisions
            GROUP BY model_name
            ORDER BY evaluations DESC, model_name ASC
            """
        )
        rows = self.session.execute(sql).mappings().all()
        return [
            ModelAnalyticsRow(
                model_name=str(r["model_name"]),
                evaluations=int(r["evaluations"]),
                avg_latency_ms=round(float(r["avg_latency_ms"]), 3),
                avg_confidence=round(float(r["avg_confidence"]), 3),
                fallback_rate_pct=round(float(r["fallback_rate_pct"]), 2),
                total_prompt_tokens=int(r["total_prompt_tokens"] or 0),
                total_completion_tokens=int(r["total_completion_tokens"] or 0),
                total_cost_usd=round(float(r["total_cost_usd"] or 0.0), 8),
            )
            for r in rows
        ]
