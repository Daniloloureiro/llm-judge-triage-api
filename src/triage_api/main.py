from __future__ import annotations

from collections.abc import Generator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from triage_api import __version__
from triage_api.config import Settings
from triage_api.database import build_engine_and_sessionmaker
from triage_api.judge import BaseLLMJudge, DeterministicHeuristicJudge, OpenAICompatibleJudge
from triage_api.repository import TriageRepository
from triage_api.schemas import (
    ActionRoute,
    AnalyticsOverviewResponse,
    ModelAnalyticsRow,
    TriageDecisionResponse,
    TriageRequest,
)
from triage_api.service import TriageOrchestrator


def build_primary_judge(settings: Settings) -> BaseLLMJudge:
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleJudge(settings=settings)
    return DeterministicHeuristicJudge()


def get_session(request: Request) -> Generator[Session, None, None]:
    session: Session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_repository(
    session: Annotated[Session, Depends(get_session)],
) -> TriageRepository:
    return TriageRepository(session)


def get_orchestrator(request: Request) -> TriageOrchestrator:
    return request.app.state.orchestrator


RepoDep = Annotated[TriageRepository, Depends(get_repository)]
OrchestratorDep = Annotated[TriageOrchestrator, Depends(get_orchestrator)]


def create_app(
    settings: Settings | None = None,
    primary_judge: BaseLLMJudge | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    engine, session_factory = build_engine_and_sessionmaker(cfg.database_url)
    judge = primary_judge or build_primary_judge(cfg)
    orchestrator = TriageOrchestrator(settings=cfg, primary_judge=judge)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.orchestrator = orchestrator
        yield
        engine.dispose()

    app = FastAPI(
        title="LLM-as-a-Judge Triage & SQL Analytics API",
        version=__version__,
        description=(
            "Production-grade conversational triage microservice combining OpenAI/vLLM-compatible "
            "LLM-as-a-Judge structured outputs, deterministic guardrails/fallback, and SQL observability."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.orchestrator = orchestrator

    @app.get("/health", tags=["System"])
    def health_check(request: Request) -> dict[str, str]:
        active_cfg: Settings = request.app.state.settings
        return {
            "status": "ok",
            "version": __version__,
            "llm_provider": active_cfg.llm_provider,
        }

    @app.post(
        "/v1/triage/evaluate",
        response_model=TriageDecisionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Triage"],
        summary="Evaluate conversation turns with LLM-as-a-Judge + deterministic guardrails",
    )
    async def evaluate_conversation(
        payload: TriageRequest,
        repo: RepoDep,
        svc: OrchestratorDep,
    ) -> TriageDecisionResponse:
        return await svc.evaluate_and_persist(payload, repo)

    @app.get(
        "/v1/triage/decisions",
        response_model=list[TriageDecisionResponse],
        tags=["Triage"],
        summary="List persisted triage audit records",
    )
    def list_decisions(
        repo: RepoDep,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        route: Annotated[ActionRoute | None, Query()] = None,
    ) -> list[TriageDecisionResponse]:
        return repo.list_recent(limit=limit, route=route.value if route else None)

    @app.get(
        "/v1/triage/decisions/{decision_id}",
        response_model=TriageDecisionResponse,
        tags=["Triage"],
        summary="Retrieve a single triage audit record by ID",
    )
    def get_decision(
        decision_id: int,
        repo: RepoDep,
    ) -> TriageDecisionResponse:
        decision = repo.get_by_id(decision_id)
        if decision is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Decision {decision_id} not found",
            )
        return decision

    @app.get(
        "/v1/analytics/overview",
        response_model=AnalyticsOverviewResponse,
        tags=["SQL Analytics"],
        summary="Aggregate latency percentiles (p50/p95), fallback rate, token cost, and route distribution",
    )
    def analytics_overview(repo: RepoDep) -> AnalyticsOverviewResponse:
        return repo.get_overview_analytics()

    @app.get(
        "/v1/analytics/models",
        response_model=list[ModelAnalyticsRow],
        tags=["SQL Analytics"],
        summary="Per-model SQL breakdown of latency, confidence, fallback rate, and token spend",
    )
    def analytics_by_model(repo: RepoDep) -> list[ModelAnalyticsRow]:
        return repo.get_model_analytics()

    return app


app = create_app()
