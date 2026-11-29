# LLM-as-a-Judge Conversational Triage & SQL Observability API

[![CI](https://github.com/Daniloloureiro/llm-judge-triage-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Daniloloureiro/llm-judge-triage-api/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAPI%203.1-009688?style=flat-square&logo=fastapi&logoColor=white)](src/triage_api/main.py)
[![SQLAlchemy](https://img.shields.io/badge/SQL-SQLite%20%7C%20PostgreSQL-336791?style=flat-square&logo=postgresql&logoColor=white)](src/triage_api/repository.py)

Production-oriented **FastAPI + SQL** microservice that evaluates multi-turn customer conversations using an **OpenAI/vLLM-compatible LLM-as-a-Judge**, wraps probabilistic model outputs in **deterministic pre/post guardrails and high-availability fallback**, and persists full telemetry for **SQL analytics** (latency percentiles, fallback rates, route distribution, and token cost).

---

## Problem Solved

Deploying LLMs directly inside customer-routing pipelines introduces three operational failure modes:
1. **Schema Drift & Hallucinated Formats:** Smaller open-weight models (`4B`–`8B`) occasionally wrap JSON in markdown fences or emit field aliases (`"signals"` instead of `"decisive_signals"`).
2. **Tail-Latency & Upstream Outages:** GPU inference endpoints can time out under burst traffic and must never drop customer conversations.
3. **Safety & SLA Violations:** Prompt-injection attempts, security incidents, or low-confidence classifications must be deterministically intercepted before reaching self-service automation.

This service addresses all three concerns through a layered **Guardrails -> Judge -> Deterministic Fallback -> SQL Audit** pipeline.

---

## Architecture

```mermaid
flowchart TD
    Client["Client / Webhook (POST /v1/triage/evaluate)"] --> Pre["Deterministic Pre-Check (Prompt Injection / SQLi)"]
    Pre -->|"Adversarial Match"| Sec["Immediate Route: security_desk"]
    Pre -->|"Clean"| Judge["OpenAICompatibleJudge (vLLM / Gemini / Ollama)"]
    Judge -->|"Valid JSON Schema"| Post["Deterministic Post-Validator (SLA & Confidence >= Threshold)"]
    Judge -->|"Timeout / HTTP 5xx / Invalid JSON"| Fallback["DeterministicHeuristicJudge (Zero-Downtime Fallback)"]
    Fallback --> Post
    Sec --> DB[("SQL Audit Store (triage_decisions)")]
    Post --> DB
    DB --> Analytics["SQL Analytics Endpoints (/v1/analytics/overview & /models)"]
```

### Tech Stack
- **Backend & API:** Python 3.11+, FastAPI, Pydantic v2 (strict schema validation + alias normalization), Uvicorn, OpenAPI/Swagger.
- **LLM Integration:** Async `httpx` client targeting any OpenAI-compatible `/chat/completions` server (**vLLM**, **Google Gemini OpenAI API**, **Ollama**, or **OpenAI**), plus a zero-key `mock` heuristic mode for offline evaluation.
- **Persistence & Analytics:** SQLAlchemy 2.0 + analytical SQL queries (`GROUP BY`, `CASE WHEN` fallback rates, p50/p95 latency percentiles, token/cost accounting) compatible with **SQLite** and **PostgreSQL**.
- **Quality & Ops:** `pytest`, `ruff`, non-root `Dockerfile`, `docker-compose.yml` (with optional GPU `vllm` profile), and GitHub Actions CI.

---

## Quickstart

### 1. Run Locally (Zero API Keys Required via `mock` Mode)

```bash
git clone https://github.com/Daniloloureiro/llm-judge-triage-api.git
cd llm-judge-triage-api

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run linter and automated test suite
ruff check src tests
pytest -v

# Start the FastAPI server
uvicorn triage_api.main:app --reload --port 8080
```

Interactive OpenAPI/Swagger documentation is immediately available at `http://localhost:8080/docs`.

### 2. Connect to Local `vLLM` or `Gemini API`

Copy `.env.example` to `.env` and set `LLM_PROVIDER=openai_compatible`:

```bash
# Option A: Self-hosted vLLM
export LLM_PROVIDER=openai_compatible
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=EMPTY
export LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

# Option B: Google Gemini (OpenAI-compatible endpoint)
export LLM_PROVIDER=openai_compatible
export OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export OPENAI_API_KEY=your_gemini_api_key
export LLM_MODEL=gemini-2.5-flash
```

### 3. Run with Docker Compose

```bash
docker compose up --build -d
# With local NVIDIA GPU vLLM inference container:
docker compose --profile gpu up --build -d
```

---

## API Usage & SQL Observability Examples

### Evaluate a Conversation (`POST /v1/triage/evaluate`)

```bash
curl -s -X POST http://localhost:8080/v1/triage/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "conv-blip-9842",
    "channel": "whatsapp",
    "customer_tier": "enterprise",
    "messages": [
      {"role": "user", "content": "Our production webhook is returning HTTP 504 timeouts since 14:00 UTC."}
    ]
  }' | python3 -m json.tool
```

Example response:

```json
{
  "id": 1,
  "conversation_id": "conv-blip-9842",
  "channel": "whatsapp",
  "customer_tier": "enterprise",
  "intent": "technical_support",
  "priority": "high",
  "route": "specialist_queue",
  "confidence": 0.88,
  "decisive_signals": ["tier_enterprise", "technical_symptom_match"],
  "rationale": "Detected API/service degradation symptoms requiring engineering support queue.",
  "model_name": "deterministic-heuristic-v1",
  "fallback_used": false,
  "fallback_reason": null,
  "guardrail_triggered": false,
  "latency_ms": 0.042,
  "prompt_tokens": 0,
  "completion_tokens": 0,
  "estimated_cost_usd": 0.0,
  "created_at": "2026-11-29T17:50:00Z"
}
```

### Query SQL Telemetry (`GET /v1/analytics/overview`)

```bash
curl -s http://localhost:8080/v1/analytics/overview | python3 -m json.tool
```

```json
{
  "total_evaluations": 12,
  "fallback_count": 1,
  "fallback_rate_pct": 8.33,
  "guardrail_override_count": 2,
  "avg_latency_ms": 184.21,
  "p50_latency_ms": 172.4,
  "p95_latency_ms": 341.8,
  "total_tokens": 3840,
  "total_estimated_cost_usd": 0.000912,
  "route_distribution": [
    {"route": "specialist_queue", "count": 6, "share_pct": 50.0},
    {"route": "automated_agent", "count": 4, "share_pct": 33.33},
    {"route": "security_desk", "count": 2, "share_pct": 16.67}
  ]
}
```

---

## Project Structure

```text
.
├── src/triage_api/
│   ├── config.py          # Environment-driven configuration & token cost calculator
│   ├── database.py        # SQLAlchemy 2.0 ORM schema & composite indexes
│   ├── guardrails.py      # Deterministic adversarial pre-check & SLA post-validator
│   ├── judge.py           # OpenAI/vLLM async client + schema parser + HA fallback
│   ├── main.py            # FastAPI application factory & OpenAPI routes
│   ├── repository.py      # Persistence & analytical SQL queries (p50/p95, GROUP BY)
│   ├── schemas.py         # Strict Pydantic v2 contracts
│   └── service.py         # TriageOrchestrator coordinating pipeline stages
├── tests/
│   └── test_api_and_sql.py
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## License

Distributed under the [MIT License](LICENSE).
