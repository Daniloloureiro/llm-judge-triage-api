FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN adduser --disabled-password --gecos "" appuser && \
    mkdir -p /app/data && chown -R appuser:appuser /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

USER appuser

ENV DATABASE_URL=sqlite:////app/data/triage_audit.db \
    LLM_PROVIDER=mock

EXPOSE 8080

CMD ["uvicorn", "triage_api.main:app", "--host", "0.0.0.0", "--port", "8080"]
