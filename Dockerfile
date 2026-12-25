# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RAG_APP__ENVIRONMENT=production \
    RAG_APP__LOG_JSON=true \
    RAG_SERVER__HOST=0.0.0.0 \
    RAG_STORAGE__SQLITE_PATH=/app/data/rag.db

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY config ./config
COPY evals ./evals
COPY web ./web
COPY examples ./examples

RUN mkdir -p /app/data /app/reports && chown -R appuser:appuser /app/data /app/reports
USER appuser

# Secrets (GITHUB_TOKEN, ANTHROPIC_API_KEY, OPENAI_API_KEY, RAG_API_KEY) must be injected at
# runtime, never baked into the image. RAG_API_KEY is required because the environment is production.
VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "codebase_rag.api.asgi:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
