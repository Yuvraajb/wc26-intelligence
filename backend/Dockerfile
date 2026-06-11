# Production API image (CPU-only torch keeps it lean)
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY scripts ./scripts

# artifacts (model bundle + JSON exports) are mounted or baked by CI:
#   docker run -v ./artifacts:/app/artifacts ...
ENV WORLDCUP_ARTIFACTS=/app/artifacts JSON_LOGS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "worldcup.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
