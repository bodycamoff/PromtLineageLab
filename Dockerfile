FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --prefer-offline --no-audit --no-fund --fetch-retries=2
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True PROMPTLAB_DATA_DIR=/app/data
WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt && pip check
RUN useradd --create-home --uid 10001 lab && mkdir data && chown lab:lab data
COPY app/*.py app/
COPY app/schemas/*.json app/schemas/
COPY app/static/app.js app/static/legacy.html app/static/styles.css app/static/
COPY app/static/guide/index.html app/static/guide/tickets*.csv app/static/guide/
COPY examples/reviews.csv examples/reviews.mapping.json examples/arguments_tiny.tsv examples/rucos_tiny.json examples/
COPY scripts/russian_mini.py scripts/
COPY --from=ui /app/static/ app/static/
USER lab
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=12s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
