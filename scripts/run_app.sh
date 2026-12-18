#!/usr/bin/env bash
set -euo pipefail
python -m uvicorn app.main:app --host "${PROMPTLAB_HOST:-127.0.0.1}" --port "${PROMPTLAB_PORT:-8000}" --reload
