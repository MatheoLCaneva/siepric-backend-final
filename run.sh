#!/usr/bin/env bash
set -euo pipefail

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
