#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON_BIN:-}" ]]; then
  CANDIDATES=("$PYTHON_BIN")
else
  CANDIDATES=(python3.13 python3.12 python3.11 python3)
fi

PY=""
for candidate in "${CANDIDATES[@]}"; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)
PY
    then
      PY="$candidate"
      break
    fi
  fi
done

if [[ -z "$PY" ]]; then
  echo "ERROR: SIEPRIC requiere Python 3.11, 3.12 o 3.13."
  echo "Si ya lo tenés instalado, ejecutá: PYTHON_BIN=python3.13 ./setup_mac.sh"
  exit 1
fi

echo "Usando: $($PY --version)"
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Backend listo."
echo "Para iniciarlo:"
echo "  source .venv/bin/activate"
echo "  ./run.sh"
