#!/usr/bin/env bash
# Corre las pruebas unitarias y de integración con cobertura y aplica la meta.
# Requiere SIEPRIC_TEST_POSTGRES_URL para la suite de integración.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

rm -f .coverage .coverage.unit .coverage.integration
python -m coverage run --data-file=.coverage.unit -m unittest discover -s tests/unit -t .
python -m coverage run --data-file=.coverage.integration -m unittest discover -s tests/integration -t .

echo "== Unitarias =="
python -m coverage report --data-file=.coverage.unit --fail-under=0 | grep TOTAL
echo "== Integración =="
python -m coverage report --data-file=.coverage.integration --fail-under=0 | grep TOTAL

python -m coverage combine --keep .coverage.unit .coverage.integration
python -m coverage xml
python -m coverage html
echo "== SIEPRIC-NLP (informativo) =="
python -m coverage report --include='src/siepric_nlp/*' --fail-under=0 | grep TOTAL
echo "== Aplicación FastAPI (meta 85 %) =="
python -m coverage report
