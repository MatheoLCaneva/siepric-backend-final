"""Pruebas de integración de la API y el worker.

Corren contra un PostgreSQL real con las migraciones de ``migrations/`` y las
políticas RLS aplicadas, y contra S3/SQS emulados en memoria con moto. La
aplicación se conecta con el rol no privilegiado ``siepric_app``, igual que en
Aurora, de modo que el aislamiento entre entidades se verifica de verdad.

Requieren la variable ``SIEPRIC_TEST_POSTGRES_URL`` con una conexión de
administrador (por ejemplo ``postgresql://<usuario>:<clave>@127.0.0.1:5432/postgres``).
Sin ella, todas las pruebas de esta carpeta se omiten.

Las variables de entorno se fijan acá porque ``app.config`` las lee al
importarse: esta suite debe ejecutarse en un proceso separado de la unitaria.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT_DIR = Path(__file__).resolve().parents[2]
ADMIN_URL = os.getenv("SIEPRIC_TEST_POSTGRES_URL", "").strip()
# Las claves de prueba se generan en cada corrida; no hay ninguna fija en el código.
APP_PASSWORD = secrets.token_urlsafe(24)
TEST_PASSWORD = f"Tst-{secrets.token_urlsafe(12)}-9a"
NEW_PASSWORD = f"Tst-{secrets.token_urlsafe(12)}-9a"
CHANGED_PASSWORD = f"Tst-{secrets.token_urlsafe(12)}-9a"
WRONG_PASSWORD = f"Bad-{secrets.token_urlsafe(12)}-0z"
QUEUE_NAME = "siepric-processing-test"
QUEUE_URL = f"https://sqs.us-east-1.amazonaws.com/123456789012/{QUEUE_NAME}"
DATA_BUCKET = "siepric-test-data"
WORK_DIR = Path(tempfile.mkdtemp(prefix="siepric-integration-"))


def _app_database_url(admin_url: str) -> str:
    parts = urlsplit(admin_url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or 5432
    netloc = f"siepric_app:{APP_PASSWORD}@{host}:{port}"
    return urlunsplit((parts.scheme, netloc, "/siepric", "", ""))


# Los fallos provocados a propósito (SQS caído, PDF corrupto) se registran con
# trazas completas; en esta suite se verifican por sus efectos, no por el log.
logging.disable(logging.ERROR)

if ADMIN_URL:
    os.environ.update(
        {
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_SESSION_TOKEN": "testing",
            "AWS_DEFAULT_REGION": "us-east-1",
            "AWS_REGION": "us-east-1",
            "SIEPRIC_AUTH_MODE": "legacy",
            "SIEPRIC_DATABASE_URL": _app_database_url(ADMIN_URL),
            "SIEPRIC_DATA_BUCKET": DATA_BUCKET,
            "SIEPRIC_PROCESSING_QUEUE_URL": QUEUE_URL,
            "SIEPRIC_MODEL_PATH": str(WORK_DIR / "siepric_nlp.joblib"),
            "SIEPRIC_MODEL_BUCKET": "",
            "SIEPRIC_PRIORITY_MODEL_PATH": str(
                ROOT_DIR / "artifacts" / "prioritization-v1.2.0.joblib"
            ),
            "SIEPRIC_AUTH_MASTER_KEY": base64.urlsafe_b64encode(b"k" * 32).decode("ascii"),
        }
    )
