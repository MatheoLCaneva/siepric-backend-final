from __future__ import annotations

import uuid
from functools import lru_cache
from typing import Any
from unittest import SkipTest, TestCase

import boto3
import psycopg
from psycopg.rows import dict_row

from tests.integration import (
    ADMIN_URL,
    APP_PASSWORD,
    DATA_BUCKET,
    QUEUE_NAME,
    TEST_PASSWORD,
    WORK_DIR,
)
from tests.support.nlp_fixture import write_fixture_model, write_regulatory_pdf

PASSWORD = TEST_PASSWORD
_state: dict[str, Any] = {}


def _admin(database: str) -> psycopg.Connection:
    return psycopg.connect(ADMIN_URL, dbname=database, autocommit=True, row_factory=dict_row)


def _reset_database() -> None:
    from tools.apply_migrations import migration_files, sql_statements

    with _admin("postgres") as server:
        server.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = 'siepric' AND pid <> pg_backend_pid()"
        )
        server.execute("DROP DATABASE IF EXISTS siepric")
        server.execute("CREATE DATABASE siepric")
        # Aurora provee rds_iam; en PostgreSQL estándar se crea vacío para que
        # la migración 002 aplique sin cambios.
        server.execute(
            "DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rds_iam') "
            "THEN CREATE ROLE rds_iam NOLOGIN; END IF; END $$"
        )
    with psycopg.connect(ADMIN_URL, dbname="siepric") as conn:
        for path in migration_files():
            for statement in sql_statements(path.read_text(encoding="utf-8")):
                conn.execute(statement)
        conn.execute(f"ALTER ROLE siepric_app WITH LOGIN PASSWORD '{APP_PASSWORD}'")


def prepare() -> None:
    """Deja listo el entorno una sola vez por proceso."""

    if not ADMIN_URL:
        raise SkipTest("SIEPRIC_TEST_POSTGRES_URL no está definida")
    if _state.get("ready"):
        return

    from moto import mock_aws

    aws = mock_aws()
    aws.start()
    _state["aws"] = aws
    boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=DATA_BUCKET)
    boto3.client("sqs", region_name="us-east-1").create_queue(QueueName=QUEUE_NAME)

    _reset_database()
    from app.config import MODEL_PATH

    write_fixture_model(MODEL_PATH)
    _state["ready"] = True


def admin_query(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    """Consulta como superusuario (sin RLS) para verificar efectos persistidos."""

    with _admin("siepric") as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall() if cursor.description else []


def drain_queue() -> None:
    from app.queue_service import delete_processing_job_message, receive_processing_jobs

    while messages := receive_processing_jobs(max_messages=10, wait_seconds=0, visibility_timeout=0):
        for message in messages:
            delete_processing_job_message(message["ReceiptHandle"])


@lru_cache(maxsize=1)
def nlp_service():
    from app.config import MODEL_PATH
    from app.nlp_service import NlpService

    return NlpService(MODEL_PATH)


def run_worker_once() -> int:
    """Procesa los mensajes pendientes como lo haría siepric-worker."""

    from app import worker
    from app.queue_service import receive_processing_jobs

    processed = 0
    while messages := receive_processing_jobs(max_messages=10, wait_seconds=0):
        for message in messages:
            worker._process_message(nlp_service(), message)
            processed += 1
    return processed


def regulatory_pdf_bytes() -> bytes:
    path = WORK_DIR / "norma-fixture.pdf"
    if not path.exists():
        write_regulatory_pdf(path)
    return path.read_bytes()


class IntegrationTestCase(TestCase):
    """Entidad propia por clase de prueba, con un auditor ya autenticado."""

    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        prepare()
        from fastapi.testclient import TestClient

        from app.main import app

        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.tenant_id = cls.create_tenant()
        cls.auditor = cls.create_user(cls.tenant_id, "auditor")
        cls.auditor_headers = cls.login(cls.auditor["username"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    @staticmethod
    def create_tenant(name: str | None = None) -> str:
        slug = f"entidad-{uuid.uuid4().hex[:10]}"
        rows = admin_query(
            "INSERT INTO tenants (name, slug, is_active) VALUES (%s, %s, TRUE) RETURNING id",
            (name or f"Entidad {slug}", slug),
        )
        return str(rows[0]["id"])

    @staticmethod
    def create_user(tenant_id: str, role: str, display_name: str | None = None) -> dict[str, Any]:
        from app.database import create_user

        username = f"{role}.{uuid.uuid4().hex[:8]}"
        return create_user(
            tenant_id=tenant_id,
            username=username,
            display_name=display_name or f"Usuario {role}",
            role=role,
            password=PASSWORD,
        )

    @classmethod
    def login(cls, username: str) -> dict[str, str]:
        response = cls.client.post(
            "/api/auth/login", json={"username": username, "password": PASSWORD}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['token']}"}

    @classmethod
    def process_document(
        cls, headers: dict[str, str] | None = None, *, filename: str = "norma-interna.pdf"
    ) -> dict[str, Any]:
        """Carga un PDF por la API y lo procesa con el worker real."""

        response = cls.client.post(
            "/api/documents/process",
            headers=headers or cls.auditor_headers,
            files={"file": (filename, regulatory_pdf_bytes(), "application/pdf")},
            data={"minimum_confidence": "0.5", "period_year": "2026"},
        )
        assert response.status_code == 202, response.text
        job = response.json()
        run_worker_once()
        document = cls.client.get(
            f"/api/documents/{job['document_id']}", headers=headers or cls.auditor_headers
        )
        assert document.status_code == 200, document.text
        return document.json()

    @classmethod
    def import_assets(cls, csv_text: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
        response = cls.client.post(
            "/api/assets/import",
            headers=headers or cls.auditor_headers,
            files={"file": ("activos.csv", csv_text.encode("utf-8"), "text/csv")},
        )
        assert response.status_code == 201, response.text
        return response.json()

