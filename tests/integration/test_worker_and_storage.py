from __future__ import annotations

import json
from unittest import mock

import boto3

from app import frontend_service, model_service, worker
from app.prioritization import model_service as priority_models
from app.queue_service import receive_processing_jobs, send_processing_job
from tests.integration import DATA_BUCKET, WORK_DIR
from tests.integration.harness import (
    IntegrationTestCase,
    admin_query,
    drain_queue,
    nlp_service,
    regulatory_pdf_bytes,
)



def s3():
    return boto3.client("s3", region_name="us-east-1")


def deliver_once() -> dict:
    """Entrega un mensaje con visibilidad cero para simular la reentrega de SQS."""

    messages = receive_processing_jobs(max_messages=1, wait_seconds=0, visibility_timeout=0)
    assert len(messages) == 1, messages
    worker._process_message(nlp_service(), messages[0])
    return messages[0]


class WorkerRetryTests(IntegrationTestCase):
    def setUp(self):
        drain_queue()

    def enqueue_corrupt_document(self) -> dict:
        with mock.patch("app.main.send_processing_job", return_value="sin-cola"):
            job = self.client.post(
                "/api/documents/process",
                headers=self.auditor_headers,
                files={"file": ("norma.pdf", regulatory_pdf_bytes(), "application/pdf")},
            ).json()
        s3().put_object(
            Bucket=DATA_BUCKET,
            Key=f"tenants/{self.tenant_id}/documents/{job['document_id']}.pdf",
            Body=b"esto no es un pdf",
        )
        send_processing_job(
            job_id=job["id"], tenant_id=self.tenant_id, document_id=job["document_id"],
            stored_filename=f"{job['document_id']}.pdf", original_filename="norma.pdf",
            minimum_confidence=0.5, actor_id=self.auditor["id"],
        )
        return job

    def state(self, job: dict) -> tuple[str, str]:
        row = admin_query(
            "SELECT j.status AS job, d.status AS document FROM processing_jobs j "
            "JOIN documents d ON d.id = j.document_id WHERE j.id = %s",
            (job["id"],),
        )[0]
        return row["job"], row["document"]

    def test_recoverable_failure_is_retried_until_attempts_are_exhausted(self):
        job = self.enqueue_corrupt_document()

        deliver_once()
        self.assertEqual(("queued", "processing"), self.state(job))
        deliver_once()
        self.assertEqual(("queued", "processing"), self.state(job))
        deliver_once()
        self.assertEqual(("failed", "failed"), self.state(job))
        self.assertEqual([], receive_processing_jobs(wait_seconds=0, visibility_timeout=0))

        document = self.client.get(f"/api/documents/{job['document_id']}", headers=self.auditor_headers).json()
        self.assertEqual("pdf_unreadable", document["error_code"])
        self.assertTrue(document["error_message"])
        job_error = admin_query("SELECT error_code FROM processing_jobs WHERE id = %s", (job["id"],))
        self.assertEqual("attempts_exhausted", job_error[0]["error_code"])

    def test_invalid_missing_and_duplicate_messages_are_discarded(self):
        sqs = boto3.client("sqs", region_name="us-east-1")
        from app.config import PROCESSING_QUEUE_URL

        sqs.send_message(QueueUrl=PROCESSING_QUEUE_URL, MessageBody="no es json")
        deliver_once()
        send_processing_job(
            job_id="00000000-0000-4000-8000-000000000000", tenant_id=self.tenant_id,
            document_id="00000000-0000-4000-8000-000000000001", stored_filename="x.pdf",
            original_filename="x.pdf", minimum_confidence=0.5, actor_id=self.auditor["id"],
        )
        deliver_once()

        document = self.process_document()
        job = admin_query("SELECT id FROM processing_jobs WHERE document_id = %s", (document["id"],))[0]
        send_processing_job(
            job_id=str(job["id"]), tenant_id=self.tenant_id, document_id=document["id"],
            stored_filename=f"{document['id']}.pdf", original_filename="norma.pdf",
            minimum_confidence=0.5, actor_id=self.auditor["id"],
        )
        deliver_once()
        self.assertEqual([], receive_processing_jobs(wait_seconds=0, visibility_timeout=0))

    def test_main_loop_processes_messages_until_shutdown(self):
        document = self.process_document()
        job = admin_query("SELECT id FROM processing_jobs WHERE document_id = %s", (document["id"],))[0]
        calls = []

        def receive(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("SQS no responde")
            if len(calls) == 3:
                worker._request_shutdown(15, None)
                return [{"ReceiptHandle": "no-procesado", "Body": "{}"}]
            return [{"ReceiptHandle": "h", "Body": json.dumps({"job_id": str(job["id"])}),
                     "Attributes": {"ApproximateReceiveCount": "x"}}]

        with mock.patch.object(worker, "receive_processing_jobs", side_effect=receive), \
                mock.patch.object(worker, "delete_processing_job_message") as delete, \
                mock.patch.object(worker, "NlpService", return_value=nlp_service()), \
                mock.patch("signal.signal"):
            try:
                worker.main()
            finally:
                worker._shutdown = False

        self.assertEqual(3, len(calls))
        delete.assert_called_once_with("h")


class ArtifactDownloadTests(IntegrationTestCase):
    def test_nlp_model_is_downloaded_and_checksum_verified(self):
        from app.config import MODEL_PATH

        s3().create_bucket(Bucket="siepric-models")
        s3().upload_file(str(MODEL_PATH), "siepric-models", "models/nlp.joblib")
        target = WORK_DIR / "descargado" / "nlp.joblib"
        digest = model_service._sha256(MODEL_PATH)

        with mock.patch.multiple(model_service, MODEL_PATH=target, MODEL_BUCKET="siepric-models",
                                 MODEL_KEY="models/nlp.joblib", MODEL_SHA256=digest):
            self.assertEqual(target, model_service.ensure_model_local())
            self.assertEqual(target, model_service.ensure_model_local())

        corrupted = WORK_DIR / "otro" / "nlp.joblib"
        with mock.patch.multiple(model_service, MODEL_PATH=corrupted, MODEL_BUCKET="siepric-models",
                                 MODEL_KEY="models/nlp.joblib", MODEL_SHA256="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                model_service.ensure_model_local()
            self.assertFalse(corrupted.exists())

        with mock.patch.multiple(model_service, MODEL_PATH=WORK_DIR / "nada.joblib", MODEL_BUCKET=""):
            with self.assertRaisesRegex(RuntimeError, "no se configuraron"):
                model_service.ensure_model_local()

    def test_prioritization_model_downloads_or_falls_back_to_baseline(self):
        from app.config import PRIORITY_MODEL_PATH

        s3().create_bucket(Bucket="siepric-priority")
        s3().upload_file(str(PRIORITY_MODEL_PATH), "siepric-priority", "models/p.joblib")
        target = WORK_DIR / "prioridad" / "p.joblib"
        self.addCleanup(priority_models.reset_for_tests)

        priority_models.reset_for_tests()
        with mock.patch.multiple(priority_models, PRIORITY_MODEL_PATH=target,
                                 PRIORITY_MODEL_BUCKET="siepric-priority", PRIORITY_MODEL_KEY="models/p.joblib"):
            self.assertTrue(priority_models.predictor_status()["available"])
        self.assertTrue(target.is_file())

        priority_models.reset_for_tests()
        with mock.patch.multiple(priority_models, PRIORITY_MODEL_PATH=WORK_DIR / "falta.joblib",
                                 PRIORITY_MODEL_BUCKET=""):
            status = priority_models.predictor_status()
            self.assertEqual("baseline", status["algorithm"])
            self.assertIn("ModelArtifactError", status["error"])
            self.assertIsNone(priority_models.get_predictor())


class FrontendDeliveryTests(IntegrationTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        s3().create_bucket(Bucket="siepric-frontend")
        s3().put_object(Bucket="siepric-frontend", Key="index.html", Body=b"<html>SIEPRIC</html>",
                      ContentType="text/html")
        s3().put_object(Bucket="siepric-frontend", Key="assets/app.js", Body=b"console.log(1)",
                      ContentType="text/javascript", CacheControl="public,max-age=31536000,immutable")

    def get(self, path: str):
        with mock.patch.object(frontend_service, "FRONTEND_BUCKET", "siepric-frontend"):
            return self.client.get(path)

    def test_spa_entry_assets_and_fallback(self):
        index = self.get("/")
        self.assertEqual(b"<html>SIEPRIC</html>", index.content)
        self.assertEqual("no-cache, no-store, must-revalidate", index.headers["cache-control"])
        self.assertIn("frame-ancestors 'none'", index.headers["content-security-policy"])

        asset = self.get("/assets/app.js")
        self.assertEqual("public,max-age=31536000,immutable", asset.headers["cache-control"])
        self.assertEqual(b"<html>SIEPRIC</html>", self.get("/brechas").content)
        self.assertEqual(404, self.get("/assets/inexistente.js").status_code)
        self.assertEqual(404, self.get("/api/ruta-inexistente").status_code)

    def test_unpublished_frontend_reports_pending_state(self):
        self.assertEqual("pendiente_de_publicacion", self.client.get("/").json()["frontend"])
        with mock.patch.object(frontend_service, "FRONTEND_BUCKET", "bucket-vacio"):
            s3().create_bucket(Bucket="bucket-vacio")
            self.assertEqual("pendiente_de_publicacion", self.client.get("/inicio").json()["frontend"])

    def test_missing_original_pdf_is_reported(self):
        drain_queue()
        document = self.process_document()
        s3().delete_object(Bucket=DATA_BUCKET, Key=f"tenants/{self.tenant_id}/documents/{document['id']}.pdf")
        response = self.client.get(f"/api/documents/{document['id']}/pdf", headers=self.auditor_headers)
        self.assertEqual(404, response.status_code)
