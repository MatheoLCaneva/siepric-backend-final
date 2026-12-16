from __future__ import annotations

from unittest import mock

import boto3

from tests.integration import DATA_BUCKET, WRONG_PASSWORD
from tests.integration.harness import (
    IntegrationTestCase,
    admin_query,
    drain_queue,
    regulatory_pdf_bytes,
    run_worker_once,
)


class HealthAndSessionTests(IntegrationTestCase):
    def test_liveness_and_readiness_report_database_and_models(self):
        self.assertEqual({"status": "ok"}, self.client.get("/api/health/live").json())

        ready = self.client.get("/api/health/ready").json()
        self.assertEqual("ok", ready["database"]["status"])
        self.assertEqual("siepric_app", ready["database"]["user"])
        self.assertTrue(ready["prioritization_model"]["available"])
        self.assertEqual("1.2.0", ready["prioritization_model"]["model_version"])
        self.assertEqual(ready, self.client.get("/api/health").json())

    def test_login_rejects_wrong_password_and_returns_profile_on_success(self):
        rejected = self.client.post(
            "/api/auth/login",
            json={"username": self.auditor["username"], "password": WRONG_PASSWORD},
        )
        self.assertEqual(401, rejected.status_code)

        me = self.client.get("/api/auth/me", headers=self.auditor_headers).json()
        self.assertEqual("tenant", me["account_type"])
        self.assertEqual(self.tenant_id, me["tenant_id"])
        self.assertIn("users:manage", me["permissions"])

    def test_requests_without_valid_session_are_rejected(self):
        self.assertEqual(401, self.client.get("/api/documents").status_code)
        invalid = {"Authorization": "Bearer sesion-inexistente"}
        self.assertEqual(401, self.client.get("/api/documents", headers=invalid).status_code)

    def test_local_auth_configuration_and_security_headers(self):
        response = self.client.get("/api/auth/config")
        self.assertEqual(
            {"sso_enabled": False, "platform_portal_enabled": False, "provider": "local"},
            response.json(),
        )
        self.assertEqual("nosniff", response.headers["X-Content-Type-Options"])
        self.assertEqual("DENY", response.headers["X-Frame-Options"])
        self.assertEqual("no-store", response.headers["Cache-Control"])

    def test_logout_revokes_the_session(self):
        user = self.create_user(self.tenant_id, "operative")
        headers = self.login(user["username"])

        response = self.client.post("/api/auth/logout", headers=headers)

        self.assertEqual(200, response.status_code)
        self.assertIsNone(response.json()["logout_url"])
        self.assertEqual(401, self.client.get("/api/auth/me", headers=headers).status_code)

    def test_sso_endpoints_are_disabled_in_local_mode(self):
        self.assertEqual(404, self.client.get("/api/auth/sso/login", follow_redirects=False).status_code)
        self.assertEqual(404, self.client.get("/auth/callback", follow_redirects=False).status_code)


class DocumentLifecycleTests(IntegrationTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        drain_queue()
        cls.document = cls.process_document()

    def test_worker_extracts_requirements_and_completes_the_job(self):
        self.assertEqual("completed", self.document["status"])
        self.assertEqual(2026, self.document["period_year"])
        self.assertGreaterEqual(self.document["total_requirements"], 3)
        self.assertNotIn("stored_filename", self.document)

        jobs = admin_query(
            "SELECT status, queue_message_id, processing_run_id FROM processing_jobs WHERE document_id = %s",
            (self.document["id"],),
        )
        self.assertEqual("completed", jobs[0]["status"])
        self.assertTrue(jobs[0]["queue_message_id"])
        self.assertIsNotNone(jobs[0]["processing_run_id"])

    def test_document_listing_job_status_and_processing_history(self):
        listed = self.client.get("/api/documents", headers=self.auditor_headers).json()
        self.assertIn(self.document["id"], {item["id"] for item in listed})

        job_id = admin_query(
            "SELECT id FROM processing_jobs WHERE document_id = %s", (self.document["id"],)
        )[0]["id"]
        job = self.client.get(f"/api/processing-jobs/{job_id}", headers=self.auditor_headers)
        self.assertEqual("completed", job.json()["status"])
        missing = self.client.get(
            "/api/processing-jobs/00000000-0000-4000-8000-000000000000",
            headers=self.auditor_headers,
        )
        self.assertEqual(404, missing.status_code)

        runs = self.client.get(
            f"/api/documents/{self.document['id']}/processing-runs", headers=self.auditor_headers
        ).json()
        self.assertEqual("completed", runs[0]["status"])

    def test_original_pdf_is_streamed_from_storage(self):
        response = self.client.get(
            f"/api/documents/{self.document['id']}/pdf", headers=self.auditor_headers
        )
        self.assertEqual(200, response.status_code)
        self.assertEqual("application/pdf", response.headers["content-type"])
        self.assertEqual(regulatory_pdf_bytes(), response.content)

    def test_period_can_be_updated_within_range(self):
        url = f"/api/documents/{self.document['id']}/period"
        response = self.client.patch(url, headers=self.auditor_headers, json={"period_year": 2025})
        self.assertEqual({"id": self.document["id"], "period_year": 2025}, response.json())
        self.assertEqual(
            422,
            self.client.patch(url, headers=self.auditor_headers, json={"period_year": 1999}).status_code,
        )
        unknown = self.client.patch(
            "/api/documents/00000000-0000-4000-8000-000000000000/period",
            headers=self.auditor_headers,
            json={"period_year": 2025},
        )
        self.assertEqual(404, unknown.status_code)

    def test_reprocess_keeps_previous_run_and_blocks_concurrent_jobs(self):
        document = self.process_document()
        url = f"/api/documents/{document['id']}/reprocess"

        first = self.client.post(url, headers=self.auditor_headers, json={"minimum_confidence": 0.6})
        self.assertEqual(202, first.status_code)
        blocked = self.client.post(url, headers=self.auditor_headers)
        self.assertEqual(409, blocked.status_code)

        self.assertEqual(1, run_worker_once())
        runs = self.client.get(
            f"/api/documents/{document['id']}/processing-runs", headers=self.auditor_headers
        ).json()
        self.assertEqual(2, len(runs))

    def test_archived_document_cannot_be_reprocessed(self):
        document = self.process_document()
        archived = self.client.post(
            f"/api/documents/{document['id']}/archive", headers=self.auditor_headers
        )
        self.assertEqual({"id": document["id"], "archived": True}, archived.json())

        response = self.client.post(
            f"/api/documents/{document['id']}/reprocess", headers=self.auditor_headers
        )
        self.assertEqual(409, response.status_code)
        missing = self.client.post(
            "/api/documents/00000000-0000-4000-8000-000000000000/archive",
            headers=self.auditor_headers,
        )
        self.assertEqual(404, missing.status_code)

    def test_delete_removes_the_document_and_its_stored_pdf(self):
        document = self.process_document()
        key = f"tenants/{self.tenant_id}/documents/{document['id']}.pdf"
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.head_object(Bucket=DATA_BUCKET, Key=key)

        response = self.client.delete(f"/api/documents/{document['id']}", headers=self.auditor_headers)

        self.assertEqual(204, response.status_code)
        listing = s3.list_objects_v2(Bucket=DATA_BUCKET, Prefix=key)
        self.assertEqual(0, listing["KeyCount"])
        again = self.client.delete(f"/api/documents/{document['id']}", headers=self.auditor_headers)
        self.assertEqual(404, again.status_code)


class DocumentUploadValidationTests(IntegrationTestCase):
    def _post(self, **kwargs):
        return self.client.post("/api/documents/process", headers=self.auditor_headers, **kwargs)

    def test_rejects_invalid_files_and_parameters(self):
        pdf = ("norma.pdf", regulatory_pdf_bytes(), "application/pdf")
        cases = (
            ({"files": {"file": ("norma.txt", b"texto", "text/plain")}}, 415),
            ({"files": {"file": ("vacio.pdf", b"", "application/pdf")}}, 400),
            ({"files": {"file": pdf}, "data": {"minimum_confidence": "1.5"}}, 422),
            ({"files": {"file": pdf}, "data": {"period_year": "1990"}}, 422),
            ({"data": {"minimum_confidence": "0.6"}}, 422),
            ({"files": {"file": pdf}, "data": {"upload_id": "a" * 32}}, 422),
        )
        for kwargs, status in cases:
            with self.subTest(status=status, kwargs=list(kwargs)):
                self.assertEqual(status, self._post(**kwargs).status_code)

    def test_failed_enqueue_marks_job_and_document_as_failed(self):
        with mock.patch("app.main.send_processing_job", side_effect=RuntimeError("SQS caído")):
            response = self._post(files={"file": ("norma.pdf", regulatory_pdf_bytes(), "application/pdf")})

        self.assertEqual(503, response.status_code)
        rows = admin_query(
            "SELECT d.status AS document_status, j.status AS job_status "
            "FROM documents d JOIN processing_jobs j ON j.document_id = d.id "
            "WHERE d.tenant_id = %s ORDER BY d.created_at DESC LIMIT 1",
            (self.tenant_id,),
        )
        self.assertEqual("failed", rows[0]["document_status"])
        self.assertEqual("enqueue_failed", rows[0]["job_status"])

    def test_failed_reprocess_enqueue_is_reported(self):
        drain_queue()
        document = self.process_document()
        with mock.patch("app.api_governance.send_processing_job", side_effect=RuntimeError("SQS caído")):
            response = self.client.post(
                f"/api/documents/{document['id']}/reprocess", headers=self.auditor_headers
            )
        self.assertEqual(503, response.status_code)

    def test_database_failure_after_upload_removes_the_stored_object(self):
        with mock.patch("app.main.insert_document", side_effect=RuntimeError("base no disponible")):
            with self.assertRaises(RuntimeError):
                self._post(files={"file": ("norma.pdf", regulatory_pdf_bytes(), "application/pdf")})
        listing = boto3.client("s3", region_name="us-east-1").list_objects_v2(
            Bucket=DATA_BUCKET, Prefix=f"tenants/{self.tenant_id}/documents/"
        )
        self.assertEqual(0, listing["KeyCount"])


class DirectUploadTests(IntegrationTestCase):
    def test_document_uploaded_to_staging_is_processed_and_staging_is_cleaned(self):
        drain_queue()
        ticket = self.client.post(
            "/api/uploads",
            headers=self.auditor_headers,
            json={"purpose": "document", "filename": "norma.pdf", "size": 2048, "content_type": "application/pdf"},
        ).json()
        key = f"tenants/{self.tenant_id}/uploads/document/{ticket['upload_id']}"
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.put_object(Bucket=DATA_BUCKET, Key=key, Body=regulatory_pdf_bytes())

        response = self.client.post(
            "/api/documents/process",
            headers=self.auditor_headers,
            data={"upload_id": ticket["upload_id"], "filename": "norma.pdf"},
        )

        self.assertEqual(202, response.status_code, response.text)
        self.assertEqual(0, s3.list_objects_v2(Bucket=DATA_BUCKET, Prefix=key)["KeyCount"])
        self.assertEqual(1, run_worker_once())

    def test_missing_staged_object_is_reported(self):
        response = self.client.post(
            "/api/documents/process",
            headers=self.auditor_headers,
            data={"upload_id": "f" * 32, "filename": "norma.pdf"},
        )
        self.assertEqual(404, response.status_code)

    def test_operatives_cannot_request_document_uploads(self):
        operative = self.create_user(self.tenant_id, "operative")
        response = self.client.post(
            "/api/uploads",
            headers=self.login(operative["username"]),
            json={"purpose": "document", "filename": "norma.pdf", "size": 10},
        )
        self.assertEqual(403, response.status_code)
