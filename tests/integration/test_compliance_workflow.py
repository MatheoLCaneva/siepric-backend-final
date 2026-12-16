from __future__ import annotations

import boto3

from tests.integration import CHANGED_PASSWORD, DATA_BUCKET, NEW_PASSWORD
from tests.integration.harness import IntegrationTestCase, admin_query, drain_queue

ASSETS_CSV = (
    "codigo_activo,nombre,tipo_activo,area_responsable,ambiente,nivel_exposicion,"
    "criticidad_negocio,sensibilidad_datos,confidencialidad,integridad,disponibilidad,"
    "cobertura_controles,controles_implementados,descripcion\n"
    "SRV-001,Servidor de pagos,servidor,Tecnología,produccion,5,5,5,5,4,5,40,MFA,Core de pagos\n"
    "APP-002,Home banking,aplicacion,Canales,produccion,4,4,4,4,4,4,60,WAF,Canal web\n"
)


class RequirementWorkflowTests(IntegrationTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        drain_queue()
        cls.document = cls.process_document()
        cls.document_id = cls.document["id"]
        cls.requirement_ids = [
            item["id_requisito"] for item in cls.document["extraction"]["requisitos"]
        ]
        cls.operative = cls.create_user(cls.tenant_id, "operative", "Lucía Operativa")
        cls.operative_headers = cls.login(cls.operative["username"])

    def url(self, requirement_id: str, suffix: str = "") -> str:
        return f"/api/documents/{self.document_id}/requirements/{requirement_id}{suffix}"

    def test_management_status_is_recorded_with_history(self):
        requirement_id = self.requirement_ids[0]
        response = self.client.patch(
            self.url(requirement_id, "/management"),
            headers=self.auditor_headers,
            json={"status": "requiere_accion", "note": "Falta política aprobada"},
        )
        self.assertEqual("requiere_accion", response.json()["status"])

        history = self.client.get(
            self.url(requirement_id, "/management/history"), headers=self.auditor_headers
        ).json()
        self.assertEqual("requiere_accion", history[0]["status"])

        unknown = self.client.patch(
            self.url("REQ-INEXISTENTE", "/management"),
            headers=self.auditor_headers,
            json={"status": "gestionado"},
        )
        self.assertEqual(404, unknown.status_code)

    def test_auditor_edits_content_and_original_is_preserved(self):
        requirement_id = self.requirement_ids[1]
        response = self.client.patch(
            self.url(requirement_id),
            headers=self.auditor_headers,
            json={
                "reference": "1.1.2",
                "section": "Gestión de accesos",
                "text": "Los administradores deben cambiar las contraseñas por defecto.",
                "expected_controls": ["Procedimiento de alta de equipos"],
                "required_evidence": ["Checklist de instalación firmado"],
            },
        )
        self.assertEqual(200, response.status_code, response.text)

        document = self.client.get(
            f"/api/documents/{self.document_id}", headers=self.auditor_headers
        ).json()
        edited = next(
            item for item in document["extraction"]["requisitos"]
            if item["id_requisito"] == requirement_id
        )
        self.assertTrue(edited["revision"]["is_modified"])
        self.assertIn(
            "Procedimiento de alta de equipos",
            [control["description"] for control in edited["controles"]],
        )
        missing = self.client.patch(
            self.url("REQ-INEXISTENTE"), headers=self.auditor_headers, json={"text": "x"}
        )
        self.assertEqual(404, missing.status_code)

    def test_requirements_can_be_reordered_only_with_the_full_set(self):
        url = f"/api/documents/{self.document_id}/requirements/order"
        reordered = list(reversed(self.requirement_ids))
        response = self.client.put(url, headers=self.auditor_headers, json={"requirement_ids": reordered})
        self.assertEqual(reordered, response.json()["requirement_ids"])

        partial = self.client.put(
            url, headers=self.auditor_headers, json={"requirement_ids": reordered[:1]}
        )
        self.assertEqual(422, partial.status_code)

    def test_assignment_limits_operative_visibility_and_allows_response(self):
        requirement_id = self.requirement_ids[2]
        assignees = self.client.get("/api/users/assignees", headers=self.auditor_headers).json()
        self.assertIn(self.operative["id"], {user["id"] for user in assignees})

        assigned = self.client.put(
            self.url(requirement_id, "/assignments"),
            headers=self.auditor_headers,
            json={"user_ids": [self.operative["id"]], "instructions": "Subir evidencia", "due_date": "2026-12-31"},
        )
        self.assertEqual(200, assigned.status_code, assigned.text)

        invalid = self.client.put(
            self.url(requirement_id, "/assignments"),
            headers=self.auditor_headers,
            json={"user_ids": [self.auditor["id"]]},
        )
        self.assertEqual(422, invalid.status_code)

        visible = self.client.get(
            f"/api/documents/{self.document_id}", headers=self.operative_headers
        ).json()
        self.assertEqual([requirement_id], [r["id_requisito"] for r in visible["extraction"]["requisitos"]])
        self.assertEqual(1, visible["assigned_requirements"])

        listed = self.client.get("/api/documents", headers=self.operative_headers).json()
        self.assertEqual([self.document_id], [item["id"] for item in listed])

        answer = self.client.patch(
            self.url(requirement_id, "/assignments/me"),
            headers=self.operative_headers,
            json={"response": "Se adjunta el procedimiento vigente"},
        )
        self.assertEqual("Se adjunta el procedimiento vigente", answer.json()["response"])

        not_assigned = self.client.patch(
            self.url(self.requirement_ids[0], "/assignments/me"),
            headers=self.operative_headers,
            json={"response": "x"},
        )
        self.assertEqual(404, not_assigned.status_code)

    def test_operative_cannot_perform_auditor_actions(self):
        requirement_id = self.requirement_ids[0]
        forbidden = (
            self.client.patch(self.url(requirement_id, "/management"), headers=self.operative_headers, json={"status": "gestionado"}),
            self.client.get("/api/users", headers=self.operative_headers),
            self.client.get("/api/audit-log", headers=self.operative_headers),
            self.client.delete(f"/api/documents/{self.document_id}", headers=self.operative_headers),
        )
        for response in forbidden:
            with self.subTest(url=str(response.url)):
                self.assertEqual(403, response.status_code)

    def test_evidence_upload_puts_requirement_in_review_and_can_be_reviewed(self):
        requirement_id = self.requirement_ids[3]
        self.client.put(
            self.url(requirement_id, "/assignments"),
            headers=self.auditor_headers,
            json={"user_ids": [self.operative["id"]]},
        )

        uploaded = self.client.post(
            self.url(requirement_id, "/evidence"),
            headers=self.operative_headers,
            files={"file": ("procedimiento.txt", "Procedimiento de cifrado vigente".encode(), "text/plain")},
            data={"description": "Procedimiento firmado"},
        )
        self.assertEqual(201, uploaded.status_code, uploaded.text)
        evidence = uploaded.json()
        self.assertEqual("en_revision", evidence["requirement_status"])
        stored = admin_query(
            "SELECT stored_filename, sha256 FROM requirement_evidence WHERE id = %s", (evidence["id"],)
        )[0]
        boto3.client("s3", region_name="us-east-1").head_object(
            Bucket=DATA_BUCKET, Key=f"tenants/{self.tenant_id}/evidence/{stored['stored_filename']}"
        )

        download = self.client.get(f"/api/evidence/{evidence['id']}/download", headers=self.auditor_headers)
        self.assertEqual(b"Procedimiento de cifrado vigente", download.content)
        self.assertIn("attachment", download.headers["content-disposition"])

        review = self.client.patch(
            f"/api/evidence/{evidence['id']}/review",
            headers=self.auditor_headers,
            json={"status": "accepted", "review_note": "Correcta"},
        )
        self.assertEqual("accepted", review.json()["status"])

        missing = self.client.patch(
            "/api/evidence/00000000-0000-4000-8000-000000000000/review",
            headers=self.auditor_headers,
            json={"status": "rejected"},
        )
        self.assertEqual(404, missing.status_code)
        not_found = self.client.get(
            "/api/evidence/00000000-0000-4000-8000-000000000000/download", headers=self.auditor_headers
        )
        self.assertEqual(404, not_found.status_code)

    def test_evidence_with_mismatched_content_is_rejected(self):
        response = self.client.post(
            self.url(self.requirement_ids[0], "/evidence"),
            headers=self.auditor_headers,
            files={"file": ("informe.pdf", b"no es un pdf", "application/pdf")},
        )
        self.assertEqual(415, response.status_code)

        long_description = self.client.post(
            self.url(self.requirement_ids[0], "/evidence"),
            headers=self.auditor_headers,
            files={"file": ("nota.txt", b"texto", "text/plain")},
            data={"description": "x" * 2001},
        )
        self.assertEqual(422, long_description.status_code)


class AssetInventoryTests(IntegrationTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        drain_queue()
        cls.document = cls.process_document()
        cls.requirement_id = cls.document["extraction"]["requisitos"][0]["id_requisito"]

    def test_template_import_listing_and_association(self):
        template = self.client.get("/api/assets/template.csv", headers=self.auditor_headers)
        self.assertTrue(template.text.startswith("codigo_activo,nombre"))

        summary = self.import_assets(ASSETS_CSV)
        self.assertEqual(2, summary["created"])
        again = self.import_assets(ASSETS_CSV)
        self.assertEqual(2, again["updated"])

        assets = self.client.get("/api/assets", headers=self.auditor_headers).json()
        by_code = {asset["asset_code"]: asset for asset in assets}
        self.assertEqual({"SRV-001", "APP-002"}, set(by_code))
        self.assertEqual("critical", by_code["SRV-001"]["context_level"])

        url = f"/api/documents/{self.document['id']}/requirements/{self.requirement_id}/assets"
        linked = self.client.put(
            url,
            headers=self.auditor_headers,
            json={"asset_ids": [by_code["SRV-001"]["id"]], "reason": "Procesa datos de tarjetas"},
        )
        self.assertEqual(["SRV-001"], [asset["asset_code"] for asset in linked.json()])

        requirements = self.client.get(
            f"/api/assets/{by_code['SRV-001']['id']}/requirements", headers=self.auditor_headers
        ).json()
        self.assertEqual([self.requirement_id], [item["requirement_id"] for item in requirements])

        duplicated = self.client.put(
            url,
            headers=self.auditor_headers,
            json={"asset_ids": [by_code["SRV-001"]["id"]] * 2},
        )
        self.assertEqual(422, duplicated.status_code)
        unknown = self.client.put(
            url,
            headers=self.auditor_headers,
            json={"asset_ids": ["00000000-0000-4000-8000-000000000000"]},
        )
        self.assertEqual(422, unknown.status_code)

    def test_invalid_inventory_returns_every_validation_error(self):
        bad = ASSETS_CSV.replace("SRV-001,Servidor de pagos,servidor,Tecnología,produccion,5", "SRV-001,Servidor de pagos,servidor,Tecnología,produccion,9")
        response = self.client.post(
            "/api/assets/import",
            headers=self.auditor_headers,
            files={"file": ("activos.csv", bad.encode(), "text/csv")},
        )
        self.assertEqual(422, response.status_code)
        self.assertTrue(response.json()["detail"]["errors"])

        wrong_type = self.client.post(
            "/api/assets/import",
            headers=self.auditor_headers,
            files={"file": ("activos.xlsx", b"x", "application/octet-stream")},
        )
        self.assertEqual(415, wrong_type.status_code)


class UserAdministrationTests(IntegrationTestCase):
    def test_auditor_manages_local_users(self):
        created = self.client.post(
            "/api/users",
            headers=self.auditor_headers,
            json={"username": "nuevo.operativo", "display_name": "Nuevo Operativo", "role": "operative", "password": NEW_PASSWORD},
        )
        self.assertEqual(201, created.status_code, created.text)
        user_id = created.json()["id"]

        duplicated = self.client.post(
            "/api/users",
            headers=self.auditor_headers,
            json={"username": "nuevo.operativo", "display_name": "Otro", "role": "operative", "password": NEW_PASSWORD},
        )
        self.assertEqual(409, duplicated.status_code)

        updated = self.client.patch(
            f"/api/users/{user_id}",
            headers=self.auditor_headers,
            json={"display_name": "Operativo Renombrado", "is_active": False, "password": CHANGED_PASSWORD},
        )
        self.assertEqual({"display_name": "Operativo Renombrado", "is_active": False},
                         {key: updated.json()[key] for key in ("display_name", "is_active")})

        listing = self.client.get("/api/users", headers=self.auditor_headers).json()
        self.assertIn(user_id, {user["id"] for user in listing})
        self.assertEqual(
            404,
            self.client.patch("/api/users/999999", headers=self.auditor_headers, json={"display_name": "Nadie"}).status_code,
        )

    def test_the_last_active_auditor_cannot_be_removed(self):
        self_deactivation = self.client.patch(
            f"/api/users/{self.auditor['id']}", headers=self.auditor_headers, json={"is_active": False}
        )
        self.assertEqual(400, self_deactivation.status_code)

        tenant = self.create_tenant()
        only_auditor = self.create_user(tenant, "auditor")
        second = self.create_user(tenant, "auditor")
        headers = self.login(second["username"])
        demoted = self.client.patch(
            f"/api/users/{second['id']}", headers=headers, json={"role": "operative"}
        )
        self.assertEqual(200, demoted.status_code)
        blocked = self.client.patch(
            f"/api/users/{only_auditor['id']}",
            headers=self.login(only_auditor["username"]),
            json={"role": "operative"},
        )
        self.assertEqual(409, blocked.status_code)

    def test_invitations_require_cognito(self):
        response = self.client.post(
            "/api/users/invitations",
            headers=self.auditor_headers,
            json={"email": "persona@entidad.com", "display_name": "Persona", "role": "operative"},
        )
        self.assertEqual(409, response.status_code)
        resend = self.client.post("/api/users/1/invitation/resend", headers=self.auditor_headers)
        self.assertEqual(409, resend.status_code)


class TenantIsolationTests(IntegrationTestCase):
    """RLS: una entidad no puede leer ni modificar datos de otra."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        drain_queue()
        cls.document = cls.process_document()
        cls.other_tenant = cls.create_tenant("Otra entidad")
        cls.other_headers = cls.login(cls.create_user(cls.other_tenant, "auditor")["username"])

    def test_other_tenant_cannot_see_or_alter_the_document(self):
        document_id = self.document["id"]
        requirement_id = self.document["extraction"]["requisitos"][0]["id_requisito"]

        self.assertEqual([], self.client.get("/api/documents", headers=self.other_headers).json())
        for response in (
            self.client.get(f"/api/documents/{document_id}", headers=self.other_headers),
            self.client.get(f"/api/documents/{document_id}/pdf", headers=self.other_headers),
            self.client.patch(
                f"/api/documents/{document_id}/requirements/{requirement_id}/management",
                headers=self.other_headers,
                json={"status": "gestionado"},
            ),
            self.client.delete(f"/api/documents/{document_id}", headers=self.other_headers),
        ):
            with self.subTest(url=str(response.url), method=response.request.method):
                self.assertEqual(404, response.status_code)

        still_there = admin_query("SELECT status FROM documents WHERE id = %s", (document_id,))
        self.assertEqual("completed", still_there[0]["status"])

    def test_database_policies_hide_rows_without_tenant_context(self):
        from app.database import connection, tenant_connection

        with connection() as conn:
            self.assertEqual(0, conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"])
        with tenant_connection(self.other_tenant) as conn:
            self.assertEqual(0, conn.execute("SELECT count(*) AS n FROM requirements").fetchone()["n"])
        with tenant_connection(self.tenant_id) as conn:
            self.assertGreater(conn.execute("SELECT count(*) AS n FROM requirements").fetchone()["n"], 0)
