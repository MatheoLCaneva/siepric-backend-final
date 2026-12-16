from __future__ import annotations

from tests.integration.harness import IntegrationTestCase, admin_query, drain_queue
from tests.integration.test_compliance_workflow import ASSETS_CSV


class EvaluatedDocumentCase(IntegrationTestCase):
    """Documento procesado y evaluado: un requisito con brecha B2, uno que
    cumple y uno sin configurar (B7)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        drain_queue()
        cls.document = cls.process_document()
        cls.document_id = cls.document["id"]
        cls.requirements = [r["id_requisito"] for r in cls.document["extraction"]["requisitos"]]
        cls.import_assets(ASSETS_CSV)
        assets = cls.client.get("/api/assets", headers=cls.auditor_headers).json()
        cls.asset_id = next(a["id"] for a in assets if a["asset_code"] == "SRV-001")
        cls.operative = cls.create_user(cls.tenant_id, "operative", "Responsable Operativo")
        cls.operative_headers = cls.login(cls.operative["username"])

        cls.partial_req, cls.compliant_req, cls.unconfigured_req = cls.requirements[:3]
        cls.partial_control = cls.configure(cls.partial_req, "critical", "Autenticación multifactor")
        cls.compliant_control = cls.configure(cls.compliant_req, "medium", "Revisión periódica de registros")
        cls.assess_control(cls.partial_control, "partial")
        cls.assess_control(cls.compliant_control, "implemented")
        response = cls.client.put(
            f"/api/controls/{cls.compliant_control}/evidence-assessment",
            headers=cls.auditor_headers,
            json={"asset_id": cls.asset_id, "quality_level": "complete"},
        )
        assert response.status_code == 200, response.text

        run = cls.client.post(f"/api/documents/{cls.document_id}/evaluations", headers=cls.auditor_headers)
        assert run.status_code == 201, run.text
        cls.evaluation_run = run.json()
        gaps = cls.client.get("/api/gaps", headers=cls.auditor_headers).json()
        cls.partial_gap = next(g for g in gaps if g["requirement_id"] == cls.partial_req)

    @classmethod
    def url(cls, requirement_id: str, suffix: str) -> str:
        return f"/api/documents/{cls.document_id}/requirements/{requirement_id}{suffix}"

    @classmethod
    def configure(cls, requirement_id: str, severity: str, control: str) -> str:
        headers = cls.auditor_headers
        steps = (
            cls.client.patch(cls.url(requirement_id, "/risk-settings"), headers=headers,
                             json={"normative_severity": severity, "severity_reason": "Definida por el auditor",
                                   "evidence_validity_days": 365}),
            cls.client.put(cls.url(requirement_id, "/controls"), headers=headers, json={"descriptions": [control]}),
            cls.client.put(cls.url(requirement_id, "/assets"), headers=headers, json={"asset_ids": [cls.asset_id]}),
            cls.client.post(cls.url(requirement_id, "/rules/approve"), headers=headers),
        )
        for response in steps:
            assert response.status_code in (200, 201), response.text
        return steps[1].json()[0]["id"]

    @classmethod
    def assess_control(cls, control_id: str, status: str) -> None:
        response = cls.client.put(
            f"/api/controls/{control_id}/assessment",
            headers=cls.auditor_headers,
            json={"asset_id": cls.asset_id, "status": status, "note": "Relevado en campo"},
        )
        assert response.status_code == 200, response.text



class EvaluationToRemediationTests(EvaluatedDocumentCase):
    """Recorre el bloque evaluación → brecha → priorización → remediación."""

    def test_run_summary_classifies_each_unit(self):
        summary = self.evaluation_run["summary"]
        self.assertEqual("completed", self.evaluation_run["status"])
        self.assertEqual(1, summary["compliant"])
        self.assertEqual(1, summary["gap_types"]["B2"])
        self.assertGreaterEqual(summary["gap_types"]["B7"], 1)
        self.assertEqual(self.evaluation_run["total_items"] - summary["compliant"], self.evaluation_run["total_gaps"])

        runs = self.client.get(f"/api/documents/{self.document_id}/evaluations", headers=self.auditor_headers).json()
        self.assertEqual(self.evaluation_run["id"], runs[0]["id"])
        detail = self.client.get(f"/api/evaluations/{self.evaluation_run['id']}", headers=self.auditor_headers)
        self.assertEqual(self.evaluation_run["id"], detail.json()["id"])
        self.assertEqual(
            404,
            self.client.get("/api/evaluations/00000000-0000-4000-8000-000000000000", headers=self.auditor_headers).status_code,
        )

    def test_gap_with_asset_and_severity_is_prioritized_by_the_model(self):
        priority = self.partial_gap["priority"]
        self.assertEqual("B2", self.partial_gap["gap_type"])
        self.assertEqual("XGBoost", priority["algorithm"])
        self.assertEqual("1.2.0", priority["model_version"])
        self.assertIn(priority["predicted"], {"low", "medium", "high", "critical"})

        detail = self.client.get(f"/api/gaps/{self.partial_gap['id']}", headers=self.auditor_headers).json()
        self.assertEqual("B2", detail["evaluation"]["primary_gap_type"])
        current = next(p for p in detail["prioritizations"] if p["is_current"])
        self.assertEqual(set("ECDONQ"), set(current["features"]))
        self.assertTrue(current["explanation"])

    def test_gap_without_asset_or_severity_is_not_prioritized(self):
        unprioritized = self.client.get(
            "/api/gaps", headers=self.auditor_headers, params={"gap_type": "B7"}
        ).json()
        self.assertTrue(unprioritized)
        self.assertTrue(all(g["priority"]["predicted"] is None for g in unprioritized))
        response = self.client.patch(
            f"/api/gaps/{unprioritized[0]['id']}/priority",
            headers=self.auditor_headers,
            json={"final_priority": "high", "override_reason": "Criterio del auditor"},
        )
        self.assertEqual(422, response.status_code)

    def test_gap_filters_and_lookup(self):
        filters = self.client.get("/api/gaps/filters", headers=self.auditor_headers).json()
        self.assertEqual([self.document_id], [d["id"] for d in filters["documents"]])
        self.assertEqual(["Tecnología"], filters["owner_areas"])
        by_asset = self.client.get("/api/gaps", headers=self.auditor_headers,
                                   params={"asset_id": self.asset_id, "q": "SRV"}).json()
        self.assertIn(self.partial_gap["id"], {g["id"] for g in by_asset})
        self.assertEqual("XGBoost", self.client.get("/api/gaps/model", headers=self.auditor_headers).json()["algorithm"])
        self.assertEqual(
            404,
            self.client.get("/api/gaps/00000000-0000-4000-8000-000000000000", headers=self.auditor_headers).status_code,
        )

    def test_priority_override_requires_justification(self):
        predicted = self.partial_gap["priority"]["predicted"]
        other = "low" if predicted != "low" else "critical"
        url = f"/api/gaps/{self.partial_gap['id']}/priority"

        unjustified = self.client.patch(url, headers=self.auditor_headers, json={"final_priority": other})
        self.assertEqual(422, unjustified.status_code)
        confirmed = self.client.patch(url, headers=self.auditor_headers, json={"final_priority": predicted})
        self.assertEqual(predicted, confirmed.json()["priority"]["final"])
        self.assertEqual(
            403,
            self.client.patch(url, headers=self.operative_headers, json={"final_priority": predicted}).status_code,
        )

    def test_rules_require_severity_and_controls(self):
        rules = self.client.get(self.url(self.partial_req, "/rules"), headers=self.auditor_headers).json()
        self.assertEqual("approved", rules[0]["status"])

        without_severity = self.client.post(self.url(self.unconfigured_req, "/rules/approve"), headers=self.auditor_headers)
        self.assertEqual(422, without_severity.status_code)
        self.client.patch(self.url(self.unconfigured_req, "/risk-settings"), headers=self.auditor_headers,
                          json={"normative_severity": "low"})
        self.client.put(self.url(self.unconfigured_req, "/controls"), headers=self.auditor_headers, json={"descriptions": []})
        without_controls = self.client.post(self.url(self.unconfigured_req, "/rules/approve"), headers=self.auditor_headers)
        self.assertEqual(422, without_controls.status_code)

    def test_assessments_validate_control_and_asset(self):
        unknown_control = self.client.put(
            "/api/controls/00000000-0000-4000-8000-000000000000/assessment",
            headers=self.auditor_headers,
            json={"asset_id": self.asset_id, "status": "implemented"},
        )
        self.assertEqual(404, unknown_control.status_code)
        unlinked_asset = self.client.put(
            f"/api/controls/{self.partial_control}/evidence-assessment",
            headers=self.auditor_headers,
            json={"asset_id": "00000000-0000-4000-8000-000000000000", "quality_level": "complete"},
        )
        self.assertEqual(422, unlinked_asset.status_code)
        foreign_evidence = self.client.put(
            f"/api/controls/{self.partial_control}/evidence-assessment",
            headers=self.auditor_headers,
            json={"asset_id": self.asset_id, "quality_level": "complete",
                  "evidence_ids": ["00000000-0000-4000-8000-000000000000"]},
        )
        self.assertEqual(422, foreign_evidence.status_code)

    def test_taxonomy_lists_the_nine_gap_types(self):
        taxonomy = self.client.get("/api/evaluation/taxonomy", headers=self.auditor_headers).json()
        self.assertEqual([f"B{n}" for n in range(1, 10)], sorted(taxonomy["gap_types"]))

    def test_document_with_evaluations_is_archived_instead_of_deleted(self):
        response = self.client.delete(f"/api/documents/{self.document_id}", headers=self.auditor_headers)
        self.assertEqual(409, response.status_code)

    def test_remediation_cycle_resolves_the_gap(self):
        gap_id = self.partial_gap["id"]
        created = self.client.post(
            f"/api/gaps/{gap_id}/remediations",
            headers=self.auditor_headers,
            json={"title": "Extender MFA al acceso remoto", "description": "Incluir VPN de proveedores",
                  "assigned_to": self.operative["id"], "due_date": "2026-11-30"},
        )
        self.assertEqual(201, created.status_code, created.text)
        action_id = created.json()["id"]
        self.assertEqual("in_treatment", self.client.get(f"/api/gaps/{gap_id}", headers=self.auditor_headers).json()["status"])

        mine = self.client.get("/api/remediations", headers=self.operative_headers, params={"mine": True}).json()
        self.assertEqual([action_id], [a["id"] for a in mine])
        # La acción muestra la referencia normativa del requisito, no su identificador interno.
        gap_reference = self.client.get(f"/api/gaps/{gap_id}", headers=self.auditor_headers).json()["reference"]
        self.assertTrue(gap_reference)
        self.assertEqual(gap_reference, mine[0]["gap"]["reference"])

        progress_url = f"/api/remediations/{action_id}/progress"
        self.assertEqual(200, self.client.patch(progress_url, headers=self.operative_headers,
                                                json={"status": "in_progress", "comment": "Iniciado"}).status_code)
        invalid = self.client.patch(progress_url, headers=self.operative_headers, json={"status": "pending"})
        self.assertEqual(422, invalid.status_code)

        evidence = self.client.post(
            f"/api/remediations/{action_id}/evidence",
            headers=self.operative_headers,
            files={"file": ("vpn.csv", b"usuario,mfa\nproveedor1,si\n", "text/csv")},
            data={"description": "Listado de cuentas VPN con MFA"},
        )
        self.assertEqual(201, evidence.status_code, evidence.text)
        evidence_id = evidence.json()["id"]
        action = self.client.get(f"/api/remediations/{action_id}", headers=self.operative_headers).json()
        self.assertEqual([evidence_id], [item["id"] for item in action["evidence"]])
        download = self.client.get(f"/api/remediation-evidence/{evidence_id}/download", headers=self.auditor_headers)
        self.assertEqual(b"usuario,mfa\nproveedor1,si\n", download.content)

        self.client.patch(progress_url, headers=self.operative_headers, json={"status": "in_review"})
        observed = self.client.post(f"/api/remediations/{action_id}/verify", headers=self.auditor_headers,
                                    json={"decision": "reopen", "note": "Faltan cuentas"})
        self.assertEqual("reopened", observed.json()["status"])
        self.client.patch(progress_url, headers=self.operative_headers, json={"status": "in_review"})
        accepted = self.client.post(f"/api/remediations/{action_id}/verify", headers=self.auditor_headers,
                                    json={"decision": "accept", "note": "Verificado", "resolve_gap": True})
        self.assertEqual("completed", accepted.json()["status"])

        gap = self.client.get(f"/api/gaps/{gap_id}", headers=self.auditor_headers).json()
        self.assertEqual(("resolved", "remediated"), (gap["status"], gap["resolution_reason"]))
        closed = self.client.post(f"/api/remediations/{action_id}/evidence", headers=self.operative_headers,
                                  files={"file": ("x.txt", b"x", "text/plain")})
        self.assertEqual(422, closed.status_code)
        new_action = self.client.post(f"/api/gaps/{gap_id}/remediations", headers=self.auditor_headers,
                                      json={"title": "Otra"})
        self.assertEqual(422, new_action.status_code)

    def test_remediation_validations(self):
        missing_gap = self.client.post("/api/gaps/00000000-0000-4000-8000-000000000000/remediations",
                                       headers=self.auditor_headers, json={"title": "X"})
        self.assertEqual(404, missing_gap.status_code)
        gaps = self.client.get("/api/gaps", headers=self.auditor_headers, params={"gap_type": "B7"}).json()
        bad_assignee = self.client.post(f"/api/gaps/{gaps[0]['id']}/remediations", headers=self.auditor_headers,
                                        json={"title": "X", "assigned_to": 999999})
        self.assertEqual(422, bad_assignee.status_code)
        action = self.client.post(f"/api/gaps/{gaps[0]['id']}/remediations", headers=self.auditor_headers,
                                  json={"title": "Completar datos"}).json()
        self.assertEqual(404, self.client.get(f"/api/remediations/{action['id']}", headers=self.operative_headers).status_code)
        self.assertEqual(action["id"], self.client.get(f"/api/remediations/{action['id']}", headers=self.auditor_headers).json()["id"])
        closing = self.client.patch(f"/api/remediations/{action['id']}/progress", headers=self.auditor_headers,
                                    json={"status": "in_progress"})
        self.assertEqual(200, closing.status_code)
        listing = self.client.get("/api/remediations", headers=self.auditor_headers, params={"status": "in_progress"}).json()
        self.assertIn(action["id"], {a["id"] for a in listing})
        self.assertEqual(404, self.client.get("/api/remediation-evidence/00000000-0000-4000-8000-000000000000/download",
                                              headers=self.auditor_headers).status_code)

    def test_dashboard_and_audit_trail(self):
        dashboard = self.client.get("/api/dashboard", headers=self.auditor_headers).json()
        self.assertGreaterEqual(dashboard["gaps"]["open_gaps"], 1)
        operative_dashboard = self.client.get("/api/dashboard", headers=self.operative_headers)
        self.assertEqual(200, operative_dashboard.status_code)

        audit = self.client.get("/api/audit-log", headers=self.auditor_headers,
                                params={"action": "evaluation_completed", "limit": 5}).json()
        self.assertEqual("evaluation_completed", audit["items"][0]["action"])
        filtered = self.client.get("/api/audit-log", headers=self.auditor_headers,
                                   params={"entity_type": "document", "entity_id": self.document_id,
                                           "user_id": self.auditor["id"], "q": "document",
                                           "since": "2020-01-01T00:00:00Z", "until": "2100-01-01T00:00:00Z"}).json()
        self.assertTrue(filtered["items"])
        events = admin_query("SELECT count(*) AS n FROM audit_log WHERE tenant_id = %s", (self.tenant_id,))
        self.assertGreaterEqual(events[0]["n"], filtered["total"])


class GapQueryAndReevaluationTests(EvaluatedDocumentCase):
    """Filtros de consulta y reevaluación con el modelo no disponible."""

    def test_each_filter_narrows_the_listing(self):
        gap = self.partial_gap
        filters = {
            "status": "open",
            "priority": gap["priority"]["predicted"],
            "gap_type": "B2",
            "document_id": self.document_id,
            "asset_id": self.asset_id,
            "owner_area": "Tecnología",
            "q": "SRV-001",
            "include_resolved": True,
        }
        for name, value in filters.items():
            with self.subTest(filter=name):
                listed = self.client.get("/api/gaps", headers=self.auditor_headers, params={name: value}).json()
                self.assertIn(gap["id"], {item["id"] for item in listed})
        self.assertEqual([], self.client.get("/api/gaps", headers=self.operative_headers).json())

        self.client.post(f"/api/gaps/{gap['id']}/remediations", headers=self.auditor_headers,
                         json={"title": "Asignada", "assigned_to": self.operative["id"]})
        by_assignee = self.client.get("/api/gaps", headers=self.auditor_headers,
                                      params={"assignee_id": self.operative["id"]}).json()
        self.assertEqual([gap["id"]], [item["id"] for item in by_assignee])
        mine = self.client.get("/api/gaps", headers=self.operative_headers).json()
        self.assertEqual([gap["id"]], [item["id"] for item in mine])
        self.assertEqual(gap["id"], self.client.get(f"/api/gaps/{gap['id']}", headers=self.operative_headers).json()["id"])

    def test_reevaluation_without_model_uses_baseline_and_keeps_human_decision(self):
        from unittest import mock

        gap = self.partial_gap
        predicted = gap["priority"]["predicted"]
        self.client.patch(f"/api/gaps/{gap['id']}/priority", headers=self.auditor_headers,
                          json={"final_priority": predicted, "override_reason": "Confirmada"})

        with mock.patch("app.prioritization.service.get_predictor", return_value=None):
            run = self.client.post(f"/api/documents/{self.document_id}/evaluations",
                                   headers=self.auditor_headers, json={"requirement_ids": [self.partial_req]})
        self.assertEqual(201, run.status_code, run.text)

        detail = self.client.get(f"/api/gaps/{gap['id']}", headers=self.auditor_headers).json()
        current = next(p for p in detail["prioritizations"] if p["is_current"])
        self.assertEqual("baseline", current["algorithm"])
        self.assertIsNone(current["final_priority"])
        self.assertEqual(predicted, current["explanation"]["previous_human_decision"]["final_priority"])
        self.assertEqual(2, len(detail["prioritizations"]))
