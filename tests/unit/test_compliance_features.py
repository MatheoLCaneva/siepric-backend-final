from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase

from app.asset_risk import AssetCsvError, calculate_asset_risk, parse_asset_csv
from app.evidence_validation import (
    EvidenceValidationError,
    validate_evidence_file,
)
from app.security import ROLE_PERMISSIONS


VALID_HEADER = (
    "codigo_activo,nombre,tipo_activo,area_responsable,ambiente,"
    "nivel_exposicion,criticidad_negocio,sensibilidad_datos,"
    "confidencialidad,integridad,disponibilidad,cobertura_controles,"
    "controles_implementados,descripcion\n"
)


class AssetRiskTest(TestCase):
    def test_context_does_not_depend_on_declared_coverage(self):
        """
        La cobertura de controles es autodeclarada y no verificable, así que no
        interviene en el contexto del activo. Lo que atenúa una brecha es la
        evidencia aceptada, no un porcentaje escrito en una planilla.
        """
        sin_cobertura = calculate_asset_risk(
            exposure_level=5,
            business_criticality=5,
            data_sensitivity=5,
            confidentiality=5,
            integrity=5,
            availability=5,
            control_coverage=0,
        )
        con_cobertura = calculate_asset_risk(
            exposure_level=5,
            business_criticality=5,
            data_sensitivity=5,
            confidentiality=5,
            integrity=5,
            availability=5,
            control_coverage=100,
        )

        self.assertEqual(100.0, sin_cobertura["context_score"])
        self.assertEqual("critical", sin_cobertura["context_level"])
        self.assertEqual(sin_cobertura["context_score"], con_cobertura["context_score"])
        self.assertEqual(sin_cobertura["context_level"], con_cobertura["context_level"])

    def test_context_uses_model_weights(self):
        """
        Contexto = (0,20 E + 0,20 C + 0,15 D + 0,10 O) / 0,65, con cada escala
        1-5 normalizada a 0-1 y O como promedio de confidencialidad,
        integridad y disponibilidad.
        """
        resultado = calculate_asset_risk(
            exposure_level=5,
            business_criticality=3,
            data_sensitivity=4,
            confidentiality=4,
            integrity=3,
            availability=4,
            control_coverage=50,
        )

        # O = (4+3+4)/3/5 = 0,7333 -> 73,33 sobre 100
        self.assertAlmostEqual(73.33, resultado["business_impact"], places=2)
        # (0,20*1 + 0,20*0,6 + 0,15*0,8 + 0,10*0,7333) / 0,65 * 100
        self.assertAlmostEqual(78.97, resultado["context_score"], places=2)

    def test_context_bounds_and_bands(self):
        """El mínimo alcanzable con escalas 1-5 es 20 y el máximo 100."""
        minimo = calculate_asset_risk(
            exposure_level=1,
            business_criticality=1,
            data_sensitivity=1,
            confidentiality=1,
            integrity=1,
            availability=1,
            control_coverage=0,
        )
        maximo = calculate_asset_risk(
            exposure_level=5,
            business_criticality=5,
            data_sensitivity=5,
            confidentiality=5,
            integrity=5,
            availability=5,
            control_coverage=0,
        )

        self.assertEqual(20.0, minimo["context_score"])
        self.assertEqual("low", minimo["context_level"])
        self.assertEqual(100.0, maximo["context_score"])
        self.assertEqual("critical", maximo["context_level"])

    def test_exposure_moves_the_context(self):
        """A igualdad del resto, más exposición debe dar más contexto."""
        base = dict(
            business_criticality=3,
            data_sensitivity=3,
            confidentiality=3,
            integrity=3,
            availability=3,
            control_coverage=50,
        )
        bajo = calculate_asset_risk(exposure_level=1, **base)
        alto = calculate_asset_risk(exposure_level=5, **base)

        self.assertGreater(alto["context_score"], bajo["context_score"])

    def test_csv_parser_accepts_project_fields(self):
        source = VALID_HEADER + (
            "ACT-001,Core bancario,Aplicación,Tecnología,producción,5,5,5,"
            "5,5,5,75,MFA y segmentación,Servicio crítico\n"
        )

        rows = parse_asset_csv(source.encode("utf-8"))

        self.assertEqual(1, len(rows))
        self.assertEqual("ACT-001", rows[0]["asset_code"])
        self.assertEqual("Core bancario", rows[0]["name"])
        self.assertGreater(rows[0]["context_score"], 0)

    def test_csv_import_is_atomic_when_a_row_is_invalid(self):
        source = VALID_HEADER + (
            "ACT-001,Core,Aplicación,IT,prod,5,5,5,5,5,5,60,MFA,Uno\n"
            "ACT-002,Otro,Servidor,IT,prod,9,3,3,3,3,3,40,EDR,Dos\n"
        )

        with self.assertRaises(AssetCsvError) as context:
            parse_asset_csv(source.encode("utf-8"))

        self.assertIn("nivel_exposicion", str(context.exception))


class EvidenceValidationTest(TestCase):
    def test_pdf_signature_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.pdf"
            path.write_bytes(b"%PDF-1.7\ncontenido")

            filename, content_type = validate_evidence_file(path, "evidencia.pdf")

            self.assertEqual("evidencia.pdf", filename)
            self.assertEqual("application/pdf", content_type)

    def test_executable_renamed_as_pdf_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.pdf"
            path.write_bytes(b"MZ-not-a-pdf")

            with self.assertRaises(EvidenceValidationError):
                validate_evidence_file(path, "evidencia.pdf")

    def test_docx_container_is_checked_without_extracting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("[Content_Types].xml", "<Types/>")
                archive.writestr("word/document.xml", "<document/>")

            _, content_type = validate_evidence_file(path, "informe.docx")

            self.assertIn("wordprocessingml", content_type)


class RolePermissionsTest(TestCase):
    def test_operative_can_work_only_on_assigned_flow(self):
        permissions = ROLE_PERMISSIONS["operative"]

        self.assertIn("requirements:work", permissions)
        self.assertIn("evidence:upload", permissions)
        self.assertNotIn("requirements:assign", permissions)
        self.assertNotIn("requirements:edit", permissions)
        self.assertNotIn("users:manage", permissions)

    def test_auditor_can_edit_assign_and_review(self):
        permissions = ROLE_PERMISSIONS["auditor"]

        self.assertIn("requirements:edit", permissions)
        self.assertIn("requirements:assign", permissions)
        self.assertIn("evidence:review", permissions)
        self.assertIn("assets:associate", permissions)
