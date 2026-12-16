"""Validaciones de dominio que protegen las entradas del sistema."""

from __future__ import annotations

import io
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase

import joblib

from app.asset_risk import AssetCsvError, CSV_HEADERS, calculate_asset_context, parse_asset_csv
from app.errors import classify_processing_error, user_message
from app.evaluation.engine import EvaluationUnit, evaluate_unit
from app.evidence_validation import EvidenceValidationError, validate_evidence_file
from app.prioritization.explanation import build_explanation
from app.prioritization.feature_builder import FEATURE_NAMES
from app.prioritization.predictor import ModelArtifactError, PriorityPredictor
from app.prioritization.xgb_wrapper import CLASSES, LabeledXGB

ROW = "SRV-1,Servidor,servidor,TI,produccion,5,4,3,5,4,3,50,MFA,Descripción"


def csv_bytes(*rows: str, header: str = ",".join(CSV_HEADERS)) -> bytes:
    return ("\n".join((header, *rows)) + "\n").encode("utf-8")


def office_file(path: Path, members: tuple[str, ...]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name in members:
            archive.writestr(name, "<xml/>")


class EvidenceValidationTests(TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def write(self, name: str, content: bytes) -> Path:
        path = self.dir / name
        path.write_bytes(content)
        return path

    def test_accepts_files_whose_signature_matches_the_extension(self):
        docx = self.dir / "politica.docx"
        office_file(docx, ("[Content_Types].xml", "word/document.xml"))
        xlsx = self.dir / "matriz.xlsx"
        office_file(xlsx, ("[Content_Types].xml", "xl/workbook.xml"))
        valid = {
            "informe.pdf": self.write("informe.pdf", b"%PDF-1.7 contenido"),
            "captura.png": self.write("captura.png", b"\x89PNG\r\n\x1a\nresto"),
            "foto.jpg": self.write("foto.jpg", b"\xff\xd8\xff\xe0resto"),
            "foto.webp": self.write("foto.webp", b"RIFF\x00\x00\x00\x00WEBPVP8 "),
            "registro.csv": self.write("registro.csv", "fecha,evento\n".encode()),
            "politica.docx": docx,
            "matriz.xlsx": xlsx,
        }
        for name, path in valid.items():
            with self.subTest(name=name):
                self.assertEqual(name, validate_evidence_file(path, name)[0])

    def test_rejects_mismatched_unsafe_or_empty_files(self):
        broken_docx = self.dir / "roto.docx"
        office_file(broken_docx, ("[Content_Types].xml",))
        cases = (
            (self.write("a.png", b"no-png"), "a.png"),
            (self.write("a.jpg", b"no-jpg"), "a.jpg"),
            (self.write("a.webp", b"RIFF0000AVI "), "a.webp"),
            (self.write("a.txt", b"\x00binario"), "a.txt"),
            (self.write("b.txt", b"\xff\xfe\xfd texto"), "b.txt"),
            (self.write("a.xlsx", b"no es zip"), "a.xlsx"),
            (broken_docx, "roto.docx"),
            (self.write("a.exe", b"MZ"), "a.exe"),
            (self.write("vacio.pdf", b""), "vacio.pdf"),
            (self.write("x.pdf", b"%PDF-"), ".."),
            (self.write("y.pdf", b"%PDF-"), "a\x01.pdf"),
            (self.write("z.pdf", b"%PDF-"), "n" * 252 + ".pdf"),
        )
        for path, name in cases:
            with self.subTest(name=name[:20]), self.assertRaises(EvidenceValidationError):
                validate_evidence_file(path, name)


class AssetInventoryParsingTests(TestCase):
    def test_parses_semicolon_files_and_header_aliases(self):
        header = ";".join(("asset_code", "name", "asset_type", "owner_area", "environment", "exposure_level",
                           "business_criticality", "data_sensitivity", "confidentiality", "integrity",
                           "availability", "control_coverage", "implemented_controls", "description"))
        rows = parse_asset_csv(csv_bytes(ROW.replace(",", ";").replace(";50;", ";50,5;"), header=header))
        self.assertEqual("SRV-1", rows[0]["asset_code"])
        self.assertEqual(50.5, rows[0]["control_coverage"])

    def test_reports_every_invalid_row(self):
        rows = (
            ROW,
            ROW,
            ROW.replace("SRV-1", "SRV-2").replace(",5,4,3,5", ",x,4,3,5"),
            ROW.replace("SRV-1", "SRV-3").replace(",50,", ",abc,"),
            ROW.replace("SRV-1", "SRV-4").replace(",50,", ",150,"),
            ROW.replace("SRV-1", "SRV-5").replace(",Servidor,", ",,"),
            ROW.replace("SRV-1", "SRV-6").replace(",Servidor,", "," + "n" * 200 + ","),
            ",,,,,,,,,,,,,",
        )
        with self.assertRaises(AssetCsvError) as raised:
            parse_asset_csv(csv_bytes(*rows))
        messages = " ".join(raised.exception.errors)
        for fragment in ("duplicado", "entero", "número", "entre 0 y 100", "obligatorio", "supera"):
            self.assertIn(fragment, messages)

    def test_rejects_structurally_invalid_files(self):
        cases = (
            b"",
            b"\xff\xfe\x00",
            b"codigo_activo,nombre\nA,B\n",
            csv_bytes(),
            b" ",
        )
        for content in cases:
            with self.subTest(content=content[:20]), self.assertRaises(AssetCsvError):
                parse_asset_csv(content)

    def test_stops_after_fifty_errors(self):
        rows = [ROW.replace("SRV-1", f"X{n}").replace(",5,4,3", ",9,4,3") for n in range(60)]
        with self.assertRaises(AssetCsvError) as raised:
            parse_asset_csv(csv_bytes(*rows))
        self.assertEqual(51, len(raised.exception.errors))

    def test_context_requires_valid_scales(self):
        base = dict(exposure_level=3, business_criticality=3, data_sensitivity=3,
                    confidentiality=3, integrity=3, availability=3, control_coverage=50)
        with self.assertRaises(ValueError):
            calculate_asset_context(**{**base, "integrity": 6})
        with self.assertRaises(ValueError):
            calculate_asset_context(**{**base, "control_coverage": 101})
        self.assertEqual("low", calculate_asset_context(**base)["context_level"])


class ProcessingErrorTests(TestCase):
    def test_errors_are_classified_without_exposing_details(self):
        cases = {
            "storage_error": RuntimeError("NoSuchKey: objeto ausente"),
            "pdf_no_text": RuntimeError("Empty document"),
            "pdf_unreadable": RuntimeError("Cannot open PDF"),
            "model_unavailable": RuntimeError("checksum distinto"),
            "processing_error": RuntimeError("otra cosa"),
        }
        for code, error in cases.items():
            with self.subTest(code=code):
                self.assertEqual(code, classify_processing_error(error))
        self.assertIsNone(user_message(None))
        self.assertEqual(user_message("processing_error"), user_message("codigo-desconocido"))


class EngineBranchTests(TestCase):
    NOW = datetime(2026, 10, 1, tzinfo=timezone.utc)
    RULE = {"status": "approved", "normative_severity": "high", "evidence_validity_days": 30}

    def outcome(self, *, status="implemented", assessment=None, files=()):
        unit = EvaluationUnit(
            requirement={"requirement_id": "R1"}, rule=self.RULE, control={"id": "c"}, asset={"id": "a"},
            control_assessment={"status": status}, evidence_assessment=assessment,
            evidence_files=list(files),
        )
        return evaluate_unit(unit, evaluated_at=self.NOW)

    def test_unknown_statuses_and_unreviewed_files(self):
        self.assertEqual("B7", self.outcome(status="raro").primary_gap_type)
        self.assertEqual("B4", self.outcome(files=[{"id": "f"}]).primary_gap_type)

    def test_expired_scope_and_traceability_reasons(self):
        old = (self.NOW - timedelta(days=90)).isoformat()
        outcome = self.outcome(assessment={
            "quality_level": "minor_observations", "reviewed_at": old, "period_coverage": "partial",
            "asset_scope": "partial", "control_scope": "no", "traceable": False, "attributable": False,
        })
        codes = {reason.code for reason in outcome.gap_reasons}
        self.assertEqual({"B4", "B5", "B6", "B8", "B9"}, codes)
        self.assertEqual("B5", outcome.primary_gap_type)
        self.assertEqual("B5", self.outcome(assessment={"quality_level": "complete",
                                                         "reviewed_at": "no-es-fecha",
                                                         "period_coverage": "no"}).primary_gap_type)
        naive = datetime(2026, 9, 30).isoformat()
        self.assertEqual(0, self.outcome(assessment={"quality_level": "complete", "reviewed_at": naive}).g)


class PredictorArtifactTests(TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "modelo.joblib"

    def bundle(self, **overrides):
        model = LabeledXGB(n_estimators=5, max_depth=2).fit(
            [[0.2] * 6, [0.4] * 6, [0.7] * 6, [1.0] * 6] * 3, list(CLASSES) * 3
        )
        bundle = {"model": model, "algorithm": "XGBoost", "model_version": "t",
                  "feature_names": FEATURE_NAMES, "feature_schema_version": "1.0",
                  "classes": list(CLASSES), "metadata": {}}
        bundle.update(overrides)
        joblib.dump(bundle, self.path)

    def test_labeled_xgb_round_trip(self):
        self.bundle()
        predictor = PriorityPredictor(self.path)
        prediction = predictor.predict(dict(zip(FEATURE_NAMES, [1.0] * 6)))
        self.assertIn(prediction.priority, CLASSES)
        self.assertEqual(set(FEATURE_NAMES), set(predictor.feature_importances))
        self.assertEqual("t", prediction.as_dict()["model_version"])

    def test_incompatible_artifacts_are_rejected(self):
        self.path.write_bytes(b"")
        with self.assertRaises(ModelArtifactError):
            PriorityPredictor(self.path)
        for overrides in ({"feature_names": ("E",)}, {"feature_schema_version": "0.1"},
                          {"classes": ["a", "b"]}):
            self.bundle(**overrides)
            with self.subTest(overrides=list(overrides)), self.assertRaises(ModelArtifactError):
                PriorityPredictor(self.path)
        joblib.dump(["no", "es", "dict"], self.path)
        with self.assertRaises(ModelArtifactError):
            PriorityPredictor(self.path)
        self.bundle()
        with self.assertRaises(ModelArtifactError):
            PriorityPredictor(self.path, expected_sha256="0" * 64)

    def test_explanation_combines_model_importances_and_qualifiers(self):
        features = {"E": 1.0, "C": 0.6, "D": 0.4, "O": 0.2, "N": 0.75, "Q": 0.66}
        weighted = build_explanation(features, feature_importances={name: 0.5 for name in FEATURE_NAMES}, top=6)
        texts = " ".join(factor["text"] for factor in weighted["top_factors"])
        for qualifier in ("muy alta", "alta", "media", "baja"):
            self.assertIn(qualifier, texts)
        self.assertEqual(features, {f["feature"]: f["value"] for f in weighted["top_factors"]})


class CsvSnifferFallbackTests(TestCase):
    def test_single_column_input_uses_default_dialect(self):
        with self.assertRaises(AssetCsvError) as raised:
            parse_asset_csv(io.BytesIO(b"solo_una_columna\nvalor\n").getvalue())
        self.assertIn("Faltan columnas", raised.exception.errors[0])
