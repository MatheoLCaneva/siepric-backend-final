import hashlib
import os
import unittest
from pathlib import Path

import siepric_nlp
from siepric_nlp.pipeline import _obligation_payloads
from siepric_nlp.weak_labels import extract_annotation_by_clause

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(os.getenv("SIEPRIC_MODEL_PATH", ROOT / "artifacts" / "siepric_nlp.joblib"))


def _expected_sha() -> str:
    return (ROOT / "artifacts" / "MODEL.sha256").read_text().split()[0]


class NlpRuntimeTests(unittest.TestCase):
    def test_pipeline_version(self):
        self.assertEqual(siepric_nlp.__version__, "0.9.0")

    def test_passive_requirement_exposes_regulated_element(self):
        text = "9.4.1 All media with cardholder data is physically secured."
        annotation = extract_annotation_by_clause(text, "requirement", document_profile="pci_dss")
        fields = {
            name: [span.to_dict() for span in getattr(annotation, name)]
            for name in ("subject", "action", "object", "condition", "frequency")
        }
        obligation = _obligation_payloads(text, fields)[0]
        self.assertEqual(obligation["voz"], "pasiva")
        self.assertEqual(obligation["sujeto"], ["All media with cardholder data"])
        self.assertEqual(obligation["elemento_regulado"], ["All media with cardholder data"])

    def test_active_requirement_uses_object_as_regulated_element(self):
        text = "La entidad debe documentar y aprobar la política de seguridad."
        annotation = extract_annotation_by_clause(text, "requirement", document_profile="bcra_a7724")
        fields = {
            name: [span.to_dict() for span in getattr(annotation, name)]
            for name in ("subject", "action", "object", "condition", "frequency")
        }
        obligation = _obligation_payloads(text, fields)[0]
        self.assertEqual(obligation["voz"], "activa")
        self.assertEqual(obligation["elemento_regulado"], obligation["objeto"])

    def test_checksum_manifest_is_well_formed(self):
        digest = _expected_sha()
        self.assertEqual(len(digest), 64)
        int(digest, 16)

    @unittest.skipUnless(MODEL.is_file(), "artefacto NLP no disponible localmente")
    def test_local_model_matches_manifest_and_loads(self):
        digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        self.assertEqual(digest, _expected_sha())
        from app.nlp_service import NlpService

        service = NlpService(MODEL)
        self.assertEqual(service.model_info.get("release_version"), "0.9.0")
        prediction = service.extractor.extract_clause(
            "The entity must implement multi-factor authentication for all remote access.",
        )
        self.assertIn(prediction["clause_type"], {"requirement", "testing_procedure", "guidance", "context"})
        self.assertIn("evidence_required", prediction["fields"])


if __name__ == "__main__":
    unittest.main()
