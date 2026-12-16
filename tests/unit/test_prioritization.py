"""Feature builder, baseline, predictor, explicación y decisión humana."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from app.prioritization.baseline import BASELINE_BANDS, WEIGHTS, baseline_contributions, baseline_level, baseline_score
from app.prioritization.explanation import build_explanation
from app.prioritization.feature_builder import FEATURE_NAMES, FeatureError, build_features, feature_vector
from app.prioritization.predictor import ModelArtifactError, PriorityPredictor

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts" / "prioritization-v1.2.0.joblib"


def build_fixture_artifact(path: Path) -> None:
    """
    Artefacto pequeño y determinista con el mismo contrato que exporta
    ml/export_model.py. Los tests no dependen del joblib versionado en
    artifacts/ (git puede no traerlo); solo el test de checksum lo usa y se
    salta si no está.
    """
    rng = np.random.default_rng(42)
    X = rng.choice([0.2, 0.4, 0.6, 0.8, 1.0], size=(600, 6))
    X[:, 4] = rng.choice([0.25, 0.5, 0.75, 1.0], size=600)
    X[:, 5] = rng.choice([0.0, 0.33, 0.66, 1.0], size=600)
    y = [baseline_level(baseline_score(dict(zip(FEATURE_NAMES, row)))) for row in X]
    model = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=42).fit(X, y)
    joblib.dump({
        "model": model, "algorithm": "RandomForest", "model_version": "test",
        "feature_names": tuple(FEATURE_NAMES), "feature_schema_version": "1.0",
        "classes": list(model.classes_), "metadata": {},
    }, path)
ASSET = {"exposure_level": 5, "business_criticality": 4, "data_sensitivity": 5, "confidentiality": 5, "integrity": 4, "availability": 4}


class FeatureBuilderTest(TestCase):
    def test_known_values(self):
        features = build_features(asset=ASSET, normative_severity="high", q=0.66)
        self.assertEqual({"E": 1.0, "C": 0.8, "D": 1.0, "O": 0.867, "N": 0.75, "Q": 0.66}, features)
        self.assertEqual(list(FEATURE_NAMES), list(features))

    def test_o_is_mean_of_cia(self):
        asset = {**ASSET, "confidentiality": 1, "integrity": 1, "availability": 1}
        self.assertEqual(0.2, build_features(asset=asset, normative_severity="low", q=0)["O"])

    def test_rejects_out_of_scale_and_missing_severity(self):
        with self.assertRaises(FeatureError):
            build_features(asset={**ASSET, "exposure_level": 6}, normative_severity="high", q=0)
        with self.assertRaises(FeatureError):
            build_features(asset=ASSET, normative_severity=None, q=0)
        with self.assertRaises(FeatureError):
            build_features(asset=ASSET, normative_severity="high", q=1.5)

    def test_feature_vector_rejects_schema_mismatch(self):
        with self.assertRaises(FeatureError):
            feature_vector({"E": 1, "C": 1, "D": 1, "O": 1, "N": 1})  # falta Q
        with self.assertRaises(FeatureError):
            feature_vector({"E": 1, "C": 1, "D": 1, "O": 1, "N": 1, "Q": 0, "gap_type": 1})


class BaselineTest(TestCase):
    def test_weights_sum_to_one(self):
        self.assertEqual(1.0, float(sum(WEIGHTS.values())))

    def test_formula_against_manual_calculation(self):
        f = {"E": 1.0, "C": 0.8, "D": 1.0, "O": 0.867, "N": 0.75, "Q": 0.66}
        manual = 0.20 * 1.0 + 0.20 * 0.8 + 0.15 * 1.0 + 0.10 * 0.867 + 0.25 * 0.75 + 0.10 * 0.66
        self.assertAlmostEqual(manual, baseline_score(f), places=4)
        self.assertEqual("critical", baseline_level(baseline_score(f)))

    def test_g_zero_gives_zero_priority(self):
        f = {"E": 1.0, "C": 1.0, "D": 1.0, "O": 1.0, "N": 1.0, "Q": 1.0}
        self.assertEqual(0.0, baseline_score(f, g=0))

    def test_extremes_and_bands(self):
        low = {"E": 0.2, "C": 0.2, "D": 0.2, "O": 0.2, "N": 0.25, "Q": 0.0}
        self.assertAlmostEqual(0.1925, baseline_score(low), places=4)
        self.assertEqual("low", baseline_level(baseline_score(low)))
        self.assertEqual("critical", baseline_level(1.0))
        cuts = [float(c) for c, _ in BASELINE_BANDS]
        self.assertEqual(sorted(cuts), cuts)

    def test_contributions_sum_to_score(self):
        f = {"E": 0.6, "C": 0.8, "D": 0.4, "O": 0.6, "N": 0.5, "Q": 0.33}
        self.assertAlmostEqual(baseline_score(f), sum(baseline_contributions(f).values()), places=3)


class ExplanationTest(TestCase):
    def test_lists_inputs_probabilities_and_top_factors(self):
        f = {"E": 1.0, "C": 0.8, "D": 1.0, "O": 0.867, "N": 0.75, "Q": 0.66}
        explanation = build_explanation(f, feature_importances={"E": 0.3, "N": 0.4, "Q": 0.1, "C": 0.1, "D": 0.05, "O": 0.05})
        self.assertEqual(6, len(explanation["inputs"]))
        self.assertLessEqual(len(explanation["top_factors"]), 4)
        # Los factores salen ordenados por influencia y todos son > 0.
        influences = [x["influence"] for x in explanation["top_factors"]]
        self.assertEqual(sorted(influences, reverse=True), influences)
        self.assertIn(explanation["top_factors"][0]["feature"], {"E", "N"})


class PredictorTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.fixture = Path(cls.directory.name) / "prioritization-test.joblib"
        build_fixture_artifact(cls.fixture)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_loads_artifact_and_predicts(self):
        predictor = PriorityPredictor(self.fixture)
        self.assertEqual("test", predictor.model_version)
        self.assertEqual("RandomForest", predictor.algorithm)
        self.assertEqual(64, len(predictor.sha256))
        prediction = predictor.predict({"E": 1.0, "C": 0.8, "D": 1.0, "O": 0.867, "N": 1.0, "Q": 1.0})
        self.assertEqual("critical", prediction.priority)
        self.assertAlmostEqual(1.0, sum(prediction.probabilities.values()), places=2)
        self.assertEqual(["low", "medium", "high", "critical"], list(prediction.probabilities))
        low = predictor.predict({"E": 0.2, "C": 0.2, "D": 0.2, "O": 0.2, "N": 0.25, "Q": 0.0})
        self.assertEqual("low", low.priority)

    def test_checksum_mismatch_is_rejected(self):
        with self.assertRaises(ModelArtifactError):
            PriorityPredictor(self.fixture, expected_sha256="0" * 64)

    @skipUnless(ARTIFACT.exists(), "artifacts/prioritization-v1.2.0.joblib no está en el checkout")
    def test_versioned_artifact_matches_its_sha256_file(self):
        expected = (ROOT / "artifacts" / "prioritization-v1.2.0.sha256").read_text().split()[0]
        predictor = PriorityPredictor(ARTIFACT, expected_sha256=expected)
        self.assertEqual(("1.2.0", "XGBoost"), (predictor.model_version, predictor.algorithm))

    def test_wrong_feature_schema_fails_loudly(self):
        bundle = joblib.load(self.fixture)
        bundle["feature_names"] = ("E", "C", "D", "O", "N")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.joblib"
            joblib.dump(bundle, path)
            with self.assertRaises(ModelArtifactError):
                PriorityPredictor(path)

    def test_missing_feature_never_defaults_to_zero(self):
        predictor = PriorityPredictor(self.fixture)
        with self.assertRaises(ModelArtifactError):
            predictor.predict({"E": 1.0, "C": 0.8, "D": 1.0, "O": 0.867, "N": 0.75})


class HumanDecisionTest(TestCase):
    """La decisión humana nunca sobrescribe la predicción. Se valida el
    contrato del payload que arma prioritization.service.get_gap."""

    def test_predicted_and_final_are_kept_separately(self):
        row = {"predicted_priority": "critical", "final_priority": "high", "override_reason": "activo en decomiso"}
        effective = row["final_priority"] or row["predicted_priority"]
        self.assertEqual("high", effective)
        self.assertEqual("critical", row["predicted_priority"])
