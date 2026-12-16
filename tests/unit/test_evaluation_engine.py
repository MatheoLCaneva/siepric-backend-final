"""Motor determinista, taxonomía B1-B9 y reproducibilidad."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest import TestCase

from app.evaluation.engine import (
    GAP_LABELS,
    RULE_ENGINE_VERSION,
    EvaluationUnit,
    evaluate_unit,
    evidence_quality_to_q,
)

NOW = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)
RULE = {"status": "approved", "normative_severity": "high", "evidence_validity_days": 365}
REQ = {"requirement_id": "REQ-1", "normative_severity": "high"}
CONTROL = {"id": "c1", "description": "Monitoreo de accesos privilegiados"}
ASSET = {"id": "a1", "asset_code": "SRV-01", "exposure_level": 5, "business_criticality": 5,
         "data_sensitivity": 4, "confidentiality": 5, "integrity": 4, "availability": 5}
GOOD_EVIDENCE = {"quality_level": "complete", "asset_scope": "yes", "control_scope": "yes", "is_current": True,
                 "period_coverage": "yes", "traceable": True, "attributable": True,
                 "reviewed_at": (NOW - timedelta(days=10)).isoformat()}


def unit(**overrides) -> EvaluationUnit:
    base = dict(requirement=REQ, rule=RULE, control=CONTROL, asset=ASSET,
                control_assessment={"status": "implemented"}, evidence_assessment=GOOD_EVIDENCE, evidence_files=[{"id": "e1"}])
    base.update(overrides)
    return EvaluationUnit(**base)


class EngineTaxonomyTest(TestCase):
    def test_compliant_unit_has_g_zero_and_no_gap(self):
        outcome = evaluate_unit(unit(), evaluated_at=NOW)
        self.assertEqual("compliant", outcome.result)
        self.assertEqual(0, outcome.g)
        self.assertIsNone(outcome.primary_gap_type)
        self.assertEqual(0.0, outcome.q)

    def test_minor_observations_still_compliant_with_q_033(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "quality_level": "minor_observations"}), evaluated_at=NOW)
        self.assertEqual("compliant", outcome.result)
        self.assertEqual(0.33, outcome.q)

    def test_b1_control_absent(self):
        outcome = evaluate_unit(unit(control_assessment={"status": "not_implemented"}), evaluated_at=NOW)
        self.assertEqual(("non_compliant", 1, "B1"), (outcome.result, outcome.g, outcome.primary_gap_type))

    def test_b2_control_partial(self):
        outcome = evaluate_unit(unit(control_assessment={"status": "partial"}), evaluated_at=NOW)
        self.assertEqual(("non_compliant", "B2"), (outcome.result, outcome.primary_gap_type))

    def test_b3_no_evidence(self):
        outcome = evaluate_unit(unit(evidence_assessment=None, evidence_files=[]), evaluated_at=NOW)
        self.assertEqual(("evidence_insufficient", "B3"), (outcome.result, outcome.primary_gap_type))
        self.assertEqual(1.0, outcome.q)

    def test_b4_evidence_insufficient(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "quality_level": "insufficient"}), evaluated_at=NOW)
        self.assertEqual(("evidence_insufficient", "B4"), (outcome.result, outcome.primary_gap_type))
        self.assertEqual(0.66, outcome.q)

    def test_b4_when_files_exist_but_were_not_assessed(self):
        outcome = evaluate_unit(unit(evidence_assessment=None), evaluated_at=NOW)
        self.assertEqual("B4", outcome.primary_gap_type)

    def test_b5_evidence_expired_by_rule_validity(self):
        old = {**GOOD_EVIDENCE, "reviewed_at": (NOW - timedelta(days=400)).isoformat()}
        outcome = evaluate_unit(unit(evidence_assessment=old), evaluated_at=NOW)
        self.assertEqual("B5", outcome.primary_gap_type)

    def test_b5_evidence_flagged_not_current(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "is_current": False}), evaluated_at=NOW)
        self.assertEqual("B5", outcome.primary_gap_type)

    def test_b6_scope_mismatch(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "asset_scope": "no"}), evaluated_at=NOW)
        self.assertEqual("B6", outcome.primary_gap_type)

    def test_b7_missing_rule(self):
        outcome = evaluate_unit(unit(rule=None), evaluated_at=NOW)
        self.assertEqual(("not_evaluable", "B7"), (outcome.result, outcome.primary_gap_type))

    def test_b7_missing_asset_or_control(self):
        self.assertEqual("B7", evaluate_unit(unit(asset=None), evaluated_at=NOW).primary_gap_type)
        self.assertEqual("B7", evaluate_unit(unit(control=None), evaluated_at=NOW).primary_gap_type)

    def test_b7_unknown_control_status(self):
        outcome = evaluate_unit(unit(control_assessment=None), evaluated_at=NOW)
        self.assertEqual("B7", outcome.primary_gap_type)

    def test_b8_not_traceable(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "traceable": False}), evaluated_at=NOW)
        self.assertEqual("B8", outcome.primary_gap_type)

    def test_b9_not_attributable(self):
        outcome = evaluate_unit(unit(evidence_assessment={**GOOD_EVIDENCE, "attributable": False}), evaluated_at=NOW)
        self.assertEqual("B9", outcome.primary_gap_type)

    def test_multiple_problems_keep_all_reasons_and_pick_primary_by_precedence(self):
        bad = {**GOOD_EVIDENCE, "traceable": False, "attributable": False, "quality_level": "insufficient"}
        outcome = evaluate_unit(unit(control_assessment={"status": "partial"}, evidence_assessment=bad), evaluated_at=NOW)
        codes = [r.code for r in outcome.gap_reasons]
        self.assertEqual("B2", outcome.primary_gap_type)
        self.assertEqual({"B2", "B8", "B9", "B4"}, set(codes))
        self.assertEqual("non_compliant", outcome.result)

    def test_taxonomy_covers_b1_to_b9(self):
        self.assertEqual([f"B{i}" for i in range(1, 10)], list(GAP_LABELS))


class EngineReproducibilityTest(TestCase):
    def test_same_inputs_same_version_same_outcome(self):
        a = evaluate_unit(unit(control_assessment={"status": "partial"}), evaluated_at=NOW)
        b = evaluate_unit(unit(control_assessment={"status": "partial"}), evaluated_at=NOW)
        self.assertEqual(a.as_dict(), b.as_dict())
        self.assertEqual(RULE_ENGINE_VERSION, a.rule_engine_version)

    def test_outcome_depends_on_evaluation_date_only_through_validity(self):
        later = NOW + timedelta(days=380)
        self.assertEqual("compliant", evaluate_unit(unit(), evaluated_at=NOW).result)
        self.assertEqual("B5", evaluate_unit(unit(), evaluated_at=later).primary_gap_type)

    def test_q_mapping(self):
        self.assertEqual([0.0, 0.33, 0.66, 1.0, 1.0],
                         [evidence_quality_to_q(x) for x in ("complete", "minor_observations", "insufficient", "invalid", None)])
