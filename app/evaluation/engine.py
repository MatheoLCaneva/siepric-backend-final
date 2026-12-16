"""
Motor determinista de evaluación de cumplimiento (RF014).

Recibe una unidad (requisito + control + activo + relevamiento del control +
evaluación de evidencia + regla aprobada) y devuelve un resultado, la variable
G y la taxonomía de brecha B1-B9 de la tesis (Tabla 2.V).

Es una función pura: mismos insumos y misma RULE_ENGINE_VERSION -> mismo
resultado. No consulta la base ni el reloj; la fecha de evaluación se recibe
como parámetro para que el resultado sea reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

RULE_ENGINE_VERSION = "1.0.0"

RESULT_COMPLIANT = "compliant"
RESULT_NON_COMPLIANT = "non_compliant"
RESULT_EVIDENCE_INSUFFICIENT = "evidence_insufficient"
RESULT_NOT_EVALUABLE = "not_evaluable"

GAP_LABELS: dict[str, str] = {
    "B1": "Control ausente",
    "B2": "Control parcial",
    "B3": "Evidencia inexistente",
    "B4": "Evidencia insuficiente",
    "B5": "Evidencia vencida",
    "B6": "Brecha de alcance",
    "B7": "Brecha de datos",
    "B8": "Brecha de trazabilidad",
    "B9": "Brecha de no repudio",
}

# Qué resultado corresponde a cada tipo de brecha cuando es la causa principal.
GAP_RESULT: dict[str, str] = {
    "B1": RESULT_NON_COMPLIANT,
    "B2": RESULT_NON_COMPLIANT,
    "B3": RESULT_EVIDENCE_INSUFFICIENT,
    "B4": RESULT_EVIDENCE_INSUFFICIENT,
    "B5": RESULT_EVIDENCE_INSUFFICIENT,
    "B6": RESULT_EVIDENCE_INSUFFICIENT,
    "B7": RESULT_NOT_EVALUABLE,
    "B8": RESULT_EVIDENCE_INSUFFICIENT,
    "B9": RESULT_EVIDENCE_INSUFFICIENT,
}

# Orden de precedencia para elegir la brecha principal cuando una unidad
# presenta varios problemas. Primero lo estructural (control), después lo que
# impide evaluar, y por último los defectos de la evidencia.
GAP_PRECEDENCE: tuple[str, ...] = ("B1", "B2", "B7", "B3", "B5", "B6", "B8", "B9", "B4")

# Q (insuficiencia de evidencia) según la calidad global relevada (Tabla 2.II).
QUALITY_TO_Q: dict[str, float] = {
    "complete": 0.0,
    "minor_observations": 0.33,
    "insufficient": 0.66,
    "invalid": 1.0,
}
Q_NO_EVIDENCE = 1.0


@dataclass(frozen=True)
class GapReason:
    code: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "label": GAP_LABELS[self.code], "detail": self.detail}


@dataclass(frozen=True)
class EvaluationUnit:
    """Insumos de una evaluación. Todos son snapshots ya materializados."""

    requirement: dict[str, Any]
    rule: dict[str, Any] | None
    control: dict[str, Any] | None
    asset: dict[str, Any] | None
    control_assessment: dict[str, Any] | None
    evidence_assessment: dict[str, Any] | None
    evidence_files: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationOutcome:
    result: str
    g: int
    primary_gap_type: str | None
    gap_reasons: list[GapReason]
    q: float
    rule_engine_version: str = RULE_ENGINE_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "result": self.result,
            "g": self.g,
            "primary_gap_type": self.primary_gap_type,
            "primary_gap_label": GAP_LABELS.get(self.primary_gap_type or "", None),
            "gap_reasons": [reason.as_dict() for reason in self.gap_reasons],
            "q": self.q,
            "rule_engine_version": self.rule_engine_version,
        }


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def evidence_quality_to_q(quality_level: str | None) -> float:
    if quality_level is None:
        return Q_NO_EVIDENCE
    return QUALITY_TO_Q.get(quality_level, Q_NO_EVIDENCE)


def evaluate_unit(unit: EvaluationUnit, *, evaluated_at: datetime) -> EvaluationOutcome:
    """
    Aplica la regla aprobada sobre la unidad y devuelve el resultado.

    La existencia de la brecha surge exclusivamente de estas reglas; la
    priorización (modelo estadístico) solo actúa después y únicamente si G = 1.
    """
    reasons: list[GapReason] = []

    # --- B7: sin datos suficientes para evaluar ------------------------------
    if unit.rule is None or unit.rule.get("status") != "approved":
        reasons.append(GapReason("B7", "El requisito no tiene una regla de evaluación aprobada."))
    if not unit.rule or not unit.rule.get("normative_severity"):
        reasons.append(GapReason("B7", "El requisito no tiene severidad normativa definida."))
    if unit.asset is None:
        reasons.append(GapReason("B7", "El requisito no tiene activos asociados."))
    if unit.control is None:
        reasons.append(GapReason("B7", "El requisito no tiene controles esperados definidos."))

    q = evidence_quality_to_q(
        (unit.evidence_assessment or {}).get("quality_level") if unit.evidence_assessment else None
    )

    if reasons:
        return _outcome(reasons, q)

    # --- Estado del control por activo (B1 / B2 / B7) ------------------------
    status = (unit.control_assessment or {}).get("status")
    if status in (None, "unknown"):
        reasons.append(
            GapReason("B7", "No se relevó el estado del control sobre el activo (desconocido).")
        )
        return _outcome(reasons, q)
    if status == "not_implemented":
        reasons.append(GapReason("B1", "El control no está implementado para el activo alcanzado."))
    elif status == "partial":
        reasons.append(GapReason("B2", "El control existe pero no cubre completamente el requisito o su alcance."))
    elif status != "implemented":
        reasons.append(GapReason("B7", f"Estado de control no reconocido: {status!r}."))
        return _outcome(reasons, q)

    # --- Evidencia (B3 / B4 / B5 / B6 / B8 / B9) -----------------------------
    assessment = unit.evidence_assessment
    if assessment is None:
        if unit.evidence_files:
            reasons.append(
                GapReason(
                    "B4",
                    f"Hay {len(unit.evidence_files)} archivo(s) presentados pero la evidencia "
                    "no fue evaluada por el auditor para este control y activo.",
                )
            )
        else:
            reasons.append(GapReason("B3", "No se presentó evidencia para el control sobre el activo."))
        return _outcome(reasons, q)

    quality = assessment.get("quality_level")
    if quality == "invalid":
        reasons.append(GapReason("B3", "La evidencia presentada fue considerada no válida o inexistente."))

    validity_days = int(unit.rule.get("evidence_validity_days") or 365)
    reviewed_at = _parse_dt(assessment.get("reviewed_at"))
    expired = not bool(assessment.get("is_current", True))
    if reviewed_at is not None and evaluated_at - reviewed_at > timedelta(days=validity_days):
        expired = True
    if expired:
        reasons.append(
            GapReason("B5", f"La evidencia está vencida o supera la vigencia de {validity_days} días de la regla.")
        )
    if assessment.get("period_coverage") == "no":
        reasons.append(GapReason("B5", "La evidencia no cubre el período exigido."))

    if assessment.get("asset_scope") in ("partial", "no"):
        reasons.append(GapReason("B6", "La evidencia no corresponde (o corresponde parcialmente) al activo alcanzado."))
    if assessment.get("control_scope") in ("partial", "no"):
        reasons.append(GapReason("B6", "La evidencia no corresponde (o corresponde parcialmente) al control esperado."))

    if not bool(assessment.get("traceable", True)):
        reasons.append(GapReason("B8", "No puede reconstruirse el origen de la evidencia."))
    if not bool(assessment.get("attributable", True)):
        reasons.append(GapReason("B9", "La evidencia no permite atribuir la acción a una identidad, fecha u origen confiable."))

    if quality == "insufficient":
        reasons.append(GapReason("B4", "La evidencia existe pero no permite sostener una conclusión confiable de cumplimiento."))
    if assessment.get("period_coverage") == "partial" and quality not in ("insufficient", "invalid"):
        reasons.append(GapReason("B4", "La evidencia cubre parcialmente el período exigido."))

    return _outcome(reasons, q)


def _outcome(reasons: list[GapReason], q: float) -> EvaluationOutcome:
    if not reasons:
        return EvaluationOutcome(RESULT_COMPLIANT, 0, None, [], q)
    # Deduplicar preservando orden; elegir principal por precedencia.
    seen: set[tuple[str, str]] = set()
    unique: list[GapReason] = []
    for reason in reasons:
        key = (reason.code, reason.detail)
        if key not in seen:
            seen.add(key)
            unique.append(reason)
    primary = min(unique, key=lambda r: GAP_PRECEDENCE.index(r.code)).code
    return EvaluationOutcome(GAP_RESULT[primary], 1, primary, unique, q)
