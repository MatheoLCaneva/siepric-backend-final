"""
Feature Builder del modelo de priorización.

Construye el vector [E, C, D, O, N, Q] en escala 0-1 a partir de:
  - el snapshot del activo (escalas 1-5 del inventario),
  - la severidad normativa del requisito (definida por el Auditor),
  - la insuficiencia de evidencia Q (surge de la evaluación estructurada).

No usa asset.context_score como feature: el modelo trabaja con las
dimensiones originales. Tampoco usa control_coverage (autodeclarada).

Decisión de escala: el inventario está en 1-5 y se normaliza dividiendo por 5
(0,20 · 0,40 · 0,60 · 0,80 · 1,00). La tesis muestra cuatro niveles
(0,25 · 0,50 · 0,75 · 1) para E, C, D, O; se mantiene la escala del inventario
y se ajusta la formalización del documento (ver README de prioritization).
"""

from __future__ import annotations

from typing import Any

FEATURE_SCHEMA_VERSION = "1.0"
FEATURE_NAMES: tuple[str, ...] = ("E", "C", "D", "O", "N", "Q")

SEVERITY_VALUES: dict[str, float] = {
    "low": 0.25,
    "medium": 0.50,
    "high": 0.75,
    "critical": 1.00,
}

ASSET_SCALE_MAX = 5


class FeatureError(ValueError):
    pass


def _scale(value: Any, name: str) -> float:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise FeatureError(f"{name} debe ser un entero entre 1 y {ASSET_SCALE_MAX}") from exc
    if number < 1 or number > ASSET_SCALE_MAX:
        raise FeatureError(f"{name} debe estar entre 1 y {ASSET_SCALE_MAX}")
    return round(number / ASSET_SCALE_MAX, 3)


def severity_value(normative_severity: str | None) -> float:
    if normative_severity not in SEVERITY_VALUES:
        raise FeatureError("El requisito no tiene severidad normativa válida (N)")
    return SEVERITY_VALUES[normative_severity]


def build_features(
    *,
    asset: dict[str, Any],
    normative_severity: str | None,
    q: float,
) -> dict[str, float]:
    """Devuelve el vector de features ordenado según FEATURE_NAMES."""
    if not 0.0 <= float(q) <= 1.0:
        raise FeatureError("Q debe estar entre 0 y 1")
    o = round(
        (
            _scale(asset.get("confidentiality"), "confidencialidad")
            + _scale(asset.get("integrity"), "integridad")
            + _scale(asset.get("availability"), "disponibilidad")
        )
        / 3,
        3,
    )
    features = {
        "E": _scale(asset.get("exposure_level"), "exposición"),
        "C": _scale(asset.get("business_criticality"), "criticidad"),
        "D": _scale(asset.get("data_sensitivity"), "sensibilidad"),
        "O": o,
        "N": severity_value(normative_severity),
        "Q": round(float(q), 3),
    }
    return {name: features[name] for name in FEATURE_NAMES}


def feature_vector(features: dict[str, float]) -> list[float]:
    missing = [name for name in FEATURE_NAMES if name not in features]
    extra = [name for name in features if name not in FEATURE_NAMES]
    if missing or extra:
        raise FeatureError(
            "Esquema de features inválido: faltan "
            f"{missing or 'ninguna'}, sobran {extra or 'ninguna'}"
        )
    return [float(features[name]) for name in FEATURE_NAMES]
