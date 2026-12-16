"""
Explicabilidad local del resultado de priorización (RF029, L1-L3).

Con seis variables alcanza con mostrar: los inputs, las probabilidades por
clase y los factores de mayor influencia. La influencia combina el aporte del
baseline (w_v · x_v) con la importancia global del modelo cuando existe
(feature_importances_ de Random Forest / XGBoost). SHAP no es bloqueante y no
se incorpora en v1.
"""

from __future__ import annotations

from typing import Any

from .baseline import baseline_contributions
from .feature_builder import FEATURE_NAMES

FEATURE_LABELS: dict[str, str] = {
    "E": "Exposición del activo",
    "C": "Criticidad operativa",
    "D": "Sensibilidad de los datos",
    "O": "Impacto sobre el proceso",
    "N": "Severidad normativa",
    "Q": "Insuficiencia de evidencia",
}


def _qualifier(value: float) -> str:
    if value >= 0.8:
        return "muy alta"
    if value >= 0.6:
        return "alta"
    if value >= 0.4:
        return "media"
    return "baja"


def build_explanation(
    features: dict[str, float],
    *,
    feature_importances: dict[str, float] | None = None,
    top: int = 4,
) -> dict[str, Any]:
    contributions = baseline_contributions(features)
    influence: dict[str, float] = {}
    for name in FEATURE_NAMES:
        base = contributions[name]
        if feature_importances and name in feature_importances:
            # Media geométrica simple entre aporte ponderado e importancia
            # global × valor: castiga variables importantes con valor bajo.
            model_term = float(feature_importances[name]) * float(features[name])
            influence[name] = round(((base + model_term) / 2), 4)
        else:
            influence[name] = round(base, 4)
    ranked = sorted(FEATURE_NAMES, key=lambda n: influence[n], reverse=True)
    factors = [
        {
            "feature": name,
            "label": FEATURE_LABELS[name],
            "value": features[name],
            "influence": influence[name],
            "text": f"{FEATURE_LABELS[name].lower()} {_qualifier(features[name])} ({features[name]:.2f})",
        }
        for name in ranked[:top]
        if features[name] > 0
    ]
    return {
        "inputs": [
            {"feature": name, "label": FEATURE_LABELS[name], "value": features[name]}
            for name in FEATURE_NAMES
        ],
        "baseline_contributions": contributions,
        "feature_importances": feature_importances or {},
        "top_factors": factors,
    }
