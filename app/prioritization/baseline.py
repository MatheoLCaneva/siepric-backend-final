"""
Modelo ponderado baseline (función de priorización de la tesis, ec. 2.3):

    P = G · (0,20 E + 0,20 C + 0,15 D + 0,10 O + 0,25 N + 0,10 Q)

Sirve para (1) contrastar la IA y (2) fallback explicable si el modelo no está
disponible. Las bandas son constantes calibrables; se documentan en el README.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from .feature_builder import FEATURE_NAMES, feature_vector

WEIGHTS: dict[str, Decimal] = {
    "E": Decimal("0.20"),
    "C": Decimal("0.20"),
    "D": Decimal("0.15"),
    "O": Decimal("0.10"),
    "N": Decimal("0.25"),
    "Q": Decimal("0.10"),
}
assert sum(WEIGHTS.values()) == Decimal("1.00")

# Cortes de la escala 0-1 del baseline. Con G=1 el mínimo teórico es 0,1925
# (todo en el nivel más bajo) y el máximo 1.
BASELINE_BANDS: tuple[tuple[Decimal, str], ...] = (
    (Decimal("0.45"), "low"),
    (Decimal("0.60"), "medium"),
    (Decimal("0.75"), "high"),
)
BASELINE_VERSION = "baseline-1.0"


def baseline_score(features: dict[str, float], *, g: int = 1) -> float:
    vector = feature_vector(features)
    if g == 0:
        return 0.0
    total = sum(
        Decimal(str(value)) * WEIGHTS[name] for name, value in zip(FEATURE_NAMES, vector)
    )
    return float(total.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def baseline_level(score: float) -> str:
    value = Decimal(str(score))
    for cut, label in BASELINE_BANDS:
        if value < cut:
            return label
    return "critical"


def baseline_contributions(features: dict[str, float]) -> dict[str, float]:
    """Aporte w_v · x_v de cada dimensión; suma el score."""
    return {
        name: float((Decimal(str(features[name])) * WEIGHTS[name]).quantize(Decimal("0.0001")))
        for name in FEATURE_NAMES
    }
