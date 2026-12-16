"""
Predictor en runtime (J1, J2).

Carga una única vez el artefacto versionado (joblib) y devuelve la prioridad
sugerida con probabilidades por clase. Valida el esquema de features: si el
artefacto espera otra cosa, falla de manera controlada y nunca infiere un 0.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .feature_builder import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, FeatureError, feature_vector

logger = logging.getLogger("siepric.prioritization")

PRIORITY_CLASSES: tuple[str, ...] = ("low", "medium", "high", "critical")


class ModelArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    priority: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    algorithm: str
    model_sha256: str | None
    feature_schema_version: str
    feature_importances: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "priority": self.priority,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "model_version": self.model_version,
            "algorithm": self.algorithm,
            "model_sha256": self.model_sha256,
            "feature_schema_version": self.feature_schema_version,
        }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PriorityPredictor:
    def __init__(self, artifact_path: Path, *, expected_sha256: str | None = None):
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            raise ModelArtifactError("El artefacto del modelo de priorización no existe o está vacío")
        self.sha256 = sha256_of(artifact_path)
        if expected_sha256 and self.sha256 != expected_sha256.lower():
            raise ModelArtifactError("El checksum del modelo de priorización no coincide con el esperado")
        bundle = joblib.load(artifact_path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ModelArtifactError("El artefacto debe ser un dict con la clave 'model'")
        self.model = bundle["model"]
        self.model_version = str(bundle.get("model_version") or "unknown")
        self.algorithm = str(bundle.get("algorithm") or type(self.model).__name__)
        self.feature_schema_version = str(bundle.get("feature_schema_version") or "")
        feature_names = tuple(bundle.get("feature_names") or ())
        if feature_names != FEATURE_NAMES:
            raise ModelArtifactError(
                f"El modelo espera features {feature_names}, el runtime produce {FEATURE_NAMES}"
            )
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ModelArtifactError(
                f"Esquema de features {self.feature_schema_version!r} incompatible con {FEATURE_SCHEMA_VERSION!r}"
            )
        classes = list(bundle.get("classes") or getattr(self.model, "classes_", []))
        self.classes = [str(c) for c in classes]
        if set(self.classes) != set(PRIORITY_CLASSES):
            raise ModelArtifactError(f"Clases del modelo inesperadas: {self.classes}")
        self.metadata = dict(bundle.get("metadata") or {})
        importances = getattr(self.model, "feature_importances_", None)
        self.feature_importances = (
            {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, importances)}
            if importances is not None
            else {}
        )
        logger.info(
            "Modelo de priorización %s (%s) cargado; sha256=%s",
            self.model_version,
            self.algorithm,
            self.sha256[:12],
        )

    def predict(self, features: dict[str, float]) -> Prediction:
        try:
            vector = feature_vector(features)
        except FeatureError as exc:
            raise ModelArtifactError(str(exc)) from exc
        proba = self.model.predict_proba([vector])[0]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(self.classes, proba)}
        # Orden estable de salida.
        probabilities = {cls: probabilities[cls] for cls in PRIORITY_CLASSES}
        priority = max(probabilities, key=probabilities.get)
        return Prediction(
            priority=priority,
            confidence=probabilities[priority],
            probabilities=probabilities,
            model_version=self.model_version,
            algorithm=self.algorithm,
            model_sha256=self.sha256,
            feature_schema_version=self.feature_schema_version,
            feature_importances=self.feature_importances,
        )
