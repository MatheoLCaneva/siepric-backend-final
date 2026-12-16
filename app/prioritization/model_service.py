"""
Carga del artefacto de priorización (I1-I4).

Configuración separada del modelo NLP (SIEPRIC_MODEL_*):
    SIEPRIC_PRIORITY_MODEL_BUCKET
    SIEPRIC_PRIORITY_MODEL_KEY
    SIEPRIC_PRIORITY_MODEL_SHA256
    SIEPRIC_PRIORITY_MODEL_PATH

Si el artefacto no está disponible, el sistema sigue funcionando con el
baseline ponderado y lo deja registrado (algorithm = "baseline").
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

import boto3

from ..config import (
    AWS_REGION,
    PRIORITY_MODEL_BUCKET,
    PRIORITY_MODEL_KEY,
    PRIORITY_MODEL_PATH,
    PRIORITY_MODEL_SHA256,
)
from .predictor import ModelArtifactError, PriorityPredictor

logger = logging.getLogger("siepric.prioritization")
_lock = threading.Lock()
_predictor: PriorityPredictor | None = None
_load_error: str | None = None


@lru_cache(maxsize=1)
def _s3():
    return boto3.client("s3", region_name=AWS_REGION)


def ensure_priority_model_local() -> Path:
    if PRIORITY_MODEL_PATH.is_file():
        return PRIORITY_MODEL_PATH
    if not PRIORITY_MODEL_BUCKET or not PRIORITY_MODEL_KEY:
        raise ModelArtifactError(
            "El modelo de priorización no existe localmente y no se configuraron "
            "SIEPRIC_PRIORITY_MODEL_BUCKET/SIEPRIC_PRIORITY_MODEL_KEY"
        )
    PRIORITY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = PRIORITY_MODEL_PATH.with_suffix(PRIORITY_MODEL_PATH.suffix + ".part")
    try:
        _s3().download_file(PRIORITY_MODEL_BUCKET, PRIORITY_MODEL_KEY, str(temporary))
        temporary.replace(PRIORITY_MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    return PRIORITY_MODEL_PATH


def get_predictor() -> PriorityPredictor | None:
    """Devuelve el predictor cargado o None si no está disponible (fallback baseline)."""
    global _predictor, _load_error
    if _predictor is not None:
        return _predictor
    with _lock:
        if _predictor is not None:
            return _predictor
        if _load_error is not None:
            return None
        try:
            path = ensure_priority_model_local()
            _predictor = PriorityPredictor(path, expected_sha256=PRIORITY_MODEL_SHA256 or None)
        except Exception as exc:  # noqa: BLE001 - se informa y se degrada a baseline
            _load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Modelo de priorización no disponible, se usa baseline: %s", _load_error)
            return None
    return _predictor


def predictor_status() -> dict[str, object]:
    predictor = get_predictor()
    if predictor is None:
        return {"available": False, "algorithm": "baseline", "error": _load_error}
    return {
        "available": True,
        "algorithm": predictor.algorithm,
        "model_version": predictor.model_version,
        "model_sha256": predictor.sha256,
        "feature_schema_version": predictor.feature_schema_version,
        "metadata": predictor.metadata,
    }


def reset_for_tests() -> None:
    global _predictor, _load_error
    _predictor = None
    _load_error = None
