from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import boto3

from .config import AWS_REGION, MODEL_BUCKET, MODEL_KEY, MODEL_PATH, MODEL_SHA256


@lru_cache(maxsize=1)
def _s3():
    return boto3.client("s3", region_name=AWS_REGION)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_model(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("El modelo NLP no existe o está vacío")
    if MODEL_SHA256 and _sha256(path) != MODEL_SHA256:
        raise RuntimeError("El checksum del modelo NLP no coincide con el esperado")


def ensure_model_local() -> Path:
    """Garantiza que el modelo confiable esté disponible localmente para joblib."""

    if MODEL_PATH.is_file():
        _verify_model(MODEL_PATH)
        return MODEL_PATH

    if not MODEL_BUCKET or not MODEL_KEY:
        raise RuntimeError(
            "El modelo no existe localmente y no se configuraron "
            "SIEPRIC_MODEL_BUCKET/SIEPRIC_MODEL_KEY"
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")

    try:
        _s3().download_file(MODEL_BUCKET, MODEL_KEY, str(temporary))
        _verify_model(temporary)
        temporary.replace(MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)

    return MODEL_PATH
