"""Utilidades compartidas del pipeline de entrenamiento del priorizador."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.prioritization.feature_builder import FEATURE_NAMES, FEATURE_SCHEMA_VERSION  # noqa: E402

DATASETS = Path(__file__).resolve().parent / "datasets"
REPORTS = Path(__file__).resolve().parent / "reports"
MODELS = Path(__file__).resolve().parent / "models"
CLASSES = ("low", "medium", "high", "critical")
RANDOM_STATE = 42
REQUIRED_COLUMNS = [*FEATURE_NAMES, "priority_label"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise SystemExit(f"Faltan columnas en {path.name}: {missing}")
    return frame


def split(frame: pd.DataFrame, test_size: float = 0.25, test_set: pd.DataFrame | None = None):
    """
    Partición estratificada y reproducible. Si se pasa `test_set` (casos
    etiquetados por especialistas), ese es el conjunto de prueba completo y se
    excluyen del entrenamiento las filas con el mismo vector de features.
    """
    X = frame[list(FEATURE_NAMES)].astype(float).to_numpy()
    y = frame["priority_label"].astype(str).to_numpy()
    if test_set is None:
        return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    Xt = test_set[list(FEATURE_NAMES)].astype(float).to_numpy()
    yt = test_set["priority_label"].astype(str).to_numpy()
    held = {tuple(np.round(row, 3)) for row in Xt}
    keep = np.array([tuple(np.round(row, 3)) not in held for row in X])
    return X[keep], Xt, y[keep], yt


def evaluate(model, X_test, y_test) -> dict:
    """Métricas mínimas exigidas."""
    pred = model.predict(X_test)
    labels = list(CLASSES)
    return {
        "macro_f1": round(float(f1_score(y_test, pred, average="macro", labels=labels)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
        "precision_macro": round(float(precision_score(y_test, pred, average="macro", labels=labels, zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, pred, average="macro", labels=labels, zero_division=0)), 4),
        "per_class": classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(y_test, pred, labels=labels).tolist()},
        "test_size": int(len(y_test)),
    }


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def bundle(model, *, algorithm: str, model_version: str, metadata: dict) -> dict:
    """Formato del artefacto que espera app/prioritization/predictor.py."""
    return {
        "model": model,
        "algorithm": algorithm,
        "model_version": model_version,
        "feature_names": tuple(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "classes": [str(c) for c in model.classes_],
        "metadata": metadata,
    }
