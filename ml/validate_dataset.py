"""Validación del dataset: nulos, rangos, clases, duplicados, desbalance."""

from __future__ import annotations

import argparse
import sys

from .common import CLASSES, FEATURE_NAMES, load_dataset


def validate(path) -> list[str]:
    frame = load_dataset(path)
    problems: list[str] = []
    nulls = frame[[*FEATURE_NAMES, "priority_label"]].isna().sum()
    if int(nulls.sum()) > 0:
        problems.append(f"nulos: {nulls[nulls > 0].to_dict()}")
    for name in FEATURE_NAMES:
        col = frame[name].astype(float)
        if ((col < 0) | (col > 1)).any():
            problems.append(f"{name} fuera de [0,1]")
    bad = set(frame["priority_label"].astype(str)) - set(CLASSES)
    if bad:
        problems.append(f"clases inexistentes: {sorted(bad)}")
    duplicates = int(frame.duplicated(subset=[*FEATURE_NAMES, "priority_label"]).sum())
    if duplicates > len(frame) * 0.5:
        problems.append(f"demasiados duplicados exactos: {duplicates}")
    counts = frame["priority_label"].value_counts()
    if len(counts) < len(CLASSES):
        problems.append(f"faltan clases en el dataset: {set(CLASSES) - set(counts.index)}")
    elif counts.min() < 10:
        problems.append(f"clase con menos de 10 casos: {counts.to_dict()}")
    elif counts.min() < 50:
        print(f"AVISO: clase minoritaria con {counts.min()} casos; las métricas por clase tendrán mayor varianza")
    elif counts.max() / counts.min() > 15:
        print(f"AVISO: desbalance alto ({counts.max() / counts.min():.0f}x); se compensa con class_weight / sample_weight")
    print(f"{path}: {len(frame)} filas; clases {counts.to_dict()}; duplicados {duplicates}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    problems = validate(args.dataset)
    if problems:
        print("PROBLEMAS:\n - " + "\n - ".join(problems))
        sys.exit(1)
    print("Dataset válido.")


if __name__ == "__main__":
    main()
