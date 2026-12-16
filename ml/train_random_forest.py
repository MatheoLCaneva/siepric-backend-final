"""Entrena Random Forest con búsqueda básica de hiperparámetros."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .common import MODELS, RANDOM_STATE, REPORTS, evaluate, load_dataset, save_json, sha256_file, split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--test-set", help="CSV etiquetado por especialistas usado como conjunto de prueba")
    parser.add_argument("--tag", default="rf")
    args = parser.parse_args()
    frame = load_dataset(Path(args.dataset))
    test_set = load_dataset(Path(args.test_set)) if args.test_set else None
    X_train, X_test, y_train, y_test = split(frame, test_set=test_set)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 3, 5]},
        scoring="f1_macro",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    metrics = evaluate(grid.best_estimator_, X_test, y_test)
    report = {
        "algorithm": "RandomForest",
        "best_params": grid.best_params_,
        "cv_macro_f1": round(float(grid.best_score_), 4),
        "dataset": Path(args.dataset).name,
        "dataset_sha256": sha256_file(Path(args.dataset)),
        "train_size": int(len(y_train)),
        "test_set": Path(args.test_set).name if args.test_set else "split-25%",
        "labels_are_expert": bool(args.test_set) or (
            "labeled_by" in frame.columns
            and not frame["labeled_by"].astype(str).str.startswith(("baseline", "bootstrap")).any()
        ),
        **metrics,
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(grid.best_estimator_, MODELS / f"{args.tag}.joblib", compress=3)
    save_json(report, REPORTS / f"{args.tag}.json")
    print(f"RandomForest macro-F1 test={metrics['macro_f1']} (cv={report['cv_macro_f1']}) params={grid.best_params_}")


if __name__ == "__main__":
    main()
