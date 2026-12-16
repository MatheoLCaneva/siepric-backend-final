"""Compara los reportes y elige el ganador por Macro F1."""

from __future__ import annotations

import json
import sys

from .common import REPORTS, save_json


def main() -> None:
    reports = {}
    for name in sys.argv[1:] or ["rf", "xgb"]:
        path = REPORTS / f"{name}.json"
        if path.exists():
            reports[name] = json.loads(path.read_text())
    if not reports:
        raise SystemExit("No hay reportes en ml/reports")
    ranking = sorted(reports.items(), key=lambda kv: (kv[1]["macro_f1"], kv[1]["balanced_accuracy"]), reverse=True)
    winner, best = ranking[0]
    comparison = {
        "ranking": [{"tag": t, "algorithm": r["algorithm"], "macro_f1": r["macro_f1"],
                     "balanced_accuracy": r["balanced_accuracy"], "precision_macro": r["precision_macro"],
                     "recall_macro": r["recall_macro"]} for t, r in ranking],
        "selected": {"tag": winner, "algorithm": best["algorithm"], "macro_f1": best["macro_f1"]},
    }
    save_json(comparison, REPORTS / "comparison.json")
    for item in comparison["ranking"]:
        print(f"{item['algorithm']:<13} Macro F1 {item['macro_f1']:.4f}  Balanced acc {item['balanced_accuracy']:.4f}")
    print(f"Modelo seleccionado: {best['algorithm']} ({winner})")


if __name__ == "__main__":
    main()
