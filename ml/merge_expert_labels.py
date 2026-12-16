"""
Consolida las etiquetas de los especialistas en el conjunto de prueba
expert-labels-v1.csv.

Entrada admitida:
  - ml/datasets/expert-labels-v1-raw.csv  (CSV exportado de la planilla; una
    columna "Prioridad" si hubo una sola pasada, o "Prioridad - <nombre>" por
    evaluador si hubo varias)
  - ml/datasets/expert-sample-v1.xlsx     (la planilla original completada)

Con dos o más evaluadores se calcula acuerdo exacto y kappa de Cohen y se
consolida: coincidencia -> esa etiqueta; un nivel de diferencia -> la más alta
(criterio conservador); dos o más -> queda fuera para revisión conjunta.

    python -m ml.merge_expert_labels
"""

from __future__ import annotations

import pandas as pd

from .common import DATASETS, FEATURE_NAMES

ES = {"Baja": "low", "Media": "medium", "Alta": "high", "Crítica": "critical"}
ORDER = ["low", "medium", "high", "critical"]


def _load_sheet() -> pd.DataFrame:
    raw = DATASETS / "expert-labels-v1-raw.csv"
    if raw.exists():
        return pd.read_csv(raw, encoding="utf-8-sig")
    return pd.read_excel(DATASETS / "expert-sample-v1.xlsx", sheet_name="Casos")


def main() -> None:
    sheet = _load_sheet()
    base = pd.read_csv(DATASETS / "real-assets-v1.csv").set_index("case_id")
    label_cols = [c for c in sheet.columns if c.strip().lower().startswith("prioridad")]
    if not label_cols:
        raise SystemExit("No se encontró ninguna columna 'Prioridad'.")
    labels = sheet[label_cols].apply(lambda col: col.map(ES))
    filled = labels.notna().all(axis=1)
    sheet, labels = sheet[filled], labels[filled]
    if labels.empty:
        raise SystemExit("La planilla no tiene filas con todas las columnas de prioridad completas.")

    rows, review = [], []
    if labels.shape[1] >= 2:
        from sklearn.metrics import cohen_kappa_score

        a, b = labels.iloc[:, 0], labels.iloc[:, 1]
        print(f"Evaluadores: {label_cols} | acuerdo exacto {(a == b).mean():.1%} | kappa {cohen_kappa_score(a, b, labels=ORDER):.3f}")
        labeled_by = "+".join(c.split("-", 1)[1].strip().lower() for c in label_cols if "-" in c) or "expertos"
    else:
        print(f"Una sola pasada de etiquetado ({label_cols[0]}); sin medida de acuerdo inter-evaluador.")
        labeled_by = "experto"

    for case_id, (_, row) in zip(sheet["ID"], labels.iterrows()):
        values = list(row)
        spread = max(ORDER.index(v) for v in values) - min(ORDER.index(v) for v in values)
        if spread >= 2:
            review.append((case_id, values))
            continue
        label = max(values, key=ORDER.index)
        src = base.loc[case_id]
        rows.append({"case_id": case_id, **{k: src[k] for k in FEATURE_NAMES}, "priority_label": label,
                     "labeled_by": labeled_by, "rule_label": src["priority_label"]})
    out = pd.DataFrame(rows)
    out.to_csv(DATASETS / "expert-labels-v1.csv", index=False)
    print(f"Conjunto de prueba: {len(out)} casos -> expert-labels-v1.csv; clases {out.priority_label.value_counts().to_dict()}")
    if review:
        print(f"Revisión conjunta ({len(review)}): " + ", ".join(f"{c} {v}" for c, v in review))
    same = (out["priority_label"] == out["rule_label"]).mean()
    adjacent = (abs(out["priority_label"].map(ORDER.index) - out["rule_label"].map(ORDER.index)) <= 1).mean()
    print(f"Concordancia experto vs baseline+reglas: exacta {same:.1%}, a lo sumo un nivel {adjacent:.1%}")
    cross = pd.crosstab(out["rule_label"], out["priority_label"]).reindex(index=ORDER, columns=ORDER, fill_value=0)
    print("Filas: etiqueta baseline+reglas · Columnas: etiqueta experto\n" + cross.to_string())


if __name__ == "__main__":
    main()
