"""
Exporta las brechas abiertas de la base (features + baseline) para que los
especialistas etiqueten `priority_label`. Requiere acceso a la BD
(SIEPRIC_DATABASE_URL o IAM) y un tenant.

    SIEPRIC_DATABASE_URL=... python -m ml.export_candidates --tenant <uuid> --out ml/datasets/candidates.csv

La planilla resultante tiene la columna `priority_label` vacía y
`baseline_level` como referencia. El experto NO debe copiar el baseline.
"""

from __future__ import annotations

import argparse
import csv

from .common import DATASETS, FEATURE_NAMES
from app.database import tenant_connection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--out", default=str(DATASETS / "candidates.csv"))
    args = parser.parse_args()
    with tenant_connection(args.tenant) as conn:
        rows = conn.execute(
            """
            SELECT g.id AS gap_id, g.gap_type, g.requirement_id, a.asset_code,
                   p.e, p.c, p.d, p.o, p.n, p.q, p.baseline_score, p.baseline_level,
                   p.predicted_priority, p.final_priority
              FROM compliance_gaps g
              JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
              LEFT JOIN assets a ON a.tenant_id = g.tenant_id AND a.id = g.asset_id
             WHERE g.tenant_id = %s
             ORDER BY g.detected_at
            """,
            (args.tenant,),
        ).fetchall()
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gap_id", "gap_type", "requirement_id", "asset_code", *FEATURE_NAMES,
                         "baseline_score", "baseline_level", "model_suggestion", "human_decision",
                         "priority_label", "labeled_by", "notes"])
        for r in rows:
            writer.writerow([r["gap_id"], r["gap_type"], r["requirement_id"], r["asset_code"],
                             r["e"], r["c"], r["d"], r["o"], r["n"], r["q"], r["baseline_score"],
                             r["baseline_level"], r["predicted_priority"],
                             # La decisión humana registrada ya es una etiqueta válida.
                             r["final_priority"] or "", r["final_priority"] or "", "", ""])
    print(f"{len(rows)} candidatos exportados a {args.out}")


if __name__ == "__main__":
    main()
