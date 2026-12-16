"""
Dataset de priorización a partir del inventario real de activos.

Entrada:  ml/datasets/assets-inventory.csv  (exportado de la base: E, C, D, CIA reales)
Salidas:  ml/datasets/real-assets-v1.csv      dataset de entrenamiento
          ml/datasets/expert-sample-v1.xlsx   muestra estratificada para etiquetar

Cada activo se combina con niveles de severidad normativa (N) e insuficiencia
de evidencia (Q). La etiqueta de entrenamiento sale del baseline ponderado de la
tesis (ec. 2.3) ajustado por reglas de auditoría; la muestra para los
especialistas se etiqueta a mano y funciona como conjunto de prueba
independiente (ver merge_expert_labels.py).

    python -m ml.build_dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from app.prioritization.baseline import baseline_level, baseline_score  # noqa: E402

from .common import DATASETS, FEATURE_NAMES, RANDOM_STATE

SEVERITY = {"low": 0.25, "medium": 0.50, "high": 0.75, "critical": 1.00}
QUALITY = {"complete": 0.0, "minor_observations": 0.33, "insufficient": 0.66, "invalid": 1.0}
ORDER = ["low", "medium", "high", "critical"]
LABEL_ES = {"low": "Baja", "medium": "Media", "high": "Alta", "critical": "Crítica"}
SEVERITY_ES = {"low": "Baja", "medium": "Media", "high": "Alta", "critical": "Crítica"}
QUALITY_ES = {"complete": "Completa", "minor_observations": "Observaciones menores",
              "insufficient": "Insuficiente", "invalid": "No válida / inexistente"}
COMBOS_PER_ASSET = 4
SAMPLE_SIZE = 360


def _adjust(level: str, delta: int) -> str:
    return ORDER[min(3, max(0, ORDER.index(level) + delta))]


def rule_label(f: dict) -> str:
    """Baseline ponderado + reglas de auditoría (documentadas en ml/README.md)."""
    level = baseline_level(baseline_score(f))
    if f["E"] >= 0.8 and f["N"] >= 0.75 and f["Q"] >= 0.66:
        level = _adjust(level, 1)
    if f["E"] <= 0.4 and f["C"] <= 0.4 and f["Q"] == 0.0 and level == "critical":
        level = "high"
    if f["N"] == 0.25 and f["Q"] == 0.0 and level in ("high", "critical"):
        level = _adjust(level, -1)
    return level


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    assets = pd.read_csv(DATASETS / "assets-inventory.csv")
    rows = []
    for _, a in assets.iterrows():
        o = round((a.confidentiality + a.integrity + a.availability) / 15, 3)
        # Los activos poco expuestos y de baja criticidad son escasos en un
        # inventario financiero: para ellos se generan las 16 combinaciones de
        # N x Q, así la clase "baja" tiene casos suficientes para aprenderse.
        if a.exposure_level <= 2 and a.business_criticality <= 3:
            combos = {(sev, qual) for sev in SEVERITY for qual in QUALITY}
        else:
            combos = {(str(rng.choice(list(SEVERITY))), str(rng.choice(list(QUALITY)))) for _ in range(COMBOS_PER_ASSET)}
        for sev, qual in combos:
            f = {"E": round(a.exposure_level / 5, 3), "C": round(a.business_criticality / 5, 3),
                 "D": round(a.data_sensitivity / 5, 3), "O": o, "N": SEVERITY[sev], "Q": QUALITY[qual]}
            rows.append({"tenant": a.tenant, "asset_code": a.asset_code, "asset_type": a.asset_type,
                         "environment": a.environment, "owner_area": a.owner_area,
                         "exposure_level": a.exposure_level, "business_criticality": a.business_criticality,
                         "data_sensitivity": a.data_sensitivity, "confidentiality": a.confidentiality,
                         "integrity": a.integrity, "availability": a.availability,
                         "severity": sev, "evidence_quality": qual, **f,
                         "baseline_score": baseline_score(f), "baseline_level": baseline_level(baseline_score(f)),
                         "priority_label": rule_label(f), "labeled_by": "baseline+reglas", "source": "real-assets"})
    frame = pd.DataFrame(rows)
    # Muchos activos comparten exactamente las mismas calificaciones: se
    # conserva un caso por vector de features (con el número de activos que lo
    # comparten) para que entrenamiento y prueba no contengan casos idénticos.
    frame["n_assets"] = frame.groupby(list(FEATURE_NAMES))["asset_code"].transform("count")
    frame = frame.drop_duplicates(subset=list(FEATURE_NAMES)).reset_index(drop=True)
    frame.insert(0, "case_id", [f"C{i:05d}" for i in range(1, len(frame) + 1)])
    frame.to_csv(DATASETS / "real-assets-v1.csv", index=False)
    print(f"real-assets-v1.csv: {len(frame)} casos; clases {frame.priority_label.value_counts().to_dict()}")

    # Muestra estratificada por etiqueta sugerida x severidad (no se muestra la sugerencia).
    strata = frame.groupby(["priority_label", "severity"])
    per = max(1, SAMPLE_SIZE // strata.ngroups)
    sample = pd.concat([g.sample(min(len(g), per), random_state=RANDOM_STATE) for _, g in strata]).sort_values("case_id")
    _write_sheet(sample, DATASETS / "expert-sample-v1.xlsx")
    print(f"expert-sample-v1.xlsx: {len(sample)} casos para etiquetar")


def _write_sheet(sample: pd.DataFrame, path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Casos"
    headers = ["ID", "Activo", "Tipo", "Ambiente", "Área", "Exposición (1-5)", "Criticidad (1-5)",
               "Sensibilidad (1-5)", "C", "I", "A", "Severidad normativa", "Calidad de la evidencia",
               "Prioridad - Matheo", "Prioridad - Elías", "Comentario"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="31647C")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for _, r in sample.iterrows():
        ws.append([r.case_id, r.asset_code, r.asset_type, r.environment, r.owner_area,
                   int(r.exposure_level), int(r.business_criticality), int(r.data_sensitivity),
                   int(r.confidentiality), int(r.integrity), int(r.availability),
                   SEVERITY_ES[r["severity"]], QUALITY_ES[r["evidence_quality"]], "", "", ""])
    dv = DataValidation(type="list", formula1='"Baja,Media,Alta,Crítica"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"N2:O{ws.max_row}")
    widths = [9, 14, 14, 12, 16, 10, 10, 11, 5, 5, 5, 14, 22, 16, 16, 40]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B2"
    guide = wb.create_sheet("Instrucciones")
    for line in [
        "Etiquetado de prioridad de brechas - SIEPRIC-F",
        "",
        "Cada fila es una brecha hipotética: un activo real del inventario, el nivel de severidad del requisito incumplido",
        "y la calidad de la evidencia presentada. Indicá la prioridad de tratamiento que asignarías como auditor.",
        "",
        "Escala: Baja / Media / Alta / Crítica.",
        "Crítica: exposición o impacto que exige acción inmediata; requisito sancionable o certificable.",
        "Alta: debe tratarse en el ciclo corriente; riesgo relevante para la entidad o el regulador.",
        "Media: tratamiento planificado; impacto acotado o evidencia parcialmente satisfactoria.",
        "Baja: seguimiento; activo poco expuesto, requisito de baja severidad o evidencia casi completa.",
        "",
        "Reglas: cada uno completa su columna sin ver la del otro. No se consulta ninguna fórmula ni puntaje.",
        "Las diferencias se discuten después; el script merge_expert_labels.py calcula el acuerdo entre ambos.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    wb.save(path)


if __name__ == "__main__":
    main()
