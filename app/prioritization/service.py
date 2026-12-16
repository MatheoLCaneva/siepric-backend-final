"""
Servicio de priorización (K1, L1-L3, M1-M3, N2-N3, O1).

`prioritize_open_gap` corre dentro de la transacción de la evaluación: por cada
brecha con G=1 calcula E,C,D,O,N,Q, el baseline y la predicción del modelo (o
baseline como fallback) y agrega una fila al histórico gap_prioritizations.
Nunca sobrescribe una predicción anterior.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from psycopg import Connection
from psycopg.types.json import Jsonb

from ..database import _insert_audit, _iso, tenant_connection, utc_now_dt
from .baseline import BASELINE_VERSION, baseline_level, baseline_score
from .explanation import build_explanation
from .feature_builder import FEATURE_SCHEMA_VERSION, FeatureError, build_features
from .model_service import get_predictor

PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


class PrioritizationError(ValueError):
    pass


class GapNotFound(PrioritizationError):
    pass


def prioritize_open_gap(
    conn: Connection,
    *,
    tenant_id: str,
    gap_id: str,
    asset: dict[str, Any] | None,
    normative_severity: str | None,
    q: float,
    created_by: int,
) -> dict[str, Any] | None:
    """
    Si faltan datos para construir el vector (brecha B7 sin activo o sin N) no
    se prioriza: la brecha queda visible con prioridad "sin calcular".
    """
    if asset is None or not normative_severity:
        return None
    try:
        features = build_features(asset=asset, normative_severity=normative_severity, q=q)
    except FeatureError:
        return None

    score = baseline_score(features)
    level = baseline_level(score)
    predictor = get_predictor()
    if predictor is not None:
        prediction = predictor.predict(features)
        predicted = prediction.priority
        confidence = prediction.confidence
        probabilities = prediction.probabilities
        model_version = prediction.model_version
        model_sha256 = prediction.model_sha256
        algorithm = prediction.algorithm
        importances = prediction.feature_importances
    else:
        predicted = level
        confidence = 1.0
        probabilities = {k: (1.0 if k == level else 0.0) for k in PRIORITY_ORDER}
        model_version = BASELINE_VERSION
        model_sha256 = None
        algorithm = "baseline"
        importances = {}
    explanation = build_explanation(features, feature_importances=importances)

    # La decisión humana anterior se conserva como referencia en la explicación,
    # pero la nueva fila arranca sin override: el auditor vuelve a confirmar.
    previous = conn.execute(
        """
        SELECT p.final_priority, p.override_reason FROM compliance_gaps g
          JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
         WHERE g.tenant_id = %s AND g.id = %s
        """,
        (tenant_id, gap_id),
    ).fetchone()
    if previous and previous["final_priority"]:
        explanation["previous_human_decision"] = {
            "final_priority": previous["final_priority"],
            "override_reason": previous["override_reason"],
        }

    now = utc_now_dt()
    row = conn.execute(
        """
        INSERT INTO gap_prioritizations
            (tenant_id, gap_id, model_version, model_sha256, feature_schema_version, algorithm,
             e, c, d, o, n, q, baseline_score, baseline_level, predicted_priority, confidence,
             probabilities_json, explanation_json, created_by, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            tenant_id, gap_id, model_version, model_sha256, FEATURE_SCHEMA_VERSION, algorithm,
            Decimal(str(features["E"])), Decimal(str(features["C"])), Decimal(str(features["D"])),
            Decimal(str(features["O"])), Decimal(str(features["N"])), Decimal(str(features["Q"])),
            Decimal(str(score)), level, predicted, Decimal(str(confidence)),
            Jsonb(probabilities), Jsonb(explanation), created_by, now,
        ),
    ).fetchone()
    conn.execute(
        "UPDATE compliance_gaps SET current_prioritization_id = %s WHERE tenant_id = %s AND id = %s",
        (row["id"], tenant_id, gap_id),
    )
    _insert_audit(
        conn,
        tenant_id=tenant_id,
        user_id=created_by,
        action="gap_prioritized",
        entity_type="gap",
        entity_id=gap_id,
        detail={"prioritization_id": str(row["id"]), "predicted_priority": predicted,
                "model_version": model_version, "algorithm": algorithm},
    )
    return {"id": str(row["id"]), "predicted_priority": predicted, "confidence": confidence}


def override_priority(
    tenant_id: str,
    gap_id: str,
    *,
    final_priority: str,
    override_reason: str,
    reviewed_by: int,
) -> dict[str, Any]:
    if final_priority not in PRIORITY_ORDER:
        raise PrioritizationError("Prioridad inválida")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        gap = conn.execute(
            "SELECT current_prioritization_id, status FROM compliance_gaps WHERE tenant_id = %s AND id = %s",
            (tenant_id, gap_id),
        ).fetchone()
        if gap is None:
            raise GapNotFound("Brecha no encontrada")
        if gap["current_prioritization_id"] is None:
            raise PrioritizationError("La brecha no tiene una priorización calculada (faltan activo o severidad)")
        row = conn.execute(
            """
            UPDATE gap_prioritizations
               SET final_priority = %s, override_reason = %s, reviewed_by = %s, reviewed_at = %s
             WHERE tenant_id = %s AND id = %s
            RETURNING predicted_priority
            """,
            (final_priority, override_reason.strip(), reviewed_by, now, tenant_id, gap["current_prioritization_id"]),
        ).fetchone()
        if row["predicted_priority"] != final_priority and not override_reason.strip():
            raise PrioritizationError("Justificá el cambio de prioridad respecto de la sugerida")
        _insert_audit(
            conn,
            tenant_id=tenant_id,
            user_id=reviewed_by,
            action="gap_priority_overridden" if row["predicted_priority"] != final_priority else "gap_priority_confirmed",
            entity_type="gap",
            entity_id=gap_id,
            detail={"predicted_priority": row["predicted_priority"], "final_priority": final_priority,
                    "override_reason": override_reason.strip()},
        )
    return get_gap(tenant_id, gap_id)


# ---------------------------------------------------------------------------
# Consulta de brechas
# ---------------------------------------------------------------------------
_GAP_SELECT = """
    SELECT g.*, d.filename AS document_filename, d.profile AS document_profile, d.period_year,
           a.asset_code, a.name AS asset_name, a.owner_area AS asset_owner_area,
           a.environment AS asset_environment,
           rc.description AS control_description,
           r.content_json -> 'identidad_normativa' ->> 'referencia' AS reference,
           LEFT(r.content_json ->> 'texto_original', 400) AS requirement_text,
           r.normative_severity,
           p.id AS prioritization_id, p.predicted_priority, p.final_priority, p.confidence,
           p.model_version, p.algorithm, p.baseline_score, p.baseline_level, p.override_reason,
           p.reviewed_at AS priority_reviewed_at,
           COALESCE(p.final_priority, p.predicted_priority) AS effective_priority,
           (SELECT COUNT(*) FROM remediation_actions ra
             WHERE ra.tenant_id = g.tenant_id AND ra.gap_id = g.id) AS remediation_count,
           (SELECT MIN(ra.due_date) FROM remediation_actions ra
             WHERE ra.tenant_id = g.tenant_id AND ra.gap_id = g.id
               AND ra.status NOT IN ('completed')) AS next_due_date,
           (SELECT STRING_AGG(DISTINCT u.display_name, ', ') FROM remediation_actions ra
              JOIN users u ON u.id = ra.assigned_to
             WHERE ra.tenant_id = g.tenant_id AND ra.gap_id = g.id) AS assignees
      FROM compliance_gaps g
      JOIN documents d ON d.tenant_id = g.tenant_id AND d.id = g.document_id
      LEFT JOIN assets a ON a.tenant_id = g.tenant_id AND a.id = g.asset_id
      LEFT JOIN requirement_controls rc ON rc.tenant_id = g.tenant_id AND rc.id = g.control_id
      LEFT JOIN requirements r ON r.tenant_id = g.tenant_id AND r.document_id = g.document_id
                              AND r.requirement_id = g.requirement_id
      LEFT JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
"""


def _gap_row_payload(row: dict[str, Any]) -> dict[str, Any]:
    reasons = row["gap_reasons"]
    if isinstance(reasons, str):
        reasons = json.loads(reasons)
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "document_filename": row["document_filename"],
        "document_profile": row["document_profile"],
        "period_year": row["period_year"],
        "requirement_id": row["requirement_id"],
        "reference": row["reference"],
        "requirement_text": row["requirement_text"],
        "normative_severity": row["normative_severity"],
        "control_id": str(row["control_id"]) if row["control_id"] else None,
        "control_description": row["control_description"],
        "asset_id": str(row["asset_id"]) if row["asset_id"] else None,
        "asset_code": row["asset_code"],
        "asset_name": row["asset_name"],
        "asset_owner_area": row["asset_owner_area"],
        "asset_environment": row["asset_environment"],
        "gap_type": row["gap_type"],
        "gap_reasons": reasons or [],
        "result": row["result"],
        "status": row["status"],
        "detected_at": _iso(row["detected_at"]),
        "last_evaluated_at": _iso(row["last_evaluated_at"]),
        "resolved_at": _iso(row["resolved_at"]),
        "resolution_reason": row["resolution_reason"],
        "evaluation_run_id": str(row["evaluation_run_id"]),
        "priority": {
            "prioritization_id": str(row["prioritization_id"]) if row["prioritization_id"] else None,
            "predicted": row["predicted_priority"],
            "final": row["final_priority"],
            "effective": row["effective_priority"],
            "confidence": float(row["confidence"]) if row["confidence"] is not None else None,
            "model_version": row["model_version"],
            "algorithm": row["algorithm"],
            "baseline_score": float(row["baseline_score"]) if row["baseline_score"] is not None else None,
            "baseline_level": row["baseline_level"],
            "override_reason": row["override_reason"],
            "reviewed_at": _iso(row["priority_reviewed_at"]),
        },
        "remediation_count": int(row["remediation_count"] or 0),
        "next_due_date": row["next_due_date"].isoformat() if row["next_due_date"] else None,
        "assignees": row["assignees"],
    }


def list_gaps(
    tenant_id: str,
    *,
    user_id: int,
    role: str,
    status: str | None = None,
    priority: str | None = None,
    gap_type: str | None = None,
    document_id: str | None = None,
    asset_id: str | None = None,
    owner_area: str | None = None,
    assignee_id: int | None = None,
    query: str | None = None,
    include_resolved: bool = False,
    limit: int = 500,
) -> list[dict[str, Any]]:
    where = ["g.tenant_id = %s"]
    params: list[Any] = [tenant_id]
    if role == "operative":
        # Solo brechas con remediaciones asignadas al usuario.
        where.append(
            "EXISTS (SELECT 1 FROM remediation_actions ra WHERE ra.tenant_id = g.tenant_id "
            "AND ra.gap_id = g.id AND ra.assigned_to = %s)"
        )
        params.append(user_id)
    if status:
        where.append("g.status = %s")
        params.append(status)
    elif not include_resolved:
        where.append("g.status <> 'resolved'")
    if priority:
        where.append("COALESCE(p.final_priority, p.predicted_priority) = %s")
        params.append(priority)
    if gap_type:
        where.append("g.gap_type = %s")
        params.append(gap_type)
    if document_id:
        where.append("g.document_id = %s")
        params.append(document_id)
    if asset_id:
        where.append("g.asset_id = %s")
        params.append(asset_id)
    if owner_area:
        where.append("a.owner_area = %s")
        params.append(owner_area)
    if assignee_id:
        where.append(
            "EXISTS (SELECT 1 FROM remediation_actions ra WHERE ra.tenant_id = g.tenant_id "
            "AND ra.gap_id = g.id AND ra.assigned_to = %s)"
        )
        params.append(assignee_id)
    if query:
        where.append(
            "(g.requirement_id ILIKE %s OR a.asset_code ILIKE %s OR a.name ILIKE %s "
            "OR rc.description ILIKE %s OR r.content_json ->> 'texto_original' ILIKE %s)"
        )
        like = f"%{query.strip()}%"
        params.extend([like] * 5)
    params.append(limit)
    sql = (
        _GAP_SELECT
        + " WHERE " + " AND ".join(where)
        + """
         ORDER BY
           CASE COALESCE(p.final_priority, p.predicted_priority)
             WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END,
           CASE p.predicted_priority
             WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END,
           g.detected_at DESC
         LIMIT %s
        """
    )
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_gap_row_payload(r) for r in rows]


def get_gap(tenant_id: str, gap_id: str, *, user_id: int | None = None, role: str | None = None) -> dict[str, Any]:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(_GAP_SELECT + " WHERE g.tenant_id = %s AND g.id = %s", (tenant_id, gap_id)).fetchone()
        if row is None:
            raise GapNotFound("Brecha no encontrada")
        if role == "operative":
            allowed = conn.execute(
                """
                SELECT 1 FROM remediation_actions
                 WHERE tenant_id = %s AND gap_id = %s AND assigned_to = %s LIMIT 1
                """,
                (tenant_id, gap_id, user_id),
            ).fetchone()
            if allowed is None:
                raise GapNotFound("Brecha no encontrada")
        payload = _gap_row_payload(row)
        item = conn.execute(
            """
            SELECT id, result, g, primary_gap_type, gap_reasons, rule_id, rule_version,
                   rule_engine_version, input_snapshot, evidence_snapshot, created_at
              FROM evaluation_items WHERE tenant_id = %s AND id = %s
            """,
            (tenant_id, row["evaluation_item_id"]),
        ).fetchone()
        history = conn.execute(
            """
            SELECT p.*, u.display_name AS reviewed_by_name
              FROM gap_prioritizations p
              LEFT JOIN users u ON u.id = p.reviewed_by
             WHERE p.tenant_id = %s AND p.gap_id = %s
             ORDER BY p.created_at DESC
            """,
            (tenant_id, gap_id),
        ).fetchall()
        actions = conn.execute(
            """
            SELECT ra.*, u.display_name AS assigned_to_name, c.display_name AS created_by_name,
                   v.display_name AS verified_by_name,
                   (SELECT COUNT(*) FROM remediation_evidence re
                     WHERE re.tenant_id = ra.tenant_id AND re.action_id = ra.id) AS evidence_count
              FROM remediation_actions ra
              LEFT JOIN users u ON u.id = ra.assigned_to
              LEFT JOIN users c ON c.id = ra.created_by
              LEFT JOIN users v ON v.id = ra.verified_by
             WHERE ra.tenant_id = %s AND ra.gap_id = %s
             ORDER BY ra.created_at
            """,
            (tenant_id, gap_id),
        ).fetchall()
        audit = conn.execute(
            """
            SELECT al.action, al.entity_type, al.entity_id, al.detail_json, al.created_at,
                   u.display_name AS user_name
              FROM audit_log al LEFT JOIN users u ON u.id = al.user_id
             WHERE al.tenant_id = %s AND (
                   (al.entity_type = 'gap' AND al.entity_id = %s)
                OR (al.entity_type = 'remediation' AND al.entity_id IN
                    (SELECT id::TEXT FROM remediation_actions WHERE tenant_id = %s AND gap_id = %s)))
             ORDER BY al.created_at DESC LIMIT 100
            """,
            (tenant_id, gap_id, tenant_id, gap_id),
        ).fetchall()

    def _json(value):
        return json.loads(value) if isinstance(value, str) else value

    payload["evaluation"] = (
        {
            "item_id": str(item["id"]),
            "result": item["result"],
            "g": int(item["g"]),
            "primary_gap_type": item["primary_gap_type"],
            "gap_reasons": _json(item["gap_reasons"]) or [],
            "rule_id": str(item["rule_id"]) if item["rule_id"] else None,
            "rule_version": item["rule_version"],
            "rule_engine_version": item["rule_engine_version"],
            "input_snapshot": _json(item["input_snapshot"]),
            "evidence_snapshot": _json(item["evidence_snapshot"]),
            "evaluated_at": _iso(item["created_at"]),
        }
        if item
        else None
    )
    payload["prioritizations"] = [
        {
            "id": str(h["id"]),
            "model_version": h["model_version"],
            "model_sha256": h["model_sha256"],
            "algorithm": h["algorithm"],
            "feature_schema_version": h["feature_schema_version"],
            "features": {k: float(h[k.lower()]) for k in ("E", "C", "D", "O", "N", "Q")},
            "baseline_score": float(h["baseline_score"]),
            "baseline_level": h["baseline_level"],
            "predicted_priority": h["predicted_priority"],
            "confidence": float(h["confidence"]),
            "probabilities": _json(h["probabilities_json"]),
            "explanation": _json(h["explanation_json"]),
            "final_priority": h["final_priority"],
            "override_reason": h["override_reason"],
            "reviewed_by_name": h["reviewed_by_name"],
            "reviewed_at": _iso(h["reviewed_at"]),
            "created_at": _iso(h["created_at"]),
            "is_current": str(h["id"]) == payload["priority"]["prioritization_id"],
        }
        for h in history
    ]
    payload["remediations"] = [
        {
            "id": str(a["id"]),
            "title": a["title"],
            "description": a["description"] or "",
            "status": a["status"],
            "assigned_to": a["assigned_to"],
            "assigned_to_name": a["assigned_to_name"],
            "due_date": a["due_date"].isoformat() if a["due_date"] else None,
            "created_by_name": a["created_by_name"],
            "created_at": _iso(a["created_at"]),
            "updated_at": _iso(a["updated_at"]),
            "verified_by_name": a["verified_by_name"],
            "verified_at": _iso(a["verified_at"]),
            "verification_note": a["verification_note"] or "",
            "evidence_count": int(a["evidence_count"] or 0),
        }
        for a in actions
    ]
    payload["history"] = [
        {
            "action": x["action"],
            "entity_type": x["entity_type"],
            "entity_id": x["entity_id"],
            "detail": _json(x["detail_json"]),
            "created_at": _iso(x["created_at"]),
            "user_name": x["user_name"],
        }
        for x in audit
    ]
    return payload


def gap_filters(tenant_id: str) -> dict[str, Any]:
    """Valores disponibles para los filtros globales (RF018/RF028)."""
    with tenant_connection(tenant_id) as conn:
        docs = conn.execute(
            """
            SELECT DISTINCT d.id, d.filename, d.period_year FROM compliance_gaps g
              JOIN documents d ON d.tenant_id = g.tenant_id AND d.id = g.document_id
             WHERE g.tenant_id = %s ORDER BY d.period_year DESC, d.filename
            """,
            (tenant_id,),
        ).fetchall()
        areas = conn.execute(
            """
            SELECT DISTINCT a.owner_area FROM compliance_gaps g
              JOIN assets a ON a.tenant_id = g.tenant_id AND a.id = g.asset_id
             WHERE g.tenant_id = %s ORDER BY 1
            """,
            (tenant_id,),
        ).fetchall()
        assignees = conn.execute(
            """
            SELECT DISTINCT u.id, u.display_name FROM remediation_actions ra
              JOIN users u ON u.id = ra.assigned_to
             WHERE ra.tenant_id = %s ORDER BY u.display_name
            """,
            (tenant_id,),
        ).fetchall()
    return {
        "documents": [{"id": str(d["id"]), "filename": d["filename"], "period_year": d["period_year"]} for d in docs],
        "owner_areas": [a["owner_area"] for a in areas],
        "assignees": [{"id": u["id"], "display_name": u["display_name"]} for u in assignees],
    }
