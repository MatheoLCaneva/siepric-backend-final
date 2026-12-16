"""Vista consolidada e indicadores (RF017, RF039, Q1-Q2)."""

from __future__ import annotations

from typing import Any

from .database import _iso, tenant_connection
from .prioritization.model_service import predictor_status


def dashboard_summary(tenant_id: str, *, user_id: int, role: str) -> dict[str, Any]:
    with tenant_connection(tenant_id) as conn:
        if role == "operative":
            reqs = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE COALESCE(rm.status, 'pendiente') = 'pendiente') AS pending,
                       COUNT(*) FILTER (WHERE rm.status = 'en_revision') AS in_review,
                       COUNT(*) FILTER (WHERE rm.status = 'gestionado') AS managed,
                       COUNT(*) FILTER (WHERE rm.status = 'requiere_accion') AS requires_action
                  FROM requirement_assignments ra
                  JOIN requirements r ON r.tenant_id = ra.tenant_id AND r.document_id = ra.document_id
                                      AND r.requirement_id = ra.requirement_id AND r.is_active
                  LEFT JOIN requirement_management rm ON rm.tenant_id = r.tenant_id
                       AND rm.document_id = r.document_id AND rm.requirement_id = r.requirement_id
                 WHERE ra.tenant_id = %s AND ra.user_id = %s
                """,
                (tenant_id, user_id),
            ).fetchone()
            gap_filter = (
                " AND EXISTS (SELECT 1 FROM remediation_actions x WHERE x.tenant_id = g.tenant_id "
                "AND x.gap_id = g.id AND x.assigned_to = %s)"
            )
            gap_params: tuple = (tenant_id, user_id)
            rem_filter = " AND ra.assigned_to = %s"
            rem_params: tuple = (tenant_id, user_id)
        else:
            reqs = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE COALESCE(rm.status, 'pendiente') = 'pendiente') AS pending,
                       COUNT(*) FILTER (WHERE rm.status = 'en_revision') AS in_review,
                       COUNT(*) FILTER (WHERE rm.status = 'gestionado') AS managed,
                       COUNT(*) FILTER (WHERE rm.status = 'requiere_accion') AS requires_action
                  FROM requirements r
                  JOIN documents d ON d.tenant_id = r.tenant_id AND d.id = r.document_id
                  LEFT JOIN requirement_management rm ON rm.tenant_id = r.tenant_id
                       AND rm.document_id = r.document_id AND rm.requirement_id = r.requirement_id
                 WHERE r.tenant_id = %s AND r.is_active AND d.archived_at IS NULL
                """,
                (tenant_id,),
            ).fetchone()
            gap_filter = ""
            gap_params = (tenant_id,)
            rem_filter = ""
            rem_params = (tenant_id,)

        gaps = conn.execute(
            f"""
            SELECT COUNT(*) FILTER (WHERE g.status <> 'resolved') AS open_gaps,
                   COUNT(*) FILTER (WHERE g.status = 'in_treatment') AS in_treatment,
                   COUNT(*) FILTER (WHERE g.status = 'resolved') AS resolved,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved'
                        AND COALESCE(p.final_priority, p.predicted_priority) = 'critical') AS critical_gaps,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved'
                        AND COALESCE(p.final_priority, p.predicted_priority) = 'high') AS high_gaps,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved'
                        AND COALESCE(p.final_priority, p.predicted_priority) = 'medium') AS medium_gaps,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved'
                        AND COALESCE(p.final_priority, p.predicted_priority) = 'low') AS low_gaps,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved' AND p.id IS NULL) AS unprioritized_gaps,
                   COUNT(*) FILTER (WHERE g.status <> 'resolved' AND p.id IS NOT NULL
                        AND p.final_priority IS NULL) AS pending_human_review
              FROM compliance_gaps g
              LEFT JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
             WHERE g.tenant_id = %s{gap_filter}
            """,
            gap_params,
        ).fetchone()
        by_type = conn.execute(
            f"""
            SELECT g.gap_type, COUNT(*) AS n FROM compliance_gaps g
             WHERE g.tenant_id = %s AND g.status <> 'resolved'{gap_filter}
             GROUP BY g.gap_type ORDER BY g.gap_type
            """,
            gap_params,
        ).fetchall()
        rems = conn.execute(
            f"""
            SELECT COUNT(*) FILTER (WHERE ra.status <> 'completed') AS open_actions,
                   COUNT(*) FILTER (WHERE ra.status = 'in_review') AS in_review_actions,
                   COUNT(*) FILTER (WHERE ra.status <> 'completed' AND ra.due_date < CURRENT_DATE) AS overdue_actions,
                   COUNT(*) FILTER (WHERE ra.status = 'completed') AS completed_actions
              FROM remediation_actions ra
             WHERE ra.tenant_id = %s{rem_filter}
            """,
            rem_params,
        ).fetchone()
        top = conn.execute(
            f"""
            SELECT g.id, g.gap_type, g.requirement_id, g.status, a.asset_code, a.name AS asset_name,
                   d.filename AS document_filename,
                   COALESCE(p.final_priority, p.predicted_priority) AS priority, p.confidence,
                   g.detected_at
              FROM compliance_gaps g
              JOIN documents d ON d.tenant_id = g.tenant_id AND d.id = g.document_id
              LEFT JOIN assets a ON a.tenant_id = g.tenant_id AND a.id = g.asset_id
              LEFT JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
             WHERE g.tenant_id = %s AND g.status <> 'resolved'{gap_filter}
             ORDER BY CASE COALESCE(p.final_priority, p.predicted_priority)
                        WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END,
                      p.confidence DESC NULLS LAST, g.detected_at DESC
             LIMIT 10
            """,
            gap_params,
        ).fetchall()
        last_run = conn.execute(
            """
            SELECT er.id, er.document_id, d.filename, er.completed_at, er.total_items, er.total_gaps,
                   er.rule_engine_version
              FROM evaluation_runs er JOIN documents d ON d.tenant_id = er.tenant_id AND d.id = er.document_id
             WHERE er.tenant_id = %s AND er.status = 'completed'
             ORDER BY er.completed_at DESC LIMIT 1
            """,
            (tenant_id,),
        ).fetchone()
    return {
        "requirements": {k: int(reqs[k] or 0) for k in ("total", "pending", "in_review", "managed", "requires_action")},
        "gaps": {k: int(gaps[k] or 0) for k in gaps.keys()},
        "gaps_by_type": {r["gap_type"]: int(r["n"]) for r in by_type},
        "remediations": {k: int(rems[k] or 0) for k in rems.keys()},
        "top_gaps": [
            {
                "id": str(t["id"]), "gap_type": t["gap_type"], "requirement_id": t["requirement_id"],
                "status": t["status"], "asset_code": t["asset_code"], "asset_name": t["asset_name"],
                "document_filename": t["document_filename"], "priority": t["priority"],
                "confidence": float(t["confidence"]) if t["confidence"] is not None else None,
                "detected_at": _iso(t["detected_at"]),
            }
            for t in top
        ],
        "last_evaluation": (
            {
                "id": str(last_run["id"]), "document_id": str(last_run["document_id"]),
                "document_filename": last_run["filename"], "completed_at": _iso(last_run["completed_at"]),
                "total_items": int(last_run["total_items"]), "total_gaps": int(last_run["total_gaps"]),
                "rule_engine_version": last_run["rule_engine_version"],
            }
            if last_run else None
        ),
        "models": {
            "prioritization": predictor_status() if role != "operative" else None,
        },
    }
