"""
Remediación (RF026, RF027, P1-P6).

    Auditor crea/asigna acción -> Operativo actualiza avance y sube evidencia
    -> Operativo envía a revisión -> Auditor acepta / observa / reabre.

Cuando el auditor acepta la última acción pendiente puede cerrar la brecha
(gap.status = resolved, resolution_reason = 'remediated').
"""

from __future__ import annotations

from datetime import date
from typing import Any

from ..database import _insert_audit, _iso, tenant_connection, utc_now_dt

ACTION_STATUSES = ("pending", "in_progress", "in_review", "completed", "reopened")
OPERATIVE_TRANSITIONS = {
    "pending": {"in_progress", "in_review"},
    "in_progress": {"in_review"},
    "reopened": {"in_progress", "in_review"},
}


class RemediationError(ValueError):
    pass


class RemediationNotFound(RemediationError):
    pass


def _action_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "gap_id": str(row["gap_id"]),
        "title": row["title"],
        "description": row["description"] or "",
        "status": row["status"],
        "assigned_to": row["assigned_to"],
        "assigned_to_name": row.get("assigned_to_name"),
        "due_date": row["due_date"].isoformat() if row["due_date"] else None,
        "created_by": row["created_by"],
        "created_by_name": row.get("created_by_name"),
        "created_at": _iso(row["created_at"]),
        "updated_at": _iso(row["updated_at"]),
        "verified_by_name": row.get("verified_by_name"),
        "verified_at": _iso(row["verified_at"]),
        "verification_note": row["verification_note"] or "",
        "gap": {
            "gap_type": row.get("gap_type"),
            "status": row.get("gap_status"),
            "requirement_id": row.get("requirement_id"),
            "reference": row.get("reference"),
            "document_id": str(row["document_id"]) if row.get("document_id") else None,
            "document_filename": row.get("document_filename"),
            "asset_code": row.get("asset_code"),
            "asset_name": row.get("asset_name"),
            "control_description": row.get("control_description"),
            "priority": row.get("effective_priority"),
        },
        "evidence_count": int(row.get("evidence_count") or 0),
        "is_overdue": bool(row["due_date"] and row["status"] != "completed" and row["due_date"] < date.today()),
    }


_ACTION_SELECT = """
    SELECT ra.*, u.display_name AS assigned_to_name, c.display_name AS created_by_name,
           v.display_name AS verified_by_name,
           g.gap_type, g.status AS gap_status, g.requirement_id, g.document_id,
           d.filename AS document_filename, a.asset_code, a.name AS asset_name,
           rc.description AS control_description,
           r.content_json -> 'identidad_normativa' ->> 'referencia' AS reference,
           COALESCE(p.final_priority, p.predicted_priority) AS effective_priority,
           (SELECT COUNT(*) FROM remediation_evidence re
             WHERE re.tenant_id = ra.tenant_id AND re.action_id = ra.id) AS evidence_count
      FROM remediation_actions ra
      JOIN compliance_gaps g ON g.tenant_id = ra.tenant_id AND g.id = ra.gap_id
      JOIN documents d ON d.tenant_id = g.tenant_id AND d.id = g.document_id
      LEFT JOIN assets a ON a.tenant_id = g.tenant_id AND a.id = g.asset_id
      LEFT JOIN requirement_controls rc ON rc.tenant_id = g.tenant_id AND rc.id = g.control_id
      LEFT JOIN requirements r ON r.tenant_id = g.tenant_id AND r.document_id = g.document_id
                              AND r.requirement_id = g.requirement_id
      LEFT JOIN gap_prioritizations p ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
      LEFT JOIN users u ON u.id = ra.assigned_to
      LEFT JOIN users c ON c.id = ra.created_by
      LEFT JOIN users v ON v.id = ra.verified_by
"""


def create_action(
    tenant_id: str,
    gap_id: str,
    *,
    title: str,
    description: str,
    assigned_to: int | None,
    due_date: date | None,
    created_by: int,
) -> dict[str, Any]:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        gap = conn.execute(
            "SELECT id, status FROM compliance_gaps WHERE tenant_id = %s AND id = %s",
            (tenant_id, gap_id),
        ).fetchone()
        if gap is None:
            raise RemediationNotFound("Brecha no encontrada")
        if gap["status"] == "resolved":
            raise RemediationError("La brecha ya está resuelta")
        if assigned_to is not None:
            member = conn.execute(
                """
                SELECT 1 FROM tenant_memberships tm JOIN users u ON u.id = tm.user_id
                 WHERE tm.tenant_id = %s AND tm.user_id = %s AND tm.is_active AND u.is_active
                """,
                (tenant_id, assigned_to),
            ).fetchone()
            if member is None:
                raise RemediationError("El responsable debe ser un usuario activo de la entidad")
        row = conn.execute(
            """
            INSERT INTO remediation_actions
                (tenant_id, gap_id, title, description, assigned_to, due_date, status,
                 created_by, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s, %s, %s)
            RETURNING id
            """,
            (tenant_id, gap_id, title.strip(), description.strip(), assigned_to, due_date, created_by, now, now),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO remediation_updates (tenant_id, action_id, author_id, status, comment, created_at)
            VALUES (%s, %s, %s, 'pending', 'Acción creada', %s)
            """,
            (tenant_id, row["id"], created_by, now),
        )
        conn.execute(
            """
            UPDATE compliance_gaps SET status = 'in_treatment'
             WHERE tenant_id = %s AND id = %s AND status = 'open'
            """,
            (tenant_id, gap_id),
        )
        _insert_audit(
            conn, tenant_id=tenant_id, user_id=created_by, action="remediation_created",
            entity_type="remediation", entity_id=str(row["id"]),
            detail={"gap_id": gap_id, "title": title.strip(), "assigned_to": assigned_to,
                    "due_date": due_date.isoformat() if due_date else None},
        )
        full = conn.execute(_ACTION_SELECT + " WHERE ra.tenant_id = %s AND ra.id = %s", (tenant_id, row["id"])).fetchone()
    return _action_payload(full)


def get_action(tenant_id: str, action_id: str, *, user_id: int, role: str) -> dict[str, Any]:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(_ACTION_SELECT + " WHERE ra.tenant_id = %s AND ra.id = %s", (tenant_id, action_id)).fetchone()
        if row is None or (role == "operative" and row["assigned_to"] != user_id):
            raise RemediationNotFound("Acción de remediación no encontrada")
        updates = conn.execute(
            """
            SELECT ru.*, u.display_name AS author_name FROM remediation_updates ru
              LEFT JOIN users u ON u.id = ru.author_id
             WHERE ru.tenant_id = %s AND ru.action_id = %s ORDER BY ru.created_at
            """,
            (tenant_id, action_id),
        ).fetchall()
        evidence = conn.execute(
            """
            SELECT re.*, u.display_name AS uploaded_by_name FROM remediation_evidence re
              LEFT JOIN users u ON u.id = re.uploaded_by
             WHERE re.tenant_id = %s AND re.action_id = %s ORDER BY re.created_at DESC
            """,
            (tenant_id, action_id),
        ).fetchall()
    payload = _action_payload(row)
    payload["updates"] = [
        {"id": str(u["id"]), "status": u["status"], "comment": u["comment"] or "",
         "author_name": u["author_name"], "created_at": _iso(u["created_at"])}
        for u in updates
    ]
    payload["evidence"] = [
        {"id": str(e["id"]), "original_filename": e["original_filename"], "content_type": e["content_type"],
         "size_bytes": int(e["size_bytes"]), "sha256": e["sha256"], "description": e["description"] or "",
         "uploaded_by_name": e["uploaded_by_name"], "created_at": _iso(e["created_at"])}
        for e in evidence
    ]
    return payload


def list_actions(
    tenant_id: str,
    *,
    user_id: int,
    role: str,
    status: str | None = None,
    only_mine: bool = False,
) -> list[dict[str, Any]]:
    where = ["ra.tenant_id = %s"]
    params: list[Any] = [tenant_id]
    if role == "operative" or only_mine:
        where.append("ra.assigned_to = %s")
        params.append(user_id)
    if status:
        where.append("ra.status = %s")
        params.append(status)
    sql = _ACTION_SELECT + " WHERE " + " AND ".join(where) + """
        ORDER BY CASE ra.status WHEN 'completed' THEN 1 ELSE 0 END,
                 ra.due_date NULLS LAST, ra.created_at
    """
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_action_payload(r) for r in rows]


def update_progress(
    tenant_id: str,
    action_id: str,
    *,
    status: str,
    comment: str,
    user_id: int,
    role: str,
) -> dict[str, Any]:
    """Operativo (o auditor) registra avance. Las transiciones del operativo están acotadas."""
    if status not in ACTION_STATUSES:
        raise RemediationError("Estado inválido")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT status, assigned_to, gap_id FROM remediation_actions WHERE tenant_id = %s AND id = %s FOR UPDATE",
            (tenant_id, action_id),
        ).fetchone()
        if row is None:
            raise RemediationNotFound("Acción de remediación no encontrada")
        if role == "operative":
            if row["assigned_to"] != user_id:
                raise RemediationNotFound("Acción de remediación no encontrada")
            allowed = OPERATIVE_TRANSITIONS.get(row["status"], set())
            if status not in allowed:
                raise RemediationError(
                    f"Desde '{row['status']}' solo podés pasar a: {', '.join(sorted(allowed)) or 'ningún estado'}"
                )
        elif status == "completed":
            raise RemediationError("Para cerrar la acción usá la verificación del auditor")
        conn.execute(
            "UPDATE remediation_actions SET status = %s, updated_at = %s WHERE tenant_id = %s AND id = %s",
            (status, now, tenant_id, action_id),
        )
        conn.execute(
            """
            INSERT INTO remediation_updates (tenant_id, action_id, author_id, status, comment, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (tenant_id, action_id, user_id, status, comment.strip(), now),
        )
        _insert_audit(
            conn, tenant_id=tenant_id, user_id=user_id, action="remediation_updated",
            entity_type="remediation", entity_id=action_id,
            detail={"gap_id": str(row["gap_id"]), "from": row["status"], "to": status},
        )
    return get_action(tenant_id, action_id, user_id=user_id, role=role)


def add_evidence(
    tenant_id: str,
    action_id: str,
    *,
    uploaded_by: int,
    role: str,
    original_filename: str,
    stored_filename: str,
    content_type: str,
    size_bytes: int,
    sha256: str,
    description: str,
) -> dict[str, Any]:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT assigned_to, status, gap_id FROM remediation_actions WHERE tenant_id = %s AND id = %s",
            (tenant_id, action_id),
        ).fetchone()
        if row is None or (role == "operative" and row["assigned_to"] != uploaded_by):
            raise RemediationNotFound("Acción de remediación no encontrada")
        if row["status"] == "completed":
            raise RemediationError("La acción ya fue verificada y cerrada")
        ev = conn.execute(
            """
            INSERT INTO remediation_evidence
                (tenant_id, action_id, uploaded_by, original_filename, stored_filename,
                 content_type, size_bytes, sha256, description, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (tenant_id, action_id, uploaded_by, original_filename, stored_filename,
             content_type, size_bytes, sha256, description.strip(), now),
        ).fetchone()
        conn.execute(
            "UPDATE remediation_actions SET updated_at = %s WHERE tenant_id = %s AND id = %s",
            (now, tenant_id, action_id),
        )
        _insert_audit(
            conn, tenant_id=tenant_id, user_id=uploaded_by, action="remediation_evidence_uploaded",
            entity_type="remediation", entity_id=action_id,
            detail={"gap_id": str(row["gap_id"]), "evidence_id": str(ev["id"]), "filename": original_filename,
                    "sha256": sha256, "size_bytes": size_bytes},
        )
    return {"id": str(ev["id"]), "action_id": action_id}


def get_remediation_evidence(tenant_id: str, evidence_id: str, *, user_id: int, role: str) -> dict[str, Any] | None:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT re.*, ra.assigned_to FROM remediation_evidence re
              JOIN remediation_actions ra ON ra.tenant_id = re.tenant_id AND ra.id = re.action_id
             WHERE re.tenant_id = %s AND re.id = %s
            """,
            (tenant_id, evidence_id),
        ).fetchone()
    if row is None or (role == "operative" and row["assigned_to"] != user_id):
        return None
    return dict(row)


def verify_action(
    tenant_id: str,
    action_id: str,
    *,
    decision: str,
    note: str,
    resolve_gap: bool,
    verified_by: int,
) -> dict[str, Any]:
    """Auditor: accept -> completed · observe -> in_progress · reopen -> reopened."""
    target = {"accept": "completed", "observe": "in_progress", "reopen": "reopened"}.get(decision)
    if target is None:
        raise RemediationError("Decisión inválida")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT status, gap_id FROM remediation_actions WHERE tenant_id = %s AND id = %s FOR UPDATE",
            (tenant_id, action_id),
        ).fetchone()
        if row is None:
            raise RemediationNotFound("Acción de remediación no encontrada")
        conn.execute(
            """
            UPDATE remediation_actions
               SET status = %s, updated_at = %s, verified_by = %s, verified_at = %s, verification_note = %s
             WHERE tenant_id = %s AND id = %s
            """,
            (target, now, verified_by, now, note.strip(), tenant_id, action_id),
        )
        conn.execute(
            """
            INSERT INTO remediation_updates (tenant_id, action_id, author_id, status, comment, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (tenant_id, action_id, verified_by, target, f"Verificación del auditor: {decision}. {note.strip()}".strip(), now),
        )
        _insert_audit(
            conn, tenant_id=tenant_id, user_id=verified_by, action="remediation_verified",
            entity_type="remediation", entity_id=action_id,
            detail={"gap_id": str(row["gap_id"]), "decision": decision, "status": target},
        )
        gap_resolved = False
        if decision == "accept" and resolve_gap:
            pending = conn.execute(
                """
                SELECT COUNT(*) AS n FROM remediation_actions
                 WHERE tenant_id = %s AND gap_id = %s AND status <> 'completed'
                """,
                (tenant_id, row["gap_id"]),
            ).fetchone()
            if int(pending["n"]) > 0:
                raise RemediationError("La brecha tiene otras acciones sin verificar; cerralas antes de resolverla")
            conn.execute(
                """
                UPDATE compliance_gaps
                   SET status = 'resolved', resolved_at = %s, resolved_by = %s, resolution_reason = 'remediated'
                 WHERE tenant_id = %s AND id = %s
                """,
                (now, verified_by, tenant_id, row["gap_id"]),
            )
            _insert_audit(
                conn, tenant_id=tenant_id, user_id=verified_by, action="gap_resolved",
                entity_type="gap", entity_id=str(row["gap_id"]),
                detail={"resolution_reason": "remediated", "action_id": action_id},
            )
            gap_resolved = True
        elif decision in {"observe", "reopen"}:
            conn.execute(
                """
                UPDATE compliance_gaps SET status = 'in_treatment', resolved_at = NULL, resolved_by = NULL,
                       resolution_reason = NULL
                 WHERE tenant_id = %s AND id = %s
                """,
                (tenant_id, row["gap_id"]),
            )
    payload = get_action(tenant_id, action_id, user_id=verified_by, role="auditor")
    payload["gap_resolved"] = gap_resolved
    return payload
