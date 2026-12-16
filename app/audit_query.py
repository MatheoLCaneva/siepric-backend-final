"""Auditoría consultable (RF030, R1-R3)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from .database import _iso, tenant_connection


def list_audit_log(
    tenant_id: str,
    *,
    entity_type: str | None = None,
    entity_id: str | None = None,
    action: str | None = None,
    user_id: int | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    query: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    where = ["al.tenant_id = %s"]
    params: list[Any] = [tenant_id]
    if entity_type:
        where.append("al.entity_type = %s")
        params.append(entity_type)
    if entity_id:
        where.append("al.entity_id = %s")
        params.append(entity_id)
    if action:
        where.append("al.action = %s")
        params.append(action)
    if user_id:
        where.append("al.user_id = %s")
        params.append(user_id)
    if since:
        where.append("al.created_at >= %s")
        params.append(since)
    if until:
        where.append("al.created_at <= %s")
        params.append(until)
    if query:
        where.append("(al.action ILIKE %s OR al.entity_id ILIKE %s OR al.detail_json::TEXT ILIKE %s)")
        like = f"%{query.strip()}%"
        params.extend([like, like, like])
    clause = " WHERE " + " AND ".join(where)
    with tenant_connection(tenant_id) as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM audit_log al{clause}", params).fetchone()
        rows = conn.execute(
            f"""
            SELECT al.id, al.action, al.entity_type, al.entity_id, al.detail_json, al.created_at,
                   al.user_id, u.display_name AS user_name, u.username
              FROM audit_log al LEFT JOIN users u ON u.id = al.user_id
              {clause}
             ORDER BY al.created_at DESC, al.id DESC
             LIMIT %s OFFSET %s
            """,
            [*params, limit, offset],
        ).fetchall()
        actions = conn.execute(
            "SELECT DISTINCT action FROM audit_log WHERE tenant_id = %s ORDER BY 1", (tenant_id,)
        ).fetchall()
        entities = conn.execute(
            "SELECT DISTINCT entity_type FROM audit_log WHERE tenant_id = %s ORDER BY 1", (tenant_id,)
        ).fetchall()
    return {
        "total": int(total["n"]),
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": int(r["id"]),
                "action": r["action"],
                "entity_type": r["entity_type"],
                "entity_id": r["entity_id"],
                "detail": json.loads(r["detail_json"]) if isinstance(r["detail_json"], str) else r["detail_json"],
                "created_at": _iso(r["created_at"]),
                "user_id": r["user_id"],
                "user_name": r["user_name"],
                "username": r["username"],
            }
            for r in rows
        ],
        "available_actions": [a["action"] for a in actions],
        "available_entity_types": [e["entity_type"] for e in entities],
    }


def requirement_management_history(tenant_id: str, document_id: str, requirement_id: str) -> list[dict[str, Any]]:
    """Historial de observaciones de gestión (RF020)."""
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT h.status, h.note, h.changed_at, u.display_name AS changed_by_name
              FROM requirement_management_history h
              LEFT JOIN users u ON u.id = h.changed_by
             WHERE h.tenant_id = %s AND h.document_id = %s AND h.requirement_id = %s
             ORDER BY h.changed_at DESC, h.id DESC
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
    return [
        {"status": r["status"], "note": r["note"] or "", "changed_at": _iso(r["changed_at"]),
         "changed_by_name": r["changed_by_name"]}
        for r in rows
    ]
