from __future__ import annotations

import copy
import json
from datetime import date
from decimal import Decimal
from typing import Any

from psycopg import Connection
from psycopg.types.json import Jsonb

from .asset_risk import RISK_METHOD
from .database import _iso, tenant_connection, utc_now_dt


class InvalidAssigneeError(ValueError):
    pass


class InvalidAssetError(ValueError):
    pass


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def seed_extracted_requirements(
    conn: Connection,
    *,
    tenant_id: str,
    document_id: str,
    requirements: list[dict[str, Any]],
    user_id: int,
) -> None:
    now = utc_now_dt()
    for order, content in enumerate(requirements):
        requirement_id = str(content.get("id_requisito") or f"REQ-{order + 1:05d}")
        normalized = copy.deepcopy(content)
        normalized["id_requisito"] = requirement_id
        inserted = conn.execute(
            """
            INSERT INTO requirements
                (tenant_id, document_id, requirement_id, sort_order,
                 content_json, original_content_json, created_at, updated_at,
                 updated_by)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, document_id, requirement_id)
            DO NOTHING
            RETURNING requirement_id
            """,
            (
                tenant_id,
                document_id,
                requirement_id,
                order,
                Jsonb(normalized),
                Jsonb(normalized),
                now,
                now,
                user_id,
            ),
        ).fetchone()
        if inserted is not None:
            controls = normalized.get("controles_esperados") or []
            descriptions = [
                (c if isinstance(c, str) else str(c.get("text") or c.get("texto") or ""))
                for c in controls
                if c
            ]
            sync_requirement_controls(
                conn,
                tenant_id=tenant_id,
                document_id=document_id,
                requirement_id=requirement_id,
                descriptions=descriptions,
                user_id=user_id,
                source="nlp",
            )


def requirement_exists(tenant_id: str, document_id: str, requirement_id: str) -> bool:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT 1
              FROM requirements
             WHERE tenant_id = %s
               AND document_id = %s
               AND requirement_id = %s
               AND is_active
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
    return row is not None


def requirement_is_accessible(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    user_id: int,
    role: str,
) -> bool:
    with tenant_connection(tenant_id) as conn:
        if role == "operative":
            row = conn.execute(
                """
                SELECT 1
                  FROM requirements r
                  JOIN requirement_assignments ra
                    ON ra.tenant_id = r.tenant_id
                   AND ra.document_id = r.document_id
                   AND ra.requirement_id = r.requirement_id
                 WHERE r.tenant_id = %s
                   AND r.document_id = %s
                   AND r.requirement_id = %s
                   AND r.is_active
                   AND ra.user_id = %s
                """,
                (tenant_id, document_id, requirement_id, user_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT 1
                  FROM requirements
                 WHERE tenant_id = %s
                   AND document_id = %s
                   AND requirement_id = %s
                   AND is_active
                """,
                (tenant_id, document_id, requirement_id),
            ).fetchone()
    return row is not None


def filter_document_metadata(
    tenant_id: str,
    *,
    user_id: int,
    role: str,
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if role != "operative":
        return documents
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT document_id, COUNT(*) AS assigned_count
              FROM requirement_assignments
             WHERE tenant_id = %s AND user_id = %s
             GROUP BY document_id
            """,
            (tenant_id, user_id),
        ).fetchall()
    counts = {str(row["document_id"]): int(row["assigned_count"]) for row in rows}
    visible: list[dict[str, Any]] = []
    for document in documents:
        count = counts.get(str(document["id"]))
        if count:
            item = dict(document)
            item["total_requirements"] = count
            item["assigned_requirements"] = count
            visible.append(item)
    return visible


def document_is_accessible(
    tenant_id: str,
    document_id: str,
    *,
    user_id: int,
    role: str,
) -> bool:
    if role != "operative":
        return True
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT 1
              FROM requirement_assignments
             WHERE tenant_id = %s
               AND document_id = %s
               AND user_id = %s
             LIMIT 1
            """,
            (tenant_id, document_id, user_id),
        ).fetchone()
    return row is not None


def _management_map(conn: Connection, tenant_id: str, document_id: str):
    rows = conn.execute(
        """
        SELECT rm.*, u.display_name AS updated_by_name,
               u.username AS updated_by_username
          FROM requirement_management rm
          LEFT JOIN users u ON u.id = rm.updated_by
         WHERE rm.tenant_id = %s AND rm.document_id = %s
        """,
        (tenant_id, document_id),
    ).fetchall()
    return {
        row["requirement_id"]: {
            "status": row["status"],
            "note": row["note"] or "",
            "updated_at": _iso(row["updated_at"]),
            "updated_by": row["updated_by"],
            "updated_by_name": row["updated_by_name"],
            "updated_by_username": row["updated_by_username"],
        }
        for row in rows
    }


def _assignment_rows(conn: Connection, tenant_id: str, document_id: str):
    rows = conn.execute(
        """
        SELECT ra.*, u.display_name, u.username,
               (u.is_active AND tm.is_active) AS is_active
          FROM requirement_assignments ra
          JOIN users u ON u.id = ra.user_id
          JOIN tenant_memberships tm
            ON tm.tenant_id = ra.tenant_id AND tm.user_id = ra.user_id
         WHERE ra.tenant_id = %s AND ra.document_id = %s
         ORDER BY u.display_name, u.id
        """,
        (tenant_id, document_id),
    ).fetchall()
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        output.setdefault(row["requirement_id"], []).append(
            {
                "user_id": row["user_id"],
                "display_name": row["display_name"],
                "username": row["username"],
                "is_active": bool(row["is_active"]),
                "assigned_by": row["assigned_by"],
                "instructions": row["instructions"] or "",
                "due_date": row["due_date"].isoformat() if row["due_date"] else None,
                "response": row["response"] or "",
                "response_updated_at": _iso(row["response_updated_at"]),
                "created_at": _iso(row["created_at"]),
                "updated_at": _iso(row["updated_at"]),
            }
        )
    return output


def _evidence_rows(conn: Connection, tenant_id: str, document_id: str):
    rows = conn.execute(
        """
        SELECT evidence.*, uploader.display_name AS uploaded_by_name,
               reviewer.display_name AS reviewed_by_name
          FROM requirement_evidence evidence
          JOIN users uploader ON uploader.id = evidence.uploaded_by
          LEFT JOIN users reviewer ON reviewer.id = evidence.reviewed_by
         WHERE evidence.tenant_id = %s AND evidence.document_id = %s
         ORDER BY evidence.created_at DESC
        """,
        (tenant_id, document_id),
    ).fetchall()
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        output.setdefault(row["requirement_id"], []).append(_evidence_payload(row))
    return output


def _asset_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "asset_code": row["asset_code"],
        "name": row["name"],
        "asset_type": row["asset_type"],
        "owner_area": row["owner_area"],
        "environment": row["environment"],
        "description": row["description"] or "",
        "exposure_level": int(row["exposure_level"]),
        "business_criticality": int(row["business_criticality"]),
        "data_sensitivity": int(row["data_sensitivity"]),
        "confidentiality": int(row["confidentiality"]),
        "integrity": int(row["integrity"]),
        "availability": int(row["availability"]),
        "control_coverage": float(row["control_coverage"]),
        # O del modelo: impacto sobre el proceso, promedio de C/I/D en escala 0-100.
        # Se deriva de columnas ya guardadas, así que no requiere migración.
        "business_impact": round(
            (int(row["confidentiality"]) + int(row["integrity"]) + int(row["availability"]))
            / 3 / 5 * 100,
            2,
        ),
        "implemented_controls": row["implemented_controls"] or "",
        # Contexto del activo (E, C, D, O renormalizados). No es riesgo.
        "context_score": float(row["context_score"]),
        "context_level": row["context_level"],
        "context_method": RISK_METHOD,
        "created_at": _iso(row["created_at"]),
        "updated_at": _iso(row["updated_at"]),
    }


def requirements_for_asset(tenant_id: str, asset_id: str) -> list[dict[str, Any]]:
    """
    Dirección inversa del vínculo: qué requisitos alcanzan a un activo.

    Cierra el ciclo requisito-activo. Desde el requisito ya se podían asociar
    activos; esto permite pararse en un activo y ver a qué exigencias está
    sujeto, junto con el estado de gestión de cada una.
    """
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT link.requirement_id, link.document_id, link.reason,
                   doc.filename, doc.period_year,
                   req.content_json,
                   COALESCE(rm.status, 'pendiente') AS status,
                   (SELECT count(*) FROM requirement_evidence ev
                     WHERE ev.tenant_id = link.tenant_id
                       AND ev.document_id = link.document_id
                       AND ev.requirement_id = link.requirement_id) AS evidence_count
              FROM requirement_assets link
              JOIN documents doc
                ON doc.tenant_id = link.tenant_id AND doc.id = link.document_id
              LEFT JOIN requirements req
                ON req.tenant_id = link.tenant_id
               AND req.document_id = link.document_id
               AND req.requirement_id = link.requirement_id
              LEFT JOIN requirement_management rm
                ON rm.tenant_id = link.tenant_id
               AND rm.document_id = link.document_id
               AND rm.requirement_id = link.requirement_id
             WHERE link.tenant_id = %s AND link.asset_id = %s
             ORDER BY doc.period_year DESC, doc.filename, link.requirement_id
            """,
            (tenant_id, asset_id),
        ).fetchall()

    salida = []
    for row in rows:
        contenido = _json_object(row["content_json"])
        salida.append(
            {
                "requirement_id": row["requirement_id"],
                "document_id": str(row["document_id"]),
                "document_filename": row["filename"],
                "period_year": row["period_year"],
                "status": row["status"],
                "evidence_count": int(row["evidence_count"] or 0),
                "reason": row["reason"] or "",
                "texto": (contenido.get("texto_original") or "")[:280],
            }
        )
    return salida


def _control_rows(conn: Connection, tenant_id: str, document_id: str):
    """Controles esperados como entidad (requirement_controls) con su relevamiento por activo."""
    rows = conn.execute(
        """
        SELECT rc.id, rc.requirement_id, rc.description, rc.sort_order, rc.source,
               rc.created_at, rc.updated_at
          FROM requirement_controls rc
         WHERE rc.tenant_id = %s AND rc.document_id = %s AND rc.is_active
         ORDER BY rc.requirement_id, rc.sort_order, rc.created_at
        """,
        (tenant_id, document_id),
    ).fetchall()
    assessments = conn.execute(
        """
        SELECT ca.control_id, ca.asset_id, ca.status, ca.note, ca.assessed_at,
               u.display_name AS assessed_by_name
          FROM control_assessments ca
          JOIN requirement_controls rc
            ON rc.tenant_id = ca.tenant_id AND rc.id = ca.control_id
          LEFT JOIN users u ON u.id = ca.assessed_by
         WHERE ca.tenant_id = %s AND rc.document_id = %s
        """,
        (tenant_id, document_id),
    ).fetchall()
    evidence_reviews = conn.execute(
        """
        SELECT ea.id, ea.control_id, ea.asset_id, ea.quality_level, ea.quality_value,
               ea.asset_scope, ea.control_scope, ea.is_current, ea.period_coverage,
               ea.traceable, ea.attributable, ea.review_note, ea.reviewed_at,
               u.display_name AS reviewed_by_name,
               COALESCE(ARRAY_AGG(f.evidence_id::TEXT) FILTER (WHERE f.evidence_id IS NOT NULL), '{}') AS evidence_ids
          FROM evidence_assessments ea
          LEFT JOIN evidence_assessment_files f
            ON f.tenant_id = ea.tenant_id AND f.assessment_id = ea.id
          LEFT JOIN users u ON u.id = ea.reviewed_by
         WHERE ea.tenant_id = %s AND ea.document_id = %s
         GROUP BY ea.id, u.display_name
        """,
        (tenant_id, document_id),
    ).fetchall()
    by_control_asset: dict[tuple[str, str], dict[str, Any]] = {}
    for row in assessments:
        by_control_asset[(str(row["control_id"]), str(row["asset_id"]))] = {
            "status": row["status"],
            "note": row["note"] or "",
            "assessed_at": _iso(row["assessed_at"]),
            "assessed_by_name": row["assessed_by_name"],
        }
    reviews_by_control_asset: dict[tuple[str, str], dict[str, Any]] = {}
    for row in evidence_reviews:
        reviews_by_control_asset[(str(row["control_id"]), str(row["asset_id"]))] = {
            "id": str(row["id"]),
            "quality_level": row["quality_level"],
            "quality_value": float(row["quality_value"]),
            "asset_scope": row["asset_scope"],
            "control_scope": row["control_scope"],
            "is_current": bool(row["is_current"]),
            "period_coverage": row["period_coverage"],
            "traceable": bool(row["traceable"]),
            "attributable": bool(row["attributable"]),
            "review_note": row["review_note"] or "",
            "reviewed_at": _iso(row["reviewed_at"]),
            "reviewed_by_name": row["reviewed_by_name"],
            "evidence_ids": list(row["evidence_ids"] or []),
        }
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        control_id = str(row["id"])
        output.setdefault(row["requirement_id"], []).append(
            {
                "id": control_id,
                "description": row["description"],
                "sort_order": int(row["sort_order"]),
                "source": row["source"],
                "created_at": _iso(row["created_at"]),
                "updated_at": _iso(row["updated_at"]),
                # Se completan por activo en enrich_document.
                "assessments": {
                    asset_id: payload
                    for (cid, asset_id), payload in by_control_asset.items()
                    if cid == control_id
                },
                "evidence_reviews": {
                    asset_id: payload
                    for (cid, asset_id), payload in reviews_by_control_asset.items()
                    if cid == control_id
                },
            }
        )
    return output


def _open_gap_rows(conn: Connection, tenant_id: str, document_id: str):
    rows = conn.execute(
        """
        SELECT g.requirement_id, g.id, g.gap_type, g.status, g.asset_id, g.control_id,
               p.predicted_priority, p.final_priority
          FROM compliance_gaps g
          LEFT JOIN gap_prioritizations p
            ON p.tenant_id = g.tenant_id AND p.id = g.current_prioritization_id
         WHERE g.tenant_id = %s AND g.document_id = %s AND g.status <> 'resolved'
        """,
        (tenant_id, document_id),
    ).fetchall()
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        output.setdefault(row["requirement_id"], []).append(
            {
                "id": str(row["id"]),
                "gap_type": row["gap_type"],
                "status": row["status"],
                "asset_id": str(row["asset_id"]) if row["asset_id"] else None,
                "control_id": str(row["control_id"]) if row["control_id"] else None,
                "priority": row["final_priority"] or row["predicted_priority"],
            }
        )
    return output


def _linked_asset_rows(conn: Connection, tenant_id: str, document_id: str):
    rows = conn.execute(
        """
        SELECT link.requirement_id, link.reason, link.created_at AS linked_at,
               asset.*
          FROM requirement_assets link
          JOIN assets asset
            ON asset.tenant_id = link.tenant_id AND asset.id = link.asset_id
         WHERE link.tenant_id = %s AND link.document_id = %s
         ORDER BY asset.context_score DESC, asset.asset_code
        """,
        (tenant_id, document_id),
    ).fetchall()
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        payload = _asset_payload(row)
        payload["link_reason"] = row["reason"] or ""
        payload["linked_at"] = _iso(row["linked_at"])
        output.setdefault(row["requirement_id"], []).append(payload)
    return output


def enrich_document(
    document: dict[str, Any],
    *,
    tenant_id: str,
    user_id: int,
    role: str,
) -> dict[str, Any]:
    extraction = _json_object(document.get("extraction"))
    document_id = str(document["id"])
    with tenant_connection(tenant_id) as conn:
        if role == "operative":
            rows = conn.execute(
                """
                SELECT r.*, updater.display_name AS updated_by_name
                  FROM requirements r
                  JOIN requirement_assignments assignment
                    ON assignment.tenant_id = r.tenant_id
                   AND assignment.document_id = r.document_id
                   AND assignment.requirement_id = r.requirement_id
                  LEFT JOIN users updater ON updater.id = r.updated_by
                 WHERE r.tenant_id = %s
                   AND r.document_id = %s
                   AND r.is_active
                   AND assignment.user_id = %s
                 ORDER BY r.sort_order, r.requirement_id
                """,
                (tenant_id, document_id, user_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.*, updater.display_name AS updated_by_name
                  FROM requirements r
                  LEFT JOIN users updater ON updater.id = r.updated_by
                 WHERE r.tenant_id = %s
                   AND r.document_id = %s
                   AND r.is_active
                 ORDER BY r.sort_order, r.requirement_id
                """,
                (tenant_id, document_id),
            ).fetchall()

        management = _management_map(conn, tenant_id, document_id)
        assignments = _assignment_rows(conn, tenant_id, document_id)
        evidence = _evidence_rows(conn, tenant_id, document_id)
        linked_assets = _linked_asset_rows(conn, tenant_id, document_id)
        controls = _control_rows(conn, tenant_id, document_id)
        open_gaps = _open_gap_rows(conn, tenant_id, document_id)
        rules = {
            row["requirement_id"]: {
                "id": str(row["id"]),
                "version": int(row["version"]),
                "status": row["status"],
                "approved_at": _iso(row["approved_at"]),
            }
            for row in conn.execute(
                """
                SELECT id, requirement_id, version, status, approved_at
                  FROM evaluation_rules
                 WHERE tenant_id = %s AND document_id = %s AND status = 'approved'
                """,
                (tenant_id, document_id),
            ).fetchall()
        }

    visible: list[dict[str, Any]] = []
    for row in rows:
        requirement_id = row["requirement_id"]
        current = _json_object(row["content_json"])
        current["id_requisito"] = requirement_id
        original = _json_object(row["original_content_json"])
        current["gestion"] = management.get(
            requirement_id,
            {
                "status": "pendiente",
                "note": "",
                "updated_at": None,
                "updated_by": None,
                "updated_by_name": None,
                "updated_by_username": None,
            },
        )
        current["asignaciones"] = assignments.get(requirement_id, [])
        current["evidencias"] = evidence.get(requirement_id, [])
        current["activos"] = linked_assets.get(requirement_id, [])
        current["controles"] = controls.get(requirement_id, [])
        current["brechas_abiertas"] = open_gaps.get(requirement_id, [])
        current["regla_aprobada"] = rules.get(requirement_id)
        current["severidad"] = {
            "normative_severity": row["normative_severity"],
            "severity_value": SEVERITY_VALUES.get(row["normative_severity"]),
            "severity_reason": row["severity_reason"] or "",
            "severity_set_at": _iso(row["severity_set_at"]),
            "evidence_validity_days": int(row["evidence_validity_days"] or 365),
        }
        current["revision"] = {
            "sort_order": int(row["sort_order"]),
            "is_modified": current_content_without_workflow(current) != original,
            "updated_at": _iso(row["updated_at"]),
            "updated_by": row["updated_by"],
            "updated_by_name": row["updated_by_name"],
        }
        visible.append(current)

    extraction["requisitos"] = visible
    extraction["total_requisitos"] = len(visible)
    result = dict(document)
    result["extraction"] = extraction
    result["total_requirements"] = len(visible)
    result["management"] = _management_summary(visible)
    if role == "operative":
        result["assigned_requirements"] = len(visible)
    return result


WORKFLOW_FIELDS = (
    "gestion",
    "asignaciones",
    "evidencias",
    "activos",
    "revision",
    "controles",
    "brechas_abiertas",
    "regla_aprobada",
    "severidad",
)

SEVERITY_VALUES = {"low": 0.25, "medium": 0.50, "high": 0.75, "critical": 1.00}


def current_content_without_workflow(content: dict[str, Any]) -> dict[str, Any]:
    cleaned = copy.deepcopy(content)
    for field in WORKFLOW_FIELDS:
        cleaned.pop(field, None)
    return cleaned


def _management_summary(requirements: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "pending": 0,
        "in_review": 0,
        "managed": 0,
        "requires_action": 0,
        "not_applicable": 0,
    }
    mapping = {
        "pendiente": "pending",
        "en_revision": "in_review",
        "gestionado": "managed",
        "requiere_accion": "requires_action",
        "no_aplica": "not_applicable",
    }
    for requirement in requirements:
        status = requirement.get("gestion", {}).get("status", "pendiente")
        counts[mapping.get(status, "pending")] += 1
    return counts


def update_requirement_content(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    reference: str,
    section: str,
    text: str,
    expected_controls: list[str],
    required_evidence: list[str],
    user_id: int,
) -> dict[str, Any] | None:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT content_json, original_content_json, sort_order
              FROM requirements
             WHERE tenant_id = %s AND document_id = %s
               AND requirement_id = %s AND is_active
             FOR UPDATE
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        if row is None:
            return None
        content = _json_object(row["content_json"])
        content["id_requisito"] = requirement_id
        content["texto_original"] = text.strip()
        source = content.setdefault("fuente", {})
        source["referencia"] = reference.strip() or None
        source["seccion"] = section.strip() or None
        identity = content.setdefault("identidad_normativa", {})
        identity["referencia"] = reference.strip() or None
        content["controles_esperados"] = [
            item.strip() for item in expected_controls if item.strip()
        ]
        content["evidencias_requeridas"] = [
            item.strip() for item in required_evidence if item.strip()
        ]
        state = content.setdefault("estado_campos", {})
        state["control_esperado"] = (
            "identificado" if content["controles_esperados"] else "no identificado"
        )
        state["evidencia_requerida"] = (
            "identificada" if content["evidencias_requeridas"] else "no identificada"
        )
        conn.execute(
            """
            UPDATE requirements
               SET content_json = %s, updated_at = %s, updated_by = %s
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (Jsonb(content), now, user_id, tenant_id, document_id, requirement_id),
        )
        sync_requirement_controls(
            conn,
            tenant_id=tenant_id,
            document_id=document_id,
            requirement_id=requirement_id,
            descriptions=content["controles_esperados"],
            user_id=user_id,
            source="manual",
        )
        original = _json_object(row["original_content_json"])
    content["revision"] = {
        "sort_order": int(row["sort_order"]),
        "is_modified": content != original,
        "updated_at": _iso(now),
        "updated_by": user_id,
    }
    return content


def sync_requirement_controls(
    conn: Connection,
    *,
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    descriptions: list[str],
    user_id: int,
    source: str,
) -> None:
    """
    Mantiene requirement_controls alineado con la lista de controles del
    requisito. Los que ya existen (misma descripción) conservan su id -y por lo
    tanto sus relevamientos y evaluaciones-; los que desaparecen se desactivan
    en lugar de borrarse para no romper snapshots históricos.
    """
    now = utc_now_dt()
    rows = conn.execute(
        """
        SELECT id, description, is_active
          FROM requirement_controls
         WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
        """,
        (tenant_id, document_id, requirement_id),
    ).fetchall()
    existing = {row["description"].strip().casefold(): row for row in rows}
    wanted = [d.strip()[:1000] for d in descriptions if d.strip()]
    wanted_keys = {d.casefold() for d in wanted}
    for order, description in enumerate(wanted):
        match = existing.get(description.casefold())
        if match is None:
            conn.execute(
                """
                INSERT INTO requirement_controls
                    (tenant_id, document_id, requirement_id, description, sort_order,
                     source, is_active, created_by, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s, %s, %s)
                """,
                (tenant_id, document_id, requirement_id, description, order,
                 source, user_id, now, now),
            )
        else:
            conn.execute(
                """
                UPDATE requirement_controls
                   SET sort_order = %s, is_active = TRUE, updated_at = %s
                 WHERE tenant_id = %s AND id = %s
                """,
                (order, now, tenant_id, match["id"]),
            )
    for key, row in existing.items():
        if key not in wanted_keys and row["is_active"]:
            conn.execute(
                """
                UPDATE requirement_controls
                   SET is_active = FALSE, updated_at = %s
                 WHERE tenant_id = %s AND id = %s
                """,
                (now, tenant_id, row["id"]),
            )


def reorder_requirements(
    tenant_id: str,
    document_id: str,
    requirement_ids: list[str],
    *,
    user_id: int,
) -> list[str]:
    if len(requirement_ids) != len(set(requirement_ids)):
        raise ValueError("El orden contiene requisitos repetidos")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT requirement_id
              FROM requirements
             WHERE tenant_id = %s AND document_id = %s AND is_active
             FOR UPDATE
            """,
            (tenant_id, document_id),
        ).fetchall()
        current_ids = {row["requirement_id"] for row in rows}
        if current_ids != set(requirement_ids):
            raise ValueError("El orden debe incluir exactamente todos los requisitos")
        for order, requirement_id in enumerate(requirement_ids):
            conn.execute(
                """
                UPDATE requirements
                   SET sort_order = %s, updated_at = %s, updated_by = %s
                 WHERE tenant_id = %s AND document_id = %s
                   AND requirement_id = %s
                """,
                (order, now, user_id, tenant_id, document_id, requirement_id),
            )
    return requirement_ids


def list_operative_users(tenant_id: str) -> list[dict[str, Any]]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.display_name
              FROM tenant_memberships tm
              JOIN users u ON u.id = tm.user_id
             WHERE tm.tenant_id = %s
               AND tm.role = 'operative'
               AND tm.is_active
               AND u.is_active
             ORDER BY u.display_name, u.id
            """,
            (tenant_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _assignment_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": row["user_id"],
        "display_name": row["display_name"],
        "username": row["username"],
        "is_active": bool(row["is_active"]),
        "assigned_by": row["assigned_by"],
        "instructions": row["instructions"] or "",
        "due_date": row["due_date"].isoformat() if row["due_date"] else None,
        "response": row["response"] or "",
        "response_updated_at": _iso(row["response_updated_at"]),
        "created_at": _iso(row["created_at"]),
        "updated_at": _iso(row["updated_at"]),
    }


def _get_assignments(
    conn: Connection, tenant_id: str, document_id: str, requirement_id: str
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT ra.*, u.display_name, u.username,
               (u.is_active AND tm.is_active) AS is_active
          FROM requirement_assignments ra
          JOIN users u ON u.id = ra.user_id
          JOIN tenant_memberships tm
            ON tm.tenant_id = ra.tenant_id AND tm.user_id = ra.user_id
         WHERE ra.tenant_id = %s AND ra.document_id = %s
           AND ra.requirement_id = %s
         ORDER BY u.display_name, u.id
        """,
        (tenant_id, document_id, requirement_id),
    ).fetchall()
    return [_assignment_payload(row) for row in rows]


def replace_requirement_assignments(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    user_ids: list[int],
    instructions: str,
    due_date: date | None,
    assigned_by: int,
) -> list[dict[str, Any]]:
    if len(user_ids) != len(set(user_ids)):
        raise InvalidAssigneeError("La asignación contiene usuarios repetidos")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        requirement = conn.execute(
            """
            SELECT 1 FROM requirements
             WHERE tenant_id = %s AND document_id = %s
               AND requirement_id = %s AND is_active
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        if requirement is None:
            raise InvalidAssigneeError("El requisito no existe")

        if user_ids:
            valid_rows = conn.execute(
                """
                SELECT tm.user_id
                  FROM tenant_memberships tm
                  JOIN users u ON u.id = tm.user_id
                 WHERE tm.tenant_id = %s
                   AND tm.user_id = ANY(%s)
                   AND tm.role = 'operative'
                   AND tm.is_active
                   AND u.is_active
                """,
                (tenant_id, user_ids),
            ).fetchall()
            valid_ids = {int(row["user_id"]) for row in valid_rows}
            if valid_ids != set(user_ids):
                raise InvalidAssigneeError(
                    "Solo se pueden asignar usuarios operativos activos de esta entidad"
                )

        existing_rows = conn.execute(
            """
            SELECT user_id FROM requirement_assignments
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
        existing_ids = {int(row["user_id"]) for row in existing_rows}
        for removed_id in existing_ids - set(user_ids):
            conn.execute(
                """
                DELETE FROM requirement_assignments
                 WHERE tenant_id = %s AND document_id = %s
                   AND requirement_id = %s AND user_id = %s
                """,
                (tenant_id, document_id, requirement_id, removed_id),
            )
        for target_id in user_ids:
            conn.execute(
                """
                INSERT INTO requirement_assignments
                    (tenant_id, document_id, requirement_id, user_id,
                     assigned_by, instructions, due_date, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, document_id, requirement_id, user_id)
                DO UPDATE SET assigned_by = EXCLUDED.assigned_by,
                              instructions = EXCLUDED.instructions,
                              due_date = EXCLUDED.due_date,
                              updated_at = EXCLUDED.updated_at
                """,
                (
                    tenant_id,
                    document_id,
                    requirement_id,
                    target_id,
                    assigned_by,
                    instructions.strip(),
                    due_date,
                    now,
                    now,
                ),
            )
        return _get_assignments(conn, tenant_id, document_id, requirement_id)


def update_assignment_response(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    user_id: int,
    response: str,
) -> dict[str, Any] | None:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            UPDATE requirement_assignments
               SET response = %s, response_updated_at = %s, updated_at = %s
             WHERE tenant_id = %s AND document_id = %s
               AND requirement_id = %s AND user_id = %s
            RETURNING *
            """,
            (
                response.strip(),
                now,
                now,
                tenant_id,
                document_id,
                requirement_id,
                user_id,
            ),
        ).fetchone()
        if row is None:
            return None
        user = conn.execute(
            """
            SELECT u.display_name, u.username,
                   (u.is_active AND tm.is_active) AS is_active
              FROM users u
              JOIN tenant_memberships tm
                ON tm.user_id = u.id AND tm.tenant_id = %s
             WHERE u.id = %s
            """,
            (tenant_id, user_id),
        ).fetchone()
    assert user is not None
    payload = dict(row)
    payload.update(user)
    return _assignment_payload(payload)


def _evidence_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "requirement_id": row["requirement_id"],
        "uploaded_by": row["uploaded_by"],
        "uploaded_by_name": row.get("uploaded_by_name"),
        "original_filename": row["original_filename"],
        "content_type": row["content_type"],
        "size_bytes": int(row["size_bytes"]),
        "sha256": row["sha256"],
        "description": row["description"] or "",
        "status": row["status"],
        "review_note": row["review_note"] or "",
        "reviewed_by": row["reviewed_by"],
        "reviewed_by_name": row.get("reviewed_by_name"),
        "reviewed_at": _iso(row["reviewed_at"]),
        "created_at": _iso(row["created_at"]),
        "updated_at": _iso(row["updated_at"]),
    }


def create_evidence(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    uploaded_by: int,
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
            """
            INSERT INTO requirement_evidence
                (tenant_id, document_id, requirement_id, uploaded_by,
                 original_filename, stored_filename, content_type, size_bytes,
                 sha256, description, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                tenant_id,
                document_id,
                requirement_id,
                uploaded_by,
                original_filename,
                stored_filename,
                content_type,
                size_bytes,
                sha256,
                description.strip(),
                now,
                now,
            ),
        ).fetchone()
        assert row is not None
        uploader = conn.execute(
            "SELECT display_name FROM users WHERE id = %s",
            (uploaded_by,),
        ).fetchone()
    payload = dict(row)
    payload["uploaded_by_name"] = uploader["display_name"] if uploader else None
    payload["reviewed_by_name"] = None
    return _evidence_payload(payload)


def get_evidence(tenant_id: str, evidence_id: str) -> dict[str, Any] | None:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT evidence.*, uploader.display_name AS uploaded_by_name,
                   reviewer.display_name AS reviewed_by_name
              FROM requirement_evidence evidence
              JOIN users uploader ON uploader.id = evidence.uploaded_by
              LEFT JOIN users reviewer ON reviewer.id = evidence.reviewed_by
             WHERE evidence.tenant_id = %s AND evidence.id = %s
            """,
            (tenant_id, evidence_id),
        ).fetchone()
    if row is None:
        return None
    payload = _evidence_payload(row)
    payload["stored_filename"] = row["stored_filename"]
    return payload


def review_evidence(
    tenant_id: str,
    evidence_id: str,
    *,
    status: str,
    review_note: str,
    reviewed_by: int,
) -> dict[str, Any] | None:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            UPDATE requirement_evidence
               SET status = %s, review_note = %s, reviewed_by = %s,
                   reviewed_at = %s, updated_at = %s
             WHERE tenant_id = %s AND id = %s
            RETURNING *
            """,
            (
                status,
                review_note.strip(),
                reviewed_by,
                now,
                now,
                tenant_id,
                evidence_id,
            ),
        ).fetchone()
        if row is None:
            return None
        uploader = conn.execute(
            "SELECT display_name FROM users WHERE id = %s",
            (row["uploaded_by"],),
        ).fetchone()
        reviewer = conn.execute(
            "SELECT display_name FROM users WHERE id = %s",
            (reviewed_by,),
        ).fetchone()
    payload = dict(row)
    payload["uploaded_by_name"] = uploader["display_name"] if uploader else None
    payload["reviewed_by_name"] = reviewer["display_name"] if reviewer else None
    return _evidence_payload(payload)


def list_document_evidence_files(tenant_id: str, document_id: str) -> list[str]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT stored_filename FROM requirement_evidence
             WHERE tenant_id = %s AND document_id = %s
            """,
            (tenant_id, document_id),
        ).fetchall()
    return [row["stored_filename"] for row in rows]


def upsert_assets(
    tenant_id: str,
    assets: list[dict[str, Any]],
    *,
    imported_by: int,
) -> dict[str, Any]:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        existing_rows = conn.execute(
            "SELECT asset_code FROM assets WHERE tenant_id = %s",
            (tenant_id,),
        ).fetchall()
        existing = {row["asset_code"].casefold() for row in existing_rows}
        created = 0
        updated = 0
        for asset in assets:
            if asset["asset_code"].casefold() in existing:
                updated += 1
            else:
                created += 1
            conn.execute(
                """
                INSERT INTO assets
                    (tenant_id, asset_code, name, asset_type, owner_area,
                     environment, description, exposure_level,
                     business_criticality, data_sensitivity, confidentiality,
                     integrity, availability, control_coverage,
                     implemented_controls, context_score,
                     context_level, imported_by, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, asset_code)
                DO UPDATE SET name = EXCLUDED.name,
                              asset_type = EXCLUDED.asset_type,
                              owner_area = EXCLUDED.owner_area,
                              environment = EXCLUDED.environment,
                              description = EXCLUDED.description,
                              exposure_level = EXCLUDED.exposure_level,
                              business_criticality = EXCLUDED.business_criticality,
                              data_sensitivity = EXCLUDED.data_sensitivity,
                              confidentiality = EXCLUDED.confidentiality,
                              integrity = EXCLUDED.integrity,
                              availability = EXCLUDED.availability,
                              control_coverage = EXCLUDED.control_coverage,
                              implemented_controls = EXCLUDED.implemented_controls,
                              context_score = EXCLUDED.context_score,
                              context_level = EXCLUDED.context_level,
                              imported_by = EXCLUDED.imported_by,
                              updated_at = EXCLUDED.updated_at
                """,
                (
                    tenant_id,
                    asset["asset_code"],
                    asset["name"],
                    asset["asset_type"],
                    asset["owner_area"],
                    asset["environment"],
                    asset["description"],
                    asset["exposure_level"],
                    asset["business_criticality"],
                    asset["data_sensitivity"],
                    asset["confidentiality"],
                    asset["integrity"],
                    asset["availability"],
                    Decimal(str(asset["control_coverage"])),
                    asset["implemented_controls"],
                    Decimal(str(asset["context_score"])),
                    asset["context_level"],
                    imported_by,
                    now,
                    now,
                ),
            )
    return {
        "processed": len(assets),
        "created": created,
        "updated": updated,
        "context_method": RISK_METHOD,
    }


def list_assets(tenant_id: str) -> list[dict[str, Any]]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT * FROM assets
             WHERE tenant_id = %s
             ORDER BY context_score DESC, asset_code
            """,
            (tenant_id,),
        ).fetchall()
    return [_asset_payload(row) for row in rows]


def replace_requirement_assets(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    asset_ids: list[str],
    reason: str,
    linked_by: int,
) -> list[dict[str, Any]]:
    if len(asset_ids) != len(set(asset_ids)):
        raise InvalidAssetError("La asociación contiene activos repetidos")
    with tenant_connection(tenant_id) as conn:
        requirement = conn.execute(
            """
            SELECT 1 FROM requirements
             WHERE tenant_id = %s AND document_id = %s
               AND requirement_id = %s AND is_active
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        if requirement is None:
            raise InvalidAssetError("El requisito no existe")

        if asset_ids:
            valid_rows = conn.execute(
                "SELECT id FROM assets WHERE tenant_id = %s AND id = ANY(%s::UUID[])",
                (tenant_id, asset_ids),
            ).fetchall()
            valid_ids = {str(row["id"]) for row in valid_rows}
            if valid_ids != set(asset_ids):
                raise InvalidAssetError(
                    "Uno o más activos no pertenecen a esta entidad"
                )

        conn.execute(
            """
            DELETE FROM requirement_assets
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (tenant_id, document_id, requirement_id),
        )
        for asset_id in asset_ids:
            conn.execute(
                """
                INSERT INTO requirement_assets
                    (tenant_id, document_id, requirement_id, asset_id,
                     linked_by, reason)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    tenant_id,
                    document_id,
                    requirement_id,
                    asset_id,
                    linked_by,
                    reason.strip(),
                ),
            )
        rows = conn.execute(
            """
            SELECT link.requirement_id, link.reason,
                   link.created_at AS linked_at, asset.*
              FROM requirement_assets link
              JOIN assets asset
                ON asset.tenant_id = link.tenant_id AND asset.id = link.asset_id
             WHERE link.tenant_id = %s AND link.document_id = %s
               AND link.requirement_id = %s
             ORDER BY asset.context_score DESC, asset.asset_code
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
    output = []
    for row in rows:
        payload = _asset_payload(row)
        payload["link_reason"] = row["reason"] or ""
        payload["linked_at"] = _iso(row["linked_at"])
        output.append(payload)
    return output
