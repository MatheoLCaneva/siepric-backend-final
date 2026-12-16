"""
Persistencia del bloque evaluación -> brecha.

Todo va por tenant_connection (RLS). Los snapshots se guardan tal cual estaban
los insumos al momento de evaluar: activos y requisitos son mutables y una
evaluación vieja no debe cambiar de significado cuando alguien edita el activo.
"""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from typing import Any

from psycopg import Connection
from psycopg.types.json import Jsonb

from ..compliance_repository import (
    SEVERITY_VALUES,
    _json_object,
    sync_requirement_controls,
)
from ..database import _insert_audit, _iso, tenant_connection, utc_now_dt
from ..prioritization.service import prioritize_open_gap
from .engine import (
    RULE_ENGINE_VERSION,
    EvaluationUnit,
    evaluate_unit,
)


class EvaluationError(ValueError):
    pass


class NotFoundError(EvaluationError):
    pass


def _plain(value: Any) -> Any:
    """Convierte filas psycopg en JSON serializable para snapshots."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "hex") and not isinstance(value, (str, bytes)):  # UUID
        return str(value)
    return value


# ---------------------------------------------------------------------------
# Severidad normativa
# ---------------------------------------------------------------------------
def set_requirement_severity(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    normative_severity: str,
    severity_reason: str,
    evidence_validity_days: int,
    user_id: int,
) -> dict[str, Any]:
    if normative_severity not in SEVERITY_VALUES:
        raise EvaluationError("Severidad normativa inválida")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            UPDATE requirements
               SET normative_severity = %s, severity_reason = %s,
                   severity_set_by = %s, severity_set_at = %s,
                   evidence_validity_days = %s, updated_at = %s, updated_by = %s
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
               AND is_active
            RETURNING normative_severity, severity_reason, severity_set_at,
                      evidence_validity_days
            """,
            (
                normative_severity,
                severity_reason.strip(),
                user_id,
                now,
                evidence_validity_days,
                now,
                user_id,
                tenant_id,
                document_id,
                requirement_id,
            ),
        ).fetchone()
        if row is None:
            raise NotFoundError("Requisito no encontrado")
        # Una regla aprobada con otra severidad queda desactualizada: el
        # auditor debe volver a aprobar. Se marca retired para que el motor
        # informe B7 hasta que exista una regla vigente.
        conn.execute(
            """
            UPDATE evaluation_rules
               SET status = 'retired', retired_at = %s
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
               AND status = 'approved' AND normative_severity <> %s
            """,
            (now, tenant_id, document_id, requirement_id, normative_severity),
        )
    return {
        "normative_severity": row["normative_severity"],
        "severity_value": SEVERITY_VALUES[row["normative_severity"]],
        "severity_reason": row["severity_reason"] or "",
        "severity_set_at": _iso(row["severity_set_at"]),
        "evidence_validity_days": int(row["evidence_validity_days"]),
    }


# ---------------------------------------------------------------------------
# Controles estructurados
# ---------------------------------------------------------------------------
def replace_requirement_controls(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    descriptions: list[str],
    user_id: int,
) -> list[dict[str, Any]]:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT content_json FROM requirements
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
               AND is_active
             FOR UPDATE
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        if row is None:
            raise NotFoundError("Requisito no encontrado")
        content = _json_object(row["content_json"])
        cleaned = [d.strip() for d in descriptions if d.strip()]
        content["controles_esperados"] = cleaned
        state = content.setdefault("estado_campos", {})
        state["control_esperado"] = "identificado" if cleaned else "no identificado"
        conn.execute(
            """
            UPDATE requirements SET content_json = %s, updated_at = %s, updated_by = %s
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (Jsonb(content), now, user_id, tenant_id, document_id, requirement_id),
        )
        sync_requirement_controls(
            conn,
            tenant_id=tenant_id,
            document_id=document_id,
            requirement_id=requirement_id,
            descriptions=cleaned,
            user_id=user_id,
            source="manual",
        )
        rows = conn.execute(
            """
            SELECT id, description, sort_order, source, created_at, updated_at
              FROM requirement_controls
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
               AND is_active
             ORDER BY sort_order
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
    return [
        {
            "id": str(r["id"]),
            "description": r["description"],
            "sort_order": int(r["sort_order"]),
            "source": r["source"],
            "created_at": _iso(r["created_at"]),
            "updated_at": _iso(r["updated_at"]),
        }
        for r in rows
    ]


def _control_belongs(conn: Connection, tenant_id: str, control_id: str) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT id, document_id, requirement_id FROM requirement_controls
         WHERE tenant_id = %s AND id = %s AND is_active
        """,
        (tenant_id, control_id),
    ).fetchone()
    if row is None:
        raise NotFoundError("Control no encontrado")
    return row


def _asset_linked(conn: Connection, tenant_id: str, document_id: str, requirement_id: str, asset_id: str) -> None:
    row = conn.execute(
        """
        SELECT 1 FROM requirement_assets
         WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s AND asset_id = %s
        """,
        (tenant_id, document_id, requirement_id, asset_id),
    ).fetchone()
    if row is None:
        raise EvaluationError("El activo no está asociado al requisito")


# ---------------------------------------------------------------------------
# Estado del control por activo
# ---------------------------------------------------------------------------
def upsert_control_assessment(
    tenant_id: str,
    *,
    control_id: str,
    asset_id: str,
    status: str,
    note: str,
    user_id: int,
) -> dict[str, Any]:
    if status not in {"implemented", "partial", "not_implemented", "unknown"}:
        raise EvaluationError("Estado de control inválido")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        control = _control_belongs(conn, tenant_id, control_id)
        _asset_linked(conn, tenant_id, str(control["document_id"]), control["requirement_id"], asset_id)
        row = conn.execute(
            """
            INSERT INTO control_assessments
                (tenant_id, control_id, asset_id, status, note, assessed_by, assessed_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, control_id, asset_id)
            DO UPDATE SET status = EXCLUDED.status, note = EXCLUDED.note,
                          assessed_by = EXCLUDED.assessed_by, assessed_at = EXCLUDED.assessed_at
            RETURNING *
            """,
            (tenant_id, control_id, asset_id, status, note.strip(), user_id, now),
        ).fetchone()
    return {
        "control_id": str(row["control_id"]),
        "asset_id": str(row["asset_id"]),
        "status": row["status"],
        "note": row["note"] or "",
        "assessed_at": _iso(row["assessed_at"]),
        "document_id": str(control["document_id"]),
        "requirement_id": control["requirement_id"],
    }


# ---------------------------------------------------------------------------
# B2/B3. Evaluación estructurada de evidencia (Q)
# ---------------------------------------------------------------------------
QUALITY_VALUES = {"complete": 0.0, "minor_observations": 0.33, "insufficient": 0.66, "invalid": 1.0}


def upsert_evidence_assessment(
    tenant_id: str,
    *,
    control_id: str,
    asset_id: str,
    quality_level: str,
    asset_scope: str,
    control_scope: str,
    is_current: bool,
    period_coverage: str,
    traceable: bool,
    attributable: bool,
    review_note: str,
    evidence_ids: list[str],
    user_id: int,
) -> dict[str, Any]:
    if quality_level not in QUALITY_VALUES:
        raise EvaluationError("Calidad global de evidencia inválida")
    for name, value in (("asset_scope", asset_scope), ("control_scope", control_scope), ("period_coverage", period_coverage)):
        if value not in {"yes", "partial", "no"}:
            raise EvaluationError(f"{name} inválido")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        control = _control_belongs(conn, tenant_id, control_id)
        document_id = str(control["document_id"])
        requirement_id = control["requirement_id"]
        _asset_linked(conn, tenant_id, document_id, requirement_id, asset_id)
        if evidence_ids:
            valid = conn.execute(
                """
                SELECT id FROM requirement_evidence
                 WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
                   AND id = ANY(%s::UUID[])
                """,
                (tenant_id, document_id, requirement_id, evidence_ids),
            ).fetchall()
            if {str(v["id"]) for v in valid} != set(evidence_ids):
                raise EvaluationError("Una o más evidencias no pertenecen al requisito")
        row = conn.execute(
            """
            INSERT INTO evidence_assessments
                (tenant_id, document_id, requirement_id, control_id, asset_id,
                 quality_level, quality_value, asset_scope, control_scope, is_current,
                 period_coverage, traceable, attributable, review_note,
                 reviewed_by, reviewed_at, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, control_id, asset_id)
            DO UPDATE SET quality_level = EXCLUDED.quality_level,
                          quality_value = EXCLUDED.quality_value,
                          asset_scope = EXCLUDED.asset_scope,
                          control_scope = EXCLUDED.control_scope,
                          is_current = EXCLUDED.is_current,
                          period_coverage = EXCLUDED.period_coverage,
                          traceable = EXCLUDED.traceable,
                          attributable = EXCLUDED.attributable,
                          review_note = EXCLUDED.review_note,
                          reviewed_by = EXCLUDED.reviewed_by,
                          reviewed_at = EXCLUDED.reviewed_at,
                          updated_at = EXCLUDED.updated_at
            RETURNING *
            """,
            (
                tenant_id, document_id, requirement_id, control_id, asset_id,
                quality_level, Decimal(str(QUALITY_VALUES[quality_level])),
                asset_scope, control_scope, is_current, period_coverage,
                traceable, attributable, review_note.strip(), user_id, now, now, now,
            ),
        ).fetchone()
        conn.execute(
            "DELETE FROM evidence_assessment_files WHERE tenant_id = %s AND assessment_id = %s",
            (tenant_id, row["id"]),
        )
        for evidence_id in evidence_ids:
            conn.execute(
                """
                INSERT INTO evidence_assessment_files (tenant_id, assessment_id, evidence_id)
                VALUES (%s, %s, %s)
                """,
                (tenant_id, row["id"], evidence_id),
            )
    return {
        "id": str(row["id"]),
        "document_id": document_id,
        "requirement_id": requirement_id,
        "control_id": control_id,
        "asset_id": asset_id,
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
        "evidence_ids": evidence_ids,
    }


# ---------------------------------------------------------------------------
# Reglas aprobadas y versionadas
# ---------------------------------------------------------------------------
def approve_rule(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    user_id: int,
) -> dict[str, Any]:
    """
    Congela la configuración vigente del requisito (severidad, vigencia,
    controles) como una regla aprobada. Reemplaza la aprobada anterior.
    """
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        req = conn.execute(
            """
            SELECT normative_severity, evidence_validity_days FROM requirements
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s AND is_active
             FOR UPDATE
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        if req is None:
            raise NotFoundError("Requisito no encontrado")
        if not req["normative_severity"]:
            raise EvaluationError("Definí la severidad normativa antes de aprobar la regla")
        controls = conn.execute(
            """
            SELECT id, description FROM requirement_controls
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s AND is_active
             ORDER BY sort_order
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
        if not controls:
            raise EvaluationError("El requisito necesita al menos un control esperado")
        conn.execute(
            """
            UPDATE evaluation_rules SET status = 'retired', retired_at = %s
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
               AND status = 'approved'
            """,
            (now, tenant_id, document_id, requirement_id),
        )
        version_row = conn.execute(
            """
            SELECT COALESCE(MAX(version), 0) + 1 AS next FROM evaluation_rules
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        row = conn.execute(
            """
            INSERT INTO evaluation_rules
                (tenant_id, document_id, requirement_id, version, status,
                 normative_severity, severity_value, evidence_validity_days,
                 controls_json, created_by, created_at, approved_by, approved_at)
            VALUES (%s, %s, %s, %s, 'approved', %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                tenant_id, document_id, requirement_id, int(version_row["next"]),
                req["normative_severity"], Decimal(str(SEVERITY_VALUES[req["normative_severity"]])),
                int(req["evidence_validity_days"]),
                Jsonb([{"id": str(c["id"]), "description": c["description"]} for c in controls]),
                user_id, now, user_id, now,
            ),
        ).fetchone()
        _insert_audit(
            conn,
            tenant_id=tenant_id,
            user_id=user_id,
            action="evaluation_rule_approved",
            entity_type="requirement",
            entity_id=requirement_id,
            detail={"document_id": document_id, "rule_id": str(row["id"]), "version": int(row["version"])},
        )
    return _rule_payload(row)


def _rule_payload(row: dict[str, Any]) -> dict[str, Any]:
    controls = row["controls_json"]
    if isinstance(controls, str):
        controls = json.loads(controls)
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "requirement_id": row["requirement_id"],
        "version": int(row["version"]),
        "status": row["status"],
        "normative_severity": row["normative_severity"],
        "severity_value": float(row["severity_value"]),
        "evidence_validity_days": int(row["evidence_validity_days"]),
        "controls": controls,
        "approved_at": _iso(row["approved_at"]),
        "created_at": _iso(row["created_at"]),
        "retired_at": _iso(row["retired_at"]),
    }


def list_rules(tenant_id: str, document_id: str, requirement_id: str) -> list[dict[str, Any]]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT * FROM evaluation_rules
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
             ORDER BY version DESC
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchall()
    return [_rule_payload(r) for r in rows]


# ---------------------------------------------------------------------------
# D1-D3. Corrida del motor, ítems con snapshot y brechas
# ---------------------------------------------------------------------------
def _load_document_units(conn: Connection, tenant_id: str, document_id: str, requirement_ids: list[str] | None):
    params: list[Any] = [tenant_id, document_id]
    filter_sql = ""
    if requirement_ids:
        filter_sql = " AND r.requirement_id = ANY(%s)"
        params.append(requirement_ids)
    requirements = conn.execute(
        f"""
        SELECT r.requirement_id, r.content_json, r.normative_severity, r.severity_reason,
               r.evidence_validity_days, r.updated_at
          FROM requirements r
         WHERE r.tenant_id = %s AND r.document_id = %s AND r.is_active{filter_sql}
         ORDER BY r.sort_order, r.requirement_id
        """,
        params,
    ).fetchall()
    rules = {
        r["requirement_id"]: r
        for r in conn.execute(
            """
            SELECT * FROM evaluation_rules
             WHERE tenant_id = %s AND document_id = %s AND status = 'approved'
            """,
            (tenant_id, document_id),
        ).fetchall()
    }
    controls: dict[str, list[dict[str, Any]]] = {}
    for c in conn.execute(
        """
        SELECT id, requirement_id, description, sort_order, source FROM requirement_controls
         WHERE tenant_id = %s AND document_id = %s AND is_active
         ORDER BY requirement_id, sort_order
        """,
        (tenant_id, document_id),
    ).fetchall():
        controls.setdefault(c["requirement_id"], []).append(c)
    assets: dict[str, list[dict[str, Any]]] = {}
    for a in conn.execute(
        """
        SELECT link.requirement_id, link.reason AS link_reason, asset.*
          FROM requirement_assets link
          JOIN assets asset ON asset.tenant_id = link.tenant_id AND asset.id = link.asset_id
         WHERE link.tenant_id = %s AND link.document_id = %s
         ORDER BY asset.asset_code
        """,
        (tenant_id, document_id),
    ).fetchall():
        assets.setdefault(a["requirement_id"], []).append(a)
    control_assessments = {
        (str(x["control_id"]), str(x["asset_id"])): x
        for x in conn.execute(
            """
            SELECT ca.* FROM control_assessments ca
              JOIN requirement_controls rc ON rc.tenant_id = ca.tenant_id AND rc.id = ca.control_id
             WHERE ca.tenant_id = %s AND rc.document_id = %s
            """,
            (tenant_id, document_id),
        ).fetchall()
    }
    evidence_assessments = {
        (str(x["control_id"]), str(x["asset_id"])): x
        for x in conn.execute(
            """
            SELECT * FROM evidence_assessments WHERE tenant_id = %s AND document_id = %s
            """,
            (tenant_id, document_id),
        ).fetchall()
    }
    assessment_files: dict[str, list[str]] = {}
    for f in conn.execute(
        """
        SELECT f.assessment_id, f.evidence_id FROM evidence_assessment_files f
          JOIN evidence_assessments ea ON ea.tenant_id = f.tenant_id AND ea.id = f.assessment_id
         WHERE f.tenant_id = %s AND ea.document_id = %s
        """,
        (tenant_id, document_id),
    ).fetchall():
        assessment_files.setdefault(str(f["assessment_id"]), []).append(str(f["evidence_id"]))
    evidence_files: dict[str, list[dict[str, Any]]] = {}
    for e in conn.execute(
        """
        SELECT id, requirement_id, original_filename, sha256, status, created_at, reviewed_at
          FROM requirement_evidence WHERE tenant_id = %s AND document_id = %s
        """,
        (tenant_id, document_id),
    ).fetchall():
        evidence_files.setdefault(e["requirement_id"], []).append(e)
    return requirements, rules, controls, assets, control_assessments, evidence_assessments, assessment_files, evidence_files


def run_evaluation(
    tenant_id: str,
    document_id: str,
    *,
    started_by: int,
    requirement_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Ejecuta el motor sobre el documento (o un subconjunto de requisitos)."""
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        doc = conn.execute(
            "SELECT id, status, archived_at FROM documents WHERE tenant_id = %s AND id = %s",
            (tenant_id, document_id),
        ).fetchone()
        if doc is None:
            raise NotFoundError("Documento no encontrado")
        if doc["status"] != "completed":
            raise EvaluationError("El documento todavía no tiene requisitos procesados")

        run = conn.execute(
            """
            INSERT INTO evaluation_runs
                (tenant_id, document_id, status, rule_engine_version, started_by, started_at)
            VALUES (%s, %s, 'running', %s, %s, %s)
            RETURNING id
            """,
            (tenant_id, document_id, RULE_ENGINE_VERSION, started_by, now),
        ).fetchone()
        run_id = str(run["id"])

        (
            requirements, rules, controls, assets, control_assessments,
            evidence_assessments, assessment_files, evidence_files,
        ) = _load_document_units(conn, tenant_id, document_id, requirement_ids)

        summary = {"compliant": 0, "non_compliant": 0, "evidence_insufficient": 0, "not_evaluable": 0, "gap_types": {}}
        total_items = 0
        total_gaps = 0
        touched_units: set[tuple[str, str | None, str | None]] = set()
        new_gap_ids: list[str] = []

        for req in requirements:
            rid = req["requirement_id"]
            rule = rules.get(rid)
            rule_snapshot = _plain(dict(rule)) if rule else None
            req_snapshot = {
                "requirement_id": rid,
                "reference": (_json_object(req["content_json"]).get("identidad_normativa") or {}).get("referencia"),
                "text": (_json_object(req["content_json"]).get("texto_original") or "")[:2000],
                "normative_severity": req["normative_severity"],
                "evidence_validity_days": int(req["evidence_validity_days"] or 365),
                "updated_at": _iso(req["updated_at"]),
            }
            req_controls = controls.get(rid) or [None]
            req_assets = assets.get(rid) or [None]
            for control in req_controls:
                for asset in req_assets:
                    control_id = str(control["id"]) if control else None
                    asset_id = str(asset["id"]) if asset else None
                    key = (control_id, asset_id)
                    ca = control_assessments.get(key) if control and asset else None
                    ea = evidence_assessments.get(key) if control and asset else None
                    files = evidence_files.get(rid, [])
                    unit = EvaluationUnit(
                        requirement=req_snapshot,
                        rule=rule_snapshot,
                        control=_plain(dict(control)) if control else None,
                        asset=_plain(dict(asset)) if asset else None,
                        control_assessment=_plain(dict(ca)) if ca else None,
                        evidence_assessment=_plain(dict(ea)) if ea else None,
                        evidence_files=_plain([dict(f) for f in files]),
                    )
                    outcome = evaluate_unit(unit, evaluated_at=now)
                    input_snapshot = {
                        "requirement": unit.requirement,
                        "rule": unit.rule,
                        "control": unit.control,
                        "asset": unit.asset,
                        "control_assessment": unit.control_assessment,
                    }
                    evidence_snapshot = {
                        "assessment": unit.evidence_assessment,
                        "assessment_files": assessment_files.get(str(ea["id"]), []) if ea else [],
                        "files": unit.evidence_files,
                        "q": outcome.q,
                    }
                    item = conn.execute(
                        """
                        INSERT INTO evaluation_items
                            (tenant_id, evaluation_run_id, document_id, requirement_id, control_id,
                             asset_id, result, g, primary_gap_type, gap_reasons, rule_id, rule_version,
                             rule_engine_version, input_snapshot, evidence_snapshot, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (
                            tenant_id, run_id, document_id, rid, control_id, asset_id,
                            outcome.result, outcome.g, outcome.primary_gap_type,
                            Jsonb([r.as_dict() for r in outcome.gap_reasons]),
                            str(rule["id"]) if rule else None,
                            int(rule["version"]) if rule else None,
                            RULE_ENGINE_VERSION,
                            Jsonb(input_snapshot), Jsonb(evidence_snapshot), now,
                        ),
                    ).fetchone()
                    total_items += 1
                    summary[outcome.result] += 1
                    touched_units.add((rid, control_id, asset_id))

                    if outcome.g == 1:
                        total_gaps += 1
                        summary["gap_types"][outcome.primary_gap_type] = summary["gap_types"].get(outcome.primary_gap_type, 0) + 1
                        gap = _upsert_gap(conn, tenant_id, run_id, str(item["id"]), document_id, rid, control_id, asset_id, outcome, now)
                        new_gap_ids.append(gap["id"])
                        prioritize_open_gap(
                            conn,
                            tenant_id=tenant_id,
                            gap_id=gap["id"],
                            asset=unit.asset,
                            normative_severity=(rule_snapshot or {}).get("normative_severity") or req["normative_severity"],
                            q=outcome.q,
                            created_by=started_by,
                        )
                    else:
                        _resolve_gap_if_compliant(conn, tenant_id, document_id, rid, control_id, asset_id, started_by, now)

        conn.execute(
            """
            UPDATE evaluation_runs
               SET status = 'completed', completed_at = %s, total_items = %s,
                   total_gaps = %s, summary_json = %s
             WHERE tenant_id = %s AND id = %s
            """,
            (utc_now_dt(), total_items, total_gaps, Jsonb(summary), tenant_id, run_id),
        )
        _insert_audit(
            conn,
            tenant_id=tenant_id,
            user_id=started_by,
            action="evaluation_completed",
            entity_type="evaluation_run",
            entity_id=run_id,
            detail={"document_id": document_id, "total_items": total_items, "total_gaps": total_gaps,
                    "rule_engine_version": RULE_ENGINE_VERSION},
        )
    return get_run(tenant_id, run_id)


def _upsert_gap(conn, tenant_id, run_id, item_id, document_id, requirement_id, control_id, asset_id, outcome, now):
    existing = conn.execute(
        """
        SELECT id FROM compliance_gaps
         WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
           AND COALESCE(control_id, '00000000-0000-0000-0000-000000000000'::UUID)
               = COALESCE(%s::UUID, '00000000-0000-0000-0000-000000000000'::UUID)
           AND COALESCE(asset_id, '00000000-0000-0000-0000-000000000000'::UUID)
               = COALESCE(%s::UUID, '00000000-0000-0000-0000-000000000000'::UUID)
           AND status <> 'resolved'
        """,
        (tenant_id, document_id, requirement_id, control_id, asset_id),
    ).fetchone()
    reasons = Jsonb([r.as_dict() for r in outcome.gap_reasons])
    if existing:
        row = conn.execute(
            """
            UPDATE compliance_gaps
               SET evaluation_item_id = %s, evaluation_run_id = %s, gap_type = %s,
                   gap_reasons = %s, result = %s, last_evaluated_at = %s
             WHERE tenant_id = %s AND id = %s
            RETURNING id
            """,
            (item_id, run_id, outcome.primary_gap_type, reasons, outcome.result, now, tenant_id, existing["id"]),
        ).fetchone()
        return {"id": str(row["id"]), "created": False}
    row = conn.execute(
        """
        INSERT INTO compliance_gaps
            (tenant_id, evaluation_item_id, evaluation_run_id, document_id, requirement_id,
             control_id, asset_id, gap_type, gap_reasons, result, status, detected_at, last_evaluated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'open', %s, %s)
        RETURNING id
        """,
        (tenant_id, item_id, run_id, document_id, requirement_id, control_id, asset_id,
         outcome.primary_gap_type, reasons, outcome.result, now, now),
    ).fetchone()
    _insert_audit(
        conn,
        tenant_id=tenant_id,
        user_id=None,
        action="gap_created",
        entity_type="gap",
        entity_id=str(row["id"]),
        detail={"document_id": document_id, "requirement_id": requirement_id, "gap_type": outcome.primary_gap_type,
                "evaluation_run_id": run_id},
    )
    return {"id": str(row["id"]), "created": True}


def _resolve_gap_if_compliant(conn, tenant_id, document_id, requirement_id, control_id, asset_id, user_id, now):
    conn.execute(
        """
        UPDATE compliance_gaps
           SET status = 'resolved', resolved_at = %s, resolved_by = %s,
               resolution_reason = 'reevaluated_compliant', last_evaluated_at = %s
         WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
           AND COALESCE(control_id, '00000000-0000-0000-0000-000000000000'::UUID)
               = COALESCE(%s::UUID, '00000000-0000-0000-0000-000000000000'::UUID)
           AND COALESCE(asset_id, '00000000-0000-0000-0000-000000000000'::UUID)
               = COALESCE(%s::UUID, '00000000-0000-0000-0000-000000000000'::UUID)
           AND status <> 'resolved'
        """,
        (now, user_id, now, tenant_id, document_id, requirement_id, control_id, asset_id),
    )


def _run_payload(row: dict[str, Any]) -> dict[str, Any]:
    summary = row["summary_json"]
    if isinstance(summary, str):
        summary = json.loads(summary)
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "status": row["status"],
        "rule_engine_version": row["rule_engine_version"],
        "total_items": int(row["total_items"]),
        "total_gaps": int(row["total_gaps"]),
        "summary": summary or {},
        "started_by": row["started_by"],
        "started_by_name": row.get("started_by_name"),
        "started_at": _iso(row["started_at"]),
        "completed_at": _iso(row["completed_at"]),
        "error": row.get("error"),
    }


def list_runs(tenant_id: str, document_id: str) -> list[dict[str, Any]]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT er.*, u.display_name AS started_by_name
              FROM evaluation_runs er
              LEFT JOIN users u ON u.id = er.started_by
             WHERE er.tenant_id = %s AND er.document_id = %s
             ORDER BY er.started_at DESC
            """,
            (tenant_id, document_id),
        ).fetchall()
    return [_run_payload(r) for r in rows]


def get_run(tenant_id: str, run_id: str) -> dict[str, Any]:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT er.*, u.display_name AS started_by_name
              FROM evaluation_runs er
              LEFT JOIN users u ON u.id = er.started_by
             WHERE er.tenant_id = %s AND er.id = %s
            """,
            (tenant_id, run_id),
        ).fetchone()
        if row is None:
            raise NotFoundError("Evaluación no encontrada")
        items = conn.execute(
            """
            SELECT ei.id, ei.requirement_id, ei.control_id, ei.asset_id, ei.result, ei.g,
                   ei.primary_gap_type, ei.gap_reasons, ei.rule_version, ei.rule_engine_version,
                   ei.input_snapshot -> 'asset' ->> 'asset_code' AS asset_code,
                   ei.input_snapshot -> 'control' ->> 'description' AS control_description,
                   ei.input_snapshot -> 'requirement' ->> 'reference' AS reference,
                   g.id AS gap_id
              FROM evaluation_items ei
              LEFT JOIN compliance_gaps g
                ON g.tenant_id = ei.tenant_id AND g.evaluation_item_id = ei.id
             WHERE ei.tenant_id = %s AND ei.evaluation_run_id = %s
             ORDER BY ei.requirement_id, ei.created_at
            """,
            (tenant_id, run_id),
        ).fetchall()
    payload = _run_payload(row)
    payload["items"] = [
        {
            "id": str(i["id"]),
            "requirement_id": i["requirement_id"],
            "reference": i["reference"],
            "control_id": str(i["control_id"]) if i["control_id"] else None,
            "control_description": i["control_description"],
            "asset_id": str(i["asset_id"]) if i["asset_id"] else None,
            "asset_code": i["asset_code"],
            "result": i["result"],
            "g": int(i["g"]),
            "primary_gap_type": i["primary_gap_type"],
            "gap_reasons": i["gap_reasons"] if not isinstance(i["gap_reasons"], str) else json.loads(i["gap_reasons"]),
            "rule_version": i["rule_version"],
            "rule_engine_version": i["rule_engine_version"],
            "gap_id": str(i["gap_id"]) if i["gap_id"] else None,
        }
        for i in items
    ]
    return payload
