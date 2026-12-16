"""Dashboard, auditoría consultable, reprocesamiento y archivado."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from .api_deps import _base_document_for_user, require
from .audit_query import list_audit_log
from .dashboard import dashboard_summary
from .database import (
    add_audit,
    archive_document,
    create_processing_job,
    document_has_evaluations,
    latest_processing_job,
    list_processing_runs,
    mark_enqueue_failed,
    set_processing_job_message_id,
)
from .queue_service import send_processing_job
from .security import AuthenticatedUser

router = APIRouter(prefix="/api", tags=["gobierno"])
logger = logging.getLogger("siepric.api")


class ReprocessRequest(BaseModel):
    minimum_confidence: float = Field(default=0.65, ge=0.0, le=1.0)


@router.get("/dashboard")
def dashboard(actor: AuthenticatedUser = Depends(require("dashboard:read"))) -> dict[str, Any]:
    return dashboard_summary(actor.tenant_id, user_id=actor.id, role=actor.role)


@router.get("/audit-log")
def audit_log(
    entity_type: str | None = Query(default=None, max_length=60),
    entity_id: str | None = Query(default=None, max_length=500),
    action: str | None = Query(default=None, max_length=80),
    user_id: int | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    actor: AuthenticatedUser = Depends(require("audit:read")),
) -> dict[str, Any]:
    return list_audit_log(
        actor.tenant_id, entity_type=entity_type, entity_id=entity_id, action=action,
        user_id=user_id, since=since, until=until, query=q, limit=limit, offset=offset,
    )


@router.get("/documents/{document_id}/processing-runs")
def processing_runs(
    document_id: str,
    actor: AuthenticatedUser = Depends(require("documents:read")),
) -> list[dict[str, Any]]:
    _base_document_for_user(actor, document_id)
    return list_processing_runs(actor.tenant_id, document_id)


@router.post("/documents/{document_id}/reprocess", status_code=202)
def reprocess_document(
    document_id: str,
    body: ReprocessRequest | None = None,
    actor: AuthenticatedUser = Depends(require("documents:process")),
) -> dict[str, Any]:
    """S3: reprocesa el PDF original ya almacenado. El resultado anterior se conserva."""
    document = _base_document_for_user(actor, document_id)
    if document.get("archived_at"):
        raise HTTPException(status_code=409, detail="El documento está archivado")
    current = latest_processing_job(actor.tenant_id, document_id)
    if current and current["status"] in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="El documento ya tiene un procesamiento en curso")
    minimum_confidence = body.minimum_confidence if body else float(document["minimum_confidence"])
    job = create_processing_job(
        tenant_id=actor.tenant_id, document_id=document_id,
        minimum_confidence=minimum_confidence, created_by=actor.id,
    )
    add_audit(actor.tenant_id, actor.id, "document_reprocess_started", "document", document_id,
              {"job_id": job["id"], "minimum_confidence": minimum_confidence})
    try:
        message_id = send_processing_job(
            job_id=job["id"], tenant_id=actor.tenant_id, document_id=document_id,
            stored_filename=document["stored_filename"], original_filename=document["filename"],
            minimum_confidence=minimum_confidence, actor_id=actor.id,
        )
        set_processing_job_message_id(actor.tenant_id, job["id"], message_id)
    except Exception as exc:
        logger.exception("No se pudo encolar el reproceso del documento %s", document_id)
        mark_enqueue_failed(actor.tenant_id, document_id, job["id"], f"{type(exc).__name__}: {exc}")
        raise HTTPException(status_code=503, detail="No se pudo encolar el reprocesamiento, reintentá en unos segundos") from exc
    return job


@router.post("/documents/{document_id}/archive", status_code=200)
def archive(
    document_id: str,
    actor: AuthenticatedUser = Depends(require("documents:delete")),
) -> dict[str, Any]:
    document = archive_document(actor.tenant_id, document_id, user_id=actor.id)
    if document is None:
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    add_audit(actor.tenant_id, actor.id, "document_archived", "document", document_id,
              {"filename": document["filename"], "had_evaluations": document_has_evaluations(actor.tenant_id, document_id)})
    return {"id": document_id, "archived": True}
