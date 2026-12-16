from __future__ import annotations

import hashlib
import tempfile
import uuid
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .api_deps import current_user, require
from .direct_uploads import resolve_upload
from .evidence_validation import MAX_EVIDENCE_BYTES, EvidenceValidationError, validate_evidence_file
from .remediation.repository import (
    RemediationError,
    RemediationNotFound,
    add_evidence,
    create_action,
    get_action,
    get_remediation_evidence,
    list_actions,
    update_progress,
    verify_action,
)
from .security import AuthenticatedUser
from .storage_service import (
    delete_remediation_evidence_object,
    iter_streaming_body,
    open_remediation_evidence,
    put_remediation_evidence,
)

router = APIRouter(prefix="/api", tags=["remediacion"])


def _remediation_reader(user: AuthenticatedUser = Depends(current_user)) -> AuthenticatedUser:
    if not (user.can("remediations:read") or user.can("remediations:read-assigned")):
        raise HTTPException(status_code=403, detail="Tu rol no permite consultar remediaciones")
    return user


def _translate(exc: Exception) -> HTTPException:
    if isinstance(exc, RemediationNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


class ActionCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    assigned_to: int | None = None
    due_date: date | None = None


class ProgressRequest(BaseModel):
    status: Literal["pending", "in_progress", "in_review", "reopened"]
    comment: str = Field(default="", max_length=5000)


class VerifyRequest(BaseModel):
    decision: Literal["accept", "observe", "reopen"]
    note: str = Field(default="", max_length=3000)
    resolve_gap: bool = True


@router.post("/gaps/{gap_id}/remediations", status_code=201)
def add_remediation(
    gap_id: uuid.UUID,
    body: ActionCreateRequest,
    actor: AuthenticatedUser = Depends(require("remediations:manage")),
) -> dict[str, Any]:
    try:
        return create_action(
            actor.tenant_id, str(gap_id),
            title=body.title, description=body.description,
            assigned_to=body.assigned_to, due_date=body.due_date, created_by=actor.id,
        )
    except RemediationError as exc:
        raise _translate(exc) from exc


@router.get("/remediations")
def remediations(
    status: str | None = Query(default=None, pattern="^(pending|in_progress|in_review|completed|reopened)$"),
    mine: bool = False,
    actor: AuthenticatedUser = Depends(_remediation_reader),
) -> list[dict[str, Any]]:
    return list_actions(actor.tenant_id, user_id=actor.id, role=actor.role, status=status, only_mine=mine)


@router.get("/remediations/{action_id}")
def remediation_detail(action_id: uuid.UUID, actor: AuthenticatedUser = Depends(_remediation_reader)) -> dict[str, Any]:
    try:
        return get_action(actor.tenant_id, str(action_id), user_id=actor.id, role=actor.role)
    except RemediationError as exc:
        raise _translate(exc) from exc


@router.patch("/remediations/{action_id}/progress")
def remediation_progress(
    action_id: uuid.UUID,
    body: ProgressRequest,
    actor: AuthenticatedUser = Depends(require("remediations:work")),
) -> dict[str, Any]:
    try:
        return update_progress(
            actor.tenant_id, str(action_id), status=body.status, comment=body.comment,
            user_id=actor.id, role=actor.role,
        )
    except RemediationError as exc:
        raise _translate(exc) from exc


@router.post("/remediations/{action_id}/verify")
def remediation_verify(
    action_id: uuid.UUID,
    body: VerifyRequest,
    actor: AuthenticatedUser = Depends(require("remediations:manage")),
) -> dict[str, Any]:
    try:
        return verify_action(
            actor.tenant_id, str(action_id), decision=body.decision, note=body.note,
            resolve_gap=body.resolve_gap, verified_by=actor.id,
        )
    except RemediationError as exc:
        raise _translate(exc) from exc


@router.post("/remediations/{action_id}/evidence", status_code=201)
async def upload_remediation_evidence(
    action_id: uuid.UUID,
    description: Annotated[str, Form()] = "",
    file: Annotated[UploadFile | None, File(description="Archivo (o usar upload_id)")] = None,
    upload_id: Annotated[str | None, Form()] = None,
    filename: Annotated[str | None, Form()] = None,
    actor: AuthenticatedUser = Depends(require("remediations:work")),
) -> dict[str, Any]:
    resolved, staged = resolve_upload(actor, "remediation_evidence", file, upload_id, filename)
    try:
        return await _upload_remediation_evidence_impl(
            action_id=action_id, file=resolved, description=description, actor=actor
        )
    finally:
        if staged is not None:
            staged.cleanup()


async def _upload_remediation_evidence_impl(
    action_id: uuid.UUID,
    file: Annotated[UploadFile, File(description="Evidencia de la remediación")],
    description: Annotated[str, Form()] = "",
    actor: AuthenticatedUser = Depends(require("remediations:work")),
) -> dict[str, Any]:
    if len(description) > 2000:
        raise HTTPException(status_code=422, detail="La descripción supera los 2000 caracteres")
    suffix = Path(file.filename or "").suffix.lower()[:10]
    with tempfile.NamedTemporaryFile(prefix="siepric-remediation-", suffix=suffix, delete=False) as temporary:
        temp_path = Path(temporary.name)
    digest = hashlib.sha256()
    total = 0
    uploaded = False
    recorded = False
    stored_filename = ""
    try:
        try:
            with temp_path.open("wb") as target:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_EVIDENCE_BYTES:
                        raise HTTPException(status_code=413, detail="La evidencia supera el máximo de 25 MB")
                    digest.update(chunk)
                    target.write(chunk)
        finally:
            await file.close()
        try:
            original_name, content_type = validate_evidence_file(temp_path, file.filename)
        except EvidenceValidationError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        stored_filename = f"{uuid.uuid4()}{Path(original_name).suffix.lower()}"
        checksum = digest.hexdigest()
        put_remediation_evidence(actor.tenant_id, stored_filename, temp_path, original_name, content_type, checksum)
        uploaded = True
        try:
            result = add_evidence(
                actor.tenant_id, str(action_id), uploaded_by=actor.id, role=actor.role,
                original_filename=original_name, stored_filename=stored_filename,
                content_type=content_type, size_bytes=total, sha256=checksum, description=description,
            )
        except RemediationError as exc:
            raise _translate(exc) from exc
        recorded = True
        return result
    except Exception:
        if uploaded and not recorded and stored_filename:
            delete_remediation_evidence_object(actor.tenant_id, stored_filename)
        raise
    finally:
        temp_path.unlink(missing_ok=True)


@router.get("/remediation-evidence/{evidence_id}/download")
def download_remediation_evidence(
    evidence_id: uuid.UUID,
    actor: AuthenticatedUser = Depends(_remediation_reader),
) -> StreamingResponse:
    evidence = get_remediation_evidence(actor.tenant_id, str(evidence_id), user_id=actor.id, role=actor.role)
    if evidence is None:
        raise HTTPException(status_code=404, detail="Evidencia no encontrada")
    body = open_remediation_evidence(actor.tenant_id, evidence["stored_filename"])
    if body is None:
        raise HTTPException(status_code=404, detail="Archivo de evidencia no encontrado")
    filename = quote(evidence["original_filename"])
    return StreamingResponse(
        iter_streaming_body(body),
        media_type=evidence["content_type"],
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}", "X-Content-Type-Options": "nosniff"},
    )
