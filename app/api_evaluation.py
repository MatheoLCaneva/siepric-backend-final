from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .api_deps import _base_document_for_user, _requirement_for_user, require
from .audit_query import requirement_management_history
from .database import add_audit
from .evaluation.engine import GAP_LABELS, RULE_ENGINE_VERSION
from .evaluation.repository import (
    EvaluationError,
    NotFoundError,
    approve_rule,
    get_run,
    list_rules,
    list_runs,
    replace_requirement_controls,
    run_evaluation,
    set_requirement_severity,
    upsert_control_assessment,
    upsert_evidence_assessment,
)
from .security import AuthenticatedUser

router = APIRouter(prefix="/api", tags=["evaluacion"])

Severity = Literal["low", "medium", "high", "critical"]
Tri = Literal["yes", "partial", "no"]


class SeverityRequest(BaseModel):
    normative_severity: Severity
    severity_reason: str = Field(default="", max_length=2000)
    evidence_validity_days: int = Field(default=365, ge=1, le=3660)


class ControlsRequest(BaseModel):
    descriptions: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        default_factory=list, max_length=100
    )


class ControlAssessmentRequest(BaseModel):
    asset_id: uuid.UUID
    status: Literal["implemented", "partial", "not_implemented", "unknown"]
    note: str = Field(default="", max_length=3000)


class EvidenceAssessmentRequest(BaseModel):
    asset_id: uuid.UUID
    quality_level: Literal["complete", "minor_observations", "insufficient", "invalid"]
    asset_scope: Tri = "yes"
    control_scope: Tri = "yes"
    is_current: bool = True
    period_coverage: Tri = "yes"
    traceable: bool = True
    attributable: bool = True
    review_note: str = Field(default="", max_length=3000)
    evidence_ids: list[uuid.UUID] = Field(default_factory=list, max_length=100)


class RunEvaluationRequest(BaseModel):
    requirement_ids: list[Annotated[str, Field(min_length=1, max_length=500)]] | None = Field(
        default=None, max_length=5000
    )


def _translate(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


@router.get("/evaluation/taxonomy")
def taxonomy(actor: AuthenticatedUser = Depends(require("requirements:read"))) -> dict[str, Any]:
    return {"rule_engine_version": RULE_ENGINE_VERSION, "gap_types": GAP_LABELS}


@router.patch("/documents/{document_id}/requirements/{requirement_id}/risk-settings")
def set_severity(
    document_id: str,
    requirement_id: str,
    body: SeverityRequest,
    actor: AuthenticatedUser = Depends(require("rules:manage")),
) -> dict[str, Any]:
    _requirement_for_user(actor, document_id, requirement_id)
    try:
        payload = set_requirement_severity(
            actor.tenant_id, document_id, requirement_id,
            normative_severity=body.normative_severity,
            severity_reason=body.severity_reason,
            evidence_validity_days=body.evidence_validity_days,
            user_id=actor.id,
        )
    except EvaluationError as exc:
        raise _translate(exc) from exc
    add_audit(actor.tenant_id, actor.id, "requirement_severity_set", "requirement", requirement_id,
              {"document_id": document_id, **payload})
    return payload


@router.put("/documents/{document_id}/requirements/{requirement_id}/controls")
def set_controls(
    document_id: str,
    requirement_id: str,
    body: ControlsRequest,
    actor: AuthenticatedUser = Depends(require("controls:manage")),
) -> list[dict[str, Any]]:
    _requirement_for_user(actor, document_id, requirement_id)
    try:
        controls = replace_requirement_controls(
            actor.tenant_id, document_id, requirement_id,
            descriptions=body.descriptions, user_id=actor.id,
        )
    except EvaluationError as exc:
        raise _translate(exc) from exc
    add_audit(actor.tenant_id, actor.id, "requirement_controls_updated", "requirement", requirement_id,
              {"document_id": document_id, "controls": [c["description"] for c in controls]})
    return controls


@router.put("/controls/{control_id}/assessment")
def assess_control(
    control_id: uuid.UUID,
    body: ControlAssessmentRequest,
    actor: AuthenticatedUser = Depends(require("controls:manage")),
) -> dict[str, Any]:
    try:
        payload = upsert_control_assessment(
            actor.tenant_id, control_id=str(control_id), asset_id=str(body.asset_id),
            status=body.status, note=body.note, user_id=actor.id,
        )
    except EvaluationError as exc:
        raise _translate(exc) from exc
    add_audit(actor.tenant_id, actor.id, "control_assessed", "requirement", payload["requirement_id"],
              {"document_id": payload["document_id"], "control_id": str(control_id),
               "asset_id": str(body.asset_id), "status": body.status})
    return payload


@router.put("/controls/{control_id}/evidence-assessment")
def assess_evidence(
    control_id: uuid.UUID,
    body: EvidenceAssessmentRequest,
    actor: AuthenticatedUser = Depends(require("evidence:review")),
) -> dict[str, Any]:
    try:
        payload = upsert_evidence_assessment(
            actor.tenant_id,
            control_id=str(control_id),
            asset_id=str(body.asset_id),
            quality_level=body.quality_level,
            asset_scope=body.asset_scope,
            control_scope=body.control_scope,
            is_current=body.is_current,
            period_coverage=body.period_coverage,
            traceable=body.traceable,
            attributable=body.attributable,
            review_note=body.review_note,
            evidence_ids=[str(e) for e in body.evidence_ids],
            user_id=actor.id,
        )
    except EvaluationError as exc:
        raise _translate(exc) from exc
    add_audit(actor.tenant_id, actor.id, "evidence_assessed", "requirement", payload["requirement_id"],
              {"document_id": payload["document_id"], "control_id": str(control_id),
               "asset_id": str(body.asset_id), "quality_level": body.quality_level,
               "quality_value": payload["quality_value"]})
    return payload


@router.post("/documents/{document_id}/requirements/{requirement_id}/rules/approve", status_code=201)
def approve_requirement_rule(
    document_id: str,
    requirement_id: str,
    actor: AuthenticatedUser = Depends(require("rules:manage")),
) -> dict[str, Any]:
    _requirement_for_user(actor, document_id, requirement_id)
    try:
        return approve_rule(actor.tenant_id, document_id, requirement_id, user_id=actor.id)
    except EvaluationError as exc:
        raise _translate(exc) from exc


@router.get("/documents/{document_id}/requirements/{requirement_id}/rules")
def requirement_rules(
    document_id: str,
    requirement_id: str,
    actor: AuthenticatedUser = Depends(require("requirements:read")),
) -> list[dict[str, Any]]:
    _requirement_for_user(actor, document_id, requirement_id)
    return list_rules(actor.tenant_id, document_id, requirement_id)


@router.get("/documents/{document_id}/requirements/{requirement_id}/management/history")
def management_history(
    document_id: str,
    requirement_id: str,
    actor: AuthenticatedUser = Depends(require("requirements:read")),
) -> list[dict[str, Any]]:
    _requirement_for_user(actor, document_id, requirement_id)
    return requirement_management_history(actor.tenant_id, document_id, requirement_id)


@router.post("/documents/{document_id}/evaluations", status_code=201)
def evaluate_document(
    document_id: str,
    body: RunEvaluationRequest | None = None,
    actor: AuthenticatedUser = Depends(require("evaluations:run")),
) -> dict[str, Any]:
    _base_document_for_user(actor, document_id)
    add_audit(actor.tenant_id, actor.id, "evaluation_started", "document", document_id,
              {"requirement_ids": (body.requirement_ids if body else None), "rule_engine_version": RULE_ENGINE_VERSION})
    try:
        return run_evaluation(
            actor.tenant_id, document_id, started_by=actor.id,
            requirement_ids=(body.requirement_ids if body else None),
        )
    except EvaluationError as exc:
        raise _translate(exc) from exc


@router.get("/documents/{document_id}/evaluations")
def document_evaluations(
    document_id: str,
    actor: AuthenticatedUser = Depends(require("evaluations:read")),
) -> list[dict[str, Any]]:
    _base_document_for_user(actor, document_id)
    return list_runs(actor.tenant_id, document_id)


@router.get("/evaluations/{run_id}")
def evaluation_detail(
    run_id: uuid.UUID,
    actor: AuthenticatedUser = Depends(require("evaluations:read")),
) -> dict[str, Any]:
    try:
        return get_run(actor.tenant_id, str(run_id))
    except NotFoundError as exc:
        raise _translate(exc) from exc
