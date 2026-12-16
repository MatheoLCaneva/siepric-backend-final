from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from .api_deps import current_user
from .prioritization.model_service import predictor_status
from .prioritization.service import (
    GapNotFound,
    PrioritizationError,
    gap_filters,
    get_gap,
    list_gaps,
    override_priority,
)
from .security import AuthenticatedUser

router = APIRouter(prefix="/api", tags=["brechas"])

Priority = Literal["low", "medium", "high", "critical"]


def _gap_reader(user: AuthenticatedUser = Depends(current_user)) -> AuthenticatedUser:
    if not (user.can("gaps:read") or user.can("gaps:read-assigned")):
        raise HTTPException(status_code=403, detail="Tu rol no permite consultar brechas")
    return user


class PriorityOverrideRequest(BaseModel):
    final_priority: Priority
    override_reason: str = Field(default="", max_length=3000)


@router.get("/gaps")
def gaps(
    status: str | None = Query(default=None, pattern="^(open|in_treatment|resolved)$"),
    priority: Priority | None = None,
    gap_type: str | None = Query(default=None, pattern="^B[1-9]$"),
    document_id: uuid.UUID | None = None,
    asset_id: uuid.UUID | None = None,
    owner_area: str | None = Query(default=None, max_length=120),
    assignee_id: int | None = None,
    q: str | None = Query(default=None, max_length=200),
    include_resolved: bool = False,
    actor: AuthenticatedUser = Depends(_gap_reader),
) -> list[dict[str, Any]]:
    return list_gaps(
        actor.tenant_id,
        user_id=actor.id,
        role=actor.role,
        status=status,
        priority=priority,
        gap_type=gap_type,
        document_id=str(document_id) if document_id else None,
        asset_id=str(asset_id) if asset_id else None,
        owner_area=owner_area,
        assignee_id=assignee_id,
        query=q,
        include_resolved=include_resolved,
    )


@router.get("/gaps/filters")
def gaps_filter_options(actor: AuthenticatedUser = Depends(_gap_reader)) -> dict[str, Any]:
    return gap_filters(actor.tenant_id)


@router.get("/gaps/model")
def prioritization_model(actor: AuthenticatedUser = Depends(_gap_reader)) -> dict[str, Any]:
    return predictor_status()


@router.get("/gaps/{gap_id}")
def gap_detail(gap_id: uuid.UUID, actor: AuthenticatedUser = Depends(_gap_reader)) -> dict[str, Any]:
    try:
        return get_gap(actor.tenant_id, str(gap_id), user_id=actor.id, role=actor.role)
    except GapNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/gaps/{gap_id}/priority")
def review_priority(
    gap_id: uuid.UUID,
    body: PriorityOverrideRequest,
    actor: AuthenticatedUser = Depends(current_user),
) -> dict[str, Any]:
    if not actor.can("gaps:review"):
        raise HTTPException(status_code=403, detail="Tu rol no permite revisar prioridades")
    try:
        return override_priority(
            actor.tenant_id, str(gap_id),
            final_priority=body.final_priority,
            override_reason=body.override_reason,
            reviewed_by=actor.id,
        )
    except GapNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PrioritizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
