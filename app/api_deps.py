"""
Dependencias de autenticación/autorización compartidas por main.py y los
routers del bloque evaluación/brechas/remediación.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request

from .compliance_repository import (
    document_is_accessible,
    enrich_document,
    requirement_is_accessible,
)
from .config import get_auth_settings
from .database import get_document, get_platform_admin_by_token, get_user_by_token
from .security import AuthenticatedUser, PlatformAdmin

Principal = AuthenticatedUser | PlatformAdmin
AUTH_SETTINGS = get_auth_settings()


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    return authorization[7:].strip() or None


def _request_session_token(request: Request, authorization: str | None) -> str:
    if AUTH_SETTINGS.sso_enabled:
        cookie_token = request.cookies.get(
            AUTH_SETTINGS.session_cookie_name, ""
        ).strip()
        if cookie_token:
            return cookie_token
    if AUTH_SETTINGS.legacy_enabled:
        bearer = _bearer_token(authorization)
        if bearer:
            return bearer
    raise HTTPException(status_code=401, detail="Sesión requerida")


def current_principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> Principal:
    token = _request_session_token(request, authorization)
    principal = get_platform_admin_by_token(token) or get_user_by_token(token)
    if principal is None:
        raise HTTPException(status_code=401, detail="Sesión inválida o vencida")
    return principal


def current_user(
    principal: Principal = Depends(current_principal),
) -> AuthenticatedUser:
    if not isinstance(principal, AuthenticatedUser):
        raise HTTPException(
            status_code=403,
            detail="Esta sesión pertenece a la administración de plataforma",
        )
    return principal


def current_platform_admin(
    principal: Principal = Depends(current_principal),
) -> PlatformAdmin:
    if not isinstance(principal, PlatformAdmin):
        raise HTTPException(
            status_code=403,
            detail="Se requiere una sesión de administración de plataforma",
        )
    return principal


def require(permission: str):
    def dependency(
        user: AuthenticatedUser = Depends(current_user),
    ) -> AuthenticatedUser:
        if not user.can(permission):
            raise HTTPException(
                status_code=403, detail="Tu rol no permite realizar esta acción"
            )
        return user

    return dependency


def _base_document_for_user(
    user: AuthenticatedUser,
    document_id: str,
) -> dict[str, Any]:
    document = get_document(user.tenant_id, document_id)
    if document is None or not document_is_accessible(
        user.tenant_id,
        document_id,
        user_id=user.id,
        role=user.role,
    ):
        # Para no filtrar identificadores de otros tenants o documentos no asignados,
        # ambos casos se exponen como recurso inexistente.
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    return document


def _document_payload_for_user(
    user: AuthenticatedUser,
    document_id: str,
) -> dict[str, Any]:
    document = _base_document_for_user(user, document_id)
    payload = enrich_document(
        document,
        tenant_id=user.tenant_id,
        user_id=user.id,
        role=user.role,
    )
    payload.pop("stored_filename", None)
    return payload


def _requirement_for_user(
    user: AuthenticatedUser,
    document_id: str,
    requirement_id: str,
) -> None:
    if not requirement_is_accessible(
        user.tenant_id,
        document_id,
        requirement_id,
        user_id=user.id,
        role=user.role,
    ):
        raise HTTPException(status_code=404, detail="Requisito no encontrado")


