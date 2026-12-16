from __future__ import annotations

import hmac
import hashlib
import logging
import secrets
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, EmailStr, Field
from starlette.concurrency import run_in_threadpool

from siepric_nlp import __version__ as NLP_PIPELINE_VERSION

from .cognito_auth import (
    OAUTH_TRANSACTION_TTL_SECONDS,
    CognitoAuthenticationError,
    CognitoOAuthClient,
    OAuthTransactionCodec,
    RefreshTokenCodec,
    new_oauth_transaction,
)
from .cognito_directory import (
    CognitoDirectoryError,
    CognitoUserAlreadyExists,
    CognitoUserDirectory,
    CognitoUserNotFound,
)
from .config import SESSION_HOURS, UPLOAD_CONNECT_SRC, get_auth_master_key, get_auth_settings
from .asset_risk import AssetCsvError, CSV_TEMPLATE, parse_asset_csv
from .compliance_repository import (
    InvalidAssetError,
    InvalidAssigneeError,
    create_evidence,
    filter_document_metadata,
    get_evidence,
    list_assets,
    requirements_for_asset,
    list_document_evidence_files,
    list_operative_users,
    reorder_requirements,
    replace_requirement_assets,
    replace_requirement_assignments,
    requirement_exists as normalized_requirement_exists,
    review_evidence,
    update_assignment_response,
    update_requirement_content,
    upsert_assets,
)
from .database import (
    REQUIREMENT_STATUSES,
    DuplicateOrganizationError,
    DuplicateUsernameError,
    LastTenantAdminError,
    DeletedAccountError,
    delete_user_account,
    membership_provider_usernames,
    PlatformIdentityConflictError,
    add_audit,
    add_platform_audit,
    authenticate_user,
    create_federated_session,
    create_invited_user,
    create_platform_invited_admin,
    create_platform_organization,
    create_platform_session,
    create_session,
    create_user,
    create_processing_job,
    database_health,
    delete_document,
    document_has_evaluations,
    mark_enqueue_failed,
    set_processing_job_message_id,
    delete_session,
    get_document,
    get_pending_invitation,
    get_platform_organization,
    get_processing_job,
    get_user_by_token,
    init_db,
    insert_document,
    list_documents,
    list_platform_organizations,
    list_users,
    resolve_federated_identity,
    resolve_platform_admin,
    revoke_session_with_metadata,
    session_csrf_is_valid,
    update_platform_organization,
    update_requirement_management,
    update_document_period,
    mark_requirement_in_review,
    update_user,
)
from .api_deps import (
    AUTH_SETTINGS,
    Principal,
    _base_document_for_user,
    _document_payload_for_user,
    _request_session_token,
    _requirement_for_user,
    current_platform_admin,
    current_principal,
    require,
)
from .api_evaluation import router as evaluation_router
from .api_gaps import router as gaps_router
from .api_remediation import router as remediation_router
from .api_governance import router as governance_router
from .direct_uploads import resolve_upload, router as uploads_router
from .frontend_service import frontend_response
from .evaluation.engine import RULE_ENGINE_VERSION
from .evidence_validation import (
    MAX_EVIDENCE_BYTES,
    EvidenceValidationError,
    validate_evidence_file,
)
from .prioritization.model_service import predictor_status
from .queue_service import send_processing_job
from .security import AuthenticatedUser, PlatformAdmin, new_session_token
from .storage_service import (
    delete_evidence_object,
    delete_document_object,
    iter_streaming_body,
    open_evidence,
    open_document,
    put_evidence,
    put_document,
)

MAX_UPLOAD_BYTES = 80 * 1024 * 1024
Role = Literal["auditor", "operative"]
logger = logging.getLogger("siepric.api")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    display_name: str = Field(min_length=2, max_length=120)
    role: Role
    password: str = Field(min_length=8, max_length=200)


class UserInviteRequest(BaseModel):
    email: EmailStr
    display_name: str = Field(min_length=2, max_length=120)
    role: Role


class UserUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=2, max_length=120)
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=200)


class RequirementManagementRequest(BaseModel):
    status: Literal[
        "pendiente", "en_revision", "gestionado", "requiere_accion", "no_aplica"
    ]
    note: str = Field(default="", max_length=3000)


class RequirementEditRequest(BaseModel):
    reference: str = Field(default="", max_length=200)
    section: str = Field(default="", max_length=500)
    text: str = Field(min_length=1, max_length=20_000)
    expected_controls: list[Annotated[str, Field(min_length=1, max_length=1000)]] = (
        Field(default_factory=list, max_length=100)
    )
    required_evidence: list[Annotated[str, Field(min_length=1, max_length=1000)]] = (
        Field(default_factory=list, max_length=100)
    )


class RequirementOrderRequest(BaseModel):
    requirement_ids: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(
        min_length=1, max_length=5000
    )


class RequirementAssignmentsRequest(BaseModel):
    user_ids: list[int] = Field(default_factory=list, max_length=100)
    instructions: str = Field(default="", max_length=3000)
    due_date: date | None = None


class AssignmentResponseRequest(BaseModel):
    response: str = Field(default="", max_length=5000)


class EvidenceReviewRequest(BaseModel):
    status: Literal["accepted", "observed", "rejected"]
    review_note: str = Field(default="", max_length=3000)


class RequirementAssetsRequest(BaseModel):
    asset_ids: list[uuid.UUID] = Field(default_factory=list, max_length=1000)
    reason: str = Field(default="", max_length=2000)


class PlatformOrganizationCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=140)
    slug: str = Field(
        min_length=2,
        max_length=80,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )
    admin_email: EmailStr
    admin_display_name: str = Field(min_length=2, max_length=120)


class PlatformOrganizationUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=140)
    is_active: bool | None = None


class PlatformAdminInviteRequest(BaseModel):
    email: EmailStr
    display_name: str = Field(min_length=2, max_length=120)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    auth_settings = get_auth_settings()
    app.state.auth_settings = auth_settings
    if auth_settings.sso_enabled:
        master_key = get_auth_master_key()
        app.state.cognito = CognitoOAuthClient(auth_settings)
        app.state.cognito_directory = CognitoUserDirectory(auth_settings)
        app.state.oauth_transactions = OAuthTransactionCodec(master_key)
        app.state.refresh_tokens = RefreshTokenCodec(master_key)
    yield


app = FastAPI(
    title="SIEPRIC-F API",
    version="4.0.0",
    description="API multitenant de SIEPRIC-F sobre PostgreSQL y servicios de AWS.",
    lifespan=lifespan,
    docs_url="/docs" if AUTH_SETTINGS.mode == "legacy" else None,
    redoc_url=None,
    openapi_url="/openapi.json" if AUTH_SETTINGS.mode == "legacy" else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# Bloque final: evaluación determinista -> brecha -> priorización -> remediación.
app.include_router(evaluation_router)
app.include_router(gaps_router)
app.include_router(remediation_router)
app.include_router(governance_router)
app.include_router(uploads_router)


@app.middleware("http")
async def protect_cookie_sessions(request: Request, call_next):
    session_token = request.cookies.get(AUTH_SETTINGS.session_cookie_name, "")
    if (
        session_token
        and request.method in UNSAFE_METHODS
        and request.url.path.startswith("/api/")
    ):
        csrf_token = request.headers.get("X-CSRF-Token", "")
        valid = await run_in_threadpool(
            session_csrf_is_valid,
            session_token,
            csrf_token,
        )
        if not valid:
            return JSONResponse(
                status_code=403,
                content={"detail": "Validación CSRF rechazada"},
                headers={"Cache-Control": "no-store"},
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), geolocation=(), microphone=(), payment=(), usb=()",
    )
    if AUTH_SETTINGS.cookie_secure:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )
    if response.headers.get("content-type", "").startswith("text/html"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'self'; object-src 'none'; "
            "frame-ancestors 'none'; form-action 'self'; "
            "script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; font-src 'self' data:; "
            f"connect-src 'self' {UPLOAD_CONNECT_SRC}".rstrip(),
        )
    if (
        request.url.path.startswith("/api/auth/")
        or request.url.path == "/auth/callback"
    ):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    return response


def user_payload(user: AuthenticatedUser) -> dict[str, Any]:
    return {
        "account_type": "tenant",
        "id": user.id,
        "username": user.username,
        "display_name": user.display_name,
        "tenant_id": user.tenant_id,
        "tenant_name": user.tenant_name,
        "tenant_slug": user.tenant_slug,
        "role": user.role,
        "is_active": user.is_active,
        "permissions": user.permissions,
    }


def platform_admin_payload(admin: PlatformAdmin) -> dict[str, Any]:
    return {
        "account_type": "platform",
        "id": admin.id,
        "username": admin.email,
        "email": admin.email,
        "display_name": admin.display_name,
        "role": "platform_admin",
        "is_active": admin.is_active,
        "permissions": admin.permissions,
    }


def _set_session_cookies(
    response: RedirectResponse, session_token: str, csrf_token: str
) -> None:
    common = {
        "secure": AUTH_SETTINGS.cookie_secure,
        "samesite": "lax",
        "path": "/",
    }
    response.set_cookie(
        AUTH_SETTINGS.session_cookie_name,
        session_token,
        httponly=True,
        max_age=SESSION_HOURS * 3600,
        **common,
    )
    response.set_cookie(
        AUTH_SETTINGS.csrf_cookie_name,
        csrf_token,
        httponly=False,
        max_age=SESSION_HOURS * 3600,
        **common,
    )


def _clear_auth_cookies(response) -> None:
    for name, httponly in (
        (AUTH_SETTINGS.session_cookie_name, True),
        (AUTH_SETTINGS.csrf_cookie_name, False),
        (AUTH_SETTINGS.oauth_cookie_name, True),
    ):
        response.delete_cookie(
            name,
            path="/",
            secure=AUTH_SETTINGS.cookie_secure,
            httponly=httponly,
            samesite="lax",
        )


def _callback_failure(code: str) -> RedirectResponse:
    response = RedirectResponse(
        url=f"{AUTH_SETTINGS.public_base_url}/?auth_error={code}",
        status_code=303,
    )
    _clear_auth_cookies(response)
    return response


@app.get("/api/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/health/ready")
def health_ready(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "pipeline_version": NLP_PIPELINE_VERSION,
        "rule_engine_version": RULE_ENGINE_VERSION,
        "database": database_health(),
        "prioritization_model": predictor_status(),
    }


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    return health_ready(request)


@app.post("/api/auth/login")
def login(body: LoginRequest) -> dict[str, Any]:
    if not AUTH_SETTINGS.legacy_enabled:
        raise HTTPException(status_code=404, detail="El login local está deshabilitado")
    user = authenticate_user(body.username, body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Usuario o contraseña incorrectos")
    token = new_session_token()
    expires_at = create_session(int(user["id"]), user["tenant_id"], token)
    add_audit(user["tenant_id"], int(user["id"]), "login", "session", None)
    auth_user = get_user_by_token(token)
    assert auth_user is not None
    return {"token": token, "expires_at": expires_at, "user": user_payload(auth_user)}


@app.get("/api/auth/config")
def auth_config() -> dict[str, Any]:
    return {
        "sso_enabled": AUTH_SETTINGS.sso_enabled,
        "platform_portal_enabled": AUTH_SETTINGS.sso_enabled,
        "provider": "Amazon Cognito" if AUTH_SETTINGS.sso_enabled else "local",
    }


@app.get("/api/auth/sso/login", include_in_schema=False)
def sso_login(
    request: Request,
    return_to: str = "/",
    portal: Literal["tenant", "platform"] = "tenant",
) -> RedirectResponse:
    if not AUTH_SETTINGS.sso_enabled:
        raise HTTPException(status_code=404, detail="SSO no está habilitado")

    transaction, challenge = new_oauth_transaction(return_to, portal)
    encoded = request.app.state.oauth_transactions.encode(transaction)
    destination = request.app.state.cognito.authorization_url(transaction, challenge)
    response = RedirectResponse(destination, status_code=302)
    response.set_cookie(
        AUTH_SETTINGS.oauth_cookie_name,
        encoded,
        max_age=OAUTH_TRANSACTION_TTL_SECONDS,
        secure=AUTH_SETTINGS.cookie_secure,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return response


@app.get("/auth/callback", include_in_schema=False)
def cognito_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    if not AUTH_SETTINGS.sso_enabled:
        raise HTTPException(status_code=404, detail="SSO no está habilitado")
    if error or not code or not state:
        logger.warning("Callback Cognito sin código/state (error=%s)", error or "ninguno")
        return _callback_failure("cognito_rechazo")

    encoded = request.cookies.get(AUTH_SETTINGS.oauth_cookie_name, "")
    if not encoded:
        logger.warning("Callback Cognito sin cookie de transacción OAuth")
        return _callback_failure("oauth_vencido")

    try:
        transaction = request.app.state.oauth_transactions.decode(encoded)
        if not hmac.compare_digest(transaction.state, state):
            raise CognitoAuthenticationError("State OAuth inválido")
        tokens = request.app.state.cognito.exchange_code(
            code, transaction.code_verifier
        )
        identity = request.app.state.cognito.validate_tokens(tokens, transaction.nonce)
        session_token = new_session_token()
        csrf_token = secrets.token_urlsafe(32)
        encrypted_refresh = request.app.state.refresh_tokens.encrypt(
            tokens.refresh_token
        )
        if transaction.portal == "platform":
            if (
                AUTH_SETTINGS.platform_admin_group not in identity.groups
                or not identity.email
            ):
                return _callback_failure("platform_forbidden")
            try:
                admin = resolve_platform_admin(
                    identity.issuer,
                    identity.subject,
                    email=identity.email,
                    display_name=identity.display_name,
                )
            except PlatformIdentityConflictError:
                logger.warning("Conflicto al resolver una identidad de plataforma")
                return _callback_failure("platform_forbidden")
            if admin is None:
                return _callback_failure("platform_forbidden")
            create_platform_session(
                platform_admin_id=admin.id,
                token=session_token,
                csrf_token=csrf_token,
                issuer=identity.issuer,
                subject=identity.subject,
                refresh_token_ciphertext=encrypted_refresh,
            )
            add_platform_audit(
                admin.id,
                "platform_sso_login",
                "platform_session",
                None,
                {"provider": identity.provider},
            )
        else:
            user = resolve_federated_identity(
                identity.issuer,
                identity.subject,
                email=identity.email,
                provider=identity.provider,
            )
            if user is None:
                logger.warning(
                    "Identidad Cognito sin membresía activa (sub=%s…)", identity.subject[:8]
                )
                return _callback_failure("sin_membresia")
            create_federated_session(
                user_id=user.id,
                tenant_id=user.tenant_id,
                token=session_token,
                csrf_token=csrf_token,
                issuer=identity.issuer,
                subject=identity.subject,
                refresh_token_ciphertext=encrypted_refresh,
            )
            add_audit(
                user.tenant_id,
                user.id,
                "sso_login",
                "session",
                None,
                {"provider": identity.provider},
            )
    except CognitoAuthenticationError as exc:
        # Diagnóstico sin datos sensibles: ni tokens ni código de autorización.
        logger.warning(
            "Callback Cognito rechazado (%s): %s",
            type(exc.__cause__).__name__ if exc.__cause__ else "sin causa",
            exc,
        )
        return _callback_failure("token_invalido")

    response = RedirectResponse(
        url=f"{AUTH_SETTINGS.public_base_url}{transaction.return_to}",
        status_code=303,
    )
    response.delete_cookie(
        AUTH_SETTINGS.oauth_cookie_name,
        path="/",
        secure=AUTH_SETTINGS.cookie_secure,
        httponly=True,
        samesite="lax",
    )
    _set_session_cookies(response, session_token, csrf_token)
    return response


@app.get("/api/auth/me")
def me(principal: Principal = Depends(current_principal)) -> dict[str, Any]:
    if isinstance(principal, PlatformAdmin):
        return platform_admin_payload(principal)
    return user_payload(principal)


@app.post("/api/auth/logout")
def logout(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    principal: Principal = Depends(current_principal),
) -> JSONResponse:
    token = _request_session_token(request, authorization)
    metadata = revoke_session_with_metadata(token)
    cognito_revoked = None
    logout_url = None

    if metadata and metadata.get("auth_method") == "cognito":
        logout_url = request.app.state.cognito.managed_logout_url()
        try:
            refresh_token = request.app.state.refresh_tokens.decrypt(
                metadata["refresh_token_ciphertext"]
            )
            cognito_revoked = request.app.state.cognito.revoke_refresh_token(
                refresh_token
            )
        except CognitoAuthenticationError:
            cognito_revoked = False

    if not metadata or metadata.get("auth_method") != "cognito" or cognito_revoked:
        delete_session(token)

    if isinstance(principal, PlatformAdmin):
        add_platform_audit(
            principal.id,
            "platform_logout",
            "platform_session",
            None,
            {"cognito_revoked": cognito_revoked},
        )
    else:
        add_audit(
            principal.tenant_id,
            principal.id,
            "logout",
            "session",
            None,
            {"cognito_revoked": cognito_revoked},
        )
    response = JSONResponse({"logout_url": logout_url})
    _clear_auth_cookies(response)
    return response


@app.get("/api/platform/organizations")
def platform_organizations(
    actor: PlatformAdmin = Depends(current_platform_admin),
) -> list[dict[str, Any]]:
    return list_platform_organizations()


@app.post("/api/platform/organizations", status_code=201)
def add_platform_organization(
    body: PlatformOrganizationCreateRequest,
    request: Request,
    actor: PlatformAdmin = Depends(current_platform_admin),
) -> dict[str, Any]:
    directory: CognitoUserDirectory = request.app.state.cognito_directory
    try:
        identity = directory.invite(
            email=str(body.admin_email),
            display_name=body.admin_display_name,
        )
    except CognitoUserAlreadyExists as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                "El email del administrador ya existe en Cognito. "
                "No se creó la organización."
            ),
        ) from exc
    except CognitoDirectoryError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cognito no pudo enviar la invitación.",
        ) from exc

    try:
        return create_platform_organization(
            name=body.name,
            slug=body.slug,
            admin_email=identity.email,
            admin_display_name=body.admin_display_name,
            issuer=AUTH_SETTINGS.issuer,
            subject=identity.subject,
            provider_username=identity.provider_username,
            platform_admin_id=actor.id,
        )
    except DuplicateOrganizationError as exc:
        if not directory.delete(identity.provider_username):
            logger.error("No se pudo compensar el alta Cognito de una organización")
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception:
        if not directory.delete(identity.provider_username):
            logger.exception(
                "No se pudo compensar el alta Cognito luego de fallar la organización"
            )
        raise


@app.patch("/api/platform/organizations/{tenant_id}")
def edit_platform_organization(
    tenant_id: uuid.UUID,
    body: PlatformOrganizationUpdateRequest,
    actor: PlatformAdmin = Depends(current_platform_admin),
) -> dict[str, Any]:
    updated = update_platform_organization(
        str(tenant_id),
        name=body.name,
        is_active=body.is_active,
        platform_admin_id=actor.id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Organización no encontrada")
    return updated


@app.post(
    "/api/platform/organizations/{tenant_id}/admin-invitations",
    status_code=201,
)
def invite_platform_organization_admin(
    tenant_id: uuid.UUID,
    body: PlatformAdminInviteRequest,
    request: Request,
    actor: PlatformAdmin = Depends(current_platform_admin),
) -> dict[str, Any]:
    organization = get_platform_organization(str(tenant_id))
    if organization is None:
        raise HTTPException(status_code=404, detail="Organización no encontrada")
    if not organization["is_active"]:
        raise HTTPException(status_code=409, detail="La organización está desactivada")

    directory: CognitoUserDirectory = request.app.state.cognito_directory
    try:
        identity = directory.invite(
            email=str(body.email),
            display_name=body.display_name,
        )
    except CognitoUserAlreadyExists as exc:
        raise HTTPException(
            status_code=409,
            detail="El email ya existe en Cognito y no fue vinculado.",
        ) from exc
    except CognitoDirectoryError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cognito no pudo enviar la invitación.",
        ) from exc

    try:
        updated = create_platform_invited_admin(
            tenant_id=str(tenant_id),
            email=identity.email,
            display_name=body.display_name,
            issuer=AUTH_SETTINGS.issuer,
            subject=identity.subject,
            provider_username=identity.provider_username,
            platform_admin_id=actor.id,
        )
    except DuplicateUsernameError as exc:
        if not directory.delete(identity.provider_username):
            logger.error("No se pudo compensar el alta Cognito de un administrador")
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception:
        if not directory.delete(identity.provider_username):
            logger.exception(
                "No se pudo compensar el alta Cognito luego de fallar la invitación"
            )
        raise
    if updated is None:
        directory.delete(identity.provider_username)
        raise HTTPException(status_code=404, detail="Organización no encontrada")
    return updated


@app.post("/api/platform/organizations/{tenant_id}/admins/{user_id}/invitation/resend")
def resend_platform_admin_invitation(
    tenant_id: uuid.UUID,
    user_id: int,
    request: Request,
    actor: PlatformAdmin = Depends(current_platform_admin),
) -> dict[str, Any]:
    invitation = get_pending_invitation(
        str(tenant_id),
        user_id,
        AUTH_SETTINGS.issuer,
    )
    if invitation is None:
        raise HTTPException(status_code=404, detail="Invitación no encontrada")
    if not invitation["is_active"]:
        raise HTTPException(status_code=409, detail="El usuario está desactivado")
    if invitation["last_login_at"] is not None:
        raise HTTPException(
            status_code=409,
            detail="El administrador ya aceptó la invitación",
        )

    provider_username = (
        invitation["provider_username"] or invitation["email"] or invitation["username"]
    )
    directory: CognitoUserDirectory = request.app.state.cognito_directory
    try:
        directory.resend(str(provider_username))
    except CognitoUserNotFound as exc:
        raise HTTPException(
            status_code=409,
            detail="La identidad ya no existe en Cognito",
        ) from exc
    except CognitoDirectoryError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cognito no pudo reenviar la invitación.",
        ) from exc

    add_platform_audit(
        actor.id,
        "tenant_admin_invitation_resent",
        "user",
        str(user_id),
        {"tenant_id": str(tenant_id)},
    )
    return {"status": "resent", "user_id": user_id}


@app.get("/api/users")
def users(
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> list[dict[str, Any]]:
    return list_users(actor.tenant_id)


@app.post("/api/users", status_code=201)
def add_user(
    body: UserCreateRequest,
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> dict[str, Any]:
    if AUTH_SETTINGS.mode == "cognito":
        raise HTTPException(
            status_code=409,
            detail=(
                "El alta SSO se realiza mediante el proceso institucional de onboarding"
            ),
        )
    try:
        created = create_user(
            tenant_id=actor.tenant_id,
            username=body.username,
            display_name=body.display_name,
            role=body.role,
            password=body.password,
        )
    except DuplicateUsernameError as exc:
        raise HTTPException(
            status_code=409, detail="El nombre de usuario ya existe"
        ) from exc
    add_audit(
        actor.tenant_id,
        actor.id,
        "user_created",
        "user",
        str(created["id"]),
        {"role": created["role"]},
    )
    return created


@app.post("/api/users/invitations", status_code=201)
def invite_user(
    body: UserInviteRequest,
    request: Request,
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> dict[str, Any]:
    if not AUTH_SETTINGS.sso_enabled:
        raise HTTPException(
            status_code=409,
            detail="Las invitaciones requieren autenticación Cognito",
        )

    directory: CognitoUserDirectory = request.app.state.cognito_directory
    try:
        identity = directory.invite(
            email=str(body.email),
            display_name=body.display_name,
        )
    except CognitoUserAlreadyExists as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                "Ese email ya existe en Cognito. No se lo vinculó automáticamente "
                "a esta entidad."
            ),
        ) from exc
    except CognitoDirectoryError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cognito no pudo enviar la invitación. Intentá nuevamente.",
        ) from exc

    try:
        return create_invited_user(
            tenant_id=actor.tenant_id,
            email=identity.email,
            display_name=body.display_name,
            role=body.role,
            issuer=AUTH_SETTINGS.issuer,
            subject=identity.subject,
            provider_username=identity.provider_username,
            invited_by=actor.id,
        )
    except DuplicateUsernameError as exc:
        if not directory.delete(identity.provider_username):
            logger.error(
                "No se pudo compensar un alta Cognito luego de un conflicto local"
            )
        raise HTTPException(
            status_code=409,
            detail="Ese email o esa identidad ya están registrados",
        ) from exc
    except Exception:
        if not directory.delete(identity.provider_username):
            logger.exception(
                "No se pudo compensar un alta Cognito luego de fallar la base"
            )
        raise


@app.post("/api/users/{user_id}/invitation/resend")
def resend_invitation(
    user_id: int,
    request: Request,
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> dict[str, Any]:
    if not AUTH_SETTINGS.sso_enabled:
        raise HTTPException(
            status_code=409,
            detail="Las invitaciones requieren autenticación Cognito",
        )

    invitation = get_pending_invitation(
        actor.tenant_id,
        user_id,
        AUTH_SETTINGS.issuer,
    )
    if invitation is None:
        raise HTTPException(status_code=404, detail="Invitación no encontrada")
    if not invitation["is_active"]:
        raise HTTPException(
            status_code=409,
            detail="El usuario está desactivado",
        )
    if invitation["last_login_at"] is not None:
        raise HTTPException(
            status_code=409,
            detail="El usuario ya aceptó la invitación",
        )

    provider_username = (
        invitation["provider_username"] or invitation["email"] or invitation["username"]
    )
    directory: CognitoUserDirectory = request.app.state.cognito_directory
    try:
        directory.resend(str(provider_username))
    except CognitoUserNotFound as exc:
        raise HTTPException(
            status_code=409,
            detail="La identidad ya no existe en Cognito",
        ) from exc
    except CognitoDirectoryError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cognito no pudo reenviar la invitación. Intentá nuevamente.",
        ) from exc

    add_audit(
        actor.tenant_id,
        actor.id,
        "user_invitation_resent",
        "user",
        str(user_id),
    )
    return {"status": "resent", "user_id": user_id}


def _sync_provider_access(request: Request, tenant_id: str, user_id: int, *, active: bool) -> bool:
    """Replica en Cognito la habilitación o deshabilitación de una membresía.

    El acceso a la API ya quedó resuelto en la base (membresía y sesiones); un
    fallo del proveedor se registra y se informa, pero no revierte la operación.
    """
    directory: CognitoUserDirectory | None = getattr(request.app.state, "cognito_directory", None)
    if directory is None:
        return True
    synced = True
    for provider_username in membership_provider_usernames(tenant_id, user_id):
        try:
            if active:
                directory.restore_access(provider_username)
            else:
                directory.revoke_access(provider_username)
        except CognitoUserNotFound:
            continue
        except CognitoDirectoryError:
            synced = False
            logger.error("No se pudo sincronizar en Cognito el estado del usuario %s", user_id)
    return synced


@app.patch("/api/users/{user_id}")
def edit_user(
    user_id: int,
    body: UserUpdateRequest,
    request: Request,
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> dict[str, Any]:
    if AUTH_SETTINGS.mode == "cognito" and body.password is not None:
        raise HTTPException(
            status_code=409,
            detail="Las credenciales se administran en el proveedor de identidad",
        )
    if user_id == actor.id and body.is_active is False:
        raise HTTPException(
            status_code=400, detail="No podés desactivar tu propia cuenta"
        )
    try:
        updated = update_user(
            actor.tenant_id,
            user_id,
            display_name=body.display_name,
            role=body.role,
            is_active=body.is_active,
            password=body.password,
        )
    except (LastTenantAdminError, DeletedAccountError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    detail: dict[str, Any] = {"role": updated["role"], "is_active": updated["is_active"]}
    if body.is_active is not None:
        detail["provider_synced"] = _sync_provider_access(
            request, actor.tenant_id, user_id, active=body.is_active
        )
    add_audit(
        actor.tenant_id,
        actor.id,
        "user_updated",
        "user",
        str(user_id),
        detail,
    )
    return updated


@app.delete("/api/users/{user_id}")
def remove_user(
    user_id: int,
    request: Request,
    actor: AuthenticatedUser = Depends(require("users:manage")),
) -> dict[str, Any]:
    """Elimina la cuenta, o solo la desvincula si la persona opera en otras entidades."""
    if user_id == actor.id:
        raise HTTPException(status_code=400, detail="No podés eliminar tu propia cuenta")
    try:
        result = delete_user_account(actor.tenant_id, user_id)
    except LastTenantAdminError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")

    provider_synced = True
    directory: CognitoUserDirectory | None = getattr(request.app.state, "cognito_directory", None)
    if directory is not None:
        for provider_username in result["provider_usernames"]:
            try:
                directory.remove(provider_username)
            except CognitoDirectoryError:
                provider_synced = False
                logger.error("No se pudo dar de baja en Cognito la cuenta del usuario %s", user_id)

    action = "user_deleted" if result["mode"] == "account_deleted" else "user_membership_removed"
    add_audit(
        actor.tenant_id,
        actor.id,
        action,
        "user",
        str(user_id),
        {"mode": result["mode"], "provider_synced": provider_synced},
    )
    return {"user_id": user_id, "mode": result["mode"], "provider_synced": provider_synced}


@app.get("/api/documents")
def documents(
    user: AuthenticatedUser = Depends(require("documents:read")),
) -> list[dict[str, Any]]:
    return filter_document_metadata(
        user.tenant_id,
        user_id=user.id,
        role=user.role,
        documents=list_documents(user.tenant_id),
    )


@app.get("/api/documents/{document_id}")
def document_detail(
    document_id: str,
    user: AuthenticatedUser = Depends(require("documents:read")),
) -> dict[str, Any]:
    return _document_payload_for_user(user, document_id)


@app.get("/api/documents/{document_id}/pdf")
def document_pdf(
    document_id: str,
    user: AuthenticatedUser = Depends(require("documents:read")),
) -> StreamingResponse:
    document = _base_document_for_user(user, document_id)

    body = open_document(user.tenant_id, document["stored_filename"])
    if body is None:
        raise HTTPException(status_code=404, detail="PDF original no encontrado")

    filename = quote(document["filename"])
    return StreamingResponse(
        iter_streaming_body(body),
        media_type="application/pdf",
        headers={"Content-Disposition": f"inline; filename*=UTF-8''{filename}"},
    )


class PeriodUpdate(BaseModel):
    period_year: int = Field(ge=2000, le=2100)


@app.patch("/api/documents/{document_id}/period")
def set_document_period(
    document_id: str,
    payload: PeriodUpdate,
    actor: AuthenticatedUser = Depends(require("documents:process")),
) -> dict[str, Any]:
    document = get_document(actor.tenant_id, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    actualizado = update_document_period(
        actor.tenant_id, document_id, payload.period_year
    )
    add_audit(
        actor.tenant_id,
        actor.id,
        "document_period_updated",
        "document",
        document_id,
        {"anterior": document.get("period_year"), "nuevo": actualizado},
    )
    return {"id": document_id, "period_year": actualizado}


@app.post("/api/documents/process", status_code=202)
async def process_document(
    minimum_confidence: Annotated[float, Form()] = 0.65,
    period_year: Annotated[int | None, Form()] = None,
    file: Annotated[UploadFile | None, File(description="Archivo (o usar upload_id)")] = None,
    upload_id: Annotated[str | None, Form()] = None,
    filename: Annotated[str | None, Form()] = None,
    actor: AuthenticatedUser = Depends(require("documents:process")),
) -> dict[str, Any]:
    resolved, staged = resolve_upload(actor, "document", file, upload_id, filename)
    try:
        return await _process_document_impl(minimum_confidence=minimum_confidence, period_year=period_year, file=resolved, actor=actor)
    finally:
        if staged is not None:
            staged.cleanup()


async def _process_document_impl(
    file: Annotated[UploadFile, File(description="PDF regulatorio")],
    minimum_confidence: Annotated[float, Form()] = 0.65,
    period_year: Annotated[int | None, Form()] = None,
    actor: AuthenticatedUser = Depends(require("documents:process")),
) -> dict[str, Any]:
    if not 0.0 <= minimum_confidence <= 1.0:
        raise HTTPException(
            status_code=422, detail="minimum_confidence debe estar entre 0 y 1"
        )
    if period_year is not None and not 2000 <= period_year <= 2100:
        raise HTTPException(
            status_code=422, detail="El ejercicio debe estar entre 2000 y 2100"
        )

    original_name = Path(file.filename or "documento.pdf").name
    if Path(original_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Solo se aceptan archivos PDF")

    document_id = str(uuid.uuid4())
    stored_filename = f"{document_id}.pdf"
    total = 0

    with tempfile.NamedTemporaryFile(
        prefix="siepric-", suffix=".pdf", delete=False
    ) as temporary:
        temp_path = Path(temporary.name)

    try:
        try:
            with temp_path.open("wb") as target:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail="El PDF supera el máximo de 80 MB"
                        )
                    target.write(chunk)
        finally:
            await file.close()

        if total == 0:
            raise HTTPException(status_code=400, detail="El archivo está vacío")

        put_document(actor.tenant_id, stored_filename, temp_path, original_name)

        try:
            insert_document(
                tenant_id=actor.tenant_id,
                document_id=document_id,
                filename=original_name,
                stored_filename=stored_filename,
                minimum_confidence=minimum_confidence,
                created_by=actor.id,
                period_year=period_year,
            )
            job = create_processing_job(
                tenant_id=actor.tenant_id,
                document_id=document_id,
                minimum_confidence=minimum_confidence,
                created_by=actor.id,
            )
        except Exception:
            delete_document_object(actor.tenant_id, stored_filename)
            raise

        add_audit(
            actor.tenant_id,
            actor.id,
            "document_processing_started",
            "document",
            document_id,
            {"filename": original_name},
        )

        try:
            message_id = send_processing_job(
                job_id=job["id"],
                tenant_id=actor.tenant_id,
                document_id=document_id,
                stored_filename=stored_filename,
                original_filename=original_name,
                minimum_confidence=minimum_confidence,
                actor_id=actor.id,
            )
            # Conservar el MessageId para correlacionar con SQS/DLQ.
            set_processing_job_message_id(actor.tenant_id, job["id"], message_id)
        except Exception as exc:
            # No dejar documento 'processing' + job 'queued' sin mensaje.
            logger.exception("No se pudo encolar el procesamiento del documento %s", document_id)
            mark_enqueue_failed(
                actor.tenant_id, document_id, job["id"], f"{type(exc).__name__}: {exc}"
            )
            raise HTTPException(
                status_code=503,
                detail="No se pudo encolar el procesamiento, reintentá en unos segundos",
            ) from exc

        return job
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/api/processing-jobs/{job_id}")
def processing_job_status(
    job_id: str,
    user: AuthenticatedUser = Depends(require("documents:read")),
) -> dict[str, Any]:
    job = get_processing_job(user.tenant_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job de procesamiento no encontrado")
    return job


@app.patch("/api/documents/{document_id}/requirements/{requirement_id}/management")
def manage_requirement(
    document_id: str,
    requirement_id: str,
    body: RequirementManagementRequest,
    actor: AuthenticatedUser = Depends(require("requirements:manage")),
) -> dict[str, Any]:
    if body.status not in REQUIREMENT_STATUSES:
        raise HTTPException(status_code=422, detail="Estado de gestión inválido")
    if not normalized_requirement_exists(actor.tenant_id, document_id, requirement_id):
        raise HTTPException(status_code=404, detail="Requisito no encontrado")

    management = update_requirement_management(
        actor.tenant_id,
        document_id,
        requirement_id,
        status=body.status,
        note=body.note,
        user_id=actor.id,
    )
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_management_updated",
        "requirement",
        requirement_id,
        {"document_id": document_id, "status": body.status},
    )
    return management


@app.patch("/api/documents/{document_id}/requirements/{requirement_id}")
def edit_requirement_content(
    document_id: str,
    requirement_id: str,
    body: RequirementEditRequest,
    actor: AuthenticatedUser = Depends(require("requirements:edit")),
) -> dict[str, Any]:
    updated = update_requirement_content(
        actor.tenant_id,
        document_id,
        requirement_id,
        reference=body.reference,
        section=body.section,
        text=body.text,
        expected_controls=body.expected_controls,
        required_evidence=body.required_evidence,
        user_id=actor.id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Requisito no encontrado")
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_content_updated",
        "requirement",
        requirement_id,
        {"document_id": document_id},
    )
    return updated


@app.put("/api/documents/{document_id}/requirements/order")
def change_requirement_order(
    document_id: str,
    body: RequirementOrderRequest,
    actor: AuthenticatedUser = Depends(require("requirements:edit")),
) -> dict[str, Any]:
    try:
        ordered = reorder_requirements(
            actor.tenant_id,
            document_id,
            body.requirement_ids,
            user_id=actor.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirements_reordered",
        "document",
        document_id,
        {"total": len(ordered)},
    )
    return {"requirement_ids": ordered}


@app.get("/api/users/assignees")
def operative_assignees(
    actor: AuthenticatedUser = Depends(require("requirements:assign")),
) -> list[dict[str, Any]]:
    return list_operative_users(actor.tenant_id)


@app.put("/api/documents/{document_id}/requirements/{requirement_id}/assignments")
def assign_requirement(
    document_id: str,
    requirement_id: str,
    body: RequirementAssignmentsRequest,
    actor: AuthenticatedUser = Depends(require("requirements:assign")),
) -> list[dict[str, Any]]:
    try:
        assignments = replace_requirement_assignments(
            actor.tenant_id,
            document_id,
            requirement_id,
            user_ids=body.user_ids,
            instructions=body.instructions,
            due_date=body.due_date,
            assigned_by=actor.id,
        )
    except InvalidAssigneeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_assignments_updated",
        "requirement",
        requirement_id,
        {
            "document_id": document_id,
            "assigned_user_ids": body.user_ids,
            "due_date": body.due_date.isoformat() if body.due_date else None,
        },
    )
    return assignments


@app.patch("/api/documents/{document_id}/requirements/{requirement_id}/assignments/me")
def respond_to_requirement(
    document_id: str,
    requirement_id: str,
    body: AssignmentResponseRequest,
    actor: AuthenticatedUser = Depends(require("requirements:work")),
) -> dict[str, Any]:
    assignment = update_assignment_response(
        actor.tenant_id,
        document_id,
        requirement_id,
        user_id=actor.id,
        response=body.response,
    )
    if assignment is None:
        raise HTTPException(
            status_code=404,
            detail="No tenés este requisito asignado",
        )
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_response_updated",
        "requirement",
        requirement_id,
        {"document_id": document_id},
    )
    return assignment


@app.post(
    "/api/documents/{document_id}/requirements/{requirement_id}/evidence",
    status_code=201,
)
async def upload_requirement_evidence(
    document_id: str,
    requirement_id: str,
    description: Annotated[str, Form()] = "",
    file: Annotated[UploadFile | None, File(description="Archivo (o usar upload_id)")] = None,
    upload_id: Annotated[str | None, Form()] = None,
    filename: Annotated[str | None, Form()] = None,
    actor: AuthenticatedUser = Depends(require("evidence:upload")),
) -> dict[str, Any]:
    resolved, staged = resolve_upload(actor, "evidence", file, upload_id, filename)
    try:
        return await _upload_requirement_evidence_impl(document_id=document_id, requirement_id=requirement_id, description=description, file=resolved, actor=actor)
    finally:
        if staged is not None:
            staged.cleanup()


async def _upload_requirement_evidence_impl(
    document_id: str,
    requirement_id: str,
    file: Annotated[UploadFile, File(description="Archivo de evidencia")],
    description: Annotated[str, Form()] = "",
    actor: AuthenticatedUser = Depends(require("evidence:upload")),
) -> dict[str, Any]:
    _requirement_for_user(actor, document_id, requirement_id)
    if len(description) > 2000:
        raise HTTPException(
            status_code=422,
            detail="La descripción supera los 2000 caracteres",
        )

    suffix = Path(file.filename or "").suffix.lower()[:10]
    with tempfile.NamedTemporaryFile(
        prefix="siepric-evidence-", suffix=suffix, delete=False
    ) as temporary:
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
                        raise HTTPException(
                            status_code=413,
                            detail="La evidencia supera el máximo de 25 MB",
                        )
                    digest.update(chunk)
                    target.write(chunk)
        finally:
            await file.close()

        try:
            original_name, content_type = validate_evidence_file(
                temp_path, file.filename
            )
        except EvidenceValidationError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        stored_filename = f"{uuid.uuid4()}{Path(original_name).suffix.lower()}"
        checksum = digest.hexdigest()
        put_evidence(
            actor.tenant_id,
            stored_filename,
            temp_path,
            original_name,
            content_type,
            checksum,
        )
        uploaded = True
        evidence = create_evidence(
            actor.tenant_id,
            document_id,
            requirement_id,
            uploaded_by=actor.id,
            original_filename=original_name,
            stored_filename=stored_filename,
            content_type=content_type,
            size_bytes=total,
            sha256=checksum,
            description=description,
        )
        recorded = True
        # La evidencia cargada pasa la pelota al auditor: el requisito entra
        # en revisión salvo que ya esté cerrado.
        nuevo_estado = mark_requirement_in_review(
            actor.tenant_id,
            document_id,
            requirement_id,
            user_id=actor.id,
        )
        if nuevo_estado:
            evidence["requirement_status"] = nuevo_estado
        add_audit(
            actor.tenant_id,
            actor.id,
            "requirement_evidence_uploaded",
            "evidence",
            evidence["id"],
            {
                "document_id": document_id,
                "requirement_id": requirement_id,
                "filename": original_name,
                "size_bytes": total,
                "sha256": checksum,
            },
        )
        return evidence
    except Exception:
        if uploaded and not recorded and stored_filename:
            delete_evidence_object(actor.tenant_id, stored_filename)
        raise
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/api/evidence/{evidence_id}/download")
def download_evidence(
    evidence_id: uuid.UUID,
    actor: AuthenticatedUser = Depends(require("evidence:read")),
) -> StreamingResponse:
    evidence = get_evidence(actor.tenant_id, str(evidence_id))
    if evidence is None:
        raise HTTPException(status_code=404, detail="Evidencia no encontrada")
    _requirement_for_user(
        actor,
        evidence["document_id"],
        evidence["requirement_id"],
    )
    body = open_evidence(actor.tenant_id, evidence["stored_filename"])
    if body is None:
        raise HTTPException(
            status_code=404, detail="Archivo de evidencia no encontrado"
        )
    filename = quote(evidence["original_filename"])
    return StreamingResponse(
        iter_streaming_body(body),
        media_type=evidence["content_type"],
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.patch("/api/evidence/{evidence_id}/review")
def evaluate_evidence(
    evidence_id: uuid.UUID,
    body: EvidenceReviewRequest,
    actor: AuthenticatedUser = Depends(require("evidence:review")),
) -> dict[str, Any]:
    evidence = review_evidence(
        actor.tenant_id,
        str(evidence_id),
        status=body.status,
        review_note=body.review_note,
        reviewed_by=actor.id,
    )
    if evidence is None:
        raise HTTPException(status_code=404, detail="Evidencia no encontrada")
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_evidence_reviewed",
        "evidence",
        str(evidence_id),
        {
            "document_id": evidence["document_id"],
            "requirement_id": evidence["requirement_id"],
            "status": body.status,
        },
    )
    return evidence


@app.get("/api/assets")
def tenant_assets(
    actor: AuthenticatedUser = Depends(require("assets:read")),
) -> list[dict[str, Any]]:
    return list_assets(actor.tenant_id)


@app.get("/api/assets/{asset_id}/requirements")
def asset_requirements(
    asset_id: str,
    actor: AuthenticatedUser = Depends(require("assets:read")),
) -> list[dict[str, Any]]:
    """Requisitos que alcanzan a un activo, con su estado de gestión."""
    return requirements_for_asset(actor.tenant_id, asset_id)


@app.get("/api/assets/template.csv")
def asset_csv_template(
    actor: AuthenticatedUser = Depends(require("assets:read")),
) -> Response:
    return Response(
        content=CSV_TEMPLATE,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": "attachment; filename=siepric-activos.csv",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/assets/import", status_code=201)
async def import_tenant_assets(

    file: Annotated[UploadFile | None, File(description="Archivo (o usar upload_id)")] = None,
    upload_id: Annotated[str | None, Form()] = None,
    filename: Annotated[str | None, Form()] = None,
    actor: AuthenticatedUser = Depends(require("assets:manage")),
) -> dict[str, Any]:
    resolved, staged = resolve_upload(actor, "assets_csv", file, upload_id, filename)
    try:
        return await _import_tenant_assets_impl(file=resolved, actor=actor)
    finally:
        if staged is not None:
            staged.cleanup()


async def _import_tenant_assets_impl(
    file: Annotated[UploadFile, File(description="Inventario de activos en CSV")],
    actor: AuthenticatedUser = Depends(require("assets:manage")),
) -> dict[str, Any]:
    filename = Path(file.filename or "activos.csv").name
    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail="El inventario debe ser un CSV")
    try:
        content = await file.read(5 * 1024 * 1024 + 1)
    finally:
        await file.close()
    try:
        parsed = parse_asset_csv(content)
    except AssetCsvError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "El inventario no superó la validación",
                "errors": exc.errors,
            },
        ) from exc
    summary = upsert_assets(actor.tenant_id, parsed, imported_by=actor.id)
    add_audit(
        actor.tenant_id,
        actor.id,
        "assets_csv_imported",
        "asset_inventory",
        None,
        {"filename": filename, **summary},
    )
    return summary


@app.put("/api/documents/{document_id}/requirements/{requirement_id}/assets")
def associate_requirement_assets(
    document_id: str,
    requirement_id: str,
    body: RequirementAssetsRequest,
    actor: AuthenticatedUser = Depends(require("assets:associate")),
) -> list[dict[str, Any]]:
    asset_ids = [str(asset_id) for asset_id in body.asset_ids]
    try:
        assets = replace_requirement_assets(
            actor.tenant_id,
            document_id,
            requirement_id,
            asset_ids=asset_ids,
            reason=body.reason,
            linked_by=actor.id,
        )
    except InvalidAssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    add_audit(
        actor.tenant_id,
        actor.id,
        "requirement_assets_updated",
        "requirement",
        requirement_id,
        {
            "document_id": document_id,
            "asset_ids": asset_ids,
        },
    )
    return assets


@app.delete("/api/documents/{document_id}", status_code=204)
def remove_document(
    document_id: str,
    actor: AuthenticatedUser = Depends(require("documents:delete")),
) -> None:
    # Un documento que ya participó en una evaluación sostiene brechas,
    # snapshots y priorizaciones. Se archiva (POST .../archive), no se destruye.
    if document_has_evaluations(actor.tenant_id, document_id):
        raise HTTPException(
            status_code=409,
            detail=(
                "El documento tiene evaluaciones registradas y no puede eliminarse "
                "físicamente. Usá 'Archivar' para retirarlo de la vista conservando la trazabilidad."
            ),
        )
    evidence_files = list_document_evidence_files(actor.tenant_id, document_id)
    document = delete_document(actor.tenant_id, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    delete_document_object(actor.tenant_id, document["stored_filename"])
    for stored_filename in evidence_files:
        delete_evidence_object(actor.tenant_id, stored_filename)
    add_audit(
        actor.tenant_id,
        actor.id,
        "document_deleted",
        "document",
        document_id,
        {"filename": document["filename"]},
    )


@app.get("/{asset_path:path}", include_in_schema=False)
def frontend(asset_path: str):
    return frontend_response(asset_path)
