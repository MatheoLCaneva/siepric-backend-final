from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from typing import Final

PBKDF2_ITERATIONS: Final = 210_000

ROLE_PERMISSIONS: Final[dict[str, set[str]]] = {
    # El auditor administra la entidad: hace todo, incluido invitar usuarios.
    "auditor": {
        "documents:read",
        "documents:process",
        "documents:delete",
        "requirements:read",
        "requirements:manage",
        "requirements:edit",
        "requirements:assign",
        "requirements:work",
        "evidence:read",
        "evidence:upload",
        "evidence:review",
        "assets:read",
        "assets:manage",
        "assets:associate",
        "users:manage",
        # Bloque evaluación -> brecha -> priorización -> remediación.
        "controls:manage",
        "rules:manage",
        "evaluations:read",
        "evaluations:run",
        "gaps:read",
        "gaps:review",
        "remediations:read",
        "remediations:manage",
        "remediations:work",
        "audit:read",
        "dashboard:read",
    },
    "operative": {
        "documents:read",
        "requirements:read",
        "requirements:work",
        "evidence:read",
        "evidence:upload",
        # Solo los activos alcanzados por sus requisitos/remediaciones
        # (el filtro se aplica en el repositorio, no acá).
        "assets:read",
        "gaps:read-assigned",
        "remediations:read-assigned",
        "remediations:work",
        "dashboard:read",
    },
}

PLATFORM_PERMISSIONS: Final[set[str]] = {
    "platform:organizations:read",
    "platform:organizations:manage",
    "platform:invitations:manage",
}


@dataclass(frozen=True)
class AuthenticatedUser:
    id: int
    username: str
    display_name: str
    tenant_id: str
    tenant_name: str
    tenant_slug: str
    role: str
    is_active: bool

    @property
    def permissions(self) -> list[str]:
        return sorted(ROLE_PERMISSIONS.get(self.role, set()))

    def can(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, set())


@dataclass(frozen=True)
class PlatformAdmin:
    id: int
    email: str
    display_name: str
    issuer: str
    subject: str
    is_active: bool

    @property
    def permissions(self) -> list[str]:
        return sorted(PLATFORM_PERMISSIONS)

    def can(self, permission: str) -> bool:
        return permission in PLATFORM_PERMISSIONS


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return "pbkdf2_sha256${}${}${}".format(
        PBKDF2_ITERATIONS,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, encoded: str | None) -> bool:
    try:
        algorithm, iterations_raw, salt_raw, digest_raw = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_raw)
        salt = base64.urlsafe_b64decode(salt_raw.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_raw.encode("ascii"))
    except (AttributeError, ValueError, TypeError):
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def new_session_token() -> str:
    return secrets.token_urlsafe(40)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
