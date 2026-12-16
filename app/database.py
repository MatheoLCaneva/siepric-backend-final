from __future__ import annotations

import hmac
import json
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import psycopg
from psycopg import Connection
from psycopg.errors import OperationalError, UniqueViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import SESSION_HOURS, get_database_config
from .errors import user_message
from .security import (
    AuthenticatedUser,
    PlatformAdmin,
    hash_password,
    token_hash,
    verify_password,
)

REQUIREMENT_STATUSES = {
    "pendiente",
    "en_revision",
    "gestionado",
    "requiere_accion",
    "no_aplica",
}


class DuplicateUsernameError(Exception):
    pass


class LastTenantAdminError(Exception):
    pass


class DeletedAccountError(Exception):
    """La cuenta fue eliminada: sus datos están disociados y no puede reactivarse."""


class DuplicateOrganizationError(Exception):
    pass


class PlatformIdentityConflictError(Exception):
    pass


def utc_now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _open_connection() -> Connection:
    last_error: OperationalError | None = None

    for delay in (0, 3, 8):
        if delay:
            time.sleep(delay)

        config = get_database_config()
        try:
            if "conninfo" in config:
                return psycopg.connect(config["conninfo"], row_factory=dict_row)
            return psycopg.connect(**config, row_factory=dict_row)
        except OperationalError as exc:
            last_error = exc

    assert last_error is not None
    raise last_error


@contextmanager
def connection() -> Iterator[Connection]:
    with _open_connection() as conn:
        yield conn


@contextmanager
def tenant_connection(tenant_id: str) -> Iterator[Connection]:
    with _open_connection() as conn:
        conn.execute(
            "SELECT set_config('app.current_tenant', %s, true)",
            (tenant_id,),
        )
        yield conn


def init_db() -> None:
    required_tables = {
        "tenants",
        "users",
        "tenant_memberships",
        "federated_identities",
        "sessions",
        "documents",
        "requirements",
        "requirement_management",
        "requirement_assignments",
        "requirement_evidence",
        "assets",
        "requirement_assets",
        "audit_log",
        "platform_admins",
        "platform_sessions",
        "platform_audit_log",
        "processing_jobs",
        # Migración 010: evaluación, brechas, priorización, remediación.
        "requirement_controls",
        "control_assessments",
        "evidence_assessments",
        "evaluation_rules",
        "evaluation_runs",
        "evaluation_items",
        "compliance_gaps",
        "gap_prioritizations",
        "remediation_actions",
        "remediation_updates",
        "remediation_evidence",
        "requirement_management_history",
        "document_processing_runs",
    }
    with connection() as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    existing = {row["table_name"] for row in rows}
    missing = required_tables - existing
    if missing:
        raise RuntimeError("Faltan tablas PostgreSQL: " + ", ".join(sorted(missing)))


def database_health() -> dict[str, str]:
    with connection() as conn:
        row = conn.execute(
            "SELECT current_database() AS database, current_user AS db_user"
        ).fetchone()
    assert row is not None
    return {"status": "ok", "database": row["database"], "user": row["db_user"]}


def _user_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "display_name": row["display_name"],
        "tenant_id": str(row["tenant_id"]),
        "tenant_name": row["tenant_name"],
        "tenant_slug": row["tenant_slug"],
        "role": row["role"],
        "is_active": bool(row["is_active"]),
        "access_status": row.get("access_status") or "local",
        "last_login_at": _iso(row.get("last_login_at")),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
    }


def _membership_user(conn: Connection, tenant_id: str, user_id: int):
    return conn.execute(
        """
        SELECT u.id, u.username, u.display_name, u.created_at, u.updated_at,
               tm.tenant_id, tm.role,
               t.name AS tenant_name, t.slug AS tenant_slug,
               (u.is_active AND tm.is_active AND t.is_active) AS is_active,
               identity.last_login_at,
               CASE
                   WHEN identity.subject IS NULL THEN 'local'
                   WHEN identity.last_login_at IS NULL THEN 'invited'
                   ELSE 'active'
               END AS access_status
          FROM users u
          JOIN tenant_memberships tm ON tm.user_id = u.id
          JOIN tenants t ON t.id = tm.tenant_id
          LEFT JOIN LATERAL (
              SELECT fi.subject, fi.last_login_at
                FROM federated_identities fi
               WHERE fi.user_id = u.id
                 AND fi.tenant_id = tm.tenant_id
                 AND fi.is_active
               ORDER BY fi.created_at
               LIMIT 1
          ) identity ON TRUE
         WHERE u.id = %s AND tm.tenant_id = %s
        """,
        (user_id, tenant_id),
    ).fetchone()


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.password_hash,
                   u.created_at, u.updated_at,
                   tm.tenant_id, tm.role,
                   t.name AS tenant_name, t.slug AS tenant_slug,
                   (u.is_active AND tm.is_active AND t.is_active) AS is_active
              FROM users u
              JOIN tenant_memberships tm ON tm.user_id = u.id
              JOIN tenants t ON t.id = tm.tenant_id
             WHERE LOWER(u.username) = LOWER(%s)
            """,
            (username.strip(),),
        ).fetchall()
    if len(rows) != 1:
        return None
    row = rows[0]
    if not bool(row["is_active"]) or not verify_password(
        password, row["password_hash"]
    ):
        return None
    return _user_payload(row)


def create_session(user_id: int, tenant_id: str, token: str) -> str:
    created = utc_now_dt()
    expires = created + timedelta(hours=SESSION_HOURS)
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= %s", (created,))
        conn.execute(
            """
            INSERT INTO sessions (token_hash, user_id, tenant_id, created_at, expires_at)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (token_hash(token), user_id, tenant_id, created, expires),
        )
    return expires.isoformat()


def create_federated_session(
    *,
    user_id: int,
    tenant_id: str,
    token: str,
    csrf_token: str,
    issuer: str,
    subject: str,
    refresh_token_ciphertext: str,
) -> str:
    created = utc_now_dt()
    expires = created + timedelta(hours=SESSION_HOURS)
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= %s", (created,))
        conn.execute(
            """
            INSERT INTO sessions
                (token_hash, user_id, tenant_id, created_at, expires_at,
                 auth_method, csrf_token_hash, issuer, subject,
                 refresh_token_ciphertext)
            VALUES (%s, %s, %s, %s, %s, 'cognito', %s, %s, %s, %s)
            """,
            (
                token_hash(token),
                user_id,
                tenant_id,
                created,
                expires,
                token_hash(csrf_token),
                issuer,
                subject,
                refresh_token_ciphertext,
            ),
        )
    return expires.isoformat()


def resolve_platform_admin(
    issuer: str,
    subject: str,
    *,
    email: str,
    display_name: str,
) -> PlatformAdmin | None:
    now = utc_now_dt()
    normalized_email = email.strip().lower()
    try:
        with connection() as conn:
            row = conn.execute(
                """
                INSERT INTO platform_admins
                    (issuer, subject, email, display_name, is_active,
                     created_at, updated_at, last_login_at)
                VALUES (%s, %s, %s, %s, TRUE, %s, %s, %s)
                ON CONFLICT (issuer, subject)
                DO UPDATE SET
                    email = EXCLUDED.email,
                    display_name = EXCLUDED.display_name,
                    updated_at = EXCLUDED.updated_at,
                    last_login_at = EXCLUDED.last_login_at
                RETURNING id, issuer, subject, email, display_name, is_active
                """,
                (
                    issuer,
                    subject,
                    normalized_email,
                    display_name.strip() or normalized_email,
                    now,
                    now,
                    now,
                ),
            ).fetchone()
    except UniqueViolation as exc:
        raise PlatformIdentityConflictError(
            "El email de plataforma ya pertenece a otra identidad"
        ) from exc

    if row is None or not bool(row["is_active"]):
        return None
    return PlatformAdmin(
        id=int(row["id"]),
        email=row["email"],
        display_name=row["display_name"],
        issuer=row["issuer"],
        subject=row["subject"],
        is_active=True,
    )


def create_platform_session(
    *,
    platform_admin_id: int,
    token: str,
    csrf_token: str,
    issuer: str,
    subject: str,
    refresh_token_ciphertext: str,
) -> str:
    created = utc_now_dt()
    expires = created + timedelta(hours=SESSION_HOURS)
    with connection() as conn:
        conn.execute(
            "DELETE FROM platform_sessions WHERE expires_at <= %s",
            (created,),
        )
        conn.execute(
            """
            INSERT INTO platform_sessions
                (token_hash, platform_admin_id, created_at, expires_at,
                 csrf_token_hash, issuer, subject, refresh_token_ciphertext)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                token_hash(token),
                platform_admin_id,
                created,
                expires,
                token_hash(csrf_token),
                issuer,
                subject,
                refresh_token_ciphertext,
            ),
        )
    return expires.isoformat()


def resolve_federated_identity(
    issuer: str,
    subject: str,
    *,
    email: str | None,
    provider: str,
) -> AuthenticatedUser | None:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, fi.tenant_id, tm.role,
                   t.name AS tenant_name, t.slug AS tenant_slug,
                   (u.is_active AND fi.is_active AND tm.is_active AND t.is_active)
                       AS is_active
              FROM federated_identities fi
              JOIN users u ON u.id = fi.user_id
              JOIN tenant_memberships tm
                ON tm.user_id = fi.user_id AND tm.tenant_id = fi.tenant_id
              JOIN tenants t ON t.id = fi.tenant_id
             WHERE fi.issuer = %s AND fi.subject = %s
            """,
            (issuer, subject),
        ).fetchone()
        if row is None or not bool(row["is_active"]):
            return None
        conn.execute(
            """
            UPDATE federated_identities
               SET last_login_at = %s,
                   email = COALESCE(%s, email),
                   provider = %s,
                   updated_at = %s
             WHERE issuer = %s AND subject = %s
            """,
            (utc_now_dt(), email, provider, utc_now_dt(), issuer, subject),
        )
    return AuthenticatedUser(
        id=row["id"],
        username=row["username"],
        display_name=row["display_name"],
        tenant_id=str(row["tenant_id"]),
        tenant_name=row["tenant_name"],
        tenant_slug=row["tenant_slug"],
        role=row["role"],
        is_active=True,
    )


def get_user_by_token(token: str) -> AuthenticatedUser | None:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, s.tenant_id, tm.role,
                   t.name AS tenant_name, t.slug AS tenant_slug,
                   (u.is_active AND tm.is_active AND t.is_active) AS is_active
              FROM sessions s
              JOIN users u ON u.id = s.user_id
              JOIN tenant_memberships tm
                ON tm.user_id = s.user_id AND tm.tenant_id = s.tenant_id
             JOIN tenants t ON t.id = s.tenant_id
             WHERE s.token_hash = %s
               AND s.expires_at > %s
               AND s.revoked_at IS NULL
            """,
            (token_hash(token), utc_now_dt()),
        ).fetchone()
    if row is None or not bool(row["is_active"]):
        return None
    return AuthenticatedUser(
        id=row["id"],
        username=row["username"],
        display_name=row["display_name"],
        tenant_id=str(row["tenant_id"]),
        tenant_name=row["tenant_name"],
        tenant_slug=row["tenant_slug"],
        role=row["role"],
        is_active=True,
    )


def get_platform_admin_by_token(token: str) -> PlatformAdmin | None:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT pa.id, pa.email, pa.display_name, pa.issuer, pa.subject,
                   pa.is_active
              FROM platform_sessions ps
              JOIN platform_admins pa ON pa.id = ps.platform_admin_id
             WHERE ps.token_hash = %s
               AND ps.expires_at > %s
               AND ps.revoked_at IS NULL
            """,
            (token_hash(token), utc_now_dt()),
        ).fetchone()
    if row is None or not bool(row["is_active"]):
        return None
    return PlatformAdmin(
        id=int(row["id"]),
        email=row["email"],
        display_name=row["display_name"],
        issuer=row["issuer"],
        subject=row["subject"],
        is_active=True,
    )


def delete_session(token: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = %s", (token_hash(token),))
        conn.execute(
            "DELETE FROM platform_sessions WHERE token_hash = %s",
            (token_hash(token),),
        )


def revoke_session_with_metadata(token: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            """
            UPDATE sessions
               SET revoked_at = %s
             WHERE token_hash = %s
             RETURNING auth_method, refresh_token_ciphertext, issuer, subject
            """,
            (utc_now_dt(), token_hash(token)),
        ).fetchone()
        if row:
            result = dict(row)
            result["principal_type"] = "tenant"
            return result

        row = conn.execute(
            """
            UPDATE platform_sessions
               SET revoked_at = %s
             WHERE token_hash = %s
             RETURNING refresh_token_ciphertext, issuer, subject
            """,
            (utc_now_dt(), token_hash(token)),
        ).fetchone()
    if row:
        result = dict(row)
        result["auth_method"] = "cognito"
        result["principal_type"] = "platform"
        return result
    return None


def session_csrf_is_valid(token: str, csrf_token: str) -> bool:
    if not token or not csrf_token:
        return False
    with connection() as conn:
        row = conn.execute(
            """
            SELECT csrf_token_hash
              FROM sessions
             WHERE token_hash = %s
               AND expires_at > %s
               AND revoked_at IS NULL
               AND auth_method = 'cognito'
            """,
            (token_hash(token), utc_now_dt()),
        ).fetchone()
        if row is None:
            row = conn.execute(
                """
                SELECT csrf_token_hash
                  FROM platform_sessions
                 WHERE token_hash = %s
                   AND expires_at > %s
                   AND revoked_at IS NULL
                """,
                (token_hash(token), utc_now_dt()),
            ).fetchone()
    expected = str(row["csrf_token_hash"]) if row and row["csrf_token_hash"] else ""
    return bool(expected) and hmac.compare_digest(expected, token_hash(csrf_token))


def list_users(tenant_id: str) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.created_at, u.updated_at,
                   tm.tenant_id, tm.role,
                   t.name AS tenant_name, t.slug AS tenant_slug,
                   (u.is_active AND tm.is_active AND t.is_active) AS is_active,
                   identity.last_login_at,
                   CASE
                       WHEN identity.subject IS NULL THEN 'local'
                       WHEN identity.last_login_at IS NULL THEN 'invited'
                       ELSE 'active'
                   END AS access_status
              FROM users u
              JOIN tenant_memberships tm ON tm.user_id = u.id
              JOIN tenants t ON t.id = tm.tenant_id
              LEFT JOIN LATERAL (
                  SELECT fi.subject, fi.last_login_at
                    FROM federated_identities fi
                   WHERE fi.user_id = u.id
                     AND fi.tenant_id = tm.tenant_id
                     AND fi.is_active
                   ORDER BY fi.created_at
                   LIMIT 1
              ) identity ON TRUE
             WHERE tm.tenant_id = %s
               AND u.is_active
             ORDER BY u.id
            """,
            (tenant_id,),
        ).fetchall()
    return [_user_payload(row) for row in rows]


def create_invited_user(
    *,
    tenant_id: str,
    email: str,
    display_name: str,
    role: str,
    issuer: str,
    subject: str,
    provider_username: str,
    invited_by: int,
) -> dict[str, Any]:
    now = utc_now_dt()
    normalized_email = email.strip().lower()
    try:
        with tenant_connection(tenant_id) as conn:
            row = conn.execute(
                """
                INSERT INTO users
                    (username, display_name, password_hash, is_active,
                     created_at, updated_at)
                VALUES (%s, %s, NULL, TRUE, %s, %s)
                RETURNING id
                """,
                (normalized_email, display_name.strip(), now, now),
            ).fetchone()
            assert row is not None
            user_id = int(row["id"])

            conn.execute(
                """
                INSERT INTO tenant_memberships
                    (tenant_id, user_id, role, is_active, created_at)
                VALUES (%s, %s, %s, TRUE, %s)
                """,
                (tenant_id, user_id, role, now),
            )
            conn.execute(
                """
                INSERT INTO federated_identities
                    (issuer, subject, tenant_id, user_id, provider,
                     provider_username, email, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, 'cognito', %s, %s, TRUE, %s, %s)
                """,
                (
                    issuer,
                    subject,
                    tenant_id,
                    user_id,
                    provider_username,
                    normalized_email,
                    now,
                    now,
                ),
            )
            _insert_audit(
                conn,
                tenant_id=tenant_id,
                user_id=invited_by,
                action="user_invited",
                entity_type="user",
                entity_id=str(user_id),
                detail={"role": role},
            )
            created = _membership_user(conn, tenant_id, user_id)
    except UniqueViolation as exc:
        raise DuplicateUsernameError(
            "El email o la identidad ya están registrados"
        ) from exc

    assert created is not None
    return _user_payload(created)


def get_pending_invitation(
    tenant_id: str,
    user_id: int,
    issuer: str,
) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username,
                   (u.is_active AND tm.is_active AND fi.is_active) AS is_active,
                   fi.provider_username, fi.email, fi.last_login_at
              FROM users u
              JOIN tenant_memberships tm
                ON tm.user_id = u.id AND tm.tenant_id = %s
              JOIN federated_identities fi
                ON fi.user_id = u.id AND fi.tenant_id = tm.tenant_id
             WHERE u.id = %s
               AND fi.issuer = %s
            """,
            (tenant_id, user_id, issuer),
        ).fetchone()
    return dict(row) if row else None


def create_user(
    *, tenant_id: str, username: str, display_name: str, role: str, password: str
):
    now = utc_now_dt()
    try:
        with connection() as conn:
            row = conn.execute(
                """
                INSERT INTO users (username, display_name, password_hash, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, TRUE, %s, %s)
                RETURNING id
                """,
                (
                    username.strip(),
                    display_name.strip(),
                    hash_password(password),
                    now,
                    now,
                ),
            ).fetchone()
            assert row is not None
            user_id = row["id"]
            conn.execute(
                """
                INSERT INTO tenant_memberships (tenant_id, user_id, role, is_active, created_at)
                VALUES (%s, %s, %s, TRUE, %s)
                """,
                (tenant_id, user_id, role, now),
            )
            created = _membership_user(conn, tenant_id, user_id)
    except UniqueViolation as exc:
        raise DuplicateUsernameError("El nombre de usuario ya existe") from exc
    assert created is not None
    return _user_payload(created)


def update_user(
    tenant_id: str,
    user_id: int,
    *,
    display_name: str | None = None,
    role: str | None = None,
    is_active: bool | None = None,
    password: str | None = None,
):
    with connection() as conn:
        current = _membership_user(conn, tenant_id, user_id)
        if current is None:
            return None

        deleted = conn.execute(
            "SELECT NOT is_active AS deleted FROM users WHERE id = %s", (user_id,)
        ).fetchone()
        if deleted and deleted["deleted"]:
            raise DeletedAccountError("La cuenta fue eliminada y no puede modificarse")

        removes_admin_access = current["role"] == "auditor" and (
            (role is not None and role != "auditor") or is_active is False
        )
        if removes_admin_access:
            _ensure_other_active_auditor(conn, tenant_id, user_id)

        fields: list[str] = []
        values: list[Any] = []
        if display_name is not None:
            fields.append("display_name = %s")
            values.append(display_name.strip())
        if password is not None:
            fields.append("password_hash = %s")
            values.append(hash_password(password))
        if fields:
            fields.append("updated_at = %s")
            values.append(utc_now_dt())
            values.append(user_id)
            conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE id = %s", values)

        if role is not None:
            conn.execute(
                "UPDATE tenant_memberships SET role = %s WHERE tenant_id = %s AND user_id = %s",
                (role, tenant_id, user_id),
            )
        if is_active is not None:
            conn.execute(
                "UPDATE tenant_memberships SET is_active = %s WHERE tenant_id = %s AND user_id = %s",
                (is_active, tenant_id, user_id),
            )
        if password is not None:
            conn.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
        elif is_active is False:
            conn.execute(
                "DELETE FROM sessions WHERE user_id = %s AND tenant_id = %s",
                (user_id, tenant_id),
            )
        updated = _membership_user(conn, tenant_id, user_id)
    return _user_payload(updated) if updated else None


def _ensure_other_active_auditor(conn: Connection, tenant_id: str, user_id: int) -> None:
    """La entidad debe conservar al menos un auditor activo distinto de user_id."""
    conn.execute(
        """
        SELECT user_id
          FROM tenant_memberships
         WHERE tenant_id = %s
         FOR UPDATE
        """,
        (tenant_id,),
    ).fetchall()
    other_admin = conn.execute(
        """
        SELECT 1
          FROM tenant_memberships tm
          JOIN users u ON u.id = tm.user_id
         WHERE tm.tenant_id = %s
           AND tm.user_id <> %s
           AND tm.role = 'auditor'
           AND tm.is_active
           AND u.is_active
         LIMIT 1
        """,
        (tenant_id, user_id),
    ).fetchone()
    if other_admin is None:
        raise LastTenantAdminError(
            "La entidad debe conservar al menos un administrador activo"
        )


def _identity_usernames(conn: Connection, where: str, params: tuple[Any, ...]) -> list[str]:
    rows = conn.execute(
        f"""
        SELECT COALESCE(provider_username, email, subject) AS username
          FROM federated_identities
         WHERE {where}
        """,
        params,
    ).fetchall()
    return [str(row["username"]) for row in rows if row["username"]]


def membership_provider_usernames(tenant_id: str, user_id: int) -> list[str]:
    """Cuentas del proveedor externo vinculadas a la membresía (tenant_id, user_id)."""
    with connection() as conn:
        return _identity_usernames(
            conn, "tenant_id = %s AND user_id = %s", (tenant_id, user_id)
        )


def delete_user_account(tenant_id: str, user_id: int) -> dict[str, Any] | None:
    """
    Elimina la cuenta de un usuario desde la entidad que lo administra.

    - Si la persona conserva membresías activas en otras entidades, solo se la
      desvincula de esta: se desactiva la membresía y se eliminan sus sesiones e
      identidades federadas en este tenant. La identidad global se conserva.
    - Si no, se elimina la cuenta: además de lo anterior en todas sus
      membresías, se disocian los datos identificatorios de ``users``.

    Las filas de users y tenant_memberships no se borran: las referencias de
    autoría (FK sin propagación del borrado) deben seguir siendo válidas.
    Devuelve las cuentas del proveedor externo que hay que dar de baja.
    """
    now = utc_now_dt()
    with connection() as conn:
        current = _membership_user(conn, tenant_id, user_id)
        if current is None:
            return None
        account = conn.execute(
            "SELECT is_active FROM users WHERE id = %s", (user_id,)
        ).fetchone()
        if account is None or not account["is_active"]:
            return None
        if current["role"] == "auditor":
            _ensure_other_active_auditor(conn, tenant_id, user_id)

        other_memberships = conn.execute(
            """
            SELECT COUNT(*) AS total
              FROM tenant_memberships
             WHERE user_id = %s
               AND tenant_id <> %s
               AND is_active
            """,
            (user_id, tenant_id),
        ).fetchone()
        keeps_other_access = bool(other_memberships and other_memberships["total"])

        if keeps_other_access:
            scope = ("tenant_id = %s AND user_id = %s", (tenant_id, user_id))
        else:
            scope = ("user_id = %s", (user_id,))
        where, params = scope

        usernames = _identity_usernames(conn, where, params)
        conn.execute(f"DELETE FROM sessions WHERE {where}", params)
        conn.execute(f"DELETE FROM federated_identities WHERE {where}", params)
        conn.execute(
            f"UPDATE tenant_memberships SET is_active = FALSE WHERE {where}", params
        )

        if keeps_other_access:
            mode = "membership_removed"
        else:
            conn.execute(
                """
                UPDATE users
                   SET username = %s,
                       display_name = %s,
                       password_hash = NULL,
                       is_active = FALSE,
                       updated_at = %s
                 WHERE id = %s
                """,
                (f"usuario-eliminado-{user_id}", "Usuario eliminado", now, user_id),
            )
            mode = "account_deleted"

    return {"user_id": user_id, "mode": mode, "provider_usernames": usernames}


def _platform_organization_rows(tenant_id: str | None = None) -> list[dict[str, Any]]:
    where = "WHERE t.id = %s" if tenant_id else ""
    parameters: tuple[Any, ...] = (tenant_id,) if tenant_id else ()
    with connection() as conn:
        organizations = conn.execute(
            f"""
            SELECT t.id::TEXT AS id, t.name, t.slug, t.is_active,
                   t.created_at, t.updated_at,
                   COUNT(DISTINCT tm.user_id) FILTER (
                       WHERE tm.is_active AND u.is_active
                   ) AS user_count,
                   COUNT(DISTINCT tm.user_id) FILTER (
                       WHERE tm.role = 'auditor' AND tm.is_active AND u.is_active
                   ) AS active_admin_count
              FROM tenants t
              LEFT JOIN tenant_memberships tm ON tm.tenant_id = t.id
              LEFT JOIN users u ON u.id = tm.user_id
              {where}
             GROUP BY t.id, t.name, t.slug, t.is_active,
                      t.created_at, t.updated_at
             ORDER BY t.created_at DESC
            """,
            parameters,
        ).fetchall()
        administrators = conn.execute(
            f"""
            SELECT t.id::TEXT AS tenant_id, u.id, u.username, u.display_name,
                   (u.is_active AND tm.is_active AND t.is_active) AS is_active,
                   identity.provider_username, identity.email,
                   identity.last_login_at,
                   CASE
                       WHEN identity.subject IS NULL THEN 'local'
                       WHEN identity.last_login_at IS NULL THEN 'invited'
                       ELSE 'active'
                   END AS access_status
              FROM tenants t
              JOIN tenant_memberships tm ON tm.tenant_id = t.id
              JOIN users u ON u.id = tm.user_id
              LEFT JOIN LATERAL (
                  SELECT fi.subject, fi.provider_username, fi.email,
                         fi.last_login_at
                    FROM federated_identities fi
                   WHERE fi.tenant_id = tm.tenant_id
                     AND fi.user_id = tm.user_id
                     AND fi.is_active
                   ORDER BY fi.created_at
                   LIMIT 1
              ) identity ON TRUE
              {where}
               {"AND" if tenant_id else "WHERE"} tm.role = 'auditor'
             ORDER BY t.created_at DESC, tm.created_at, u.id
            """,
            parameters,
        ).fetchall()

    admins_by_tenant: dict[str, list[dict[str, Any]]] = {}
    for row in administrators:
        admins_by_tenant.setdefault(row["tenant_id"], []).append(
            {
                "id": int(row["id"]),
                "username": row["username"],
                "email": row["email"] or row["username"],
                "display_name": row["display_name"],
                "is_active": bool(row["is_active"]),
                "access_status": row["access_status"],
                "last_login_at": _iso(row["last_login_at"]),
            }
        )

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "slug": row["slug"],
            "is_active": bool(row["is_active"]),
            "created_at": _iso(row["created_at"]),
            "updated_at": _iso(row["updated_at"]),
            "user_count": int(row["user_count"] or 0),
            "active_admin_count": int(row["active_admin_count"] or 0),
            "administrators": admins_by_tenant.get(row["id"], []),
        }
        for row in organizations
    ]


def list_platform_organizations() -> list[dict[str, Any]]:
    return _platform_organization_rows()


def get_platform_organization(tenant_id: str) -> dict[str, Any] | None:
    rows = _platform_organization_rows(tenant_id)
    return rows[0] if rows else None


def create_platform_organization(
    *,
    name: str,
    slug: str,
    admin_email: str,
    admin_display_name: str,
    issuer: str,
    subject: str,
    provider_username: str,
    platform_admin_id: int,
) -> dict[str, Any]:
    now = utc_now_dt()
    normalized_email = admin_email.strip().lower()
    normalized_slug = slug.strip().lower()
    try:
        with connection() as conn:
            tenant = conn.execute(
                """
                INSERT INTO tenants
                    (name, slug, is_active, created_at, updated_at,
                     created_by_platform_admin_id)
                VALUES (%s, %s, TRUE, %s, %s, %s)
                RETURNING id::TEXT AS id
                """,
                (name.strip(), normalized_slug, now, now, platform_admin_id),
            ).fetchone()
            assert tenant is not None
            tenant_id = tenant["id"]
            conn.execute(
                "SELECT set_config('app.current_tenant', %s, true)",
                (tenant_id,),
            )

            user = conn.execute(
                """
                INSERT INTO users
                    (username, display_name, password_hash, is_active,
                     created_at, updated_at)
                VALUES (%s, %s, NULL, TRUE, %s, %s)
                RETURNING id
                """,
                (normalized_email, admin_display_name.strip(), now, now),
            ).fetchone()
            assert user is not None
            user_id = int(user["id"])
            conn.execute(
                """
                INSERT INTO tenant_memberships
                    (tenant_id, user_id, role, is_active, created_at)
                VALUES (%s, %s, 'auditor', TRUE, %s)
                """,
                (tenant_id, user_id, now),
            )
            conn.execute(
                """
                INSERT INTO federated_identities
                    (issuer, subject, tenant_id, user_id, provider,
                     provider_username, email, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, 'cognito', %s, %s, TRUE, %s, %s)
                """,
                (
                    issuer,
                    subject,
                    tenant_id,
                    user_id,
                    provider_username,
                    normalized_email,
                    now,
                    now,
                ),
            )
            _insert_audit(
                conn,
                tenant_id=tenant_id,
                user_id=None,
                action="organization_created",
                entity_type="tenant",
                entity_id=tenant_id,
                detail={"source": "platform", "initial_admin_id": user_id},
            )
            _insert_platform_audit(
                conn,
                platform_admin_id=platform_admin_id,
                action="organization_created",
                entity_type="tenant",
                entity_id=tenant_id,
                detail={"slug": normalized_slug, "initial_admin_id": user_id},
            )
    except UniqueViolation as exc:
        raise DuplicateOrganizationError(
            "El slug de la organización o el email del administrador ya existen"
        ) from exc

    created = get_platform_organization(tenant_id)
    assert created is not None
    return created


def create_platform_invited_admin(
    *,
    tenant_id: str,
    email: str,
    display_name: str,
    issuer: str,
    subject: str,
    provider_username: str,
    platform_admin_id: int,
) -> dict[str, Any] | None:
    now = utc_now_dt()
    normalized_email = email.strip().lower()
    try:
        with tenant_connection(tenant_id) as conn:
            tenant = conn.execute(
                "SELECT id FROM tenants WHERE id = %s AND is_active FOR UPDATE",
                (tenant_id,),
            ).fetchone()
            if tenant is None:
                return None
            user = conn.execute(
                """
                INSERT INTO users
                    (username, display_name, password_hash, is_active,
                     created_at, updated_at)
                VALUES (%s, %s, NULL, TRUE, %s, %s)
                RETURNING id
                """,
                (normalized_email, display_name.strip(), now, now),
            ).fetchone()
            assert user is not None
            user_id = int(user["id"])
            conn.execute(
                """
                INSERT INTO tenant_memberships
                    (tenant_id, user_id, role, is_active, created_at)
                VALUES (%s, %s, 'auditor', TRUE, %s)
                """,
                (tenant_id, user_id, now),
            )
            conn.execute(
                """
                INSERT INTO federated_identities
                    (issuer, subject, tenant_id, user_id, provider,
                     provider_username, email, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, 'cognito', %s, %s, TRUE, %s, %s)
                """,
                (
                    issuer,
                    subject,
                    tenant_id,
                    user_id,
                    provider_username,
                    normalized_email,
                    now,
                    now,
                ),
            )
            _insert_audit(
                conn,
                tenant_id=tenant_id,
                user_id=None,
                action="tenant_admin_invited",
                entity_type="user",
                entity_id=str(user_id),
                detail={"source": "platform"},
            )
            _insert_platform_audit(
                conn,
                platform_admin_id=platform_admin_id,
                action="tenant_admin_invited",
                entity_type="user",
                entity_id=str(user_id),
                detail={"tenant_id": tenant_id},
            )
    except UniqueViolation as exc:
        raise DuplicateUsernameError(
            "El email o la identidad ya están registrados"
        ) from exc

    return get_platform_organization(tenant_id)


def update_platform_organization(
    tenant_id: str,
    *,
    name: str | None,
    is_active: bool | None,
    platform_admin_id: int,
) -> dict[str, Any] | None:
    with connection() as conn:
        current = conn.execute(
            "SELECT id, name, is_active FROM tenants WHERE id = %s FOR UPDATE",
            (tenant_id,),
        ).fetchone()
        if current is None:
            return None

        fields = ["updated_at = %s"]
        values: list[Any] = [utc_now_dt()]
        if name is not None:
            fields.append("name = %s")
            values.append(name.strip())
        if is_active is not None:
            fields.append("is_active = %s")
            values.append(is_active)
        values.append(tenant_id)
        conn.execute(
            f"UPDATE tenants SET {', '.join(fields)} WHERE id = %s",
            values,
        )
        if is_active is False:
            conn.execute("DELETE FROM sessions WHERE tenant_id = %s", (tenant_id,))
        _insert_platform_audit(
            conn,
            platform_admin_id=platform_admin_id,
            action="organization_updated",
            entity_type="tenant",
            entity_id=tenant_id,
            detail={"name": name, "is_active": is_active},
        )

    return get_platform_organization(tenant_id)


def insert_document(
    *,
    tenant_id: str,
    document_id: str,
    filename: str,
    stored_filename: str,
    minimum_confidence: float,
    created_by: int,
    period_year: int | None = None,
) -> None:
    now = utc_now_dt()
    ejercicio = period_year or now.year
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, tenant_id, filename, stored_filename, status,
                 minimum_confidence, created_at, created_by, period_year)
            VALUES (%s, %s, %s, %s, 'processing', %s, %s, %s, %s)
            """,
            (
                document_id,
                tenant_id,
                filename,
                stored_filename,
                minimum_confidence,
                now,
                created_by,
                ejercicio,
            ),
        )


def update_document_period(tenant_id: str, document_id: str, period_year: int):
    """Corrige el ejercicio de un documento ya cargado."""
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            UPDATE documents SET period_year = %s
             WHERE tenant_id = %s AND id = %s
            RETURNING period_year
            """,
            (period_year, tenant_id, document_id),
        ).fetchone()
    return row["period_year"] if row else None


def mark_completed(
    tenant_id: str,
    document_id: str,
    result: dict[str, Any],
    elapsed: float,
    *,
    job_id: str | None = None,
    actor_id: int | None = None,
) -> str:
    """
    Cierra el procesamiento: guarda el resultado como una corrida en
    document_processing_runs (histórico, RF036/RF037) y lo deja como resultado
    activo del documento. Los requisitos ya existentes se conservan (ON CONFLICT
    DO NOTHING): una corrección del auditor no se pierde por reprocesar.
    """
    from .compliance_repository import seed_extracted_requirements

    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        doc = conn.execute(
            """
            SELECT created_by, minimum_confidence FROM documents
             WHERE id = %s AND tenant_id = %s FOR UPDATE
            """,
            (document_id, tenant_id),
        ).fetchone()
        if doc is None:
            raise RuntimeError("El documento no existe o pertenece a otra entidad")
        run = conn.execute(
            """
            INSERT INTO document_processing_runs
                (tenant_id, document_id, job_id, pipeline_version, model_metadata,
                 minimum_confidence, result_json, status, total_requirements,
                 processing_seconds, started_at, completed_at, created_by)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'completed', %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                tenant_id,
                document_id,
                job_id,
                result.get("pipeline_version"),
                Jsonb(result.get("modelo") or {}),
                float(result.get("umbral_confianza") or doc["minimum_confidence"] or 0),
                Jsonb(result),
                int(result.get("total_requisitos", 0)),
                elapsed,
                now,
                now,
                actor_id or int(doc["created_by"]),
            ),
        ).fetchone()
        conn.execute(
            """
            UPDATE documents
               SET status = 'completed', profile = %s, schema_version = %s,
                   total_requirements = %s, total_general_provisions = %s,
                   processing_seconds = %s, completed_at = %s,
                   error = NULL, error_code = NULL, result_json = %s,
                   current_processing_run_id = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (
                result.get("perfil_documental"),
                result.get("schema_version"),
                int(result.get("total_requisitos", 0)),
                int(result.get("total_disposiciones_generales", 0)),
                elapsed,
                now,
                Jsonb(result),
                run["id"],
                document_id,
                tenant_id,
            ),
        )
        if job_id:
            conn.execute(
                "UPDATE processing_jobs SET processing_run_id = %s WHERE tenant_id = %s AND id = %s",
                (run["id"], tenant_id, job_id),
            )
        seed_extracted_requirements(
            conn,
            tenant_id=tenant_id,
            document_id=document_id,
            requirements=list(result.get("requisitos") or []),
            user_id=int(doc["created_by"]),
        )
    return str(run["id"])


def mark_failed(
    tenant_id: str,
    document_id: str,
    error: str,
    elapsed: float,
    *,
    error_code: str = "processing_error",
    job_id: str | None = None,
    actor_id: int | None = None,
) -> None:
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        doc = conn.execute(
            "SELECT created_by, minimum_confidence, status, result_json FROM documents WHERE id = %s AND tenant_id = %s",
            (document_id, tenant_id),
        ).fetchone()
        if doc is None:
            return
        conn.execute(
            """
            INSERT INTO document_processing_runs
                (tenant_id, document_id, job_id, minimum_confidence, status, error, error_code,
                 processing_seconds, started_at, completed_at, created_by)
            VALUES (%s, %s, %s, %s, 'failed', %s, %s, %s, %s, %s, %s)
            """,
            (tenant_id, document_id, job_id, float(doc["minimum_confidence"] or 0), error, error_code,
             elapsed, now, now, actor_id or int(doc["created_by"])),
        )
        # Un reproceso fallido no destruye el resultado anterior: el
        # documento sigue 'completed' con su corrida activa.
        if doc["status"] == "completed" and doc["result_json"]:
            conn.execute(
                "UPDATE documents SET error = %s, error_code = %s WHERE id = %s AND tenant_id = %s",
                (error, error_code, document_id, tenant_id),
            )
        else:
            conn.execute(
                """
                UPDATE documents
                   SET status = 'failed', processing_seconds = %s,
                       completed_at = %s, error = %s, error_code = %s
                 WHERE id = %s AND tenant_id = %s
                """,
                (elapsed, now, error, error_code, document_id, tenant_id),
            )


def create_processing_job(
    *,
    tenant_id: str,
    document_id: str,
    minimum_confidence: float,
    created_by: int,
) -> dict[str, Any]:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            INSERT INTO processing_jobs
                (tenant_id, document_id, status, minimum_confidence,
                 created_at, created_by)
            VALUES (%s, %s, 'queued', %s, %s, %s)
            RETURNING id, document_id, status, created_at
            """,
            (tenant_id, document_id, minimum_confidence, utc_now_dt(), created_by),
        ).fetchone()
    assert row is not None
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "status": row["status"],
        "created_at": _iso(row["created_at"]),
    }


def set_processing_job_message_id(
    tenant_id: str, job_id: str, message_id: str
) -> None:
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET queue_message_id = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (message_id, job_id, tenant_id),
        )


def get_processing_job(tenant_id: str, job_id: str) -> dict[str, Any] | None:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT id, document_id, status, error, error_code, attempts,
                   created_at, started_at, completed_at
              FROM processing_jobs
             WHERE id = %s AND tenant_id = %s
            """,
            (job_id, tenant_id),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": str(row["id"]),
        "document_id": str(row["document_id"]),
        "status": row["status"],
        "error_code": row["error_code"],
        "error_message": user_message(row["error_code"]) if row["status"] in {"failed", "enqueue_failed"} else None,
        "attempts": row["attempts"],
        "created_at": _iso(row["created_at"]),
        "started_at": _iso(row["started_at"]),
        "completed_at": _iso(row["completed_at"]),
    }


def mark_job_running(tenant_id: str, job_id: str) -> None:
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET status = 'running', started_at = %s, attempts = attempts + 1
             WHERE id = %s AND tenant_id = %s
            """,
            (utc_now_dt(), job_id, tenant_id),
        )


def mark_job_completed(tenant_id: str, job_id: str) -> None:
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET status = 'completed', completed_at = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (utc_now_dt(), job_id, tenant_id),
        )


def mark_job_failed(
    tenant_id: str, job_id: str, error: str, *, error_code: str = "processing_error",
    status: str = "failed",
) -> None:
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET status = %s, error = %s, error_code = %s, completed_at = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (status, error, error_code, utc_now_dt(), job_id, tenant_id),
        )


def mark_job_retrying(tenant_id: str, job_id: str, error: str) -> None:
    """El intento falló pero SQS lo va a reentregar: el job vuelve a 'queued'."""
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET status = 'queued', error = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (error, job_id, tenant_id),
        )


def mark_enqueue_failed(tenant_id: str, document_id: str, job_id: str, error: str) -> None:
    """Si SQS rechazó el mensaje no queda un job huérfano en 'queued'."""
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE processing_jobs
               SET status = 'enqueue_failed', error = %s, error_code = 'enqueue_failed', completed_at = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (error, now, job_id, tenant_id),
        )
        conn.execute(
            """
            UPDATE documents
               SET status = CASE WHEN result_json IS NULL THEN 'failed' ELSE status END,
                   error = %s, error_code = 'enqueue_failed', completed_at = COALESCE(completed_at, %s)
             WHERE id = %s AND tenant_id = %s
            """,
            (error, now, document_id, tenant_id),
        )


def latest_processing_job(tenant_id: str, document_id: str) -> dict[str, Any] | None:
    """Permite reanudar el polling del frontend tras un reload."""
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            """
            SELECT id, status, created_at FROM processing_jobs
             WHERE tenant_id = %s AND document_id = %s
             ORDER BY created_at DESC LIMIT 1
            """,
            (tenant_id, document_id),
        ).fetchone()
    if row is None:
        return None
    return {"id": str(row["id"]), "status": row["status"], "created_at": _iso(row["created_at"])}


def list_processing_runs(tenant_id: str, document_id: str) -> list[dict[str, Any]]:
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT r.id, r.job_id, r.pipeline_version, r.model_metadata, r.minimum_confidence,
                   r.status, r.error_code, r.total_requirements, r.processing_seconds,
                   r.started_at, r.completed_at, u.display_name AS created_by_name,
                   (d.current_processing_run_id = r.id) AS is_current
              FROM document_processing_runs r
              JOIN documents d ON d.tenant_id = r.tenant_id AND d.id = r.document_id
              LEFT JOIN users u ON u.id = r.created_by
             WHERE r.tenant_id = %s AND r.document_id = %s
             ORDER BY r.started_at DESC
            """,
            (tenant_id, document_id),
        ).fetchall()
    return [
        {
            "id": str(r["id"]),
            "job_id": str(r["job_id"]) if r["job_id"] else None,
            "pipeline_version": r["pipeline_version"],
            "model_metadata": r["model_metadata"] if not isinstance(r["model_metadata"], str) else json.loads(r["model_metadata"]),
            "minimum_confidence": float(r["minimum_confidence"]),
            "status": r["status"],
            "error_code": r["error_code"],
            "error_message": user_message(r["error_code"]),
            "total_requirements": int(r["total_requirements"] or 0),
            "processing_seconds": r["processing_seconds"],
            "started_at": _iso(r["started_at"]),
            "completed_at": _iso(r["completed_at"]),
            "created_by_name": r["created_by_name"],
            "is_current": bool(r["is_current"]),
        }
        for r in rows
    ]


def archive_document(tenant_id: str, document_id: str, *, user_id: int) -> dict[str, Any] | None:
    """Archivado lógico. El documento y su trazabilidad se conservan."""
    document = get_document(tenant_id, document_id)
    if document is None:
        return None
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            UPDATE documents SET archived_at = %s, archived_by = %s
             WHERE id = %s AND tenant_id = %s
            """,
            (utc_now_dt(), user_id, document_id, tenant_id),
        )
    return document


def document_has_evaluations(tenant_id: str, document_id: str) -> bool:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT 1 FROM evaluation_runs WHERE tenant_id = %s AND document_id = %s LIMIT 1",
            (tenant_id, document_id),
        ).fetchone()
    return row is not None


def _management_summary(conn: Connection, tenant_id: str, document_id: str, total: int):
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS n
          FROM requirement_management
         WHERE tenant_id = %s AND document_id = %s
         GROUP BY status
        """,
        (tenant_id, document_id),
    ).fetchall()
    counts = {row["status"]: int(row["n"]) for row in rows}
    explicit_non_pending = sum(
        n for status, n in counts.items() if status != "pendiente"
    )
    explicit_pending = counts.get("pendiente", 0)
    pending = max(total - explicit_non_pending, explicit_pending)
    return {
        "pending": pending,
        "in_review": counts.get("en_revision", 0),
        "managed": counts.get("gestionado", 0),
        "requires_action": counts.get("requiere_accion", 0),
        "not_applicable": counts.get("no_aplica", 0),
    }


def row_to_metadata(row: dict[str, Any], conn: Connection | None = None):
    payload = {
        "id": row["id"],
        "filename": row["filename"],
        "status": row["status"],
        "profile": row["profile"],
        "schema_version": row["schema_version"],
        "total_requirements": row["total_requirements"],
        "total_general_provisions": row["total_general_provisions"],
        "processing_seconds": row["processing_seconds"],
        "minimum_confidence": row["minimum_confidence"],
        "created_at": _iso(row["created_at"]),
        "completed_at": _iso(row["completed_at"]),
        "period_year": row["period_year"],
        # El detalle técnico queda en la columna `error` (logs/BD); al
        # usuario le llega solo un código y un mensaje genérico.
        "error_code": row.get("error_code"),
        "error_message": user_message(row.get("error_code")) if row["status"] == "failed" or row.get("error_code") else None,
        "archived_at": _iso(row.get("archived_at")),
        "current_processing_run_id": str(row["current_processing_run_id"]) if row.get("current_processing_run_id") else None,
    }
    if conn is not None:
        payload["management"] = _management_summary(
            conn, str(row["tenant_id"]), row["id"], int(row["total_requirements"] or 0)
        )
        job = conn.execute(
            """
            SELECT id, status FROM processing_jobs
             WHERE tenant_id = %s AND document_id = %s
             ORDER BY created_at DESC LIMIT 1
            """,
            (str(row["tenant_id"]), row["id"]),
        ).fetchone()
        payload["latest_job"] = (
            {"id": str(job["id"]), "status": job["status"]} if job else None
        )
    return payload


def list_documents(tenant_id: str):
    with tenant_connection(tenant_id) as conn:
        rows = conn.execute(
            """
            SELECT * FROM documents WHERE tenant_id = %s AND archived_at IS NULL
             ORDER BY period_year DESC, created_at DESC
            """,
            (tenant_id,),
        ).fetchall()
        return [row_to_metadata(row, conn) for row in rows]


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


def get_document(tenant_id: str, document_id: str):
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = %s AND tenant_id = %s",
            (document_id, tenant_id),
        ).fetchone()
        if row is None:
            return None
        payload = row_to_metadata(row, conn)
        payload["stored_filename"] = row["stored_filename"]
        extraction = row["result_json"]
        if isinstance(extraction, str):
            extraction = json.loads(extraction)
        if extraction:
            management = _management_map(conn, tenant_id, document_id)
            for req in extraction.get("requisitos", []):
                req_id = req.get("id_requisito")
                req["gestion"] = management.get(
                    req_id,
                    {
                        "status": "pendiente",
                        "note": "",
                        "updated_at": None,
                        "updated_by": None,
                        "updated_by_name": None,
                        "updated_by_username": None,
                    },
                )
        payload["extraction"] = extraction
        return payload


def requirement_exists(tenant_id: str, document_id: str, requirement_id: str) -> bool:
    with tenant_connection(tenant_id) as conn:
        row = conn.execute(
            "SELECT result_json FROM documents WHERE id = %s AND tenant_id = %s",
            (document_id, tenant_id),
        ).fetchone()
    if row is None or not row["result_json"]:
        return False
    data = row["result_json"]
    if isinstance(data, str):
        data = json.loads(data)
    return any(
        req.get("id_requisito") == requirement_id for req in data.get("requisitos", [])
    )


def update_requirement_management(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    status: str,
    note: str,
    user_id: int,
):
    if status not in REQUIREMENT_STATUSES:
        raise ValueError("Estado de gestión inválido")
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            """
            INSERT INTO requirement_management
                (tenant_id, document_id, requirement_id, status, note, updated_by, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, document_id, requirement_id)
            DO UPDATE SET status = EXCLUDED.status,
                          note = EXCLUDED.note,
                          updated_by = EXCLUDED.updated_by,
                          updated_at = EXCLUDED.updated_at
            """,
            (
                tenant_id,
                document_id,
                requirement_id,
                status,
                note.strip(),
                user_id,
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT rm.*, u.display_name AS updated_by_name,
                   u.username AS updated_by_username
              FROM requirement_management rm
              LEFT JOIN users u ON u.id = rm.updated_by
             WHERE rm.tenant_id = %s AND rm.document_id = %s AND rm.requirement_id = %s
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
    assert row is not None
    return {
        "status": row["status"],
        "note": row["note"] or "",
        "updated_at": _iso(row["updated_at"]),
        "updated_by": row["updated_by"],
        "updated_by_name": row["updated_by_name"],
        "updated_by_username": row["updated_by_username"],
    }


def mark_requirement_in_review(
    tenant_id: str,
    document_id: str,
    requirement_id: str,
    *,
    user_id: int,
) -> str | None:
    """
    Mueve el requisito a 'en_revision' cuando se carga evidencia.

    Conserva la nota del auditor y no pisa estados terminales: si el requisito
    ya fue gestionado o marcado como no aplicable, no se toca. Devuelve el
    estado resultante, o None si no hubo cambio.
    """
    now = utc_now_dt()
    with tenant_connection(tenant_id) as conn:
        actual = conn.execute(
            """
            SELECT status FROM requirement_management
             WHERE tenant_id = %s AND document_id = %s AND requirement_id = %s
            """,
            (tenant_id, document_id, requirement_id),
        ).fetchone()
        anterior = actual["status"] if actual else "pendiente"
        if anterior in {"gestionado", "no_aplica", "en_revision"}:
            return None
        conn.execute(
            """
            INSERT INTO requirement_management
                (tenant_id, document_id, requirement_id, status, note,
                 updated_by, updated_at)
            VALUES (%s, %s, %s, 'en_revision', '', %s, %s)
            ON CONFLICT (tenant_id, document_id, requirement_id)
            DO UPDATE SET status = 'en_revision',
                          updated_by = EXCLUDED.updated_by,
                          updated_at = EXCLUDED.updated_at
            """,
            (tenant_id, document_id, requirement_id, user_id, now),
        )
    return "en_revision"


def delete_document(tenant_id: str, document_id: str):
    document = get_document(tenant_id, document_id)
    if document is None:
        return None
    with tenant_connection(tenant_id) as conn:
        conn.execute(
            "DELETE FROM documents WHERE id = %s AND tenant_id = %s",
            (document_id, tenant_id),
        )
    return document


def add_audit(
    tenant_id: str,
    user_id: int | None,
    action: str,
    entity_type: str,
    entity_id: str | None,
    detail: dict[str, Any] | None = None,
) -> None:
    with tenant_connection(tenant_id) as conn:
        _insert_audit(
            conn,
            tenant_id=tenant_id,
            user_id=user_id,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            detail=detail,
        )


def _insert_audit(
    conn: Connection,
    *,
    tenant_id: str,
    user_id: int | None,
    action: str,
    entity_type: str,
    entity_id: str | None,
    detail: dict[str, Any] | None,
) -> None:
    conn.execute(
        """
        INSERT INTO audit_log
            (tenant_id, user_id, action, entity_type, entity_id, detail_json, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            tenant_id,
            user_id,
            action,
            entity_type,
            entity_id,
            Jsonb(detail or {}),
            utc_now_dt(),
        ),
    )


def add_platform_audit(
    platform_admin_id: int,
    action: str,
    entity_type: str,
    entity_id: str | None,
    detail: dict[str, Any] | None = None,
) -> None:
    with connection() as conn:
        _insert_platform_audit(
            conn,
            platform_admin_id=platform_admin_id,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            detail=detail,
        )


def _insert_platform_audit(
    conn: Connection,
    *,
    platform_admin_id: int,
    action: str,
    entity_type: str,
    entity_id: str | None,
    detail: dict[str, Any] | None,
) -> None:
    conn.execute(
        """
        INSERT INTO platform_audit_log
            (platform_admin_id, action, entity_type, entity_id,
             detail_json, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (
            platform_admin_id,
            action,
            entity_type,
            entity_id,
            Jsonb(detail or {}),
            utc_now_dt(),
        ),
    )
