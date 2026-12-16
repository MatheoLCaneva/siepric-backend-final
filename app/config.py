from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import boto3

ROOT_DIR = Path(__file__).resolve().parents[1]

SESSION_HOURS = int(os.getenv("SIEPRIC_SESSION_HOURS", "12"))
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

AUTH_MODE = os.getenv("SIEPRIC_AUTH_MODE", "legacy").strip().lower()
PUBLIC_BASE_URL = (
    os.getenv("SIEPRIC_PUBLIC_BASE_URL", "http://127.0.0.1:5173").strip().rstrip("/")
)
AUTH_SECRET_ID = os.getenv("SIEPRIC_AUTH_SECRET_ID", "siepric/auth/session").strip()
COOKIE_SECURE = os.getenv("SIEPRIC_COOKIE_SECURE", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
COGNITO_REGION = os.getenv("SIEPRIC_COGNITO_REGION", AWS_REGION).strip()
COGNITO_USER_POOL_ID = os.getenv("SIEPRIC_COGNITO_USER_POOL_ID", "").strip()
COGNITO_CLIENT_ID = os.getenv("SIEPRIC_COGNITO_CLIENT_ID", "").strip()
COGNITO_DOMAIN = os.getenv("SIEPRIC_COGNITO_DOMAIN", "").strip().rstrip("/")
COGNITO_REQUIRE_VERIFIED_EMAIL = os.getenv(
    "SIEPRIC_COGNITO_REQUIRE_VERIFIED_EMAIL", "true"
).strip().lower() in {"1", "true", "yes", "on"}
PLATFORM_ADMIN_GROUP = os.getenv(
    "SIEPRIC_PLATFORM_ADMIN_GROUP", "siepric-platform-admins"
).strip()

DB_SECRET_ID = os.getenv("SIEPRIC_DB_SECRET_ID", "siepric/rds/app").strip()
DATABASE_URL = os.getenv("SIEPRIC_DATABASE_URL", "").strip()
DATABASE_HOST = os.getenv("SIEPRIC_DATABASE_HOST", "").strip()
DATABASE_PORT = int(os.getenv("SIEPRIC_DATABASE_PORT", "5432"))
DATABASE_NAME = os.getenv("SIEPRIC_DATABASE_NAME", "siepric").strip()
DATABASE_USER = os.getenv("SIEPRIC_DATABASE_USER", "siepric_app").strip()
DB_IAM_AUTH = os.getenv("SIEPRIC_DB_IAM_AUTH", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

MODEL_BUCKET = os.getenv("SIEPRIC_MODEL_BUCKET", "").strip()
MODEL_KEY = os.getenv(
    "SIEPRIC_MODEL_KEY",
    "models/v0.9.0/siepric_nlp.joblib",
).strip()
MODEL_SHA256 = os.getenv("SIEPRIC_MODEL_SHA256", "").strip().lower()
MODEL_PATH = Path(
    os.getenv(
        "SIEPRIC_MODEL_PATH",
        str(ROOT_DIR / "artifacts" / "siepric_nlp.joblib"),
    )
)

# Modelo de priorización de brechas (separado del NLP).
PRIORITY_MODEL_BUCKET = os.getenv("SIEPRIC_PRIORITY_MODEL_BUCKET", MODEL_BUCKET).strip()
PRIORITY_MODEL_KEY = os.getenv(
    "SIEPRIC_PRIORITY_MODEL_KEY",
    "models/prioritization/v1.2.0/prioritization.joblib",
).strip()
PRIORITY_MODEL_SHA256 = os.getenv("SIEPRIC_PRIORITY_MODEL_SHA256", "").strip().lower()
PRIORITY_MODEL_PATH = Path(
    os.getenv(
        "SIEPRIC_PRIORITY_MODEL_PATH",
        str(ROOT_DIR / "artifacts" / "prioritization.joblib"),
    )
)

DATA_BUCKET = os.getenv("SIEPRIC_DATA_BUCKET", "").strip()
# Orígenes a los que el navegador sube archivos con URL prefirmadas (CSP connect-src).
UPLOAD_CONNECT_SRC = (
    f"https://{DATA_BUCKET}.s3.amazonaws.com https://{DATA_BUCKET}.s3.{AWS_REGION}.amazonaws.com"
    if DATA_BUCKET
    else ""
)
FRONTEND_BUCKET = os.getenv("SIEPRIC_FRONTEND_BUCKET", "").strip()

PROCESSING_QUEUE_URL = os.getenv("SIEPRIC_PROCESSING_QUEUE_URL", "").strip()


@dataclass(frozen=True)
class AuthSettings:
    mode: str
    public_base_url: str
    cookie_secure: bool
    cognito_region: str
    cognito_user_pool_id: str
    cognito_client_id: str
    cognito_domain: str
    require_verified_email: bool
    platform_admin_group: str = "siepric-platform-admins"

    @property
    def sso_enabled(self) -> bool:
        return self.mode in {"hybrid", "cognito"}

    @property
    def legacy_enabled(self) -> bool:
        return self.mode in {"legacy", "hybrid"}

    @property
    def issuer(self) -> str:
        return (
            f"https://cognito-idp.{self.cognito_region}.amazonaws.com/"
            f"{self.cognito_user_pool_id}"
        )

    @property
    def jwks_url(self) -> str:
        return f"{self.issuer}/.well-known/jwks.json"

    @property
    def callback_url(self) -> str:
        return f"{self.public_base_url}/auth/callback"

    @property
    def logout_url(self) -> str:
        return self.public_base_url

    @property
    def session_cookie_name(self) -> str:
        return "__Host-siepric_session" if self.cookie_secure else "siepric_session"

    @property
    def csrf_cookie_name(self) -> str:
        return "__Host-siepric_csrf" if self.cookie_secure else "siepric_csrf"

    @property
    def oauth_cookie_name(self) -> str:
        return "__Host-siepric_oauth" if self.cookie_secure else "siepric_oauth"

    def validate(self) -> None:
        if self.mode not in {"legacy", "hybrid", "cognito"}:
            raise RuntimeError("SIEPRIC_AUTH_MODE debe ser legacy, hybrid o cognito")
        if not self.sso_enabled:
            return

        missing = [
            name
            for name, value in {
                "SIEPRIC_PUBLIC_BASE_URL": self.public_base_url,
                "SIEPRIC_COGNITO_USER_POOL_ID": self.cognito_user_pool_id,
                "SIEPRIC_COGNITO_CLIENT_ID": self.cognito_client_id,
                "SIEPRIC_COGNITO_DOMAIN": self.cognito_domain,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Faltan variables de autenticación: " + ", ".join(missing)
            )
        if self.cookie_secure and not self.public_base_url.startswith("https://"):
            raise RuntimeError(
                "SIEPRIC_PUBLIC_BASE_URL debe usar HTTPS cuando las cookies son Secure"
            )
        if not self.cognito_domain.startswith("https://"):
            raise RuntimeError("SIEPRIC_COGNITO_DOMAIN debe comenzar con https://")
        if not self.platform_admin_group:
            raise RuntimeError("SIEPRIC_PLATFORM_ADMIN_GROUP no puede estar vacío")


@lru_cache(maxsize=1)
def get_auth_settings() -> AuthSettings:
    settings = AuthSettings(
        mode=AUTH_MODE,
        public_base_url=PUBLIC_BASE_URL,
        cookie_secure=COOKIE_SECURE,
        cognito_region=COGNITO_REGION,
        cognito_user_pool_id=COGNITO_USER_POOL_ID,
        cognito_client_id=COGNITO_CLIENT_ID,
        cognito_domain=COGNITO_DOMAIN,
        require_verified_email=COGNITO_REQUIRE_VERIFIED_EMAIL,
        platform_admin_group=PLATFORM_ADMIN_GROUP,
    )
    settings.validate()
    return settings


def _decode_master_key(encoded: str) -> bytes:
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        key = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise RuntimeError(
            "La clave maestra de autenticación no es Base64 URL válida"
        ) from exc
    if len(key) != 32:
        raise RuntimeError(
            "La clave maestra de autenticación debe tener exactamente 32 bytes"
        )
    return key


@lru_cache(maxsize=1)
def get_auth_master_key() -> bytes:
    local_value = os.getenv("SIEPRIC_AUTH_MASTER_KEY", "").strip()
    if local_value:
        return _decode_master_key(local_value)

    if not AUTH_SECRET_ID:
        raise RuntimeError("No se configuró SIEPRIC_AUTH_SECRET_ID")

    client = boto3.client("secretsmanager", region_name=AWS_REGION)
    response = client.get_secret_value(SecretId=AUTH_SECRET_ID)
    secret_raw = response.get("SecretString")
    if not secret_raw:
        raise RuntimeError(f"El secreto {AUTH_SECRET_ID} no contiene SecretString")
    try:
        secret = json.loads(secret_raw)
        encoded = str(secret["master_key"]).strip()
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"El secreto {AUTH_SECRET_ID} debe contener el campo master_key"
        ) from exc
    return _decode_master_key(encoded)


def get_database_config() -> dict[str, Any]:
    if DATABASE_URL:
        return {"conninfo": DATABASE_URL}

    if DB_IAM_AUTH:
        if not DATABASE_HOST:
            raise RuntimeError(
                "SIEPRIC_DATABASE_HOST es obligatorio cuando se usa IAM DB Auth"
            )

        client = boto3.client("rds", region_name=AWS_REGION)
        token = client.generate_db_auth_token(
            DBHostname=DATABASE_HOST,
            Port=DATABASE_PORT,
            DBUsername=DATABASE_USER,
            Region=AWS_REGION,
        )
        return {
            "host": DATABASE_HOST,
            "port": DATABASE_PORT,
            "dbname": DATABASE_NAME,
            "user": DATABASE_USER,
            "password": token,
            "sslmode": "require",
            "connect_timeout": 35,
            "application_name": "siepric-api",
        }

    return _get_secret_database_config()


@lru_cache(maxsize=1)
def _get_secret_database_config() -> dict[str, Any]:

    if not DB_SECRET_ID:
        raise RuntimeError(
            "No se configuró SIEPRIC_DB_SECRET_ID ni SIEPRIC_DATABASE_URL"
        )

    client = boto3.client("secretsmanager", region_name=AWS_REGION)
    response = client.get_secret_value(SecretId=DB_SECRET_ID)
    secret_raw = response.get("SecretString")

    if not secret_raw:
        raise RuntimeError(f"El secreto {DB_SECRET_ID} no contiene SecretString")

    secret = json.loads(secret_raw)
    required = {"username", "password", "host", "port", "dbname"}
    missing = required.difference(secret)

    if missing:
        raise RuntimeError(
            "Faltan campos en el secreto PostgreSQL: " + ", ".join(sorted(missing))
        )

    return {
        "host": secret["host"],
        "port": int(secret["port"]),
        "dbname": secret["dbname"],
        "user": secret["username"],
        "password": secret["password"],
        "sslmode": "require",
        "connect_timeout": 35,
        "application_name": "siepric-api",
    }
