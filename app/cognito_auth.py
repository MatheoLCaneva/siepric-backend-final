from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from jwt import PyJWKClient

from .config import AuthSettings

OAUTH_TRANSACTION_TTL_SECONDS = 10 * 60
JWT_CLOCK_SKEW_SECONDS = 60


class CognitoAuthenticationError(Exception):
    """Error de autenticación que no debe exponer tokens ni respuestas internas."""


@dataclass(frozen=True)
class OAuthTransaction:
    state: str
    nonce: str
    code_verifier: str
    issued_at: int
    return_to: str
    portal: str = "tenant"


@dataclass(frozen=True)
class CognitoTokens:
    id_token: str
    access_token: str
    refresh_token: str
    expires_in: int


@dataclass(frozen=True)
class CognitoIdentity:
    issuer: str
    subject: str
    email: str | None
    email_verified: bool
    provider: str
    expires_at: int
    display_name: str
    groups: tuple[str, ...]


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padded = value + "=" * (-len(value) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise CognitoAuthenticationError("Contenido de autenticación inválido") from exc
    # Base64 admite representaciones no canónicas con bits finales ignorados.
    # Rechazarlas evita que un valor alterado sea aceptado como equivalente.
    if _b64url_encode(decoded) != value:
        raise CognitoAuthenticationError("Contenido de autenticación inválido")
    return decoded


def _derive_key(master_key: bytes, purpose: bytes) -> bytes:
    return hmac.new(master_key, purpose, hashlib.sha256).digest()


def safe_return_path(value: str | None) -> str:
    candidate = (value or "/").strip()
    parsed = urlsplit(candidate)
    if (
        not candidate.startswith("/")
        or candidate.startswith("//")
        or "\\" in candidate
        or parsed.scheme
        or parsed.netloc
        or any(ord(char) < 32 for char in candidate)
    ):
        return "/"
    return candidate


def safe_portal(value: str | None) -> str:
    return "platform" if value == "platform" else "tenant"


def new_pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def new_oauth_transaction(
    return_to: str | None = None,
    portal: str | None = None,
) -> tuple[OAuthTransaction, str]:
    verifier, challenge = new_pkce_pair()
    transaction = OAuthTransaction(
        state=secrets.token_urlsafe(32),
        nonce=secrets.token_urlsafe(32),
        code_verifier=verifier,
        issued_at=int(time.time()),
        return_to=safe_return_path(return_to),
        portal=safe_portal(portal),
    )
    return transaction, challenge


class EncryptedValueCodec:
    def __init__(self, master_key: bytes, purpose: bytes):
        if len(master_key) != 32:
            raise ValueError("master_key debe tener 32 bytes")
        self._key = _derive_key(master_key, purpose)
        self._aad = b"siepric:" + purpose + b":v1"

    def encrypt_bytes(self, cleartext: bytes) -> str:
        nonce = secrets.token_bytes(12)
        encrypted = AESGCM(self._key).encrypt(nonce, cleartext, self._aad)
        return _b64url_encode(nonce + encrypted)

    def decrypt_bytes(self, encoded: str) -> bytes:
        raw = _b64url_decode(encoded)
        if len(raw) < 29:
            raise CognitoAuthenticationError("Contenido de autenticación inválido")
        try:
            return AESGCM(self._key).decrypt(raw[:12], raw[12:], self._aad)
        except Exception as exc:
            raise CognitoAuthenticationError(
                "Contenido de autenticación alterado o vencido"
            ) from exc


class OAuthTransactionCodec:
    def __init__(self, master_key: bytes):
        self._codec = EncryptedValueCodec(master_key, b"oauth-transaction")

    def encode(self, transaction: OAuthTransaction) -> str:
        payload = {
            "state": transaction.state,
            "nonce": transaction.nonce,
            "code_verifier": transaction.code_verifier,
            "issued_at": transaction.issued_at,
            "return_to": transaction.return_to,
            "portal": safe_portal(transaction.portal),
        }
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return self._codec.encrypt_bytes(serialized)

    def decode(self, encoded: str, *, now: int | None = None) -> OAuthTransaction:
        try:
            payload = json.loads(self._codec.decrypt_bytes(encoded))
            transaction = OAuthTransaction(
                state=str(payload["state"]),
                nonce=str(payload["nonce"]),
                code_verifier=str(payload["code_verifier"]),
                issued_at=int(payload["issued_at"]),
                return_to=safe_return_path(str(payload.get("return_to", "/"))),
                portal=safe_portal(str(payload.get("portal", "tenant"))),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise CognitoAuthenticationError("Transacción OAuth inválida") from exc

        current_time = int(time.time()) if now is None else now
        age = current_time - transaction.issued_at
        if age < -JWT_CLOCK_SKEW_SECONDS or age > OAUTH_TRANSACTION_TTL_SECONDS:
            raise CognitoAuthenticationError("La transacción OAuth venció")
        if (
            not transaction.state
            or not transaction.nonce
            or len(transaction.code_verifier) < 43
        ):
            raise CognitoAuthenticationError("Transacción OAuth incompleta")
        return transaction


class RefreshTokenCodec:
    def __init__(self, master_key: bytes):
        self._codec = EncryptedValueCodec(master_key, b"refresh-token")

    def encrypt(self, token: str) -> str:
        if not token:
            raise CognitoAuthenticationError("Cognito no entregó refresh_token")
        return self._codec.encrypt_bytes(token.encode("utf-8"))

    def decrypt(self, encoded: str) -> str:
        try:
            return self._codec.decrypt_bytes(encoded).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CognitoAuthenticationError("Refresh token cifrado inválido") from exc


class CognitoOAuthClient:
    def __init__(self, settings: AuthSettings):
        self.settings = settings
        self._jwk_client = PyJWKClient(
            settings.jwks_url,
            cache_keys=True,
            cache_jwk_set=True,
            lifespan=300,
            timeout=10,
        )

    def authorization_url(
        self,
        transaction: OAuthTransaction,
        code_challenge: str,
    ) -> str:
        query = urlencode(
            {
                "client_id": self.settings.cognito_client_id,
                "response_type": "code",
                "scope": "openid email profile",
                "redirect_uri": self.settings.callback_url,
                "state": transaction.state,
                "nonce": transaction.nonce,
                "code_challenge_method": "S256",
                "code_challenge": code_challenge,
            }
        )
        return f"{self.settings.cognito_domain}/oauth2/authorize?{query}"

    def exchange_code(self, code: str, code_verifier: str) -> CognitoTokens:
        try:
            response = httpx.post(
                f"{self.settings.cognito_domain}/oauth2/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": self.settings.cognito_client_id,
                    "code": code,
                    "redirect_uri": self.settings.callback_url,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
                timeout=10.0,
                follow_redirects=False,
            )
            if response.status_code >= 400:
                # Cognito devuelve {"error": "invalid_grant" | "invalid_client" | ...}.
                # Se conserva solo el código de error, nunca el cuerpo completo.
                try:
                    error_code = str(response.json().get("error", "desconocido"))
                except ValueError:
                    error_code = "sin_cuerpo"
                raise CognitoAuthenticationError(
                    f"Cognito rechazó el intercambio del código (HTTP {response.status_code}, {error_code})"
                )
            payload = response.json()
            return CognitoTokens(
                id_token=str(payload["id_token"]),
                access_token=str(payload["access_token"]),
                refresh_token=str(payload["refresh_token"]),
                expires_in=int(payload["expires_in"]),
            )
        except (
            httpx.HTTPError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise CognitoAuthenticationError(
                f"Cognito no pudo completar el intercambio del código ({type(exc).__name__})"
            ) from exc

    def _signing_key(self, token: str):
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise CognitoAuthenticationError("JWT malformado") from exc
        if header.get("alg") != "RS256" or not header.get("kid"):
            raise CognitoAuthenticationError("Algoritmo o clave JWT no permitidos")
        try:
            return self._jwk_client.get_signing_key_from_jwt(token).key
        except Exception as exc:
            raise CognitoAuthenticationError(
                "No se pudo validar la clave del JWT"
            ) from exc

    def validate_tokens(
        self, tokens: CognitoTokens, expected_nonce: str
    ) -> CognitoIdentity:
        required = ["iss", "sub", "exp", "iat", "token_use"]
        try:
            id_claims: dict[str, Any] = jwt.decode(
                tokens.id_token,
                self._signing_key(tokens.id_token),
                algorithms=["RS256"],
                audience=self.settings.cognito_client_id,
                issuer=self.settings.issuer,
                leeway=JWT_CLOCK_SKEW_SECONDS,
                options={"require": required + ["aud", "nonce"]},
            )
            access_claims: dict[str, Any] = jwt.decode(
                tokens.access_token,
                self._signing_key(tokens.access_token),
                algorithms=["RS256"],
                issuer=self.settings.issuer,
                leeway=JWT_CLOCK_SKEW_SECONDS,
                options={
                    "require": required + ["client_id"],
                    "verify_aud": False,
                },
            )
        except jwt.PyJWTError as exc:
            raise CognitoAuthenticationError(
                f"Firma o claims del JWT inválidos ({type(exc).__name__})"
            ) from exc

        if id_claims.get("token_use") != "id":
            raise CognitoAuthenticationError("Se esperaba un ID token")
        if access_claims.get("token_use") != "access":
            raise CognitoAuthenticationError("Se esperaba un access token")
        if access_claims.get("client_id") != self.settings.cognito_client_id:
            raise CognitoAuthenticationError("El access token pertenece a otro cliente")
        if not hmac.compare_digest(str(id_claims.get("nonce", "")), expected_nonce):
            raise CognitoAuthenticationError("Nonce OAuth inválido")
        if id_claims.get("sub") != access_claims.get("sub"):
            raise CognitoAuthenticationError(
                "Los tokens pertenecen a identidades distintas"
            )

        email = id_claims.get("email")
        email_verified = id_claims.get("email_verified") is True
        if self.settings.require_verified_email and not email_verified:
            raise CognitoAuthenticationError(
                "La identidad no tiene un email verificado"
            )

        provider = "cognito"
        identities = id_claims.get("identities")
        if (
            isinstance(identities, list)
            and identities
            and isinstance(identities[0], dict)
        ):
            provider = str(identities[0].get("providerName") or "federated")

        groups_raw = id_claims.get("cognito:groups") or access_claims.get(
            "cognito:groups"
        )
        groups = (
            tuple(str(group) for group in groups_raw if group)
            if isinstance(groups_raw, list)
            else ()
        )
        display_name = str(id_claims.get("name") or email or id_claims["sub"]).strip()

        return CognitoIdentity(
            issuer=str(id_claims["iss"]),
            subject=str(id_claims["sub"]),
            email=str(email) if email else None,
            email_verified=email_verified,
            provider=provider,
            expires_at=int(id_claims["exp"]),
            display_name=display_name,
            groups=groups,
        )

    def revoke_refresh_token(self, refresh_token: str) -> bool:
        try:
            response = httpx.post(
                f"{self.settings.cognito_domain}/oauth2/revoke",
                data={
                    "token": refresh_token,
                    "client_id": self.settings.cognito_client_id,
                },
                timeout=10.0,
                follow_redirects=False,
            )
            return 200 <= response.status_code < 300
        except httpx.HTTPError:
            return False

    def managed_logout_url(self) -> str:
        query = urlencode(
            {
                "client_id": self.settings.cognito_client_id,
                "logout_uri": self.settings.logout_url,
            }
        )
        return f"{self.settings.cognito_domain}/logout?{query}"
