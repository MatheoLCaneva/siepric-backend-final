"""Casos límite de autenticación, directorio Cognito y configuración."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import replace
from unittest import TestCase, mock

import httpx
import jwt
from botocore.exceptions import ClientError, EndpointConnectionError
from cryptography.hazmat.primitives.asymmetric import rsa

from app import config
from app.cognito_auth import (
    CognitoAuthenticationError,
    CognitoOAuthClient,
    CognitoTokens,
    OAuthTransaction,
    OAuthTransactionCodec,
    RefreshTokenCodec,
    _b64url_decode,
    new_oauth_transaction,
)
from app.cognito_directory import (
    CognitoDirectoryError,
    CognitoUserDirectory,
    CognitoUserNotFound,
)
from app.config import AuthSettings

SETTINGS = AuthSettings(
    mode="cognito",
    public_base_url="https://app.siepric.com.ar",
    cookie_secure=True,
    cognito_region="us-east-1",
    cognito_user_pool_id="us-east-1_pool",
    cognito_client_id="client-123",
    cognito_domain="https://auth.siepric.com.ar",
    require_verified_email=True,
)


def client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code}}, "Operation")


def http_response(status: int, payload=None, *, text: str | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://auth.siepric.com.ar/oauth2/token")
    if text is not None:
        return httpx.Response(status, text=text, request=request)
    return httpx.Response(status, json=payload, request=request)


class CodecEdgeTests(TestCase):
    key = bytes(range(32))

    def test_rejects_non_canonical_or_short_ciphertext(self):
        for value in ("%%%", "QR"):
            with self.subTest(value=value), self.assertRaises(CognitoAuthenticationError):
                _b64url_decode(value)
        with self.assertRaises(CognitoAuthenticationError):
            RefreshTokenCodec(self.key).decrypt("AAAA")
        with self.assertRaises(ValueError):
            RefreshTokenCodec(b"corta")

    def test_refresh_token_requires_value_and_valid_utf8(self):
        codec = RefreshTokenCodec(self.key)
        with self.assertRaises(CognitoAuthenticationError):
            codec.encrypt("")
        raw = codec._codec.encrypt_bytes(b"\xff\xfe")
        with self.assertRaises(CognitoAuthenticationError):
            codec.decrypt(raw)

    def test_transaction_payload_must_be_complete(self):
        codec = OAuthTransactionCodec(self.key)
        incomplete = codec._codec.encrypt_bytes(json.dumps({"state": "s"}).encode())
        with self.assertRaises(CognitoAuthenticationError):
            codec.decode(incomplete)
        short = OAuthTransaction("s", "n", "corto", 1000, "/")
        with self.assertRaisesRegex(CognitoAuthenticationError, "incompleta"):
            codec.decode(codec.encode(short), now=1000)

    def test_new_transaction_sanitizes_destination_and_portal(self):
        transaction, challenge = new_oauth_transaction("https://externo.com", "otro")
        self.assertEqual(("/", "tenant"), (transaction.return_to, transaction.portal))
        self.assertGreaterEqual(len(challenge), 43)


class OAuthClientHttpTests(TestCase):
    def setUp(self):
        self.client = CognitoOAuthClient(SETTINGS)

    def test_authorization_url_carries_pkce_and_callback(self):
        transaction, challenge = new_oauth_transaction("/documentos")
        url = self.client.authorization_url(transaction, challenge)
        self.assertTrue(url.startswith("https://auth.siepric.com.ar/oauth2/authorize?"))
        self.assertIn("code_challenge_method=S256", url)
        self.assertIn("redirect_uri=https%3A%2F%2Fapp.siepric.com.ar%2Fauth%2Fcallback", url)

    def test_exchange_code_returns_tokens(self):
        payload = {"id_token": "i", "access_token": "a", "refresh_token": "r", "expires_in": 3600}
        with mock.patch("app.cognito_auth.httpx.post", return_value=http_response(200, payload)):
            self.assertEqual(CognitoTokens("i", "a", "r", 3600), self.client.exchange_code("c", "v"))

    def test_exchange_code_reports_only_the_error_code(self):
        cases = (
            (http_response(400, {"error": "invalid_grant", "secreto": "x"}), "invalid_grant"),
            (http_response(500, text="<html>"), "sin_cuerpo"),
            (http_response(200, {"id_token": "i"}), "KeyError"),
        )
        for response, expected in cases:
            with self.subTest(expected=expected), \
                    mock.patch("app.cognito_auth.httpx.post", return_value=response):
                with self.assertRaisesRegex(CognitoAuthenticationError, expected) as raised:
                    self.client.exchange_code("c", "v")
                self.assertNotIn("secreto", str(raised.exception))
        with mock.patch("app.cognito_auth.httpx.post", side_effect=httpx.ConnectError("caído")):
            with self.assertRaisesRegex(CognitoAuthenticationError, "ConnectError"):
                self.client.exchange_code("c", "v")

    def test_revocation_reports_success_or_failure(self):
        with mock.patch("app.cognito_auth.httpx.post", return_value=http_response(200, {})):
            self.assertTrue(self.client.revoke_refresh_token("r"))
        with mock.patch("app.cognito_auth.httpx.post", return_value=http_response(400, {})):
            self.assertFalse(self.client.revoke_refresh_token("r"))
        with mock.patch("app.cognito_auth.httpx.post", side_effect=httpx.ReadTimeout("lento")):
            self.assertFalse(self.client.revoke_refresh_token("r"))

    def test_signing_key_rejects_malformed_and_unsupported_tokens(self):
        with self.assertRaisesRegex(CognitoAuthenticationError, "malformado"):
            self.client._signing_key("no-es-un-jwt")
        hs256 = jwt.encode({"sub": "x"}, "secreto-compartido-de-prueba-0123456789", algorithm="HS256")
        with self.assertRaisesRegex(CognitoAuthenticationError, "no permitidos"):
            self.client._signing_key(hs256)
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        rs256 = jwt.encode({"sub": "x"}, key, algorithm="RS256", headers={"kid": "k1"})
        with mock.patch.object(self.client._jwk_client, "get_signing_key_from_jwt",
                               side_effect=RuntimeError("sin red")):
            with self.assertRaisesRegex(CognitoAuthenticationError, "clave del JWT"):
                self.client._signing_key(rs256)


class StaticKeyClient(CognitoOAuthClient):
    def __init__(self, settings, public_key):
        self.settings = settings
        self.public_key = public_key

    def _signing_key(self, token):
        return self.public_key


class TokenClaimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def tokens(self, *, id_claims=None, access_claims=None):
        now = int(time.time())
        base = {"iss": SETTINGS.issuer, "sub": "s", "exp": now + 600, "iat": now}
        id_payload = {**base, "aud": SETTINGS.cognito_client_id, "token_use": "id", "nonce": "n",
                      "email": "persona@entidad.com.ar", "email_verified": True, **(id_claims or {})}
        access_payload = {**base, "token_use": "access", "client_id": SETTINGS.cognito_client_id,
                          **(access_claims or {})}
        encode = lambda payload: jwt.encode(payload, self.key, algorithm="RS256")  # noqa: E731
        return CognitoTokens(encode(id_payload), encode(access_payload), "r", 600)

    def validate(self, settings=SETTINGS, **kwargs):
        return StaticKeyClient(settings, self.key.public_key()).validate_tokens(self.tokens(**kwargs), "n")

    def test_rejects_mismatched_access_tokens(self):
        for claims in ({"token_use": "id"}, {"client_id": "otro"}, {"sub": "otra-persona"}):
            with self.subTest(claims=claims), self.assertRaises(CognitoAuthenticationError):
                self.validate(access_claims=claims)

    def test_identity_reports_federated_provider_and_name(self):
        identity = self.validate(id_claims={"identities": [{"providerName": "AzureAD"}], "name": "Ana Pérez"},
                                 access_claims={"cognito:groups": ["siepric-platform-admins", ""]})
        self.assertEqual("AzureAD", identity.provider)
        self.assertEqual("Ana Pérez", identity.display_name)
        self.assertEqual(("siepric-platform-admins",), identity.groups)

    def test_unverified_email_is_accepted_when_not_required(self):
        relaxed = replace(SETTINGS, require_verified_email=False)
        identity = self.validate(relaxed, id_claims={"email_verified": False, "email": None})
        self.assertIsNone(identity.email)
        self.assertEqual("s", identity.display_name)


class FakeIdp:
    def __init__(self):
        self.create = mock.Mock(return_value={"User": {"Username": "u", "Attributes": []}})
        self.get = mock.Mock(return_value={"UserAttributes": []})
        self.remove = mock.Mock()

    def admin_create_user(self, **kwargs):
        return self.create(**kwargs)

    def admin_get_user(self, **kwargs):
        return self.get(**kwargs)

    def admin_delete_user(self, **kwargs):
        return self.remove(**kwargs)


class DirectoryErrorTests(TestCase):
    def setUp(self):
        self.idp = FakeIdp()
        self.directory = CognitoUserDirectory(SETTINGS, client=self.idp)

    def test_invite_failures_are_translated_and_compensated(self):
        self.idp.create.side_effect = client_error("InternalErrorException")
        with self.assertRaises(CognitoDirectoryError):
            self.directory.invite(email="a@entidad.com.ar", display_name="A")
        self.idp.create.side_effect = EndpointConnectionError(endpoint_url="https://cognito")
        with self.assertRaises(CognitoDirectoryError):
            self.directory.invite(email="a@entidad.com.ar", display_name="A")

        self.idp.create.side_effect = None
        with self.assertRaisesRegex(CognitoDirectoryError, "identificador"):
            self.directory.invite(email="a@entidad.com.ar", display_name="A")
        self.idp.get.side_effect = client_error("InternalErrorException")
        with self.assertRaisesRegex(CognitoDirectoryError, "identificador"):
            self.directory.invite(email="a@entidad.com.ar", display_name="A")
        self.assertEqual(2, self.idp.remove.call_count)

    def test_resend_and_delete_translate_errors(self):
        self.directory.resend("u")
        self.idp.create.side_effect = client_error("UserNotFoundException")
        with self.assertRaises(CognitoUserNotFound):
            self.directory.resend("u")
        for error in (client_error("LimitExceededException"), EndpointConnectionError(endpoint_url="x")):
            self.idp.create.side_effect = error
            with self.subTest(error=type(error).__name__), self.assertRaises(CognitoDirectoryError):
                self.directory.resend("u")

        self.assertTrue(self.directory.delete("u"))
        self.idp.remove.side_effect = client_error("UserNotFoundException")
        self.assertTrue(self.directory.delete("u"))
        self.idp.remove.side_effect = client_error("NotAuthorizedException")
        self.assertFalse(self.directory.delete("u"))
        self.idp.remove.side_effect = EndpointConnectionError(endpoint_url="x")
        self.assertFalse(self.directory.delete("u"))


class SecretsClient:
    def __init__(self, secret: str | None):
        self.secret = secret

    def get_secret_value(self, SecretId):
        return {"SecretString": self.secret} if self.secret is not None else {}

    def generate_db_auth_token(self, **kwargs):
        return "token-iam"


class ConfigurationTests(TestCase):
    def tearDown(self):
        config.get_auth_master_key.cache_clear()
        config._get_secret_database_config.cache_clear()

    def test_auth_settings_validation(self):
        SETTINGS.validate()
        replace(SETTINGS, mode="legacy").validate()
        self.assertTrue(replace(SETTINGS, mode="hybrid").legacy_enabled)
        self.assertEqual("__Host-siepric_oauth", SETTINGS.oauth_cookie_name)
        invalid = (
            replace(SETTINGS, mode="otro"),
            replace(SETTINGS, cognito_client_id=""),
            replace(SETTINGS, public_base_url="http://app"),
            replace(SETTINGS, cognito_domain="auth.siepric.com.ar"),
            replace(SETTINGS, platform_admin_group=""),
        )
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(RuntimeError):
                settings.validate()

    def test_master_key_from_environment_or_secret(self):
        encoded = base64.urlsafe_b64encode(b"m" * 32).decode().rstrip("=")
        with mock.patch.dict("os.environ", {"SIEPRIC_AUTH_MASTER_KEY": encoded}):
            self.assertEqual(b"m" * 32, config.get_auth_master_key())
        config.get_auth_master_key.cache_clear()

        for value in ("***", base64.urlsafe_b64encode(b"corta").decode()):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                config._decode_master_key(value)

        secret = json.dumps({"master_key": encoded})
        with mock.patch.dict("os.environ", {"SIEPRIC_AUTH_MASTER_KEY": ""}), \
                mock.patch.object(config.boto3, "client", return_value=SecretsClient(secret)):
            self.assertEqual(b"m" * 32, config.get_auth_master_key())
        for broken in (None, "{}", "no-json"):
            config.get_auth_master_key.cache_clear()
            with self.subTest(secret=broken), \
                    mock.patch.dict("os.environ", {"SIEPRIC_AUTH_MASTER_KEY": ""}), \
                    mock.patch.object(config.boto3, "client", return_value=SecretsClient(broken)), \
                    self.assertRaises(RuntimeError):
                config.get_auth_master_key()
        config.get_auth_master_key.cache_clear()
        with mock.patch.dict("os.environ", {"SIEPRIC_AUTH_MASTER_KEY": ""}), \
                mock.patch.object(config, "AUTH_SECRET_ID", ""), self.assertRaises(RuntimeError):
            config.get_auth_master_key()

    def test_database_configuration_sources(self):
        with mock.patch.object(config, "DATABASE_URL", "postgresql://u@h/db"):
            self.assertEqual({"conninfo": "postgresql://u@h/db"}, config.get_database_config())

        with mock.patch.multiple(config, DATABASE_URL="", DB_IAM_AUTH=True, DATABASE_HOST="aurora.local"), \
                mock.patch.object(config.boto3, "client", return_value=SecretsClient(None)):
            iam = config.get_database_config()
        self.assertEqual(("aurora.local", "token-iam", "require"), (iam["host"], iam["password"], iam["sslmode"]))
        with mock.patch.multiple(config, DATABASE_URL="", DB_IAM_AUTH=True, DATABASE_HOST=""), \
                self.assertRaises(RuntimeError):
            config.get_database_config()

        secret = json.dumps({"username": "app", "password": "p", "host": "h", "port": "5432", "dbname": "siepric"})
        with mock.patch.multiple(config, DATABASE_URL="", DB_IAM_AUTH=False), \
                mock.patch.object(config.boto3, "client", return_value=SecretsClient(secret)):
            self.assertEqual(5432, config.get_database_config()["port"])
        for broken in (None, json.dumps({"username": "app"})):
            config._get_secret_database_config.cache_clear()
            with self.subTest(secret=broken), \
                    mock.patch.multiple(config, DATABASE_URL="", DB_IAM_AUTH=False), \
                    mock.patch.object(config.boto3, "client", return_value=SecretsClient(broken)), \
                    self.assertRaises(RuntimeError):
                config.get_database_config()
        config._get_secret_database_config.cache_clear()
        with mock.patch.multiple(config, DATABASE_URL="", DB_IAM_AUTH=False, DB_SECRET_ID=""), \
                self.assertRaises(RuntimeError):
            config.get_database_config()
