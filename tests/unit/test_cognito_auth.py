import time
from unittest import TestCase
from urllib.parse import parse_qs, urlsplit

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from app.cognito_auth import (
    CognitoAuthenticationError,
    CognitoOAuthClient,
    CognitoTokens,
    OAuthTransaction,
    OAuthTransactionCodec,
    RefreshTokenCodec,
    new_pkce_pair,
    safe_return_path,
)
from app.config import AuthSettings


class StaticKeyCognitoClient(CognitoOAuthClient):
    def __init__(self, settings: AuthSettings, public_key):
        self.settings = settings
        self.public_key = public_key

    def _signing_key(self, token: str):
        return self.public_key


class OAuthSecurityTest(TestCase):
    def setUp(self):
        self.master_key = bytes(range(32))

    def test_pkce_uses_s256_and_a_long_verifier(self):
        verifier, challenge = new_pkce_pair()

        self.assertGreaterEqual(len(verifier), 43)
        self.assertGreaterEqual(len(challenge), 43)
        self.assertNotEqual(verifier, challenge)

    def test_oauth_transaction_is_encrypted_and_expires(self):
        codec = OAuthTransactionCodec(self.master_key)
        transaction = OAuthTransaction(
            state="state-value",
            nonce="nonce-value",
            code_verifier="v" * 64,
            issued_at=1_000,
            return_to="/documents",
            portal="platform",
        )
        encoded = codec.encode(transaction)

        self.assertNotIn("state-value", encoded)
        self.assertEqual(transaction, codec.decode(encoded, now=1_100))
        with self.assertRaises(CognitoAuthenticationError):
            codec.decode(encoded[:-1] + ("A" if encoded[-1] != "A" else "B"), now=1_100)
        with self.assertRaises(CognitoAuthenticationError):
            codec.decode(encoded, now=2_000)

    def test_refresh_token_is_not_stored_in_plaintext(self):
        codec = RefreshTokenCodec(self.master_key)
        encrypted = codec.encrypt("refresh-token-value")

        self.assertNotIn("refresh-token-value", encrypted)
        self.assertEqual("refresh-token-value", codec.decrypt(encrypted))

    def test_return_path_rejects_external_redirects(self):
        self.assertEqual("/documents/1", safe_return_path("/documents/1"))
        for unsafe in (
            "https://evil.example",
            "//evil.example",
            "/\\evil",
            "javascript:x",
        ):
            with self.subTest(unsafe=unsafe):
                self.assertEqual("/", safe_return_path(unsafe))

    def test_oauth_transaction_defaults_to_the_tenant_portal(self):
        codec = OAuthTransactionCodec(self.master_key)
        transaction = OAuthTransaction(
            state="state-value",
            nonce="nonce-value",
            code_verifier="v" * 64,
            issued_at=1_000,
            return_to="/",
        )

        decoded = codec.decode(codec.encode(transaction), now=1_100)

        self.assertEqual("tenant", decoded.portal)


class CognitoJwtValidationTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.public_key = cls.private_key.public_key()

    def setUp(self):
        self.settings = AuthSettings(
            mode="cognito",
            public_base_url="https://app.example",
            cookie_secure=True,
            cognito_region="us-east-1",
            cognito_user_pool_id="us-east-1_example",
            cognito_client_id="client-123",
            cognito_domain="https://example.auth.us-east-1.amazoncognito.com",
            require_verified_email=True,
        )
        self.client = StaticKeyCognitoClient(self.settings, self.public_key)
        self.now = int(time.time())

    def _tokens(self, **id_overrides):
        subject = str(id_overrides.pop("sub", "subject-123"))
        id_claims = {
            "iss": self.settings.issuer,
            "sub": subject,
            "aud": self.settings.cognito_client_id,
            "exp": self.now + 600,
            "iat": self.now,
            "token_use": "id",
            "nonce": "expected-nonce",
            "email": "admin@entidad.test",
            "email_verified": True,
        }
        id_claims.update(id_overrides)
        access_claims = {
            "iss": self.settings.issuer,
            "sub": subject,
            "client_id": self.settings.cognito_client_id,
            "exp": self.now + 600,
            "iat": self.now,
            "token_use": "access",
        }
        return CognitoTokens(
            id_token=jwt.encode(id_claims, self.private_key, algorithm="RS256"),
            access_token=jwt.encode(access_claims, self.private_key, algorithm="RS256"),
            refresh_token="opaque-refresh",
            expires_in=600,
        )

    def test_validates_signature_issuer_audience_type_and_nonce(self):
        identity = self.client.validate_tokens(self._tokens(), "expected-nonce")

        self.assertEqual("subject-123", identity.subject)
        self.assertEqual(self.settings.issuer, identity.issuer)
        self.assertTrue(identity.email_verified)

    def test_reads_the_signed_cognito_groups(self):
        identity = self.client.validate_tokens(
            self._tokens(**{"cognito:groups": ["siepric-platform-admins"]}),
            "expected-nonce",
        )

        self.assertEqual(("siepric-platform-admins",), identity.groups)

    def test_rejects_expired_false_issuer_and_false_audience(self):
        invalid_claims = (
            {"exp": self.now - 300},
            {"iss": "https://issuer.example/otro-pool"},
            {"aud": "otro-cliente"},
            {"token_use": "access"},
        )
        for overrides in invalid_claims:
            with self.subTest(overrides=overrides):
                with self.assertRaises(CognitoAuthenticationError):
                    self.client.validate_tokens(
                        self._tokens(**overrides), "expected-nonce"
                    )

    def test_rejects_wrong_nonce_and_unverified_email(self):
        with self.assertRaises(CognitoAuthenticationError):
            self.client.validate_tokens(self._tokens(), "other-nonce")
        with self.assertRaises(CognitoAuthenticationError):
            self.client.validate_tokens(
                self._tokens(email_verified=False),
                "expected-nonce",
            )

    def test_logout_uses_the_exact_allowed_url(self):
        query = parse_qs(urlsplit(self.client.managed_logout_url()).query)

        self.assertEqual([self.settings.cognito_client_id], query["client_id"])
        self.assertEqual([self.settings.public_base_url], query["logout_uri"])
