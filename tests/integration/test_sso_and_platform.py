"""SSO y administración de plataforma con Cognito reemplazado por dobles.

La aplicación corre en modo híbrido: el login local sigue disponible y el
callback OAuth, las cookies de sesión, la validación CSRF, las invitaciones y
el portal de plataforma se ejercitan contra la base real. Solo se sustituye la
comunicación con Cognito (intercambio de código, validación de JWT y API de
usuarios), que ya tiene sus propias pruebas unitarias.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from unittest import mock

from fastapi.testclient import TestClient

from app.cognito_auth import (
    CognitoAuthenticationError,
    CognitoIdentity,
    CognitoTokens,
    OAuthTransactionCodec,
    RefreshTokenCodec,
)
from app.cognito_directory import (
    CognitoDirectoryError,
    CognitoUserAlreadyExists,
    CognitoUserNotFound,
    InvitedCognitoUser,
)
from app.config import AuthSettings, get_auth_master_key
from tests.integration import CHANGED_PASSWORD, NEW_PASSWORD
from tests.integration.harness import IntegrationTestCase, admin_query

HYBRID = AuthSettings(
    mode="hybrid",
    public_base_url="http://testserver",
    cookie_secure=False,
    cognito_region="us-east-1",
    cognito_user_pool_id="us-east-1_PRUEBA",
    cognito_client_id="cliente-prueba",
    cognito_domain="https://auth.siepric.test",
    require_verified_email=True,
)


class FakeCognito:
    def __init__(self) -> None:
        self.identity: CognitoIdentity | None = None
        self.exchange_error: Exception | None = None
        self.revoked: list[str] = []

    def authorization_url(self, transaction, challenge) -> str:
        return f"{HYBRID.cognito_domain}/oauth2/authorize?state={transaction.state}"

    def exchange_code(self, code: str, code_verifier: str) -> CognitoTokens:
        if self.exchange_error:
            raise self.exchange_error
        return CognitoTokens("id-token", "access-token", f"refresh-{code}", 3600)

    def validate_tokens(self, tokens: CognitoTokens, nonce: str) -> CognitoIdentity:
        assert self.identity is not None
        return self.identity

    def managed_logout_url(self) -> str:
        return f"{HYBRID.cognito_domain}/logout"

    def revoke_refresh_token(self, refresh_token: str) -> bool:
        self.revoked.append(refresh_token)
        return True


class FakeDirectory:
    def __init__(self) -> None:
        self.invite_error: Exception | None = None
        self.resend_error: Exception | None = None
        self.resent: list[str] = []
        self.deleted: list[str] = []
        self.revoked: list[str] = []
        self.restored: list[str] = []
        self.removed: list[str] = []
        self.lifecycle_error: Exception | None = None

    def invite(self, *, email: str, display_name: str) -> InvitedCognitoUser:
        if self.invite_error:
            raise self.invite_error
        subject = str(uuid.uuid4())
        return InvitedCognitoUser(provider_username=subject, subject=subject, email=email.lower())

    def resend(self, provider_username: str) -> None:
        if self.resend_error:
            raise self.resend_error
        self.resent.append(provider_username)

    def delete(self, provider_username: str) -> bool:
        self.deleted.append(provider_username)
        return True

    def revoke_access(self, provider_username: str) -> None:
        if self.lifecycle_error:
            raise self.lifecycle_error
        self.revoked.append(provider_username)

    def restore_access(self, provider_username: str) -> None:
        if self.lifecycle_error:
            raise self.lifecycle_error
        self.restored.append(provider_username)

    def remove(self, provider_username: str) -> None:
        if self.lifecycle_error:
            raise self.lifecycle_error
        self.removed.append(provider_username)


def identity(subject: str, email: str, *, groups: tuple[str, ...] = ()) -> CognitoIdentity:
    return CognitoIdentity(
        issuer=HYBRID.issuer,
        subject=subject,
        email=email,
        email_verified=True,
        provider="Cognito",
        expires_at=4_102_444_800,
        display_name=email.split("@")[0],
        groups=groups,
    )


class SsoTestCase(IntegrationTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from app import api_deps, main

        cls.patches = [
            mock.patch.object(main, "AUTH_SETTINGS", HYBRID),
            mock.patch.object(api_deps, "AUTH_SETTINGS", HYBRID),
        ]
        for patch in cls.patches:
            patch.start()
        master_key = get_auth_master_key()
        cls.codec = OAuthTransactionCodec(master_key)
        state = main.app.state
        state.oauth_transactions = cls.codec
        state.refresh_tokens = RefreshTokenCodec(master_key)

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()
        super().tearDownClass()

    def setUp(self):
        from app.main import app

        self.cognito = FakeCognito()
        self.directory = FakeDirectory()
        app.state.cognito = self.cognito
        app.state.cognito_directory = self.directory
        self.browser = TestClient(app, follow_redirects=False)

    def sso_login(self, who: CognitoIdentity, *, portal: str = "tenant", return_to: str = "/brechas"):
        start = self.browser.get("/api/auth/sso/login", params={"return_to": return_to, "portal": portal})
        assert start.status_code == 302, start.text
        transaction = self.codec.decode(start.cookies["siepric_oauth"])
        self.cognito.identity = who
        return self.browser.get("/auth/callback", params={"code": "codigo", "state": transaction.state})

    def csrf(self) -> dict[str, str]:
        return {"X-CSRF-Token": self.browser.cookies["siepric_csrf"]}


class TenantSsoTests(SsoTestCase):
    def invite(self, email: str, role: str = "operative") -> dict:
        response = self.client.post(
            "/api/users/invitations",
            headers=self.auditor_headers,
            json={"email": email, "display_name": "Persona Invitada", "role": role},
        )
        assert response.status_code == 201, response.text
        return response.json()

    def subject_of(self, user_id: int) -> str:
        return admin_query("SELECT subject FROM federated_identities WHERE user_id = %s", (user_id,))[0]["subject"]

    def test_invited_user_signs_in_with_cookies_and_csrf(self):
        invited = self.invite("operativa@entidad.com")
        self.assertEqual("invited", invited["access_status"])

        callback = self.sso_login(identity(self.subject_of(invited["id"]), "operativa@entidad.com"))
        self.assertEqual(303, callback.status_code)
        self.assertEqual("http://testserver/brechas", callback.headers["location"])
        self.assertEqual("no-store", callback.headers["cache-control"])

        me = self.browser.get("/api/auth/me").json()
        self.assertEqual(invited["id"], me["id"])

        without_csrf = self.browser.post("/api/remediations/00000000-0000-4000-8000-000000000000/verify",
                                         json={"decision": "accept"})
        self.assertEqual(403, without_csrf.status_code)

        logout = self.browser.post("/api/auth/logout", headers=self.csrf())
        self.assertEqual(f"{HYBRID.cognito_domain}/logout", logout.json()["logout_url"])
        self.assertEqual(["refresh-codigo"], self.cognito.revoked)
        self.assertEqual(401, self.browser.get("/api/auth/me").status_code)

        accepted = self.client.post(f"/api/users/{invited['id']}/invitation/resend", headers=self.auditor_headers)
        self.assertEqual(409, accepted.status_code)

    def test_callback_failures_redirect_with_a_reason(self):
        self.assertIn("auth_error=cognito_rechazo",
                      self.browser.get("/auth/callback", params={"error": "access_denied"}).headers["location"])
        self.assertIn("auth_error=oauth_vencido",
                      self.browser.get("/auth/callback", params={"code": "c", "state": "s"}).headers["location"])

        self.browser.get("/api/auth/sso/login")
        mismatch = self.browser.get("/auth/callback", params={"code": "c", "state": "otro"})
        self.assertIn("auth_error=token_invalido", mismatch.headers["location"])

        self.cognito.exchange_error = CognitoAuthenticationError("código vencido")
        self.assertIn("auth_error=token_invalido",
                      self.sso_login(identity("x", "x@entidad.com")).headers["location"])
        self.cognito.exchange_error = None

        unknown = self.sso_login(identity(str(uuid.uuid4()), "desconocida@entidad.com"))
        self.assertIn("auth_error=sin_membresia", unknown.headers["location"])

    def test_invitation_errors_are_translated_and_compensated(self):
        payload = {"email": "nueva@entidad.com", "display_name": "Nueva", "role": "operative"}
        self.directory.invite_error = CognitoUserAlreadyExists("existe")
        self.assertEqual(409, self.client.post("/api/users/invitations", headers=self.auditor_headers, json=payload).status_code)
        self.directory.invite_error = CognitoDirectoryError("caído")
        self.assertEqual(503, self.client.post("/api/users/invitations", headers=self.auditor_headers, json=payload).status_code)
        self.directory.invite_error = None

        self.invite("repetida@entidad.com")
        duplicated = self.client.post(
            "/api/users/invitations",
            headers=self.auditor_headers,
            json={"email": "repetida@entidad.com", "display_name": "Otra", "role": "operative"},
        )
        self.assertEqual(409, duplicated.status_code)
        self.assertEqual(1, len(self.directory.deleted))

    def test_pending_invitation_can_be_resent(self):
        invited = self.invite("pendiente@entidad.com")
        url = f"/api/users/{invited['id']}/invitation/resend"

        self.assertEqual({"status": "resent", "user_id": invited["id"]},
                         self.client.post(url, headers=self.auditor_headers).json())
        self.directory.resend_error = CognitoUserNotFound("borrado")
        self.assertEqual(409, self.client.post(url, headers=self.auditor_headers).status_code)
        self.directory.resend_error = CognitoDirectoryError("caído")
        self.assertEqual(503, self.client.post(url, headers=self.auditor_headers).status_code)
        self.directory.resend_error = None

        self.client.patch(f"/api/users/{invited['id']}", headers=self.auditor_headers, json={"is_active": False})
        self.assertEqual(409, self.client.post(url, headers=self.auditor_headers).status_code)
        self.assertEqual(404, self.client.post("/api/users/999999/invitation/resend",
                                               headers=self.auditor_headers).status_code)

    def signed_in(self, email: str) -> dict:
        invited = self.invite(email)
        callback = self.sso_login(identity(self.subject_of(invited["id"]), email))
        assert callback.status_code == 303, callback.text
        return invited

    def test_deactivation_revokes_access_in_the_provider_and_reactivation_restores_it(self):
        invited = self.signed_in("desactivada@entidad.com")
        subject = self.subject_of(invited["id"])
        self.assertEqual(200, self.browser.get("/api/auth/me").status_code)

        off = self.client.patch(f"/api/users/{invited['id']}", headers=self.auditor_headers,
                                json={"is_active": False})
        self.assertEqual(200, off.status_code, off.text)
        self.assertEqual([subject], self.directory.revoked)
        self.assertEqual(401, self.browser.get("/api/auth/me").status_code)
        self.assertIn("auth_error=sin_membresia",
                      self.sso_login(identity(subject, "desactivada@entidad.com")).headers["location"])

        on = self.client.patch(f"/api/users/{invited['id']}", headers=self.auditor_headers,
                               json={"is_active": True})
        self.assertEqual(200, on.status_code, on.text)
        self.assertEqual([subject], self.directory.restored)
        self.assertEqual(303, self.sso_login(identity(subject, "desactivada@entidad.com")).status_code)

    def test_provider_failure_does_not_undo_the_deactivation(self):
        invited = self.invite("proveedor.caido@entidad.com")
        self.directory.lifecycle_error = CognitoDirectoryError("caído")
        try:
            off = self.client.patch(f"/api/users/{invited['id']}", headers=self.auditor_headers,
                                    json={"is_active": False})
        finally:
            self.directory.lifecycle_error = None
        self.assertEqual(200, off.status_code)
        self.assertFalse(off.json()["is_active"])
        audit = admin_query(
            "SELECT detail_json FROM audit_log WHERE action = 'user_updated' AND entity_id = %s "
            "ORDER BY id DESC LIMIT 1", (str(invited["id"]),))
        self.assertFalse(audit[0]["detail_json"]["provider_synced"])

    def test_account_deletion_dissociates_personal_data_and_keeps_history(self):
        invited = self.signed_in("eliminada@entidad.com")
        user_id = invited["id"]
        subject = self.subject_of(user_id)
        admin_query(
            "INSERT INTO audit_log (tenant_id, user_id, action, entity_type, entity_id, detail_json, created_at) "
            "VALUES (%s, %s, 'evidence_uploaded', 'evidence', 'x', '{}'::jsonb, now())",
            (self.tenant_id, user_id),
        )

        deleted = self.client.delete(f"/api/users/{user_id}", headers=self.auditor_headers)
        self.assertEqual(200, deleted.status_code, deleted.text)
        self.assertEqual({"user_id": user_id, "mode": "account_deleted", "provider_synced": True},
                         deleted.json())
        self.assertEqual([subject], self.directory.removed)

        user = admin_query("SELECT username, display_name, password_hash, is_active FROM users WHERE id = %s",
                           (user_id,))[0]
        self.assertEqual(f"usuario-eliminado-{user_id}", user["username"])
        self.assertEqual("Usuario eliminado", user["display_name"])
        self.assertIsNone(user["password_hash"])
        self.assertFalse(user["is_active"])
        self.assertEqual([], admin_query("SELECT 1 FROM federated_identities WHERE user_id = %s", (user_id,)))
        self.assertEqual([], admin_query("SELECT 1 FROM sessions WHERE user_id = %s", (user_id,)))
        membership = admin_query("SELECT is_active FROM tenant_memberships WHERE user_id = %s", (user_id,))
        self.assertEqual([{"is_active": False}], membership)
        self.assertEqual(1, len(admin_query(
            "SELECT 1 FROM audit_log WHERE user_id = %s AND action = 'evidence_uploaded'", (user_id,))))

        self.assertEqual(401, self.browser.get("/api/auth/me").status_code)
        listed = self.client.get("/api/users", headers=self.auditor_headers).json()
        self.assertNotIn(user_id, [item["id"] for item in listed])
        self.assertEqual(404, self.client.delete(f"/api/users/{user_id}", headers=self.auditor_headers).status_code)
        self.assertEqual(409, self.client.patch(f"/api/users/{user_id}", headers=self.auditor_headers,
                                                json={"is_active": True}).status_code)
        self.assertIn("auth_error=sin_membresia",
                      self.sso_login(identity(subject, "eliminada@entidad.com")).headers["location"])
        self.assertEqual(1, len(admin_query(
            "SELECT 1 FROM audit_log WHERE action = 'user_deleted' AND entity_id = %s", (str(user_id),))))

        reinvited = self.invite("eliminada@entidad.com")
        self.assertNotEqual(user_id, reinvited["id"])

    def test_deletion_only_unlinks_a_person_who_operates_in_another_entity(self):
        invited = self.invite("compartida@entidad.com")
        user_id = invited["id"]
        other_tenant = self.create_tenant()
        admin_query(
            "INSERT INTO tenant_memberships (tenant_id, user_id, role, is_active, created_at) "
            "VALUES (%s, %s, 'operative', TRUE, now())",
            (other_tenant, user_id),
        )

        deleted = self.client.delete(f"/api/users/{user_id}", headers=self.auditor_headers)
        self.assertEqual(200, deleted.status_code, deleted.text)
        self.assertEqual("membership_removed", deleted.json()["mode"])

        user = admin_query("SELECT username, is_active FROM users WHERE id = %s", (user_id,))[0]
        self.assertEqual("compartida@entidad.com", user["username"])
        self.assertTrue(user["is_active"])
        memberships = {str(row["tenant_id"]): row["is_active"] for row in admin_query(
            "SELECT tenant_id, is_active FROM tenant_memberships WHERE user_id = %s", (user_id,))}
        self.assertEqual({self.tenant_id: False, other_tenant: True}, memberships)
        self.assertEqual([], admin_query(
            "SELECT 1 FROM federated_identities WHERE user_id = %s AND tenant_id = %s", (user_id, self.tenant_id)))
        self.assertEqual(1, len(admin_query(
            "SELECT 1 FROM audit_log WHERE action = 'user_membership_removed' AND entity_id = %s",
            (str(user_id),))))

    def test_deletion_guards(self):
        own = self.client.delete(f"/api/users/{self.auditor['id']}", headers=self.auditor_headers)
        self.assertEqual(400, own.status_code)
        self.assertEqual(404, self.client.delete("/api/users/999999", headers=self.auditor_headers).status_code)

        invited = self.invite("baja.parcial@entidad.com")
        self.directory.lifecycle_error = CognitoDirectoryError("caído")
        try:
            deleted = self.client.delete(f"/api/users/{invited['id']}", headers=self.auditor_headers)
        finally:
            self.directory.lifecycle_error = None
        self.assertEqual(200, deleted.status_code)
        self.assertFalse(deleted.json()["provider_synced"])

    def test_cognito_only_mode_disables_local_user_management(self):
        from app import api_deps, main

        operative = self.invite("solo.sso@entidad.com")
        auditor = self.invite("auditora.sso@entidad.com", role="auditor")
        cognito_only = replace(HYBRID, mode="cognito")
        with mock.patch.object(main, "AUTH_SETTINGS", cognito_only), \
                mock.patch.object(api_deps, "AUTH_SETTINGS", cognito_only):
            local = self.browser.post("/api/auth/login", json={"username": "x", "password": "y"})
            self.assertEqual(404, local.status_code)
            self.sso_login(identity(self.subject_of(auditor["id"]), "auditora.sso@entidad.com"))
            create = self.browser.post("/api/users", headers=self.csrf(), json={
                "username": "local.user", "display_name": "Local", "role": "operative", "password": NEW_PASSWORD})
            self.assertEqual(409, create.status_code)
            password = self.browser.patch(f"/api/users/{operative['id']}", headers=self.csrf(),
                                          json={"password": CHANGED_PASSWORD})
            self.assertEqual(409, password.status_code)


class PlatformPortalTests(SsoTestCase):
    def platform_login(self, email: str = "plataforma@siepric.com.ar"):
        return self.sso_login(
            identity(str(uuid.uuid4()), email, groups=(HYBRID.platform_admin_group,)),
            portal="platform",
            return_to="/plataforma",
        )

    def test_platform_access_requires_the_admin_group(self):
        denied = self.sso_login(identity(str(uuid.uuid4()), "intruso@siepric.com.ar"), portal="platform")
        self.assertIn("auth_error=platform_forbidden", denied.headers["location"])

        self.platform_login()
        me = self.browser.get("/api/auth/me").json()
        self.assertEqual("platform", me["account_type"])
        self.assertEqual(403, self.browser.get("/api/documents").status_code)
        self.assertEqual(403, self.client.get("/api/platform/organizations", headers=self.auditor_headers).status_code)

        conflict = self.sso_login(
            identity(str(uuid.uuid4()), "plataforma@siepric.com.ar", groups=(HYBRID.platform_admin_group,)),
            portal="platform",
        )
        self.assertIn("auth_error=platform_forbidden", conflict.headers["location"])

    def test_organization_lifecycle(self):
        self.platform_login("operador@siepric.com.ar")
        slug = f"banco-{uuid.uuid4().hex[:8]}"
        created = self.browser.post("/api/platform/organizations", headers=self.csrf(), json={
            "name": "Banco Integración", "slug": slug,
            "admin_email": "admin@banco-integracion.com.ar", "admin_display_name": "Admin Banco"})
        self.assertEqual(201, created.status_code, created.text)
        tenant_id = created.json()["id"]

        listed = self.browser.get("/api/platform/organizations").json()
        self.assertIn(tenant_id, {org["id"] for org in listed})

        duplicated = self.browser.post("/api/platform/organizations", headers=self.csrf(), json={
            "name": "Banco Repetido", "slug": slug,
            "admin_email": "otro@banco-integracion.com.ar", "admin_display_name": "Otro"})
        self.assertEqual(409, duplicated.status_code)
        self.assertEqual(1, len(self.directory.deleted))

        invited = self.browser.post(f"/api/platform/organizations/{tenant_id}/admin-invitations",
                                    headers=self.csrf(), json={"email": "segundo@banco-integracion.com.ar", "display_name": "Segundo"})
        self.assertEqual(201, invited.status_code, invited.text)
        admin_id = next(a["id"] for a in invited.json()["administrators"] if a["email"] == "segundo@banco-integracion.com.ar")
        resend = self.browser.post(f"/api/platform/organizations/{tenant_id}/admins/{admin_id}/invitation/resend",
                                   headers=self.csrf())
        self.assertEqual("resent", resend.json()["status"])

        renamed = self.browser.patch(f"/api/platform/organizations/{tenant_id}", headers=self.csrf(),
                                     json={"name": "Banco Renombrado", "is_active": False})
        self.assertEqual(("Banco Renombrado", False), (renamed.json()["name"], renamed.json()["is_active"]))
        inactive = self.browser.post(f"/api/platform/organizations/{tenant_id}/admin-invitations",
                                     headers=self.csrf(), json={"email": "tercero@banco-integracion.com.ar", "display_name": "Tercero"})
        self.assertEqual(409, inactive.status_code)

        logout = self.browser.post("/api/auth/logout", headers=self.csrf())
        self.assertEqual(200, logout.status_code)

    def test_platform_errors(self):
        self.platform_login("errores@siepric.com.ar")
        unknown = "00000000-0000-4000-8000-000000000000"
        self.assertEqual(404, self.browser.patch(f"/api/platform/organizations/{unknown}", headers=self.csrf(),
                                                 json={"name": "Nada"}).status_code)
        self.assertEqual(404, self.browser.post(f"/api/platform/organizations/{unknown}/admin-invitations",
                                                headers=self.csrf(),
                                                json={"email": "x@banco-integracion.com.ar", "display_name": "Equis"}).status_code)
        self.assertEqual(404, self.browser.post(f"/api/platform/organizations/{unknown}/admins/1/invitation/resend",
                                                headers=self.csrf()).status_code)
        body = {"name": "Banco Falla", "slug": f"falla-{uuid.uuid4().hex[:6]}",
                "admin_email": "falla@banco-integracion.com.ar", "admin_display_name": "Falla"}
        for error, status in ((CognitoUserAlreadyExists("existe"), 409), (CognitoDirectoryError("caído"), 503)):
            self.directory.invite_error = error
            self.assertEqual(status, self.browser.post("/api/platform/organizations",
                                                       headers=self.csrf(), json=body).status_code)
        self.directory.invite_error = None

        tenant = self.browser.post("/api/platform/organizations", headers=self.csrf(), json=body).json()
        for error, status in ((CognitoUserAlreadyExists("existe"), 409), (CognitoDirectoryError("caído"), 503)):
            self.directory.invite_error = error
            response = self.browser.post(f"/api/platform/organizations/{tenant['id']}/admin-invitations",
                                         headers=self.csrf(), json={"email": "dos@banco-integracion.com.ar", "display_name": "Dos"})
            self.assertEqual(status, response.status_code)
        self.directory.invite_error = None
        duplicated = self.browser.post(f"/api/platform/organizations/{tenant['id']}/admin-invitations",
                                       headers=self.csrf(), json={"email": "falla@banco-integracion.com.ar", "display_name": "Falla"})
        self.assertEqual(409, duplicated.status_code)
