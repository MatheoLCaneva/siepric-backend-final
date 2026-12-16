"""Inmutabilidad de audit_log y platform_audit_log (migración 011).

Se verifica contra PostgreSQL real con las dos identidades que importan: el rol
de la aplicación (siepric_app), que es con el que corre la API, y el dueño del
esquema, que no tiene restricciones de privilegios pero sí está alcanzado por
los disparadores.
"""

from __future__ import annotations

import uuid

import psycopg

from tests.integration.harness import IntegrationTestCase, admin_query


class AuditImmutabilityTest(IntegrationTestCase):
    def setUp(self) -> None:
        self.tenant_id = self.create_tenant()
        self.event_id = admin_query(
            "INSERT INTO audit_log (tenant_id, user_id, action, entity_type, entity_id, detail_json, created_at) "
            "VALUES (%s, NULL, 'evaluation_completed', 'evaluation_run', 'r-1', '{}'::jsonb, now()) RETURNING id",
            (self.tenant_id,),
        )[0]["id"]

    def _as_app(self, sql: str, params: tuple) -> None:
        from app.database import tenant_connection

        with tenant_connection(self.tenant_id) as conn:
            conn.execute(sql, params)

    def _event_count(self) -> int:
        return len(admin_query("SELECT 1 FROM audit_log WHERE id = %s", (self.event_id,)))

    def test_the_application_can_still_append_and_read_events(self):
        from app.database import tenant_connection

        with tenant_connection(self.tenant_id) as conn:
            conn.execute(
                "INSERT INTO audit_log (tenant_id, user_id, action, entity_type, entity_id, detail_json, created_at) "
                "VALUES (%s, NULL, 'gap_created', 'gap', 'g-1', '{}'::jsonb, now())",
                (self.tenant_id,),
            )
            rows = conn.execute(
                "SELECT action FROM audit_log WHERE tenant_id = %s ORDER BY id", (self.tenant_id,)
            ).fetchall()
        self.assertEqual(["evaluation_completed", "gap_created"], [row["action"] for row in rows])

    def test_the_application_role_cannot_modify_or_delete_events(self):
        statements = (
            ("UPDATE audit_log SET action = 'alterada' WHERE id = %s", (self.event_id,)),
            ("DELETE FROM audit_log WHERE id = %s", (self.event_id,)),
            ("TRUNCATE audit_log", ()),
            ("UPDATE platform_audit_log SET action = 'alterada'", ()),
            ("DELETE FROM platform_audit_log", ()),
        )
        for sql, params in statements:
            with self.subTest(sql=sql):
                with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                    self._as_app(sql, params)
        self.assertEqual(1, self._event_count())

    def test_the_schema_owner_is_stopped_by_the_triggers(self):
        statements = (
            ("UPDATE audit_log SET action = 'alterada' WHERE id = %s", (self.event_id,)),
            ("DELETE FROM audit_log WHERE id = %s", (self.event_id,)),
            ("TRUNCATE audit_log", ()),
        )
        for sql, params in statements:
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(psycopg.errors.IntegrityConstraintViolation, "inmutable"):
                    admin_query(sql, params)
        stored = admin_query("SELECT action FROM audit_log WHERE id = %s", (self.event_id,))
        self.assertEqual([{"action": "evaluation_completed"}], stored)

    def test_a_tenant_with_audit_history_cannot_be_physically_deleted(self):
        with self.assertRaisesRegex(psycopg.errors.IntegrityConstraintViolation, "inmutable"):
            admin_query("DELETE FROM tenants WHERE id = %s", (self.tenant_id,))
        self.assertEqual(1, len(admin_query("SELECT 1 FROM tenants WHERE id = %s", (self.tenant_id,))))
        self.assertEqual(1, self._event_count())

    def _platform_event(self) -> tuple[int, int]:
        subject = str(uuid.uuid4())
        admin_id = admin_query(
            "INSERT INTO platform_admins (issuer, subject, email, display_name) "
            "VALUES ('https://idp.example', %s, %s, 'Admin') RETURNING id",
            (subject, f"{subject}@plataforma.test"),
        )[0]["id"]
        event_id = admin_query(
            "INSERT INTO platform_audit_log (platform_admin_id, action, entity_type, entity_id, detail_json) "
            "VALUES (%s, 'organization_created', 'tenant', 't-1', '{\"plan\": \"base\"}'::jsonb) RETURNING id",
            (admin_id,),
        )[0]["id"]
        return admin_id, event_id

    def test_removing_a_platform_admin_keeps_the_event_without_attribution(self):
        admin_id, event_id = self._platform_event()

        admin_query("DELETE FROM platform_admins WHERE id = %s", (admin_id,))

        event = admin_query(
            "SELECT platform_admin_id, action, entity_id, detail_json FROM platform_audit_log WHERE id = %s",
            (event_id,),
        )
        self.assertEqual(
            [{"platform_admin_id": None, "action": "organization_created", "entity_id": "t-1",
              "detail_json": {"plan": "base"}}],
            event,
        )

    def test_dissociation_is_the_only_change_allowed_on_platform_events(self):
        admin_id, event_id = self._platform_event()
        for sql in (
            "UPDATE platform_audit_log SET action = 'alterada' WHERE id = %s",
            "UPDATE platform_audit_log SET platform_admin_id = NULL, action = 'alterada' WHERE id = %s",
            "DELETE FROM platform_audit_log WHERE id = %s",
        ):
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(psycopg.errors.IntegrityConstraintViolation, "inmutable"):
                    admin_query(sql, (event_id,))
        with self.assertRaisesRegex(psycopg.errors.IntegrityConstraintViolation, "inmutable"):
            admin_query("TRUNCATE platform_audit_log")
        self.assertEqual(
            [{"platform_admin_id": admin_id}],
            admin_query("SELECT platform_admin_id FROM platform_audit_log WHERE id = %s", (event_id,)),
        )
