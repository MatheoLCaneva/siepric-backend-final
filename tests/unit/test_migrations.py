from pathlib import Path
from unittest import TestCase

from tools.apply_migrations import sql_statements
from tools.create_isolation_fixture import FIXTURE_SQL

ROOT_DIR = Path(__file__).resolve().parents[2]


class SqlStatementsTest(TestCase):
    def test_initial_migration_has_no_manual_transaction(self):
        source = (ROOT_DIR / "migrations" / "001_initial.sql").read_text()
        statements = sql_statements(source)

        self.assertGreater(len(statements), 10)
        self.assertTrue(statements[0].startswith("CREATE TABLE tenants"))
        self.assertTrue(
            statements[-1].startswith("CREATE POLICY audit_log_tenant_policy")
        )
        self.assertNotIn("BEGIN", {statement.upper() for statement in statements})
        self.assertNotIn("COMMIT", {statement.upper() for statement in statements})

    def test_audit_immutability_migration_keeps_its_function_whole(self):
        source = (ROOT_DIR / "migrations" / "011_auditoria_inmutable.sql").read_text()
        statements = sql_statements(source)

        self.assertEqual(10, len(statements))
        self.assertIn("CREATE OR REPLACE FUNCTION reject_audit_log_change()", statements[0])
        self.assertIn("RAISE EXCEPTION", statements[0])
        self.assertTrue(statements[0].rstrip().endswith("$$"))
        self.assertTrue(statements[-1].startswith("REVOKE UPDATE, DELETE, TRUNCATE"))
        self.assertEqual(4, sum(statement.startswith("CREATE TRIGGER") for statement in statements))

    def test_semicolons_inside_strings_are_preserved(self):
        source = """
            INSERT INTO example (text) VALUES ('uno;dos');
            DO $$ BEGIN RAISE NOTICE 'tres;cuatro'; END $$;
        """

        statements = sql_statements(source)

        self.assertEqual(2, len(statements))
        self.assertIn("uno;dos", statements[0])
        self.assertIn("tres;cuatro", statements[1])

    def test_isolation_fixture_sets_the_tenant_context(self):
        statements = sql_statements(FIXTURE_SQL)

        self.assertEqual(1, len(statements))
        self.assertIn("set_config('app.current_tenant'", statements[0])
        self.assertIn("entidad-aislamiento", statements[0])

    def test_cognito_invitation_migration_accepts_email_usernames(self):
        source = (ROOT_DIR / "migrations" / "004_cognito_invitations.sql").read_text()
        statements = sql_statements(source)

        self.assertEqual(5, len(statements))
        self.assertIn("DROP CONSTRAINT users_username_format", statements[0])
        self.assertIn("254", statements[1])
        self.assertIn("LOWER(username)", statements[2])
        self.assertIn("provider_username", statements[3])

    def test_platform_migration_separates_admins_and_sessions_from_tenants(self):
        source = (
            ROOT_DIR / "migrations" / "005_platform_administration.sql"
        ).read_text()
        statements = sql_statements(source)

        self.assertTrue(
            any(
                statement.startswith("CREATE TABLE platform_admins")
                for statement in statements
            )
        )
        self.assertTrue(
            any(
                statement.startswith("CREATE TABLE platform_sessions")
                for statement in statements
            )
        )
        self.assertTrue(
            any(
                statement.startswith("CREATE TABLE platform_audit_log")
                for statement in statements
            )
        )
        self.assertTrue(
            any("created_by_platform_admin_id" in statement for statement in statements)
        )

    def test_compliance_migration_is_tenant_isolated_and_keeps_nlp_original(self):
        source = (ROOT_DIR / "migrations" / "006_compliance_workflow.sql").read_text()
        statements = sql_statements(source)

        self.assertGreater(len(statements), 25)
        self.assertIn("'operative'", source)
        for table in (
            "requirements",
            "requirement_assignments",
            "requirement_evidence",
            "assets",
            "requirement_assets",
        ):
            self.assertTrue(
                any(
                    statement.startswith(f"CREATE TABLE {table}")
                    for statement in statements
                ),
                table,
            )
            self.assertIn(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY", source)
        self.assertIn("original_content_json JSONB NOT NULL", source)
        self.assertIn("requirements_original_content_immutable", source)
        self.assertIn("JSONB_ARRAY_ELEMENTS", source)
        self.assertNotIn("BEGIN", {statement.upper() for statement in statements})
        self.assertNotIn("COMMIT", {statement.upper() for statement in statements})
