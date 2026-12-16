from __future__ import annotations

import argparse
import json
import os

import boto3

FIXTURE_DOCUMENT_ID = "00000000-0000-4000-8000-000000000002"

FIXTURE_SQL = f"""
WITH tenant AS (
    INSERT INTO tenants (name, slug, is_active)
    VALUES ('Entidad de aislamiento', 'entidad-aislamiento', TRUE)
    ON CONFLICT (slug)
    DO UPDATE SET name = EXCLUDED.name, is_active = TRUE
    RETURNING id
), app_user AS (
    INSERT INTO users
        (username, display_name, password_hash, is_active, created_at, updated_at)
    VALUES
        ('isolation.user', 'Usuario de aislamiento', NULL, TRUE,
         CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
    ON CONFLICT (username)
    DO UPDATE SET display_name = EXCLUDED.display_name,
                  is_active = TRUE,
                  updated_at = CURRENT_TIMESTAMP
    RETURNING id
), membership AS (
    INSERT INTO tenant_memberships
        (tenant_id, user_id, role, is_active, created_at)
    SELECT tenant.id, app_user.id, 'read_only', TRUE, CURRENT_TIMESTAMP
      FROM tenant CROSS JOIN app_user
    ON CONFLICT (tenant_id, user_id)
    DO UPDATE SET role = EXCLUDED.role, is_active = TRUE
    RETURNING tenant_id, user_id
), tenant_context AS (
    SELECT set_config('app.current_tenant', membership.tenant_id::TEXT, TRUE)
      FROM membership
)
INSERT INTO documents
    (id, tenant_id, filename, stored_filename, status, total_requirements,
     total_general_provisions, minimum_confidence, created_at, completed_at,
     result_json, created_by)
SELECT
    CAST('{FIXTURE_DOCUMENT_ID}' AS UUID), membership.tenant_id,
    'aislamiento-control.pdf', 'aislamiento-control.pdf', 'completed', 0, 0,
    0.65, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP,
    '{{"requisitos": [], "fixture": true}}'::JSONB, membership.user_id
  FROM membership CROSS JOIN tenant_context
ON CONFLICT (tenant_id, id) DO NOTHING
RETURNING id::TEXT AS document_id, tenant_id::TEXT AS tenant_id
"""


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Falta la variable requerida {name}.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crea un documento centinela en un segundo tenant del entorno dev."
    )
    parser.add_argument(
        "--confirm-dev",
        action="store_true",
        help="Confirma que el destino es un ambiente de desarrollo.",
    )
    args = parser.parse_args()
    if not args.confirm_dev:
        raise SystemExit("Usá --confirm-dev solamente contra el ambiente dev.")

    region = os.getenv("AWS_REGION", "us-east-1").strip()
    client = boto3.client("rds-data", region_name=region)
    response = client.execute_statement(
        resourceArn=required("SIEPRIC_DB_CLUSTER_ARN"),
        secretArn=required("SIEPRIC_DB_SECRET_ARN"),
        database=os.getenv("SIEPRIC_DATABASE_NAME", "siepric").strip(),
        sql=FIXTURE_SQL,
        formatRecordsAs="JSON",
    )
    rows = json.loads(response.get("formattedRecords", "[]"))
    print(
        json.dumps(
            {
                "result": "created" if rows else "already-present",
                "document_id": FIXTURE_DOCUMENT_ID,
                "database_response": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
