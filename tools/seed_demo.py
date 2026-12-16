from __future__ import annotations

import os
import uuid

import boto3

from app.security import hash_password


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Falta la variable requerida {name}.")
    return value


def value(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def main() -> None:
    resource_arn = required("SIEPRIC_DB_CLUSTER_ARN")
    secret_arn = required("SIEPRIC_DB_SECRET_ARN")
    database = value("SIEPRIC_DATABASE_NAME", "siepric")
    region = value("AWS_REGION", "us-east-1")

    username = value("SIEPRIC_DEMO_ADMIN_USERNAME", "admin")
    display_name = value("SIEPRIC_DEMO_ADMIN_DISPLAY_NAME", "Administrador SIEPRIC")
    password = required("SIEPRIC_DEMO_ADMIN_PASSWORD")
    tenant_name = value("SIEPRIC_DEMO_TENANT_NAME", "Entidad Demo")
    tenant_slug = value("SIEPRIC_DEMO_TENANT_SLUG", "entidad-demo")

    if len(password) < 12:
        raise SystemExit("La contraseña inicial debe tener al menos 12 caracteres.")

    client = boto3.client("rds-data", region_name=region)
    common = {
        "resourceArn": resource_arn,
        "secretArn": secret_arn,
        "database": database,
    }
    transaction = client.begin_transaction(**common)["transactionId"]

    tenant_id = str(uuid.uuid4())
    encoded_password = hash_password(password)

    try:
        client.execute_statement(
            **common,
            transactionId=transaction,
            sql="""
                INSERT INTO tenants (id, name, slug, is_active)
                VALUES (CAST(:id AS uuid), :name, :slug, TRUE)
                ON CONFLICT (slug) DO UPDATE
                    SET name = EXCLUDED.name,
                        is_active = TRUE
            """,
            parameters=[
                {"name": "id", "value": {"stringValue": tenant_id}},
                {"name": "name", "value": {"stringValue": tenant_name}},
                {"name": "slug", "value": {"stringValue": tenant_slug}},
            ],
        )

        client.execute_statement(
            **common,
            transactionId=transaction,
            sql="""
                INSERT INTO users
                    (username, display_name, password_hash, is_active)
                VALUES (:username, :display_name, :password_hash, TRUE)
                ON CONFLICT (username) DO UPDATE
                    SET display_name = EXCLUDED.display_name,
                        password_hash = EXCLUDED.password_hash,
                        is_active = TRUE,
                        updated_at = CURRENT_TIMESTAMP
            """,
            parameters=[
                {"name": "username", "value": {"stringValue": username}},
                {"name": "display_name", "value": {"stringValue": display_name}},
                {"name": "password_hash", "value": {"stringValue": encoded_password}},
            ],
        )

        client.execute_statement(
            **common,
            transactionId=transaction,
            sql="""
                INSERT INTO tenant_memberships
                    (tenant_id, user_id, role, is_active)
                SELECT t.id, u.id, 'admin', TRUE
                  FROM tenants t
                  JOIN users u ON u.username = :username
                 WHERE t.slug = :tenant_slug
                ON CONFLICT (tenant_id, user_id) DO UPDATE
                    SET role = 'admin',
                        is_active = TRUE
            """,
            parameters=[
                {"name": "username", "value": {"stringValue": username}},
                {"name": "tenant_slug", "value": {"stringValue": tenant_slug}},
            ],
        )

        client.commit_transaction(
            resourceArn=resource_arn,
            secretArn=secret_arn,
            transactionId=transaction,
        )
    except Exception:
        client.rollback_transaction(
            resourceArn=resource_arn,
            secretArn=secret_arn,
            transactionId=transaction,
        )
        raise

    print(f"Usuario {username!r} preparado para el tenant {tenant_slug!r}.")


if __name__ == "__main__":
    main()
