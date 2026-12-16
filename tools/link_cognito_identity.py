from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import boto3


def required_environment(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Falta la variable requerida {name}.")
    return value


@dataclass(frozen=True)
class Target:
    cluster_arn: str
    secret_arn: str
    database: str
    region: str
    user_pool_id: str

    @property
    def issuer(self) -> str:
        return f"https://cognito-idp.{self.region}.amazonaws.com/{self.user_pool_id}"


def target_from_environment() -> Target:
    return Target(
        cluster_arn=required_environment("SIEPRIC_DB_CLUSTER_ARN"),
        secret_arn=required_environment("SIEPRIC_DB_SECRET_ARN"),
        database=os.getenv("SIEPRIC_DATABASE_NAME", "siepric").strip(),
        region=os.getenv("AWS_REGION", "us-east-1").strip(),
        user_pool_id=required_environment("SIEPRIC_COGNITO_USER_POOL_ID"),
    )


class IdentityLinker:
    def __init__(self, target: Target):
        self.target = target
        self.cognito = boto3.client("cognito-idp", region_name=target.region)
        self.data = boto3.client("rds-data", region_name=target.region)

    def _database_args(self) -> dict[str, str]:
        return {
            "resourceArn": self.target.cluster_arn,
            "secretArn": self.target.secret_arn,
            "database": self.target.database,
        }

    def _query(self, sql: str, values: dict[str, Any]) -> list[dict[str, Any]]:
        parameters = []
        for name, value in values.items():
            if isinstance(value, int):
                field = {"longValue": value}
            else:
                field = {"stringValue": str(value)}
            parameters.append({"name": name, "value": field})
        response = self.data.execute_statement(
            **self._database_args(),
            sql=sql,
            parameters=parameters,
            formatRecordsAs="JSON",
        )
        return json.loads(response.get("formattedRecords", "[]"))

    def cognito_identity(self, username: str) -> dict[str, str]:
        response = self.cognito.admin_get_user(
            UserPoolId=self.target.user_pool_id,
            Username=username,
        )
        if not response.get("Enabled"):
            raise SystemExit("El usuario de Cognito está deshabilitado.")
        attributes = {
            item["Name"]: item["Value"] for item in response.get("UserAttributes", [])
        }
        subject = attributes.get("sub", "").strip()
        email = attributes.get("email", "").strip()
        if not subject:
            raise SystemExit("El usuario de Cognito no tiene atributo sub.")
        if attributes.get("email_verified", "false").lower() != "true":
            raise SystemExit(
                "El email del usuario de Cognito todavía no está verificado."
            )
        return {
            "subject": subject,
            "email": email,
            "status": str(response.get("UserStatus", "UNKNOWN")),
        }

    def membership(self, tenant_slug: str, local_username: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT t.id::TEXT AS tenant_id, t.name AS tenant_name,
                   t.slug AS tenant_slug,
                   u.id AS user_id, u.username, u.display_name, tm.role,
                   (t.is_active AND u.is_active AND tm.is_active) AS is_active
              FROM tenants t
              JOIN tenant_memberships tm ON tm.tenant_id = t.id
              JOIN users u ON u.id = tm.user_id
             WHERE t.slug = :tenant_slug
               AND LOWER(u.username) = LOWER(:local_username)
            """,
            {
                "tenant_slug": tenant_slug,
                "local_username": local_username,
            },
        )
        if len(rows) != 1:
            raise SystemExit(
                "No se encontró una única membresía local para ese tenant y usuario."
            )
        if not rows[0]["is_active"]:
            raise SystemExit(
                "La entidad, el usuario o la membresía local están deshabilitados."
            )
        return rows[0]

    def existing_link(self, subject: str) -> dict[str, Any] | None:
        rows = self._query(
            """
            SELECT fi.tenant_id::TEXT AS tenant_id, fi.user_id, t.slug AS tenant_slug,
                   u.username, fi.email, fi.is_active
              FROM federated_identities fi
              JOIN tenants t ON t.id = fi.tenant_id
              JOIN users u ON u.id = fi.user_id
             WHERE fi.issuer = :issuer AND fi.subject = :subject
            """,
            {"issuer": self.target.issuer, "subject": subject},
        )
        return rows[0] if rows else None

    def link(
        self,
        *,
        cognito_username: str,
        tenant_slug: str,
        local_username: str,
        dry_run: bool,
    ) -> dict[str, Any]:
        identity = self.cognito_identity(cognito_username)
        membership = self.membership(tenant_slug, local_username)
        existing = self.existing_link(identity["subject"])

        expected = (membership["tenant_id"], int(membership["user_id"]))
        if existing:
            actual = (existing["tenant_id"], int(existing["user_id"]))
            if actual != expected:
                raise SystemExit(
                    "La identidad ya está asociada a otra membresía. "
                    "No se reasigna automáticamente."
                )
            return {
                "result": "already-linked",
                "issuer": self.target.issuer,
                "subject": identity["subject"],
                "email": identity["email"],
                "tenant": membership["tenant_slug"],
                "username": membership["username"],
                "role": membership["role"],
            }

        result = {
            "result": "validated" if dry_run else "linked",
            "issuer": self.target.issuer,
            "subject": identity["subject"],
            "email": identity["email"],
            "tenant": membership["tenant_slug"],
            "username": membership["username"],
            "role": membership["role"],
        }
        if dry_run:
            return result

        inserted = self._query(
            """
            INSERT INTO federated_identities
                (issuer, subject, tenant_id, user_id, provider, email,
                 is_active, created_at, updated_at)
            VALUES
                (:issuer, :subject, CAST(:tenant_id AS UUID), :user_id,
                 'cognito', :email, TRUE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT (issuer, subject) DO NOTHING
            RETURNING subject
            """,
            {
                "issuer": self.target.issuer,
                "subject": identity["subject"],
                "tenant_id": membership["tenant_id"],
                "user_id": int(membership["user_id"]),
                "email": identity["email"],
            },
        )
        if not inserted:
            existing = self.existing_link(identity["subject"])
            actual = (
                (
                    existing["tenant_id"],
                    int(existing["user_id"]),
                )
                if existing
                else None
            )
            if actual != expected:
                raise SystemExit(
                    "Otra operación asoció la identidad a una membresía distinta."
                )
            result["result"] = "already-linked"
        return result


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vincula una identidad Cognito con una membresía local de SIEPRIC."
    )
    parser.add_argument("--cognito-username", required=True)
    parser.add_argument("--tenant-slug", required=True)
    parser.add_argument("--local-username", required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida todos los datos sin modificar la base.",
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    result = IdentityLinker(target_from_environment()).link(
        cognito_username=args.cognito_username,
        tenant_slug=args.tenant_slug,
        local_username=args.local_username,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
