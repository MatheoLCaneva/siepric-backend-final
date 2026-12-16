from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = ROOT_DIR / "migrations"
MIGRATION_NAME = re.compile(r"^\d{3}_[a-z0-9_]+\.sql$")


@dataclass(frozen=True)
class DatabaseTarget:
    resource_arn: str
    secret_arn: str
    database: str
    region: str


def required_environment(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Falta la variable requerida {name}.")
    return value


def target_from_environment() -> DatabaseTarget:
    return DatabaseTarget(
        resource_arn=required_environment("SIEPRIC_DB_CLUSTER_ARN"),
        secret_arn=required_environment("SIEPRIC_DB_SECRET_ARN"),
        database=os.getenv("SIEPRIC_DATABASE_NAME", "siepric").strip(),
        region=os.getenv("AWS_REGION", "us-east-1").strip(),
    )


def sql_statements(source: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    state = "normal"
    dollar_tag = ""
    index = 0

    while index < len(source):
        char = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""

        if state == "line_comment":
            current.append(char)
            if char == "\n":
                state = "normal"
            index += 1
            continue

        if state == "block_comment":
            current.append(char)
            if char == "*" and following == "/":
                current.append(following)
                index += 2
                state = "normal"
            else:
                index += 1
            continue

        if state == "single_quote":
            current.append(char)
            if char == "'":
                if following == "'":
                    current.append(following)
                    index += 2
                    continue
                state = "normal"
            index += 1
            continue

        if state == "double_quote":
            current.append(char)
            if char == '"':
                if following == '"':
                    current.append(following)
                    index += 2
                    continue
                state = "normal"
            index += 1
            continue

        if state == "dollar_quote":
            if source.startswith(dollar_tag, index):
                current.append(dollar_tag)
                index += len(dollar_tag)
                state = "normal"
            else:
                current.append(char)
                index += 1
            continue

        if char == "-" and following == "-":
            current.extend((char, following))
            index += 2
            state = "line_comment"
            continue
        if char == "/" and following == "*":
            current.extend((char, following))
            index += 2
            state = "block_comment"
            continue
        if char == "'":
            current.append(char)
            index += 1
            state = "single_quote"
            continue
        if char == '"':
            current.append(char)
            index += 1
            state = "double_quote"
            continue
        if char == "$":
            match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", source[index:])
            if match:
                dollar_tag = match.group(0)
                current.append(dollar_tag)
                index += len(dollar_tag)
                state = "dollar_quote"
                continue
        if char == ";":
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
            index += 1
            continue

        current.append(char)
        index += 1

    if state in {"single_quote", "double_quote", "dollar_quote", "block_comment"}:
        raise ValueError("La migración termina dentro de una cadena o comentario.")

    statement = "".join(current).strip()
    if statement:
        statements.append(statement)
    return statements


class MigrationRunner:
    def __init__(self, target: DatabaseTarget):
        import boto3

        self.target = target
        self.client = boto3.client("rds-data", region_name=target.region)

    def retry_resuming(self, operation, **arguments):
        """Aurora Serverless v2 puede tardar unos segundos en salir de auto-pause."""
        delays = (0, 5, 10, 15, 20, 30)
        for attempt, delay in enumerate(delays, start=1):
            if delay:
                print(
                    f"Aurora se está reanudando; reintento {attempt}/{len(delays)} "
                    f"en {delay}s..."
                )
                time.sleep(delay)
            try:
                return operation(**arguments)
            except Exception as exc:
                error = getattr(exc, "response", {}).get("Error", {})
                if (
                    error.get("Code") != "DatabaseResumingException"
                    or attempt == len(delays)
                ):
                    raise
        raise RuntimeError("No se pudo reanudar Aurora")

    def call_arguments(self) -> dict[str, str]:
        return {
            "resourceArn": self.target.resource_arn,
            "secretArn": self.target.secret_arn,
            "database": self.target.database,
        }

    def transaction_arguments(self) -> dict[str, str]:
        return {
            "resourceArn": self.target.resource_arn,
            "secretArn": self.target.secret_arn,
        }

    def prepare_history(self) -> None:
        self.retry_resuming(
            self.client.execute_statement,
            **self.call_arguments(),
            sql="""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    checksum CHAR(64) NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """,
        )

    def applied_checksum(self, filename: str) -> str | None:
        response = self.retry_resuming(
            self.client.execute_statement,
            **self.call_arguments(),
            sql="SELECT checksum FROM schema_migrations WHERE filename = :filename",
            parameters=[
                {"name": "filename", "value": {"stringValue": filename}},
            ],
            formatRecordsAs="JSON",
        )
        rows = json.loads(response.get("formattedRecords", "[]"))
        return rows[0]["checksum"].strip() if rows else None

    def apply(self, filename: str, checksum: str, statements: list[str]) -> None:
        transaction = self.retry_resuming(
            self.client.begin_transaction,
            **self.call_arguments(),
        )
        transaction_id = transaction["transactionId"]

        try:
            for statement in statements:
                self.client.execute_statement(
                    **self.call_arguments(),
                    transactionId=transaction_id,
                    sql=statement,
                )
            self.client.execute_statement(
                **self.call_arguments(),
                transactionId=transaction_id,
                sql="""
                    INSERT INTO schema_migrations (filename, checksum)
                    VALUES (:filename, :checksum)
                """,
                parameters=[
                    {"name": "filename", "value": {"stringValue": filename}},
                    {"name": "checksum", "value": {"stringValue": checksum}},
                ],
            )
            self.client.commit_transaction(
                **self.transaction_arguments(),
                transactionId=transaction_id,
            )
        except Exception:
            self.client.rollback_transaction(
                **self.transaction_arguments(),
                transactionId=transaction_id,
            )
            raise


def migration_files() -> list[Path]:
    files = sorted(
        path
        for path in MIGRATIONS_DIR.iterdir()
        if path.is_file() and MIGRATION_NAME.fullmatch(path.name)
    )
    if not files:
        raise SystemExit("No se encontraron migraciones numeradas.")
    return files


def main() -> None:
    runner = MigrationRunner(target_from_environment())
    runner.prepare_history()

    for path in migration_files():
        content = path.read_text(encoding="utf-8")
        checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()
        applied = runner.applied_checksum(path.name)

        if applied == checksum:
            print(f"{path.name}: ya aplicada")
            continue
        if applied is not None:
            raise SystemExit(
                f"{path.name}: el contenido cambió después de ser aplicado."
            )

        statements = sql_statements(content)
        runner.apply(path.name, checksum, statements)
        print(f"{path.name}: aplicada")


if __name__ == "__main__":
    main()
