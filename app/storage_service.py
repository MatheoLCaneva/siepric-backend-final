from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterator
from urllib.parse import quote

import boto3
from botocore.exceptions import ClientError

from .config import AWS_REGION, DATA_BUCKET


@lru_cache(maxsize=1)
def _s3():
    if not DATA_BUCKET:
        raise RuntimeError("SIEPRIC_DATA_BUCKET no está configurado")
    return boto3.client("s3", region_name=AWS_REGION)


def document_key(tenant_id: str, stored_filename: str) -> str:
    safe_filename = Path(stored_filename).name
    return f"tenants/{tenant_id}/documents/{safe_filename}"


def evidence_key(tenant_id: str, stored_filename: str) -> str:
    safe_filename = Path(stored_filename).name
    return f"tenants/{tenant_id}/evidence/{safe_filename}"


def put_document(
    tenant_id: str,
    stored_filename: str,
    local_path: Path,
    original_filename: str,
) -> None:
    _s3().upload_file(
        str(local_path),
        DATA_BUCKET,
        document_key(tenant_id, stored_filename),
        ExtraArgs={"ContentType": "application/pdf"},
    )


def download_document_to(
    tenant_id: str, stored_filename: str, destination: Path
) -> None:
    _s3().download_file(
        DATA_BUCKET,
        document_key(tenant_id, stored_filename),
        str(destination),
    )


def delete_document_object(tenant_id: str, stored_filename: str) -> None:
    _s3().delete_object(
        Bucket=DATA_BUCKET,
        Key=document_key(tenant_id, stored_filename),
    )


def open_document(tenant_id: str, stored_filename: str):
    try:
        response = _s3().get_object(
            Bucket=DATA_BUCKET,
            Key=document_key(tenant_id, stored_filename),
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"NoSuchKey", "404"}:
            return None
        raise

    return response["Body"]


def put_evidence(
    tenant_id: str,
    stored_filename: str,
    local_path: Path,
    original_filename: str,
    content_type: str,
    sha256: str,
) -> None:
    disposition_name = quote(original_filename, safe="")
    _s3().upload_file(
        str(local_path),
        DATA_BUCKET,
        evidence_key(tenant_id, stored_filename),
        ExtraArgs={
            "ContentType": content_type,
            "ContentDisposition": f"attachment; filename*=UTF-8''{disposition_name}",
            "Metadata": {"sha256": sha256},
        },
    )


def open_evidence(tenant_id: str, stored_filename: str):
    try:
        response = _s3().get_object(
            Bucket=DATA_BUCKET,
            Key=evidence_key(tenant_id, stored_filename),
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"NoSuchKey", "404"}:
            return None
        raise
    return response["Body"]


def delete_evidence_object(tenant_id: str, stored_filename: str) -> None:
    _s3().delete_object(
        Bucket=DATA_BUCKET,
        Key=evidence_key(tenant_id, stored_filename),
    )


def iter_streaming_body(body, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
    try:
        while True:
            chunk = body.read(chunk_size)
            if not chunk:
                break
            yield chunk
    finally:
        body.close()


def remediation_evidence_key(tenant_id: str, stored_filename: str) -> str:
    safe_filename = Path(stored_filename).name
    return f"tenants/{tenant_id}/remediation-evidence/{safe_filename}"


def put_remediation_evidence(
    tenant_id: str,
    stored_filename: str,
    local_path: Path,
    original_filename: str,
    content_type: str,
    sha256: str,
) -> None:
    disposition_name = quote(original_filename, safe="")
    _s3().upload_file(
        str(local_path),
        DATA_BUCKET,
        remediation_evidence_key(tenant_id, stored_filename),
        ExtraArgs={
            "ContentType": content_type,
            "ContentDisposition": f"attachment; filename*=UTF-8''{disposition_name}",
            "Metadata": {"sha256": sha256},
        },
    )


def open_remediation_evidence(tenant_id: str, stored_filename: str):
    try:
        response = _s3().get_object(
            Bucket=DATA_BUCKET,
            Key=remediation_evidence_key(tenant_id, stored_filename),
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"NoSuchKey", "404"}:
            return None
        raise
    return response["Body"]


def delete_remediation_evidence_object(tenant_id: str, stored_filename: str) -> None:
    _s3().delete_object(
        Bucket=DATA_BUCKET,
        Key=remediation_evidence_key(tenant_id, stored_filename),
    )
