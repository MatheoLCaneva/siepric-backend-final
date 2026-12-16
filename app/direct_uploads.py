"""Cargas directas a S3 mediante URL prefirmadas.

El navegador sube el archivo con un PUT a S3 y luego llama al endpoint de
siempre con ``upload_id`` en lugar del archivo. Así el cuerpo grande nunca
pasa por CloudFront/WAF ni por la API, y las validaciones existentes (tipo,
tamaño, contenido) se siguen aplicando sobre el archivo descargado de S3.
"""

from __future__ import annotations

import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from botocore.exceptions import ClientError
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .api_deps import current_user
from .asset_risk import MAX_CSV_BYTES
from .config import DATA_BUCKET
from .evidence_validation import MAX_EVIDENCE_BYTES
from .security import AuthenticatedUser
from .storage_service import _s3

UploadPurpose = Literal["document", "evidence", "remediation_evidence", "assets_csv"]

MAX_DOCUMENT_BYTES = 80 * 1024 * 1024
PRESIGNED_SECONDS = 900
STAGING_TAG = "siepric-staging=1"
_UPLOAD_ID = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class PurposeRule:
    permission: str
    max_bytes: int
    extensions: tuple[str, ...] | None


PURPOSES: dict[str, PurposeRule] = {
    "document": PurposeRule("documents:process", MAX_DOCUMENT_BYTES, (".pdf",)),
    "evidence": PurposeRule("evidence:upload", MAX_EVIDENCE_BYTES, None),
    "remediation_evidence": PurposeRule("remediations:work", MAX_EVIDENCE_BYTES, None),
    "assets_csv": PurposeRule("assets:manage", MAX_CSV_BYTES, (".csv",)),
}


def staging_key(tenant_id: str, purpose: str, upload_id: str) -> str:
    return f"tenants/{tenant_id}/uploads/{purpose}/{upload_id}"


class UploadRequest(BaseModel):
    purpose: UploadPurpose
    filename: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0)
    content_type: str = Field(default="application/octet-stream", max_length=127)


router = APIRouter(prefix="/api", tags=["cargas"])


@router.post("/uploads", status_code=201)
def create_upload(
    body: UploadRequest,
    actor: AuthenticatedUser = Depends(current_user),
) -> dict[str, Any]:
    rule = PURPOSES[body.purpose]
    if not actor.can(rule.permission):
        raise HTTPException(status_code=403, detail="Tu rol no permite realizar esta acción")
    name = Path(body.filename).name
    if rule.extensions and Path(name).suffix.lower() not in rule.extensions:
        raise HTTPException(status_code=415, detail="Tipo de archivo no permitido")
    if body.size > rule.max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo supera el máximo de {rule.max_bytes // (1024 * 1024)} MB",
        )
    upload_id = uuid.uuid4().hex
    content_type = body.content_type or "application/octet-stream"
    url = _s3().generate_presigned_url(
        "put_object",
        Params={
            "Bucket": DATA_BUCKET,
            "Key": staging_key(actor.tenant_id, body.purpose, upload_id),
            "ContentType": content_type,
            "Tagging": STAGING_TAG,
        },
        ExpiresIn=PRESIGNED_SECONDS,
        HttpMethod="PUT",
    )
    return {
        "upload_id": upload_id,
        "url": url,
        "method": "PUT",
        "headers": {"Content-Type": content_type, "x-amz-tagging": STAGING_TAG},
        "expires_in": PRESIGNED_SECONDS,
    }


class StagedUpload:
    """An UploadFile backed by the object the browser put in S3."""

    def __init__(self, actor: AuthenticatedUser, purpose: str, upload_id: str, filename: str) -> None:
        if not _UPLOAD_ID.match(upload_id or ""):
            raise HTTPException(status_code=422, detail="upload_id inválido")
        rule = PURPOSES[purpose]
        if not actor.can(rule.permission):
            raise HTTPException(status_code=403, detail="Tu rol no permite realizar esta acción")
        self.key = staging_key(actor.tenant_id, purpose, upload_id)
        try:
            head = _s3().head_object(Bucket=DATA_BUCKET, Key=self.key)
        except ClientError as exc:
            raise HTTPException(
                status_code=404, detail="No se encontró el archivo subido; volvé a intentarlo"
            ) from exc
        if int(head.get("ContentLength") or 0) > rule.max_bytes:
            self.discard()
            raise HTTPException(status_code=413, detail="El archivo supera el máximo permitido")
        suffix = Path(filename).suffix.lower()[:10]
        with tempfile.NamedTemporaryFile(prefix="siepric-upload-", suffix=suffix, delete=False) as handle:
            self.path = Path(handle.name)
        _s3().download_file(DATA_BUCKET, self.key, str(self.path))
        self._handle = self.path.open("rb")
        self.file = UploadFile(file=self._handle, filename=Path(filename).name)

    def discard(self) -> None:
        try:
            _s3().delete_object(Bucket=DATA_BUCKET, Key=self.key)
        except ClientError:
            pass

    def cleanup(self) -> None:
        try:
            self._handle.close()
        except Exception:
            pass
        self.path.unlink(missing_ok=True)
        self.discard()


def resolve_upload(
    actor: AuthenticatedUser,
    purpose: str,
    file: UploadFile | None,
    upload_id: str | None,
    filename: str | None,
) -> tuple[UploadFile, StagedUpload | None]:
    """Return the file to process: the multipart one, or the staged S3 object."""

    if file is not None and upload_id:
        raise HTTPException(status_code=422, detail="Enviá el archivo o upload_id, no ambos")
    if file is not None:
        return file, None
    if not upload_id:
        raise HTTPException(status_code=422, detail="Falta el archivo")
    staged = StagedUpload(actor, purpose, upload_id, filename or "archivo")
    return staged.file, staged


