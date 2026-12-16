from __future__ import annotations

import json
from functools import lru_cache
from pathlib import PurePosixPath

import boto3
from botocore.exceptions import ClientError
from fastapi.responses import Response

from .config import AWS_REGION, FRONTEND_BUCKET, UPLOAD_CONNECT_SRC


@lru_cache(maxsize=1)
def _s3():
    return boto3.client("s3", region_name=AWS_REGION)


def _not_found() -> Response:
    return Response(
        content=json.dumps({"detail": "Recurso no encontrado"}),
        status_code=404,
        media_type="application/json",
    )


def _waiting_frontend() -> Response:
    return Response(
        content=json.dumps(
            {
                "status": "ok",
                "service": "siepric-api",
                "frontend": "pendiente_de_publicacion",
            }
        ),
        status_code=200,
        media_type="application/json",
    )


def _object(key: str):
    try:
        return _s3().get_object(Bucket=FRONTEND_BUCKET, Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"NoSuchKey", "NoSuchBucket", "404"}:
            return None
        raise


def frontend_response(asset_path: str) -> Response:
    if asset_path == "api" or asset_path.startswith("api/"):
        return _not_found()

    path = PurePosixPath(asset_path)
    if path.is_absolute() or ".." in path.parts:
        return _not_found()

    if not FRONTEND_BUCKET:
        return _waiting_frontend()

    key = str(path) if asset_path else "index.html"
    response = _object(key)

    if response is None and "." not in path.name:
        key = "index.html"
        response = _object(key)

    if response is None:
        return _waiting_frontend() if key == "index.html" else _not_found()

    body = response["Body"]
    try:
        content = body.read()
    finally:
        body.close()

    headers = {
        "Cache-Control": response.get(
            "CacheControl",
            "no-cache, no-store, must-revalidate"
            if key == "index.html"
            else "public, max-age=3600",
        ),
        "Content-Security-Policy": (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            f"img-src 'self' data:; connect-src 'self' {UPLOAD_CONNECT_SRC}; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        ),
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
    }

    return Response(
        content=content,
        media_type=response.get("ContentType", "application/octet-stream"),
        headers=headers,
    )
