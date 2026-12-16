from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import boto3

from .config import AWS_REGION, PROCESSING_QUEUE_URL


@lru_cache(maxsize=1)
def _sqs():
    if not PROCESSING_QUEUE_URL:
        raise RuntimeError("SIEPRIC_PROCESSING_QUEUE_URL no está configurado")
    return boto3.client("sqs", region_name=AWS_REGION)


def send_processing_job(
    *,
    job_id: str,
    tenant_id: str,
    document_id: str,
    stored_filename: str,
    original_filename: str,
    minimum_confidence: float,
    actor_id: int,
) -> str:
    body = {
        "job_id": job_id,
        "tenant_id": tenant_id,
        "document_id": document_id,
        "stored_filename": stored_filename,
        "original_filename": original_filename,
        "minimum_confidence": minimum_confidence,
        "actor_id": actor_id,
    }
    response = _sqs().send_message(
        QueueUrl=PROCESSING_QUEUE_URL,
        MessageBody=json.dumps(body),
    )
    return response["MessageId"]


def receive_processing_jobs(
    *, max_messages: int = 1, wait_seconds: int = 20, visibility_timeout: int = 900
) -> list[dict[str, Any]]:
    response = _sqs().receive_message(
        QueueUrl=PROCESSING_QUEUE_URL,
        MaxNumberOfMessages=max_messages,
        WaitTimeSeconds=wait_seconds,
        VisibilityTimeout=visibility_timeout,
        # ApproximateReceiveCount permite saber en qué intento estamos.
        AttributeNames=["ApproximateReceiveCount"],
    )
    return response.get("Messages", [])


def delete_processing_job_message(receipt_handle: str) -> None:
    _sqs().delete_message(QueueUrl=PROCESSING_QUEUE_URL, ReceiptHandle=receipt_handle)
