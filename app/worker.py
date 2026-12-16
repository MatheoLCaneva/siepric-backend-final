from __future__ import annotations

import json
import logging
import os
import signal
import tempfile
from pathlib import Path
from typing import Any

from .database import (
    get_processing_job,
    init_db,
    mark_job_completed,
    mark_job_failed,
    mark_job_retrying,
    mark_job_running,
)
from .errors import classify_processing_error
from .model_service import ensure_model_local
from .nlp_service import NlpService
from .processing import procesar_documento
from .queue_service import delete_processing_job_message, receive_processing_jobs
from .storage_service import download_document_to

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("siepric.worker")

# Debe coincidir con maxReceiveCount de la redrive policy de la cola (DLQ tras 3).
MAX_ATTEMPTS = int(os.getenv("SIEPRIC_PROCESSING_MAX_ATTEMPTS", "3"))

_shutdown = False


def _request_shutdown(signum: int, _frame: Any) -> None:
    global _shutdown
    logger.info("Señal %s recibida; termina luego del mensaje en curso", signum)
    _shutdown = True


def _receive_count(message: dict[str, Any]) -> int:
    try:
        return int(message.get("Attributes", {}).get("ApproximateReceiveCount", "1"))
    except (TypeError, ValueError):
        return 1


def _process_message(nlp: NlpService, message: dict[str, Any]) -> None:
    """
    El mensaje se borra solo en éxito o cuando el error es definitivo.
    Ante un error recuperable se deja en la cola: al vencer el visibility
    timeout SQS lo reentrega y, agotados MAX_ATTEMPTS, lo manda a la DLQ.
    """
    receipt_handle = message["ReceiptHandle"]
    attempt = _receive_count(message)

    try:
        body = json.loads(message["Body"])
        job_id = str(body["job_id"])
        tenant_id = str(body["tenant_id"])
        document_id = str(body["document_id"])
        stored_filename = str(body["stored_filename"])
        minimum_confidence = float(body["minimum_confidence"])
        actor_id = int(body["actor_id"])
        original_filename = str(body.get("original_filename", ""))
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Mensaje SQS inválido, se descarta sin reintentar: %s", exc)
        delete_processing_job_message(receipt_handle)
        return

    job = get_processing_job(tenant_id, job_id)
    if job is None:
        logger.warning("Job %s ya no existe (documento borrado?); se descarta", job_id)
        delete_processing_job_message(receipt_handle)
        return
    if job["status"] in {"completed", "failed", "enqueue_failed"}:
        logger.info("Job %s ya está en estado final (%s); duplicado, se descarta", job_id, job["status"])
        delete_processing_job_message(receipt_handle)
        return

    final_attempt = attempt >= MAX_ATTEMPTS
    mark_job_running(tenant_id, job_id)
    logger.info("Procesando job %s (documento %s), intento %s/%s", job_id, document_id, attempt, MAX_ATTEMPTS)

    with tempfile.NamedTemporaryFile(prefix="siepric-worker-", suffix=".pdf", delete=False) as tmp:
        pdf_path = Path(tmp.name)

    try:
        download_document_to(tenant_id, stored_filename, pdf_path)
        procesar_documento(
            nlp,
            tenant_id=tenant_id,
            document_id=document_id,
            pdf_path=pdf_path,
            minimum_confidence=minimum_confidence,
            actor_id=actor_id,
            original_filename=original_filename,
            job_id=job_id,
            final_attempt=final_attempt,
        )
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        if final_attempt:
            logger.exception("Job %s falló definitivamente tras %s intentos", job_id, attempt)
            mark_job_failed(
                tenant_id, job_id, detail,
                error_code="attempts_exhausted" if attempt > 1 else classify_processing_error(exc),
            )
            # Éste era el último intento permitido: borramos para no duplicar
            # el fallo en la DLQ (SQS lo movería igual al vencer la visibilidad).
            delete_processing_job_message(receipt_handle)
        else:
            logger.warning("Job %s falló (intento %s/%s); SQS lo reentregará: %s", job_id, attempt, MAX_ATTEMPTS, detail)
            mark_job_retrying(tenant_id, job_id, detail)
            # No se borra: queda para reintento.
    else:
        mark_job_completed(tenant_id, job_id)
        delete_processing_job_message(receipt_handle)
        logger.info("Job %s completado", job_id)
    finally:
        pdf_path.unlink(missing_ok=True)


def main() -> None:
    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)

    init_db()
    model_path = ensure_model_local()
    nlp = NlpService(model_path)
    logger.info("siepric-worker listo; modelo %s cargado", model_path)

    while not _shutdown:
        try:
            messages = receive_processing_jobs(max_messages=1, wait_seconds=20)
        except Exception:
            logger.exception("Error consultando SQS, reintenta en el próximo ciclo")
            continue

        for message in messages:
            if _shutdown:
                break
            _process_message(nlp, message)

    logger.info("siepric-worker detenido")


if __name__ == "__main__":
    main()
