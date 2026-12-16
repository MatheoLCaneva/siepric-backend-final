from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .database import add_audit, mark_completed, mark_failed
from .errors import classify_processing_error
from .nlp_service import NlpService


def procesar_documento(
    nlp: NlpService,
    *,
    tenant_id: str,
    document_id: str,
    pdf_path: Path,
    minimum_confidence: float,
    actor_id: int,
    original_filename: str,
    job_id: str | None = None,
    final_attempt: bool = True,
) -> dict[str, Any]:
    """
    Corre el pipeline NLP y deja documento + corrida de procesamiento + auditoría
    consistentes. Si `final_attempt` es False (SQS va a reentregar el mensaje)
    el documento no se marca 'failed' todavía: solo se audita el intento.
    """
    started = time.perf_counter()
    try:
        result = nlp.extract_pdf(pdf_path, minimum_confidence)
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 3)
        error_code = classify_processing_error(exc)
        if final_attempt:
            mark_failed(
                tenant_id,
                document_id,
                f"{type(exc).__name__}: {exc}",
                elapsed,
                error_code=error_code,
                job_id=job_id,
                actor_id=actor_id,
            )
        add_audit(
            tenant_id,
            actor_id,
            "document_processing_failed" if final_attempt else "document_processing_attempt_failed",
            "document",
            document_id,
            {"error_code": error_code, "error_type": type(exc).__name__, "job_id": job_id},
        )
        raise

    elapsed = round(time.perf_counter() - started, 3)
    run_id = mark_completed(
        tenant_id, document_id, result, elapsed, job_id=job_id, actor_id=actor_id
    )
    add_audit(
        tenant_id,
        actor_id,
        "document_processed",
        "document",
        document_id,
        {
            "filename": original_filename,
            "total_requirements": result.get("total_requisitos", 0),
            "pipeline_version": result.get("pipeline_version"),
            "processing_run_id": run_id,
            "job_id": job_id,
        },
    )
    return result
