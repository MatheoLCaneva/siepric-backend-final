"""
Errores hacia el usuario (RNF012): el detalle técnico va a logs/BD
(`error`), el frontend recibe solo `error_code` + mensaje genérico.
"""

from __future__ import annotations

USER_MESSAGES: dict[str, str] = {
    "pdf_unreadable": "No pudimos leer el PDF. Verificá que no esté protegido ni dañado.",
    "pdf_no_text": "El PDF no contiene texto extraíble (puede ser una imagen escaneada).",
    "model_unavailable": "El servicio de análisis no está disponible en este momento.",
    "storage_error": "No pudimos recuperar el archivo original del almacenamiento.",
    "enqueue_failed": "No se pudo encolar el procesamiento. Volvé a intentarlo.",
    "attempts_exhausted": "El procesamiento falló tras varios intentos.",
    "processing_error": "El procesamiento falló por un error interno. El equipo técnico fue notificado.",
}


def classify_processing_error(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "nosuchkey" in text or "not found" in text and "s3" in text or "botocore" in name and "download" in text:
        return "storage_error"
    if "no text" in text or "sin texto" in text or "empty document" in text:
        return "pdf_no_text"
    if "pdf" in text or "fitz" in name or "pdfplumber" in text or "mupdf" in text:
        return "pdf_unreadable"
    if "model" in text or "joblib" in text or "checksum" in text:
        return "model_unavailable"
    return "processing_error"


def user_message(code: str | None) -> str | None:
    if not code:
        return None
    return USER_MESSAGES.get(code, USER_MESSAGES["processing_error"])
