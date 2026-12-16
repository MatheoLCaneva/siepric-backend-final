from __future__ import annotations

import zipfile
from pathlib import Path

MAX_EVIDENCE_BYTES = 25 * 1024 * 1024

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


class EvidenceValidationError(ValueError):
    pass


def safe_original_filename(value: str | None) -> str:
    name = Path(value or "evidencia").name.strip()
    if not name or name in {".", ".."}:
        raise EvidenceValidationError("El archivo no tiene un nombre válido")
    if len(name) > 255:
        raise EvidenceValidationError("El nombre del archivo supera 255 caracteres")
    if any(ord(char) < 32 for char in name):
        raise EvidenceValidationError(
            "El nombre del archivo contiene caracteres inválidos"
        )
    return name


def _validate_signature(path: Path, suffix: str) -> None:
    with path.open("rb") as source:
        header = source.read(16)

    valid = True
    if suffix == ".pdf":
        valid = header.startswith(b"%PDF-")
    elif suffix == ".png":
        valid = header.startswith(b"\x89PNG\r\n\x1a\n")
    elif suffix in {".jpg", ".jpeg"}:
        valid = header.startswith(b"\xff\xd8\xff")
    elif suffix == ".webp":
        valid = header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    elif suffix in {".txt", ".csv"}:
        if b"\x00" in header:
            valid = False
        else:
            try:
                path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                valid = False
    elif suffix in {".docx", ".xlsx"}:
        try:
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
                if len(names) > 20_000:
                    valid = False
                elif suffix == ".docx":
                    valid = {
                        "[Content_Types].xml",
                        "word/document.xml",
                    }.issubset(names)
                else:
                    valid = {
                        "[Content_Types].xml",
                        "xl/workbook.xml",
                    }.issubset(names)
        except (OSError, zipfile.BadZipFile):
            valid = False

    if not valid:
        raise EvidenceValidationError(
            "El contenido del archivo no coincide con su extensión"
        )


def validate_evidence_file(
    path: Path, original_filename: str | None
) -> tuple[str, str]:
    filename = safe_original_filename(original_filename)
    size = path.stat().st_size
    if size <= 0:
        raise EvidenceValidationError("El archivo está vacío")
    if size > MAX_EVIDENCE_BYTES:
        raise EvidenceValidationError("La evidencia supera el máximo de 25 MB")

    suffix = Path(filename).suffix.lower()
    content_type = CONTENT_TYPES.get(suffix)
    if not content_type:
        allowed = ", ".join(sorted(CONTENT_TYPES))
        raise EvidenceValidationError(
            f"Tipo de archivo no admitido. Extensiones permitidas: {allowed}"
        )
    _validate_signature(path, suffix)
    return filename, content_type
