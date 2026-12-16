from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


_BULLET_RE = re.compile(r"^(?:[•●▪◦\uf0a7]|[-–—]|(?:[a-zA-Z]|\d{1,3})[.)])\s+")
_LEADING_REFERENCE_RE = re.compile(
    r"^\s*(?P<ref>(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
    r"(?:RCC|RCA|RIR|RMC|RGI)\d{3}|"
    r"(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.\d+)*(?:\.[a-z])?))\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])\s+(?=(?:[A-ZÁÉÍÓÚÑ]|\d{1,3}[.)]\s))"
)


@dataclass(frozen=True)
class TextUnit:
    """A logical unit recovered from a PDF block.

    ``is_bullet`` is intentionally preserved.  Regulatory obligations often
    place the governing subject and modal verb in a lead-in followed by noun
    phrase bullets.  Discarding this bit of layout information produces
    incomplete training examples.
    """

    text: str
    is_bullet: bool = False


def slugify_filename(path: str | Path) -> str:
    stem = Path(path).stem
    normalized = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    return slug or "document"


def stable_id(*parts: object, length: int = 16) -> str:
    raw = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def normalize_block_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).replace("\u00ad", "")
    text = re.sub(
        r"(?<=[A-Za-zÁÉÍÓÚÜÑáéíóúüñ])-\s*\n\s*(?=[a-záéíóúüñ])",
        "",
        text,
    )
    text = re.sub(r"\s*[•●▪◦\uf0a7]\s+", "\n• ", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    output: list[str] = []
    for line in lines:
        if not line:
            if output and output[-1] != "":
                output.append("")
            continue
        if _BULLET_RE.match(line):
            output.append(line)
        elif output and output[-1] and not _BULLET_RE.match(output[-1]):
            output[-1] = f"{output[-1]} {line}"
        else:
            output.append(line)
    return "\n".join(part for part in output if part).strip()


def split_block_units(text: str, max_chars: int = 900) -> list[TextUnit]:
    if not text:
        return []

    text = re.sub(
        r"\s+(?=(?:Customized Approach Objective|Defined Approach Requirements|"
        r"Defined Approach Testing Procedures|Control Statement|Control Context|"
        r"Implementation Guidance|Implementation Guidelines|Good Practice|Definitions|Examples)\s*:?$)",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks: list[TextUnit] = []
    current = ""
    current_is_bullet = False

    def flush() -> None:
        nonlocal current, current_is_bullet
        if current:
            chunks.append(TextUnit(current.strip(), current_is_bullet))
        current = ""
        current_is_bullet = False

    for line in lines:
        if _BULLET_RE.match(line):
            flush()
            current = _BULLET_RE.sub("", line, count=1).strip()
            current_is_bullet = True
        elif re.match(
            r"^(?:Customized Approach Objective|Defined Approach Requirements|"
            r"Defined Approach Testing Procedures|Control Statement|Control Context|"
            r"Implementation Guidance|Implementation Guidelines|Good Practice|Definitions|Examples)\s*:?$",
            line,
            re.IGNORECASE,
        ):
            flush()
            chunks.append(TextUnit(line, False))
        else:
            current = f"{current} {line}".strip()
    flush()

    result: list[TextUnit] = []
    for unit in chunks:
        chunk = re.sub(r"\s+", " ", unit.text).strip()
        if not chunk:
            continue
        if len(chunk) <= max_chars:
            result.append(TextUnit(chunk, unit.is_bullet))
            continue

        sentences = _SENTENCE_BOUNDARY_RE.split(chunk)
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) + 1 > max_chars:
                result.append(TextUnit(current.strip(), unit.is_bullet))
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            result.append(TextUnit(current.strip(), unit.is_bullet))
    return result


def split_block_text(text: str, max_chars: int = 900) -> list[str]:
    """Backward-compatible text-only view of :func:`split_block_units`."""

    return [unit.text for unit in split_block_units(text, max_chars)]


def extract_reference(text: str) -> tuple[str | None, str | None]:
    match = _LEADING_REFERENCE_RE.match(text)
    if not match:
        return None, None
    raw_reference = match.group("ref")
    named = re.match(r"^(Requirement|Control Objective)\s+(.+)$", raw_reference, re.IGNORECASE)
    if named:
        label = "Requirement" if named.group(1).lower().startswith("requirement") else "Control Objective"
        reference = f"{label} {named.group(2)}"
    else:
        reference = re.sub(r"\s+", "", raw_reference)
    base = re.sub(r"\.[a-z]$", "", reference, flags=re.IGNORECASE)
    return reference, base


def marginal_signature(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).lower()
    value = re.sub(r"\b\d{1,4}\b", "#", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def looks_like_heading(text: str) -> bool:
    compact = re.sub(r"\s+", " ", text).strip()
    if not compact or len(compact) > 180:
        return False
    if re.match(
        r"^(?:control (?:definition|statement|context|objective|type)|"
        r"implementation (?:guidance|guidelines)|in-scope components|risk drivers|"
        r"defined approach requirements|defined approach testing procedures|"
        r"customized approach objective|applicability notes?|purpose|good practice|"
        r"definitions?|examples?|further information|notes?)\s*:?$",
        compact,
        re.I,
    ):
        return True
    if re.match(r"^(?:section|secci[oó]n|annex|anexo|appendix|ap[eé]ndice)\b", compact, re.I):
        return True
    numbered = re.match(
        r"^(?P<number>\d+(?:\.\d+){0,3}A?)\.?(?:\s+)(?P<title>[A-ZÁÉÍÓÚÑ].*)",
        compact,
        re.IGNORECASE,
    )
    if numbered:
        depth = numbered.group("number").count(".")
        if depth >= 2 and compact.endswith((".", ":", ";")):
            return False
        return not bool(
            re.search(
                r"\b(?:must|shall|deber[aá]n?|(?:se\s+)?debe(?:n)?|se deber[aá])\b",
                compact,
                re.I,
            )
        )
    if compact.endswith((".", ":", ";", "?", "!")):
        return False
    words = compact.split()
    return len(words) <= 12 and sum(word[:1].isupper() for word in words) >= max(2, len(words) // 2)


def heading_context_role(text: str, document_profile: str = "generic") -> str | None:
    compact = re.sub(r"\s+", " ", text).strip(" :")
    if re.match(r"^defined approach requirements$", compact, re.I):
        return "requirement"
    if re.match(r"^customized approach objective$", compact, re.I):
        return "customized_objective"
    if re.match(r"^control statement$", compact, re.I):
        return "control_statement"
    if re.match(r"^control objective$", compact, re.I):
        return "control_objective" if document_profile == "swift_cscf" else "context"
    if re.match(r"^control definition$", compact, re.I):
        return "control_definition" if document_profile == "swift_cscf" else "context"
    if re.match(r"^(?:defined approach testing procedures|testing procedures?)$", compact, re.I):
        return "testing_procedure"
    if re.match(
        r"^(?:implementation guidance|implementation guidelines|control context|purpose|"
        r"good practice|definitions?|examples?)$",
        compact,
        re.I,
    ):
        return "guidance"
    if document_profile == "pci_dss" and re.match(
        r"^(?:further information|applicability notes?|notes?)$",
        compact,
        re.I,
    ):
        return "guidance"
    if re.match(r"^(?:in-scope components|risk drivers|control type)$", compact, re.I):
        return "context"
    return None
