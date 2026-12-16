from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any


DOCUMENT_PROFILES = (
    "bcra_a7724",
    "pci_dss",
    "pci_pin",
    "swift_cscf",
    "generic",
)


_PCI_DSS_REFERENCE_RE = re.compile(r"^A?\d+(?:\.\d+){2,4}$", re.IGNORECASE)
_PCI_PIN_REFERENCE_RE = re.compile(
    r"^(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
    r"(?:[1-9]|[12]\d|3[0-3])(?:-\d+)+(?:\.\d+)*)$",
    re.IGNORECASE,
)
_SWIFT_REFERENCE_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?A?$", re.IGNORECASE)
_BCRA_TECHNICAL_REFERENCE_RE = re.compile(r"^(?:RCC|RCA|RIR|RMC|RGI)\d{3}$")
_TEST_REFERENCE_RE = re.compile(r"\.[a-z]$", re.IGNORECASE)
_DOTTED_LEADER_RE = re.compile(r"\.{5,}\s*\d+\s*$")
_CONTINUATION_RE = re.compile(
    r"^(?:\(?continued(?:\s+on\s+(?:the\s+)?next\s+page)?\)?|continuaci[oó]n)\.?$",
    re.IGNORECASE,
)


def _text_from_item(item: Any) -> str:
    if isinstance(item, str):
        return item
    return str(getattr(item, "text", ""))


def detect_document_profile(
    filename: str | Path,
    content: Iterable[Any] | None = None,
) -> str:
    """Identify the layout family without relying exclusively on the filename."""

    name = Path(filename).name.lower().replace("-", "_")
    sample_parts: list[str] = []
    if content is not None:
        for index, item in enumerate(content):
            if index >= 240:
                break
            sample_parts.append(_text_from_item(item))
    sample = " ".join(sample_parts).lower()

    if (
        "pci_dss" in name
        or "payment card industry data security standard" in sample
        or "defined approach testing procedures" in sample
    ):
        return "pci_dss"
    if (
        "pci_pin" in name
        or "pin security requirements" in sample
        or "cardholder-entered pins" in sample
    ):
        return "pci_pin"
    if (
        "a7724" in name
        or "comunicación “a” 7724" in sample
        or "banco central de la república argentina" in sample
    ):
        return "bcra_a7724"
    if (
        "swift" in name
        or "customer security controls framework" in sample
        or "detailed control descriptions" in sample
    ):
        return "swift_cscf"
    return "generic"


def source_profile(source: dict[str, Any] | None) -> str:
    source = source or {}
    profile = str(source.get("document_profile") or "")
    if profile in DOCUMENT_PROFILES:
        return profile
    return detect_document_profile(str(source.get("filename") or ""))


def column_band(profile: str, x_ratio: float) -> str:
    """Map x coordinates using the actual column boundaries of each layout."""

    if profile == "pci_dss":
        return "left" if x_ratio < 0.34 else "middle" if x_ratio < 0.63 else "right"
    if profile == "pci_pin":
        # Table widths vary by section and the separator can be as far left
        # as x=0.45.  Reconstructed blocks use the outer cell coordinate, so
        # 0.40 safely distinguishes the requirement and testing columns.
        return "left" if x_ratio < 0.40 else "middle" if x_ratio < 0.78 else "right"
    return "left" if x_ratio < 0.37 else "middle" if x_ratio < 0.64 else "right"


def reference_depth(reference: str | None) -> int:
    if not reference:
        return 0
    value = re.sub(r"^(?:Requirement|Control Objective)\s+", "", reference, flags=re.IGNORECASE)
    value = re.sub(r"^[A-Z](?=\d)", "", value, flags=re.IGNORECASE)
    return len(re.findall(r"[.-]", value)) + 1


def is_testing_reference(reference: str | None) -> bool:
    return bool(reference and _TEST_REFERENCE_RE.search(reference))


def is_primary_reference(profile: str, reference: str | None) -> bool:
    if not reference or is_testing_reference(reference):
        return False
    compact = re.sub(r"\s+", " ", reference).strip()
    if profile == "pci_dss":
        return bool(_PCI_DSS_REFERENCE_RE.fullmatch(compact))
    if profile == "pci_pin":
        return bool(_PCI_PIN_REFERENCE_RE.fullmatch(compact))
    if profile == "swift_cscf":
        return bool(_SWIFT_REFERENCE_RE.fullmatch(compact))
    if profile == "bcra_a7724":
        return bool(
            _BCRA_TECHNICAL_REFERENCE_RE.fullmatch(compact)
            or re.fullmatch(r"\d+(?:\.\d+){2,5}", compact)
        )
    return True


def section_reference(profile: str, section: str | None) -> str | None:
    if not section:
        return None
    if profile == "swift_cscf":
        match = re.match(r"^\s*(\d+\.\d+(?:\.\d+)?A?)\b", section, re.IGNORECASE)
        return match.group(1) if match else None
    return None


def is_hard_context(text: str) -> bool:
    compact = re.sub(r"\s+", " ", text).strip()
    lower = compact.lower()
    if not compact or _CONTINUATION_RE.fullmatch(compact):
        return True
    if _DOTTED_LEADER_RE.search(compact):
        return True
    if re.fullmatch(r"(?:page|p[aá]gina)\s+\d+", compact, re.IGNORECASE):
        return True
    if re.fullmatch(
        r"(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
        r"(?:RCC|RCA|RIR|RMC|RGI)\d{3}|"
        r"A?\d+(?:[.-]\d+)+(?:\.[a-z])?)\.?",
        compact,
        re.IGNORECASE,
    ):
        return True
    if re.fullmatch(
        r"(?:(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
        r"(?:[A-Z]\s*)?\d+(?:[.-]\d+)*(?:\.[a-z])?)\s+)?(?:X|N/?A|[-–—])",
        compact,
        re.IGNORECASE,
    ):
        return True
    if re.match(r"^(?:table|figure|tabla|figura)\s+of\s+contents\b", lower):
        return True
    if lower in {
        "defined approach requirements",
        "defined approach testing procedures",
        "customized approach objective",
        "requirements and testing procedures",
        "guidance",
        "testing procedures",
        "sections",
        "overview",
        "ifc (rsa)",
    }:
        return True
    return False


def related_content_kind(text: str, context_role: str | None = None) -> str | None:
    lower = re.sub(r"\s+", " ", text).strip().lower()
    if context_role == "customized_objective":
        return "customized_approach_objective"
    if re.search(r"\bnot eligible for the customized approach\b", lower):
        return "customized_approach_note"
    if re.search(r"\bbest practice until\b|\beffective (?:as of|from)\b", lower):
        return "effective_date_note"
    if re.search(r"\bnot used in .{0,80}\bprocedures\b", lower):
        return "applicability_note"
    if re.search(r"\bno additional security requirements? (?:were )?added\b", lower):
        return "applicability_note"
    if lower.startswith(("applicability note", "applicability notes", "nota de aplicabilidad")):
        return "applicability_note"
    if re.match(r"^a partir del \d{2}/\d{2}/\d{4}\b", lower):
        return "applicability_note"
    if lower.startswith(("note:", "notes:", "nota:", "notas:")) or re.search(
        r"^.{0,48}\b(?:note|notes|nota|notas)\s*:",
        lower,
    ):
        return "note"
    if lower.startswith(("see ", "refer to ")):
        return "cross_reference_note"
    if re.match(r"^(?:enciphered|plaintext) pin\b", lower):
        return "implementation_example"
    if context_role == "guidance":
        return "guidance"
    return None


def administrative_bcra_text(text: str) -> bool:
    lower = re.sub(r"\s+", " ", text).strip().lower()
    return bool(
        re.match(
            r"^(?:establecer que la presente comunicaci[oó]n tendr[aá] vigencia|"
            r"derogar las normas|nos dirigimos a uds\.|saludamos a uds\.)",
            lower,
        )
    )


def strong_structural_label(
    profile: str,
    *,
    text: str,
    context_role: str | None,
    reference: str | None,
    column_band: str | None,
) -> tuple[str, float] | None:
    """Return labels backed by document topology rather than vocabulary."""

    if is_hard_context(text):
        return "context", 0.995
    if profile == "pci_pin" and re.search(
        r"\bnot\s+used\s+in\s+Transaction\s+Process(?:ing)?\s+Operations\s+procedures\b",
        text,
        re.IGNORECASE,
    ):
        return "context", 0.995
    if profile in {"pci_dss", "pci_pin"} and re.match(
        r"^\s*(?:Note|Notes|For example|As an example)\s*[:;,]",
        text,
        re.IGNORECASE,
    ):
        return "guidance", 0.98
    if profile in {"pci_dss", "pci_pin"} and re.search(
        r"^.{0,48}\bNotes?\s*:",
        text,
        re.IGNORECASE,
    ):
        return "guidance", 0.97
    if is_testing_reference(reference):
        return "testing_procedure", 0.99
    if context_role == "testing_procedure":
        return "testing_procedure", 0.96
    if context_role == "annex_c_requirement":
        return "requirement", 0.985
    if (
        profile == "pci_dss"
        and (reference or context_role == "testing_procedure")
        and re.match(
            r"^\s*(?:A?\d+(?:\.\d+){2,4}\s+)?(?:"
            r"Additional testing procedure\b|(?:Examine|Interview|Observe|Inspect)\b)",
            text,
            re.IGNORECASE,
        )
    ):
        return "testing_procedure", 0.995
    if profile == "pci_pin" and column_band in {"middle", "right"} and reference:
        return "testing_procedure", 0.985
    if context_role in {"customized_objective", "guidance"}:
        return "guidance", 0.95
    if context_role in {"control_objective", "control_statement"}:
        return "requirement", 0.98
    if (
        profile == "bcra_a7724"
        and reference
        and (
            re.fullmatch(r"(?:RCC|RCA|RIR|RMC|RGI)\d{3}", reference)
            or re.fullmatch(r"11\.3\.\d+(?:\.\d+){1,3}", reference)
        )
    ):
        return "requirement", 0.995
    if profile == "pci_dss":
        if (
            column_band == "middle"
            and (reference or context_role == "testing_procedure")
            and re.search(
            r"\b(?:examine|interview|observe|inspect|obtain|verify|check|compare|review|test)\b",
            text,
            re.IGNORECASE,
            )
        ):
            return "testing_procedure", 0.99
        if is_primary_reference(profile, reference) and column_band == "left":
            return "requirement", 0.99
        if column_band == "right":
            return "guidance", 0.96
    if profile == "pci_pin":
        if is_primary_reference(profile, reference) and column_band == "left":
            return "requirement", 0.98
        if column_band == "right" and reference:
            return "testing_procedure", 0.94
    if profile == "swift_cscf" and context_role in {
        "control_definition",
        "control_objective",
        "control_statement",
    }:
        return "requirement", 0.96
    if profile == "bcra_a7724" and administrative_bcra_text(text):
        return "context", 0.98
    return None


def training_priority(source: dict[str, Any], text: str) -> int:
    profile = source_profile(source)
    role = source.get("context_role")
    reference = source.get("reference")
    if is_hard_context(text):
        return 4
    if is_primary_reference(profile, reference) or is_testing_reference(reference):
        return 5
    if role in {
        "requirement",
        "testing_procedure",
        "control_objective",
        "control_statement",
        "customized_objective",
        "guidance",
    }:
        return 4
    return 1
