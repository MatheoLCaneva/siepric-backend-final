from __future__ import annotations

import re
from collections.abc import Iterable

from .profiles import (
    column_band as profile_column_band,
    detect_document_profile,
    is_hard_context,
    is_primary_reference,
    is_testing_reference,
    section_reference,
    strong_structural_label,
)
from .schemas import Segment, SourceBlock
from .text import (
    TextUnit,
    extract_reference,
    heading_context_role,
    looks_like_heading,
    split_block_units,
    stable_id,
)


_REQUIREMENT_RE = re.compile(
    r"\b(?:must|shall|is required to|are required to|"
    r"deber[aá]n?|(?:se\s+)?debe(?:n)?|se deber[aá]|tendr[aá]n?|"
    r"es obligatorio|son obligatorios)\b",
    re.IGNORECASE,
)
_PROHIBITION_RE = re.compile(
    r"\b(?:must not|shall not|may not|must never|(?:is|are|does|do)\s+(?:strictly\s+)?(?:not|never)|"
    r"(?:is|are)\s+(?:strictly\s+)?prohibited|no podr[aá]n?|"
    r"no (?:deber[aá]n?|debe(?:n)?)|nunca deber[aá])\b",
    re.IGNORECASE,
)
_PERMISSION_RE = re.compile(
    r"\b(?:may|can|(?:is|are)\s+(?:only\s+)?(?:allowed|permitted)|"
    r"podr[aá]n?|(?:se\s+)?puede(?:n)?|se podr[aá])\b",
    re.IGNORECASE,
)
_TEST_RE = re.compile(
    r"(?:testing procedures?|\b(?:examine|interview|observe|inspect|obtain|verify)\b|"
    r"procedimientos? de prueba|\b(?:examinar|entrevistar|observar|inspeccionar|obtener|verificar)\b)",
    re.IGNORECASE,
)
_GUIDANCE_RE = re.compile(
    r"(?:implementation guidance|implementation guidelines?|good practice|purpose|definitions?|examples?|"
    r"gu[ií]a de implementaci[oó]n|buenas pr[aá]cticas?|objetivo|definiciones?|ejemplos?)",
    re.IGNORECASE,
)


_IMPERATIVE_RE = re.compile(
    r"^(?:implement|maintain|define|establish|ensure|document|review|use|restrict|remove|"
    r"monitor|protect|perform|retain|apply|design|approve|supervise|assess|include|align|"
    r"adopt|identify|verify|configure|log|test|assign|train|develop|manage|classify|notify|"
    r"implementar|mantener|definir|establecer|asegurar|documentar|revisar|utilizar|"
    r"restringir|remover|monitorear|proteger|realizar|conservar|aplicar|diseñar|aprobar|"
    r"supervisar|evaluar|garantizar|disponer|contar|incluir|alinearse|adoptar|identificar|"
    r"verificar|configurar|registrar|probar|asignar|capacitar|desarrollar|gestionar|"
    r"clasificar|notificar)\b",
    re.IGNORECASE,
)
_ACTIVE_PREDICATE_RE = re.compile(
    r"\b(?:safeguards?|protects?|maintains?|implements?|defines?|establishes?|ensures?|"
    r"documents?|reviews?|restricts?|monitors?|retains?|applies|approves?|assesses|"
    r"identifies|configures?|manages?|stores?|transmits?|prevents?|detects?|supports?|"
    r"tracks?|includes?|coordinates?|reports?|uses?|captures?|records?|confirms?|provides?|"
    r"allows?|requires?|receives?|results?|performs?|removes?|blocks?|contains?|acknowledges?|"
    r"protege|mantiene|implementa|define|establece|asegura|documenta|revisa|restringe|"
    r"monitorea|conserva|aplica|aprueba|eval[uú]a|identifica|configura|gestiona|almacena|"
    r"transmite|previene|detecta|incluye|coordina|informa|provee|ofrece|ejecuta|realiza|"
    r"garantiza|permite|administra|controla)\b",
    re.IGNORECASE,
)
_LEADING_NORMATIVE_REFERENCE_RE = re.compile(
    r"^(?:(?:requirement|control objective)\s+\d+|(?:[A-Z]\s*)?\d+(?:[.-]\d+)+)(?!\.[a-z]\b)",
    re.IGNORECASE,
)
_MULTI_REFERENCE_RE = re.compile(r"(?<!\w)\d+(?:\.\d+){1,3}\.?\b")
_EMBEDDED_REFERENCE_PATTERNS = {
    "pci_dss": re.compile(
        r"(?<![\w.(])(?:A?\d+(?:\.\d+){2,4}(?:\.[a-z])?)\s+"
        r"(?=(?:Additional\s+(?:requirement|testing procedure)|[A-Z]))",
    ),
    "pci_pin": re.compile(
        r"(?<![\w.(])(?:(?:Requirement|Control Objective)\s+\d+(?:\.\d+)*|"
        r"\d+(?:-\d+)+(?:\.\d+)*(?:\.[a-z])?)\s+"
        r"(?=(?:Additional\s+(?:requirement|testing procedure)|[A-Z]))",
    ),
    "bcra_a7724": re.compile(
        r"(?<![\w.(])(?:(?:RCC|RCA|RIR|RMC|RGI)\d{3}|"
        r"\d+(?:\.\d+){2,5}\.)\s+(?=[A-ZÁÉÍÓÚÑ])"
    ),
}
_CONTINUED_REFERENCE_RE = re.compile(
    r"^\s*(?P<reference>(?:A?\d+(?:\.\d+){2,4}|\d+(?:-\d+)+(?:\.\d+)*))\s+"
    r"\(?continued(?:\s+on\s+(?:the\s+)?next\s+page)?\)?\.?\s*(?P<remainder>.*)$",
    re.IGNORECASE,
)
_CONTINUED_SUFFIX_RE = re.compile(
    r"\s*\(\s*continued(?:\s+on\s+(?:the\s+)?next\s+page)?\s*\)\s*$",
    re.IGNORECASE,
)
_EMBEDDED_RELATED_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])\s+(?=(?:Notes?\s*:|See\b|Refer to\b|For example\b|As an example\b))",
    re.IGNORECASE,
)


def _split_embedded_references(unit: TextUnit, profile: str) -> list[TextUnit]:
    pattern = _EMBEDDED_REFERENCE_PATTERNS.get(profile)
    if pattern is None:
        return [unit]
    matches = list(pattern.finditer(unit.text))
    boundaries = [match.start() for match in matches if match.start() > 0]
    if not boundaries:
        return [unit]
    starts = [0, *boundaries]
    ends = [*boundaries, len(unit.text)]
    return [
        TextUnit(unit.text[start:end].strip(), unit.is_bullet and index == 0)
        for index, (start, end) in enumerate(zip(starts, ends, strict=False))
        if unit.text[start:end].strip()
    ]


def _split_embedded_related_content(unit: TextUnit) -> list[TextUnit]:
    parts = _EMBEDDED_RELATED_BOUNDARY_RE.split(unit.text)
    return [
        TextUnit(part.strip(), unit.is_bullet and index == 0)
        for index, part in enumerate(parts)
        if part.strip()
    ]


def _scope_heading(profile: str, text: str) -> str | None:
    compact = re.sub(r"\s+", " ", text).strip()
    if profile == "pci_pin":
        if re.match(r"^Transaction Processing Operations$", compact, re.IGNORECASE):
            return "transaction_processing"
        if re.match(
            r"^A1\s*[–—-]\s*Remote Key(?:-| )Distribution\b",
            compact,
            re.IGNORECASE,
        ):
            return "annex_a_remote_key_distribution"
        if re.match(
            r"^A2\s*[–—-]\s*Certification and Registration Authority Operations\b",
            compact,
            re.IGNORECASE,
        ):
            return "annex_a_certification_registration_authority"
        if re.match(r"^Normative Annex A\b", compact, re.IGNORECASE):
            return "normative_annex_a_introduction"
        if re.match(r"^Normative Annex B\b", compact, re.IGNORECASE):
            return "normative_annex_b"
        if re.match(r"^Normative Annex C\b", compact, re.IGNORECASE):
            return "normative_annex_c"
        if re.match(r"^Appendix A:\s*Applicability of Requirements$", compact, re.IGNORECASE):
            return "appendix_a_applicability"
    if profile == "swift_cscf":
        if re.match(r"^\d+\.\d+A?\s+", compact, re.IGNORECASE):
            return "security_control_catalog"
        if re.match(
            r"^(?:Risk Driver Summary Matrix|Secure Zone Reference Architectures|"
            r"Sample Threat Scenarios|Glossary of Terms|Mapping to Industry Standards)\b",
            compact,
            re.IGNORECASE,
        ):
            return "supporting_material"
        if re.match(r"^Appendix\b", compact, re.IGNORECASE):
            return "appendix"
    return None


def weak_clause_type(
    text: str,
    context_role: str | None = None,
    column_band: str | None = None,
    reference: str | None = None,
    filename: str = "",
    document_profile: str | None = None,
) -> tuple[str, str, float]:
    profile = document_profile or detect_document_profile(filename)
    structural = strong_structural_label(
        profile,
        text=text,
        context_role=context_role,
        reference=reference,
        column_band=column_band,
    )
    if structural is not None:
        clause_type, confidence = structural
        if clause_type != "requirement":
            modality = "not_applicable"
        elif _PROHIBITION_RE.search(text):
            modality = "prohibition"
        elif _PERMISSION_RE.search(text):
            modality = "permission"
        else:
            modality = "obligation"
        return clause_type, modality, confidence
    if profile == "swift_cscf":
        # CSCF describes controls and implementation guidance but does not
        # provide PCI-style formal testing procedures.
        return "context", "not_applicable", 0.98
    if profile == "bcra_a7724":
        # A7724 has obligations and technical-requirement tables, but no
        # PCI-style testing-procedure column.  A bare verb such as
        # ``verificar`` must therefore not turn a condition into evidence.
        if _PROHIBITION_RE.search(text):
            return "requirement", "prohibition", 0.90
        if _REQUIREMENT_RE.search(text):
            return "requirement", "obligation", 0.86
        if _PERMISSION_RE.search(text):
            return "requirement", "permission", 0.72
        if _IMPERATIVE_RE.search(text):
            return "requirement", "obligation", 0.78
        if _GUIDANCE_RE.search(text):
            return "guidance", "not_applicable", 0.72
        return "context", "not_applicable", 0.78
    if is_hard_context(text):
        return "context", "not_applicable", 0.995
    filename_lower = filename.lower()
    if (
        len(_MULTI_REFERENCE_RE.findall(text)) >= 3
        and not _REQUIREMENT_RE.search(text)
        and not _PROHIBITION_RE.search(text)
        and not _TEST_RE.search(text)
    ):
        return "context", "not_applicable", 0.95
    if reference and re.search(r"\.[a-z]$", reference, re.I) and _TEST_RE.search(text):
        return "testing_procedure", "not_applicable", 0.94
    if context_role == "testing_procedure":
        return "testing_procedure", "not_applicable", 0.88
    if context_role in {"guidance", "customized_objective"}:
        return "guidance", "not_applicable", 0.82
    if context_role in {"requirement", "control_objective", "control_statement"}:
        return "requirement", "obligation", 0.82
    if "pci-dss" in filename_lower or "pci_dss" in filename_lower:
        if column_band == "right":
            return "guidance", "not_applicable", 0.88
        if column_band == "middle" and (
            (reference and _TEST_RE.search(text))
            or (reference and re.search(r"\.[a-z]$", reference, re.I))
            or context_role == "testing_procedure"
        ):
            return "testing_procedure", "not_applicable", 0.9
        if _TEST_RE.search(text):
            return "context", "not_applicable", 0.97
    if "pci_pin" in filename_lower or "pci-pin" in filename_lower:
        if column_band in {"middle", "right"} and _TEST_RE.search(text):
            return "testing_procedure", "not_applicable", 0.88
    if _TEST_RE.search(text) and not _REQUIREMENT_RE.search(text):
        return "testing_procedure", "not_applicable", 0.78
    if _PROHIBITION_RE.search(text):
        return "requirement", "prohibition", 0.9
    if _REQUIREMENT_RE.search(text):
        return "requirement", "obligation", 0.86
    if _PERMISSION_RE.search(text):
        return "requirement", "permission", 0.68
    if _LEADING_NORMATIVE_REFERENCE_RE.search(text) and not _TEST_RE.search(text):
        return "requirement", "obligation", 0.74
    if _IMPERATIVE_RE.search(text):
        return "requirement", "obligation", 0.76
    if _GUIDANCE_RE.search(text) or re.search(r"\bshould\b", text, re.I):
        return "guidance", "not_applicable", 0.65
    # Absence of normative, testing and guidance cues is a usable negative
    # signal for weak supervision.  It is not treated as gold truth.
    return "context", "not_applicable", 0.72


def segment_blocks(
    blocks: Iterable[SourceBlock],
    document_profile: str | None = None,
) -> list[Segment]:
    block_list = list(blocks)
    if not block_list:
        return []
    block_list.sort(
        key=lambda block: (
            block.document_id,
            block.page,
            round(block.bbox[1], 1),
            block.bbox[0],
            block.block_index,
        )
    )
    profile = document_profile or detect_document_profile(block_list[0].filename, block_list)
    segments: list[Segment] = []
    section_by_document: dict[str, str | None] = {}
    control_reference_by_document: dict[str, str | None] = {}
    scope_by_document: dict[str, str] = {}
    reference_by_context: dict[
        tuple[str, str, str], tuple[str, str | None, int]
    ] = {}
    role_by_context: dict[tuple[str, str, str], str | None] = {}
    heading_by_context: dict[tuple[str, str, str], str | None] = {}
    heading_token_by_context: dict[tuple[str, str, str], str | None] = {}
    # A normative lead-in such as "Las entidades deberán promover:" belongs
    # to each following noun-phrase bullet.  Keeping it here prevents examples
    # with a missing subject/action from reaching either training or inference.
    lead_in_by_context: dict[tuple[str, str, str], tuple[str, SourceBlock]] = {}
    for block in block_list:
        current_section = section_by_document.get(block.document_id)
        detected_scope = _scope_heading(profile, block.text)
        if detected_scope is not None:
            scope_by_document[block.document_id] = detected_scope
            stale_keys = [
                key
                for key in reference_by_context
                if key[0] == block.document_id and key[1] == detected_scope
            ]
            for key in stale_keys:
                reference_by_context.pop(key, None)
                role_by_context.pop(key, None)
                heading_by_context.pop(key, None)
                heading_token_by_context.pop(key, None)
                lead_in_by_context.pop(key, None)
            if detected_scope != "security_control_catalog":
                control_reference_by_document[block.document_id] = None
        current_scope = scope_by_document.get(
            block.document_id,
            {
                "pci_dss": "defined_approach",
                "pci_pin": "front_matter",
                "swift_cscf": "front_matter",
                "bcra_a7724": "general_provisions",
            }.get(profile, "document"),
        )
        x_ratio = block.bbox[0] / block.page_width
        column_band = profile_column_band(profile, x_ratio)
        role_key = (block.document_id, current_scope, column_band)
        current_role = role_by_context.get(role_key)
        raw_units = split_block_units(
            block.text,
            max_chars=5_000 if profile == "bcra_a7724" else 900,
        )
        units = [
            related
            for unit in raw_units
            for expanded in _split_embedded_references(unit, profile)
            for related in _split_embedded_related_content(expanded)
        ]
        pending_continuation_reference: str | None = None
        for local_index, unit in enumerate(units):
            text = unit.text
            if len(text) < 5:
                continue
            text = _CONTINUED_SUFFIX_RE.sub("", text).strip()
            if len(text) < 5:
                continue
            continuation = _CONTINUED_REFERENCE_RE.match(text)
            continuation_base: str | None = None
            continuation_guidance = False
            if continuation:
                continued_reference = continuation.group("reference")
                remainder = continuation.group("remainder").strip()
                if not remainder:
                    pending_continuation_reference = continued_reference
                    continue
                text = remainder
                continuation_base = continued_reference
                continuation_guidance = True
            pci_dss_requirement_heading = bool(
                profile == "pci_dss"
                and re.match(r"^Requirement\s+\d+\s*:\s*\S", text, re.I)
            )
            contextual_citation = bool(
                current_role == "guidance"
                and str(heading_by_context.get(role_key) or "").lower()
                == "further information"
                and heading_context_role(text, profile) is None
            )
            if (
                looks_like_heading(text) or pci_dss_requirement_heading
            ) and not contextual_citation:
                lead_in_by_context.pop(role_key, None)
                compact_heading = re.sub(r"\s+", " ", text).strip(" :")
                if pci_dss_requirement_heading:
                    current_section = text
                    section_by_document[block.document_id] = text
                    for lane in ("left", "middle", "right"):
                        lane_key = (block.document_id, current_scope, lane)
                        role_by_context[lane_key] = None
                        heading_by_context[lane_key] = compact_heading
                        heading_token_by_context[lane_key] = stable_id(
                            block.document_id,
                            block.page,
                            block.block_index,
                            lane,
                            compact_heading,
                        )
                    continue
                if profile == "pci_dss" and re.search(
                    r"Defined Approach Requirements\s+Defined Approach Testing Procedures\s+Purpose$",
                    compact_heading,
                    re.IGNORECASE,
                ):
                    current_section = text
                    section_by_document[block.document_id] = text
                    for lane, lane_role, lane_heading in (
                        ("left", "requirement", "Defined Approach Requirements"),
                        ("middle", "testing_procedure", "Defined Approach Testing Procedures"),
                        ("right", "guidance", "Purpose"),
                    ):
                        lane_key = (block.document_id, current_scope, lane)
                        role_by_context[lane_key] = lane_role
                        heading_by_context[lane_key] = lane_heading
                        heading_token_by_context[lane_key] = stable_id(
                            block.document_id,
                            block.page,
                            block.block_index,
                            lane,
                            lane_heading,
                        )
                    continue
                if profile == "pci_dss" and re.search(
                    r"Requirements and Testing Procedures\s+Guidance$",
                    compact_heading,
                    re.IGNORECASE,
                ):
                    current_section = text
                    section_by_document[block.document_id] = text
                    right_key = (block.document_id, current_scope, "right")
                    role_by_context[right_key] = "guidance"
                    heading_by_context[right_key] = "Guidance"
                    heading_token_by_context[right_key] = stable_id(
                        block.document_id,
                        block.page,
                        block.block_index,
                        "right",
                        "Guidance",
                    )
                    continue
                role = heading_context_role(text, profile)
                if role is not None:
                    current_role = role
                    role_by_context[role_key] = role
                    heading_by_context[role_key] = compact_heading
                    heading_token_by_context[role_key] = stable_id(
                        block.document_id,
                        block.page,
                        block.block_index,
                        column_band,
                        compact_heading,
                    )
                else:
                    current_section = text
                    current_role = None
                    section_by_document[block.document_id] = text
                    role_by_context[role_key] = None
                    heading_by_context[role_key] = compact_heading
                    heading_token_by_context[role_key] = stable_id(
                        block.document_id,
                        block.page,
                        block.block_index,
                        column_band,
                        compact_heading,
                    )
                    if profile == "swift_cscf":
                        swift_reference = re.match(
                            r"^\s*(\d+\.\d+(?:\.\d+)?A?)\b",
                            text,
                            re.IGNORECASE,
                        )
                        if swift_reference:
                            control_reference_by_document[block.document_id] = swift_reference.group(1).upper()
                continue
            is_normative_lead_in = (
                text.rstrip().endswith(":")
                and (
                    _REQUIREMENT_RE.search(text)
                    or _LEADING_NORMATIVE_REFERENCE_RE.search(text)
                    or re.search(
                        r"\b(?:responsibilities|responsabilidades)\b",
                        text,
                        re.I,
                    )
                    or re.search(
                        r"\b(?:provided\s+that|subject\s+to|siempre\s+que|"
                        r"a\s+condici[oó]n\s+de)\s*:$",
                        text,
                        re.I,
                    )
                )
            )
            if is_normative_lead_in:
                lead_in_by_context[role_key] = (text, block)
                # The lead-in is not an independent obligation.  It will be
                # attached to bullets that need it.  A numbered normative
                # lead-in is also retained as its own hierarchical identity
                # (for example PCI PIN 21-3 followed by 21-3.1 to 21-3.3).
                if not _LEADING_NORMATIVE_REFERENCE_RE.search(text):
                    continue

            context_prefix: str | None = None
            context_source: SourceBlock | None = None
            segment_role = current_role
            if continuation_guidance:
                segment_role = "guidance"
            if re.match(r"^Control Objective\s*:", text, re.IGNORECASE):
                segment_role = "control_objective"
            elif re.match(r"^Control Statement\s*:", text, re.IGNORECASE):
                segment_role = "control_statement"
            elif profile == "pci_pin" and re.match(
                r"^(?:Control Objective|Requirement)\s+\d+\s*:",
                text,
                re.IGNORECASE,
            ):
                segment_role = "requirement"
            pending_lead_in = lead_in_by_context.get(role_key)
            has_own_predicate = bool(
                _REQUIREMENT_RE.search(text)
                or _PROHIBITION_RE.search(text)
                or _PERMISSION_RE.search(text)
                or _IMPERATIVE_RE.search(text)
                or _ACTIVE_PREDICATE_RE.search(text)
                or _LEADING_NORMATIVE_REFERENCE_RE.search(text)
            )
            if re.fullmatch(r"\s*In\s+use[.;]?\s*", text, re.IGNORECASE):
                has_own_predicate = False
            if (
                pending_lead_in
                and not has_own_predicate
                and (unit.is_bullet or profile == "bcra_a7724")
            ):
                context_prefix, context_source = pending_lead_in
                text = f"{context_prefix} {text}"
                segment_role = "requirement"
            elif unit.is_bullet and pending_lead_in:
                context_prefix, context_source = pending_lead_in
                segment_role = "requirement"
            elif not unit.is_bullet and not is_normative_lead_in:
                lead_in_by_context.pop(role_key, None)

            reference, base_reference = extract_reference(text)
            if (
                reference is None
                and profile == "pci_dss"
                and context_prefix
            ):
                reference, base_reference = extract_reference(context_prefix)
                reference_inherited = reference is not None
            else:
                reference_inherited = bool(
                    profile == "pci_dss" and context_prefix and reference is not None
                )
            if reference is not None and profile == "pci_pin":
                normative_base = re.sub(r"\.[a-z]$", "", reference, flags=re.IGNORECASE)
                if not is_primary_reference("pci_pin", normative_base):
                    reference = None
                    base_reference = None
            if (
                profile in {"pci_dss", "pci_pin"}
                and column_band == "left"
                and is_primary_reference(profile, reference)
            ):
                segment_role = "requirement"
            elif profile in {"pci_dss", "pci_pin"} and is_testing_reference(reference):
                segment_role = "testing_procedure"
            if pending_continuation_reference and unit.is_bullet and reference is None:
                reference = pending_continuation_reference
                base_reference = pending_continuation_reference
                reference_inherited = True
                segment_role = "requirement"
                pending_continuation_reference = None
            elif pending_continuation_reference:
                pending_continuation_reference = None
            if continuation_base is not None:
                reference = None
                base_reference = continuation_base
            if reference is not None and profile == "pci_pin":
                reference_by_context[role_key] = (
                    reference,
                    base_reference,
                    block.page,
                )
            elif reference is None and profile == "pci_pin":
                inherited_reference = reference_by_context.get(role_key)
                if (
                    inherited_reference is not None
                    and 0 <= block.page - inherited_reference[2] <= 1
                ):
                    reference, base_reference, _ = inherited_reference
                    reference_inherited = True
                elif inherited_reference is not None:
                    reference_by_context.pop(role_key, None)
            if reference is None and segment_role in {
                "control_objective",
                "control_statement",
            }:
                reference = (
                    control_reference_by_document.get(block.document_id)
                    or section_reference(profile, current_section)
                )
                base_reference = reference
            if profile == "swift_cscf" and base_reference is None:
                base_reference = control_reference_by_document.get(block.document_id)
            segment_id = stable_id(
                block.document_id,
                block.page,
                block.block_index,
                local_index,
                text,
            )
            segments.append(
                Segment(
                    segment_id=segment_id,
                    source=block,
                    text=text,
                    section=current_section,
                    reference=reference,
                    base_reference=base_reference,
                    reference_inherited=reference_inherited,
                    context_role=segment_role,
                    context_prefix=context_prefix,
                    context_source=context_source,
                    metadata={
                        "identity_scope": current_scope,
                        "continued_reference": continuation_base,
                        "context_heading": heading_by_context.get(role_key),
                        "context_heading_token": heading_token_by_context.get(role_key),
                    },
                )
            )
    return segments
