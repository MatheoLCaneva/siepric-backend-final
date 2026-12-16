from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .association import (
    AssociationDecision,
    StructuralAssociationEngine,
    detect_document_general_pages,
)
from .model import ModelBundle
from .pdf_reader import PdfBlockReader
from .profiles import (
    administrative_bcra_text,
    column_band,
    detect_document_profile,
    is_hard_context,
    is_primary_reference,
    is_testing_reference,
    related_content_kind,
)
from .segmenter import weak_clause_type
from .structure import extract_document_structure, segments_for_document
from .weak_labels import infer_modality


_TEMPORAL_CUE_RE = re.compile(
    r"\b(?:regularly|annual(?:ly)?|periodically|continuous(?:ly)?|at\s+all\s+times|"
    r"immediately|upon\s+hire|on\s+(?:an\s+)?(?:ongoing|regular)\s+basis|"
    r"daily|weekly|monthly|quarterly|"
    r"at\s+least\s+(?:once\s+)?every|within\s+\w+\s+(?:hours?|days?|weeks?|months?|years?)|"
    r"regularmente|anualmente|peri[oó]dicamente|continuamente|inmediatamente|"
    r"de\s+(?:manera|forma)\s+(?:continua|regular)|en\s+forma\s+inmediata|"
    r"diariamente|semanalmente|"
    r"mensualmente|trimestralmente|semestralmente|periodicidad|peri[oó]dica\s+(?:m[ií]nima\s+)?anual|"
    r"con\s+una\s+antelaci[oó]n\s+(?:m[ií]nima\s+de\s+\w+\s+(?:horas?|d[ií]as?|semanas?|mes(?:es)?|años?)|no\s+menor\s+al\s+tiempo\s+operativo\s+necesario)|"
    r"(?:en\s+)?(?:un\s+)?tiempo\s+no\s+mayor\s+a\s+\w+\s+(?:horas?|d[ií]as?|semanas?|mes(?:es)?|años?)|"
    r"no\s+mayor\s+al\s+plazo\s+[^,.;:]+|"
    r"dentro\s+de\s+\w+\s+(?:horas?|d[ií]as?|semanas?|mes(?:es)?|años?))\b",
    re.IGNORECASE,
)
_DANGLING_EVIDENCE_RE = re.compile(
    r"\b(?:and|or|of|for|to|with|de|del|para|con|y|o)$",
    re.IGNORECASE,
)
_MINIMUM_STRUCTURAL_ASSOCIATION_CONFIDENCE = 0.80
_INLINE_CONTEXT_PREFIX_RE = re.compile(
    r"^(?P<label>Applicability Notes?|Customized Approach Objective|"
    r"Purpose|Guidance|Notes?)\s*:\s*\S",
    re.IGNORECASE,
)


def _texts(spans: list[dict[str, Any]]) -> list[str]:
    return [span["text"] for span in spans]


def _scope(segment: Any) -> str:
    return str(segment.metadata.get("identity_scope") or "document")


def _reference_key(segment: Any, reference: str | None) -> str | None:
    if not reference:
        return None
    return f"{_scope(segment)}::{reference}"


def _mark_cross_page_context_continuations(
    segments: list[Any],
    document_profile: str,
) -> None:
    """Keep an inline contextual sentence intact when it crosses a page."""

    ordered = sorted(
        segments,
        key=lambda value: (
            int(value.source.page),
            float(value.source.bbox[1]),
            float(value.source.bbox[0]),
            int(value.source.block_index),
        ),
    )
    for index, segment in enumerate(ordered):
        match = _INLINE_CONTEXT_PREFIX_RE.match(segment.text.strip())
        if match is None:
            continue
        if float(segment.source.bbox[3]) < float(segment.source.page_height) * 0.72:
            continue
        if re.search(r"[.!?;:]\s*[\])}”’\"']*$", segment.text.strip()):
            continue
        if any(
            candidate.source.page == segment.source.page
            and candidate.source.block_index == segment.source.block_index
            for candidate in ordered[index + 1 :]
        ):
            continue

        source_lane = column_band(
            document_profile,
            float(segment.source.bbox[0]) / max(1.0, float(segment.source.page_width)),
        )
        continuation = None
        for candidate in ordered[index + 1 :]:
            if int(candidate.source.page) > int(segment.source.page) + 1:
                break
            if int(candidate.source.page) != int(segment.source.page) + 1:
                continue
            candidate_lane = column_band(
                document_profile,
                float(candidate.source.bbox[0])
                / max(1.0, float(candidate.source.page_width)),
            )
            if (
                _scope(candidate) == _scope(segment)
                and candidate_lane == source_lane
                and float(candidate.source.bbox[1])
                <= float(candidate.source.page_height) * 0.22
                and re.match(r"^[\s(\[\{\"'“‘]*[a-záéíóúñ]", candidate.text)
            ):
                continuation = candidate
                break
        if continuation is None:
            continue

        label = re.sub(r"\s+", " ", match.group("label")).strip()
        kind = {
            "applicability note": "applicability_note",
            "applicability notes": "applicability_note",
            "customized approach objective": "customized_approach_objective",
            "purpose": "purpose",
            "guidance": "guidance",
            "note": "note",
            "notes": "note",
        }[label.lower()]
        token = f"continuacion-contextual-{segment.segment_id}"
        for value in (segment, continuation):
            value.metadata["context_heading"] = label
            value.metadata["context_heading_token"] = token
            value.metadata["context_continuation_kind"] = kind


def _source_context(segment: Any, document_profile: str) -> dict[str, Any]:
    x_ratio = segment.source.bbox[0] / segment.source.page_width
    column_band_value = column_band(document_profile, x_ratio)
    return {
        "filename": segment.source.filename,
        "document_profile": document_profile,
        "context_role": segment.context_role,
        "column_band": column_band_value,
        "reference": segment.reference,
        "base_reference": segment.base_reference,
        "reference_inherited": segment.reference_inherited,
        "assembled": bool(segment.context_prefix) or bool(
            segment.metadata.get("assembled_from_table")
        ),
        "identity_scope": _scope(segment),
        "bbox_normalized": [
            segment.source.bbox[0] / segment.source.page_width,
            segment.source.bbox[1] / segment.source.page_height,
            segment.source.bbox[2] / segment.source.page_width,
            segment.source.bbox[3] / segment.source.page_height,
        ],
    }


def _source_payload(segment: Any, document_profile: str) -> dict[str, Any]:
    return {
        "documento": segment.source.filename,
        "perfil_documental": document_profile,
        "pagina_pdf": segment.source.page,
        "seccion": segment.section,
        "referencia": segment.reference,
        "referencia_heredada": segment.reference_inherited,
        "ambito_normativo": _scope(segment),
        "bbox": [round(value, 2) for value in segment.source.bbox],
        "ensamblado_con_contexto": bool(segment.context_prefix) or bool(
            segment.metadata.get("assembled_from_table")
        ),
        "fragmento_introductorio": (
            {
                "texto": segment.context_prefix,
                "pagina_pdf": segment.context_source.page,
                "bbox": [round(value, 2) for value in segment.context_source.bbox],
            }
            if segment.context_source is not None
            else None
        ),
        "estructura": {
            key: value
            for key, value in segment.metadata.items()
            if value is not None and key not in {"identity_scope"}
        },
    }


def _explicit_normative_signal(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:must|shall|is required to|are required to|is responsible for|"
            r"deber[aá]n?|(?:se\s+)?debe(?:n)?|tendr[aá]n?|se deber[aá])\b",
            text,
            re.IGNORECASE,
        )
        or re.match(
            r"^\s*(?:implement|maintain|define|establish|ensure|document|review|restrict|"
            r"protect|retain|approve|assess|identify|configure|manage|"
            r"implementar|mantener|definir|establecer|asegurar|documentar|revisar|"
            r"restringir|proteger|conservar|aprobar|evaluar|identificar|configurar|gestionar)\b",
            text,
            re.IGNORECASE,
        )
    )


def _explicit_modal_signal(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:must(?:\s+not|\s+never)?|shall(?:\s+not)?|is required to|"
            r"are required to|"
            r"deber[aá]n?|(?:se\s+)?debe(?:n)?|tendr[aá]n?|se deber[aá]|"
            r"no (?:deber[aá]n?|debe(?:n)?))\b",
            text,
            re.IGNORECASE,
        )
    )


def _section_related_content_kind(section: str | None, text: str) -> str | None:
    if (
        re.fullmatch(r"\s*Applicability Notes?\s*", section or "", re.IGNORECASE)
        and not _explicit_modal_signal(text)
    ):
        return "applicability_note"
    return None


def _structural_related_content_kind(
    segment: Any,
    document_profile: str,
) -> str | None:
    """Preserve the exact contextual subsection instead of flattening it."""

    continuation_kind = segment.metadata.get("context_continuation_kind")
    if continuation_kind:
        return str(continuation_kind)

    lane = column_band(
        document_profile,
        float(segment.source.bbox[0]) / max(1.0, float(segment.source.page_width)),
    )
    if is_testing_reference(segment.reference) or (
        lane == "left" and is_primary_reference(document_profile, segment.reference)
    ):
        return None

    heading = re.sub(
        r"\s+",
        " ",
        str(segment.metadata.get("context_heading") or ""),
    ).strip(" :").lower()
    if not heading:
        return None
    if heading.endswith("purpose"):
        return "purpose"
    if heading == "good practice":
        return "good_practice"
    if heading in {"definition", "definitions"}:
        return "definition"
    if heading in {"example", "examples"}:
        return "example"
    if heading in {"implementation guidance", "implementation guidelines"}:
        return "implementation_guidance"
    if heading == "further information":
        return "further_information"
    if heading == "control context":
        return "control_context"
    if heading in {"applicability note", "applicability notes"}:
        return "applicability_note"
    if heading == "customized approach objective":
        return "customized_approach_objective"
    if heading in {"note", "notes"}:
        return "note"
    return None


def _should_override_clause_type(
    clause_type: str,
    structural_confidence: float,
    text: str,
) -> bool:
    """Protect explicit obligations even when a cross-domain classifier disagrees."""

    return structural_confidence >= 0.94 or (
        clause_type == "requirement" and _explicit_modal_signal(text)
    )


def _should_emit_requirement(
    profile: str,
    segment: Any,
    fields: dict[str, list[dict[str, Any]]],
) -> bool:
    if profile == "pci_dss":
        x_ratio = segment.source.bbox[0] / segment.source.page_width
        return bool(
            is_primary_reference(profile, segment.reference)
            and column_band(profile, x_ratio) == "left"
        )
    if profile == "pci_pin":
        x_ratio = segment.source.bbox[0] / segment.source.page_width
        return bool(
            (
                is_primary_reference(profile, segment.reference)
                and column_band(profile, x_ratio) == "left"
            )
            or (
                segment.context_role in {"requirement", "annex_c_requirement"}
                and _explicit_normative_signal(segment.text)
                and (fields["action"] or fields["object"])
            )
            or segment.context_role == "annex_c_requirement"
        )
    if profile == "swift_cscf":
        return bool(
            segment.reference
            and segment.context_role in {"control_objective", "control_statement"}
        )
    if profile == "bcra_a7724":
        if is_primary_reference(profile, segment.reference):
            return not administrative_bcra_text(segment.text)
        return bool(
            not administrative_bcra_text(segment.text)
            and (
                segment.context_role == "requirement"
                or bool(segment.context_prefix)
                or _explicit_normative_signal(segment.text)
            )
            and (fields["action"] or fields["object"])
        )
    return bool((fields["action"] or fields["object"]) and _explicit_normative_signal(segment.text))


def _testing_payload(
    segment: Any,
    fields: dict[str, list[dict[str, Any]]],
    document_profile: str,
) -> dict[str, Any]:
    return {
        "referencia": segment.reference,
        "texto_original": segment.text,
        "metodos_verificacion": fields["verification_method"],
        "evidencias": fields["evidence_required"],
        "fuente": _source_payload(segment, document_profile),
    }


def _related_payload(
    segment: Any,
    kind: str,
    document_profile: str,
    association: AssociationDecision,
) -> dict[str, Any]:
    return {
        "tipo": kind,
        "texto_original": segment.text,
        "fuente": _source_payload(segment, document_profile),
        **association.to_payload(),
    }


def _automatic_requirement_association(
    association: AssociationDecision,
) -> str | None:
    if (
        association.destination == "requirement"
        and association.confidence >= _MINIMUM_STRUCTURAL_ASSOCIATION_CONFIDENCE
    ):
        return association.reference_key
    return None


def _sentence_bounds(text: str, position: int) -> tuple[int, int]:
    starts = [text.rfind(mark, 0, position) for mark in (".", "?", "!", "\n")]
    start = max(starts) + 1
    endings = [
        found + 1
        for mark in (".", "?", "!", "\n")
        if (found := text.find(mark, position)) >= 0
    ]
    return start, min(endings) if endings else len(text)


def _identified_texts(values: list[dict[str, Any]]) -> list[str]:
    texts = _texts(values)
    return texts or ["no identificado"]


_PASSIVE_AUX_RE = re.compile(
    r"^(?:is|are|was|were|be|been|son|es|est[aá]n?|ser[aá]n?)\b", re.IGNORECASE
)


def _obligation_payloads(
    text: str,
    fields: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    actions = fields["action"]
    ranges: list[tuple[int, int]] = []
    for action in actions:
        bounds = _sentence_bounds(text, int(action["start"]))
        if bounds not in ranges:
            ranges.append(bounds)
    if not ranges:
        ranges = [(0, len(text))]

    output: list[dict[str, Any]] = []
    field_map = {
        "sujeto": "subject",
        "accion": "action",
        "objeto": "object",
        "condicion": "condition",
        "periodicidad": "frequency",
    }
    for start, end in ranges:
        clause = text[start:end].strip()
        obligation: dict[str, Any] = {
            "modalidad": infer_modality(clause, "requirement"),
        }
        unidentified: list[str] = []
        for output_name, field_name in field_map.items():
            values = [
                span
                for span in fields[field_name]
                if int(span["start"]) < end and int(span["end"]) > start
            ]
            obligation[output_name] = _identified_texts(values)
            if not values:
                unidentified.append(output_name)
        obligation["campos_no_identificados"] = unidentified
        # v0.8.0: integration helpers. In passive clauses the regulated element
        # is the grammatical subject; in active clauses it is the object.
        passive = any(
            _PASSIVE_AUX_RE.match(str(value))
            for value in obligation["accion"]
            if value != "no identificado"
        )
        obligation["voz"] = "pasiva" if passive else "activa"
        regulated_source = obligation["sujeto"] if passive else obligation["objeto"]
        obligation["elemento_regulado"] = [
            value for value in regulated_source if value != "no identificado"
        ] or ["no identificado"]
        output.append(obligation)

    # A PDF list marker such as "a." can create a sentence boundary between
    # the governing predicate and its temporal qualifier. Preserve every
    # literal frequency by attaching an otherwise orphaned span to the nearest
    # predicate clause instead of silently dropping it from the JSON payload.
    for frequency in fields["frequency"]:
        frequency_start = int(frequency["start"])
        frequency_end = int(frequency["end"])
        if any(
            frequency_start < end and frequency_end > start
            for start, end in ranges
        ):
            continue
        nearest = min(
            range(len(ranges)),
            key=lambda index: min(
                abs(frequency_start - ranges[index][1]),
                abs(ranges[index][0] - frequency_end),
            ),
        )
        value = str(frequency["text"])
        periodicity = output[nearest]["periodicidad"]
        if periodicity == ["no identificado"]:
            output[nearest]["periodicidad"] = [value]
        elif value not in periodicity:
            periodicity.append(value)
        if output[nearest]["periodicidad"] != ["no identificado"]:
            output[nearest]["campos_no_identificados"] = [
                field
                for field in output[nearest]["campos_no_identificados"]
                if field != "periodicidad"
            ]
    return output


def _requirement_payload(
    segment: Any,
    prediction: dict[str, Any],
    confidence: dict[str, Any],
    document_profile: str,
    *,
    category: str = "normative_requirement",
) -> dict[str, Any]:
    fields = prediction["fields"]
    scope = _scope(segment)
    identifier_base = (
        f"{segment.source.document_id}-{scope}-{segment.reference or segment.segment_id}"
    )
    payload = {
        "id_requisito": identifier_base,
        "categoria": category,
        "identidad_normativa": {
            "ambito": scope,
            "referencia": segment.reference,
        },
        "fuente": _source_payload(segment, document_profile),
        "texto_original": segment.text,
        "obligaciones": _obligation_payloads(segment.text, fields),
        "controles_esperados": fields["control_expected"],
        "evidencias_requeridas": fields["evidence_required"],
        "metodos_verificacion": fields["verification_method"],
        "estado_campos": {
            "control_esperado": (
                "identificado" if fields["control_expected"] else "no identificado"
            ),
            "evidencia_requerida": (
                "identificada" if fields["evidence_required"] else "no identificada"
            ),
            "metodo_verificacion": (
                "identificado" if fields["verification_method"] else "no identificado"
            ),
        },
        "procedimientos_verificacion": [],
        "contenido_relacionado": [],
        "confianza": confidence,
        "estado_revision": "pendiente",
        "_base_reference": _reference_key(
            segment,
            segment.base_reference or segment.reference,
        ),
        "_merge_key": identifier_base,
    }
    if applicability := segment.metadata.get("applicability_text"):
        payload["alcance_normativo"] = applicability
    return payload


def _merge_requirement_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in rows:
        merge_key = row.pop("_merge_key")
        if merge_key not in merged:
            merged[merge_key] = row
            continue
        target = merged[merge_key]
        existing_fragment_texts = {
            fragment["texto_original"]
            for fragment in target["fuente"].get("fragmentos", [])
        } or {target["texto_original"]}
        if row["texto_original"] in existing_fragment_texts:
            continue
        original_target_text = target["texto_original"]
        separator = "\n"
        offset = len(original_target_text) + len(separator)
        if "fragmentos" not in target["fuente"]:
            target["fuente"]["fragmentos"] = [
                {**target["fuente"], "texto_original": original_target_text}
            ]
        target["fuente"]["fragmentos"].append(
            {**row["fuente"], "texto_original": row["texto_original"]}
        )
        target["texto_original"] = original_target_text + separator + row["texto_original"]
        existing_obligations = {
            json.dumps(value, ensure_ascii=False, sort_keys=True)
            for value in target["obligaciones"]
        }
        for obligation in row["obligaciones"]:
            key = json.dumps(obligation, ensure_ascii=False, sort_keys=True)
            if key not in existing_obligations:
                target["obligaciones"].append(obligation)
                existing_obligations.add(key)

        for field_name in (
            "controles_esperados",
            "evidencias_requeridas",
            "metodos_verificacion",
        ):
            existing = {
                (
                    item.get("text"),
                    item.get("fuente", {}).get("referencia"),
                    item.get("fuente", {}).get("pagina_pdf"),
                )
                for item in target[field_name]
            }
            for item in row[field_name]:
                candidate = dict(item)
                if "fuente" not in candidate:
                    candidate["start"] = int(candidate["start"]) + offset
                    candidate["end"] = int(candidate["end"]) + offset
                key = (
                    candidate.get("text"),
                    candidate.get("fuente", {}).get("referencia"),
                    candidate.get("fuente", {}).get("pagina_pdf"),
                )
                if key not in existing:
                    target[field_name].append(candidate)
                    existing.add(key)

        target["estado_campos"] = {
            "control_esperado": (
                "identificado" if target["controles_esperados"] else "no identificado"
            ),
            "evidencia_requerida": (
                "identificada" if target["evidencias_requeridas"] else "no identificada"
            ),
            "metodo_verificacion": (
                "identificado" if target["metodos_verificacion"] else "no identificado"
            ),
        }

        for confidence_name in (
            "clause",
            "model_clause",
            "structural_signal",
            "roles",
            "controls",
            "evidence",
            "verification_methods",
        ):
            values = [
                value
                for value in (
                    target["confianza"].get(confidence_name),
                    row["confianza"].get(confidence_name),
                )
                if value is not None
            ]
            target["confianza"][confidence_name] = max(values) if values else None
    for target in merged.values():
        obligations = target.get("obligaciones", [])
        if any(
            obligation.get("accion") != ["no identificado"]
            for obligation in obligations
        ):
            target["obligaciones"] = [
                obligation
                for obligation in obligations
                if obligation.get("accion") != ["no identificado"]
            ]
    return list(merged.values())


def _deduplicate_reference_payloads(
    values: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    for value in values:
        source = value.get("fuente", {})
        key = (
            str(source.get("referencia") or "").lower(),
            re.sub(r"\s+", " ", str(value.get("texto_original") or "")).strip().lower(),
        )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        output.append(value)
    return output, duplicates


def _related_group_key(value: dict[str, Any]) -> tuple[str, ...]:
    source = value.get("fuente", {})
    structure = source.get("estructura", {})
    heading = str(
        structure.get("context_heading")
        or source.get("seccion")
        or value.get("tipo")
        or ""
    )
    return (
        str(value.get("tipo") or ""),
        str(value.get("referencia_asociada") or ""),
        str(value.get("ambito_asociado") or source.get("ambito_normativo") or ""),
        str(value.get("motivo_contenido_documental_general") or ""),
        re.sub(r"\s+", " ", heading).strip().lower(),
    )


def _context_heading_token(value: dict[str, Any]) -> str:
    return str(
        value.get("fuente", {})
        .get("estructura", {})
        .get("context_heading_token")
        or ""
    )


def _can_group_related(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> bool:
    if _related_group_key(previous) != _related_group_key(current):
        return False
    previous_fragments = previous.get("fragmentos") or []
    previous_source = (
        previous_fragments[-1].get("fuente", {})
        if previous_fragments
        else previous.get("fuente", {})
    )
    current_source = current.get("fuente", {})
    previous_page = int(previous_source.get("pagina_pdf") or 0)
    current_page = int(current_source.get("pagina_pdf") or 0)
    if current_page == previous_page + 1:
        return True
    if current_page != previous_page:
        return False
    previous_bbox = previous_source.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    current_bbox = current_source.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    if previous_bbox == current_bbox:
        return True
    vertical_gap = float(current_bbox[1]) - float(previous_bbox[3])
    return -8.0 <= vertical_gap <= 36.0


def _association_methods(value: dict[str, Any]) -> list[str]:
    methods = value.get("metodos_asociacion")
    if methods:
        return [str(method) for method in methods]
    method = value.get("metodo_asociacion")
    return [str(method)] if method else []


def _merge_related_payload(
    target: dict[str, Any],
    value: dict[str, Any],
) -> None:
    target_fragments = target.setdefault(
        "fragmentos",
        [
            {
                "texto_original": target["texto_original"],
                "fuente": target["fuente"],
            }
        ],
    )
    incoming_fragments = value.get("fragmentos") or [
        {
            "texto_original": value["texto_original"],
            "fuente": value["fuente"],
        }
    ]
    existing = {
        (
            re.sub(r"\s+", " ", str(fragment.get("texto_original") or "")).strip(),
            int(fragment.get("fuente", {}).get("pagina_pdf") or 0),
            tuple(fragment.get("fuente", {}).get("bbox") or []),
        )
        for fragment in target_fragments
    }
    appended_texts: list[str] = []
    for fragment in incoming_fragments:
        key = (
            re.sub(r"\s+", " ", str(fragment.get("texto_original") or "")).strip(),
            int(fragment.get("fuente", {}).get("pagina_pdf") or 0),
            tuple(fragment.get("fuente", {}).get("bbox") or []),
        )
        if key not in existing:
            target_fragments.append(fragment)
            existing.add(key)
            appended_texts.append(str(fragment.get("texto_original") or "").strip())
    if appended_texts:
        target["texto_original"] = "\n".join(
            [target["texto_original"], *appended_texts]
        )

    methods = list(
        dict.fromkeys(
            [
                *_association_methods(target),
                *_association_methods(value),
            ]
        )
    )
    if len(methods) == 1:
        target["metodo_asociacion"] = methods[0]
        target.pop("metodos_asociacion", None)
    else:
        target["metodo_asociacion"] = "asociacion_estructural_compuesta"
        target["metodos_asociacion"] = methods
    target["confianza_asociacion"] = round(
        min(
            float(target.get("confianza_asociacion") or 0.0),
            float(value.get("confianza_asociacion") or 0.0),
        ),
        4,
    )
    target["asociacion_inferida"] = bool(
        target.get("asociacion_inferida") or value.get("asociacion_inferida")
    )
    target["senales_asociacion"] = list(
        dict.fromkeys(
            [
                *target.get("senales_asociacion", []),
                *value.get("senales_asociacion", []),
            ]
        )
    )
    target["cantidad_fragmentos"] = len(target_fragments)
    pages = sorted(
        {
            int(fragment.get("fuente", {}).get("pagina_pdf") or 0)
            for fragment in target_fragments
            if fragment.get("fuente", {}).get("pagina_pdf")
        }
    )
    target["fuente"] = {**target["fuente"], "paginas_pdf": pages}


def _group_related_content(
    values: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    deduplicated: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    duplicates = 0
    for value in values:
        source = value.get("fuente", {})
        key = (
            str(value.get("tipo") or ""),
            re.sub(r"\s+", " ", str(value.get("texto_original") or ""))
            .strip()
            .lower(),
            int(source.get("pagina_pdf") or 0),
            tuple(source.get("bbox") or []),
            str(value.get("referencia_asociada") or ""),
            str(value.get("motivo_contenido_documental_general") or ""),
        )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        candidate = dict(value)
        candidate["fuente"] = dict(value.get("fuente", {}))
        candidate["cantidad_fragmentos"] = 1
        deduplicated.append(candidate)

    output: list[dict[str, Any]] = []
    for value in deduplicated:
        if output and _can_group_related(output[-1], value):
            _merge_related_payload(output[-1], value)
            continue
        token = _context_heading_token(value)
        merge_target = next(
            (
                previous
                for previous in reversed(output)
                if token
                and _context_heading_token(previous) == token
                and _can_group_related(previous, value)
            ),
            None,
        )
        if merge_target is not None:
            _merge_related_payload(merge_target, value)
            continue
        output.append(value)
    return output, duplicates


def _attach_related_content(
    rows: list[dict[str, Any]],
    testing_by_reference: dict[str, list[dict[str, Any]]],
    related_by_reference: dict[str, list[dict[str, Any]]],
) -> None:
    for row in rows:
        base_reference = row.pop("_base_reference", None)
        if not base_reference:
            continue
        row["procedimientos_verificacion"], _ = _deduplicate_reference_payloads(
            testing_by_reference.get(base_reference, [])
        )
        row["contenido_relacionado"], _ = _group_related_content(
            related_by_reference.get(base_reference, [])
        )
        evidence_keys = {
            (
                item.get("text"),
                item.get("fuente", {}).get("referencia"),
                item.get("fuente", {}).get("pagina_pdf"),
            )
            for item in row["evidencias_requeridas"]
        }
        for procedure in row["procedimientos_verificacion"]:
            for evidence in procedure["evidencias"]:
                enriched = {
                    **evidence,
                    "origen": "procedimiento_de_prueba_vinculado",
                    "fuente": procedure["fuente"],
                }
                key = (
                    enriched.get("text"),
                    enriched["fuente"].get("referencia"),
                    enriched["fuente"].get("pagina_pdf"),
                )
                if key not in evidence_keys:
                    row["evidencias_requeridas"].append(enriched)
                    evidence_keys.add(key)
        procedure_methods = any(
            procedure.get("metodos_verificacion")
            for procedure in row["procedimientos_verificacion"]
        )
        row["estado_campos"] = {
            "control_esperado": (
                "identificado" if row["controles_esperados"] else "no identificado"
            ),
            "evidencia_requerida": (
                "identificada" if row["evidencias_requeridas"] else "no identificada"
            ),
            "metodo_verificacion": (
                "identificado"
                if row["metodos_verificacion"] or procedure_methods
                else "no identificado"
            ),
        }


def _enrich_profile_rows(
    rows: list[dict[str, Any]],
    document_profile: str,
    structure: dict[str, Any],
) -> None:
    if document_profile != "swift_cscf":
        return
    controls = structure.get("controles", {})
    for row in rows:
        reference = str(row.get("fuente", {}).get("referencia") or "").upper()
        if reference in controls:
            row["atributos_control"] = controls[reference]


def _row_scopes(row: dict[str, Any]) -> set[str]:
    source = row.get("fuente", {})
    scopes = {str(source.get("ambito_normativo") or "document")}
    for fragment in source.get("fragmentos", []):
        scopes.add(str(fragment.get("ambito_normativo") or "document"))
    return scopes


def _profile_quality_gates(
    document_profile: str,
    rows: list[dict[str, Any]],
    structure: dict[str, Any],
    unlinked_testing_count: int = 0,
    discarded_duplicate_testing: int = 0,
    unlinked_related_count: int = 0,
    document_general: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    document_general = document_general or []
    reference_identities = {
        (
            str(row.get("fuente", {}).get("ambito_normativo") or "document"),
            str(row.get("fuente", {}).get("referencia")),
        )
        for row in rows
        if row.get("fuente", {}).get("referencia")
    }
    references = {reference for _, reference in reference_identities}
    continuations = sum(
        bool(
            re.search(
                r"\(\s*continued(?:\s+on\s+(?:the\s+)?next\s+page)?\s*\)|"
                r"\bcontinued\s+on\s+(?:the\s+)?next\s+page\b",
                row["texto_original"],
                re.I,
            )
        )
        for row in rows
    )
    empty_actions = sum(
        obligation.get("accion") == ["no identificado"]
        for row in rows
        for obligation in row.get("obligaciones", [])
    )
    actionless_identities = {
        (
            str(row.get("fuente", {}).get("ambito_normativo") or "document"),
            str(row.get("fuente", {}).get("referencia")),
        )
        for row in rows
        if not any(
            action != "no identificado"
            for obligation in row.get("obligaciones", [])
            for action in obligation.get("accion", [])
        )
    }
    single_word_evidence = sum(
        len(str(span.get("text") or "").split()) < 2
        for row in rows
        for span in row.get("evidencias_requeridas", [])
    )
    explicit_verify_methods = sum(
        str(span.get("text") or "").lower() in {"verify", "verificar"}
        for row in rows
        for procedure in row.get("procedimientos_verificacion", [])
        for span in procedure.get("metodos_verificacion", [])
    )
    dangling_evidence = sum(
        bool(_DANGLING_EVIDENCE_RE.search(str(span.get("text") or "").strip()))
        for row in rows
        for span in row.get("evidencias_requeridas", [])
    )
    suspicious_actions = 0
    for row in rows:
        row_text = str(row.get("texto_original") or "")
        for obligation in row.get("obligaciones", []):
            actions = [
                str(action).strip().lower()
                for action in obligation.get("accion", [])
            ]
            invalid_exact = {
                "a",
                "after",
                "be block",
                "control",
                "controls",
                "per",
                "their",
                "under",
            }
            invalid_result_noun = any(
                action in {"result", "results"}
                and not re.search(rf"\b{re.escape(action)}\s+in\b", row_text, re.I)
                for action in actions
            )
            review_subjects = [
                str(subject).strip().lower()
                for subject in obligation.get("sujeto", [])
                if str(subject).strip().lower() != "no identificado"
            ]
            invalid_review_noun = (
                "reviews" in actions
                and any(
                    re.search(r"\b(?:code|log|configuration)$", subject)
                    for subject in review_subjects
                )
            )
            suspicious_actions += (
                any(action in invalid_exact for action in actions)
                or invalid_result_noun
                or invalid_review_noun
                or (
                    obligation.get("sujeto") == ["In"]
                    and actions == ["use"]
                )
            )
    temporal_without_frequency = sum(
        bool(_TEMPORAL_CUE_RE.search(row.get("texto_original", "")))
        and not any(
            obligation.get("periodicidad") != ["no identificado"]
            for obligation in row.get("obligaciones", [])
        )
        for row in rows
    )
    duplicated_procedures = 0
    cross_scope_related = 0
    state_inconsistencies = 0
    related_without_traceability = 0
    related_reference_mismatches = 0
    inferred_context_associations = 0
    explicit_context_associations = 0
    association_confidences: list[float] = []
    linked_context_fragments = 0
    low_confidence_context_associations = 0
    for row in rows:
        seen_procedures: set[tuple[str, str]] = set()
        row_scope = str(row.get("fuente", {}).get("ambito_normativo") or "document")
        for procedure in row.get("procedimientos_verificacion", []):
            key = (
                str(procedure.get("referencia") or "").lower(),
                re.sub(r"\s+", " ", procedure.get("texto_original", "")).strip().lower(),
            )
            duplicated_procedures += key in seen_procedures
            seen_procedures.add(key)
        for value in row.get("contenido_relacionado", []):
            value_scope = str(
                value.get("ambito_asociado")
                or value.get("fuente", {}).get("ambito_normativo")
                or "document"
            )
            cross_scope_related += value_scope != row_scope
            missing_trace = any(
                key not in value
                for key in (
                    "referencia_asociada",
                    "metodo_asociacion",
                    "confianza_asociacion",
                    "asociacion_inferida",
                )
            )
            related_without_traceability += missing_trace
            related_reference_mismatches += (
                str(value.get("referencia_asociada") or "")
                != str(row.get("fuente", {}).get("referencia") or "")
            )
            inferred_context_associations += bool(value.get("asociacion_inferida"))
            explicit_context_associations += not bool(value.get("asociacion_inferida"))
            if value.get("confianza_asociacion") is not None:
                confidence = float(value["confianza_asociacion"])
                association_confidences.append(confidence)
                low_confidence_context_associations += (
                    confidence < _MINIMUM_STRUCTURAL_ASSOCIATION_CONFIDENCE
                )
            linked_context_fragments += int(value.get("cantidad_fragmentos") or 1)
        expected_evidence_state = (
            "identificada" if row.get("evidencias_requeridas") else "no identificada"
        )
        state_inconsistencies += (
            row.get("estado_campos", {}).get("evidencia_requerida")
            != expected_evidence_state
        )
    result: dict[str, Any] = {
        "identidades_normativas_unicas": len(reference_identities),
        "marcadores_continuacion_en_requisitos": continuations,
        "obligaciones_sin_accion_explicita": empty_actions,
        "identidades_sin_accion_explicita": [
            {"ambito": scope, "referencia": reference}
            for scope, reference in sorted(actionless_identities)
        ],
        "evidencias_de_una_palabra": single_word_evidence,
        "metodos_verify_verificar_detectados": explicit_verify_methods,
        "evidencias_con_conector_incompleto": dangling_evidence,
        "acciones_semanticamente_sospechosas": suspicious_actions,
        "requisitos_con_temporalidad_no_extraida": temporal_without_frequency,
        "procedimientos_duplicados_en_salida": duplicated_procedures,
        "procedimientos_duplicados_descartados": discarded_duplicate_testing,
        "contenido_relacionado_cruzado_entre_ambitos": cross_scope_related,
        "contenido_relacionado_sin_trazabilidad_de_asociacion": related_without_traceability,
        "contenido_relacionado_con_referencia_inconsistente": related_reference_mismatches,
        "asociaciones_contextuales_inferidas": inferred_context_associations,
        "asociaciones_contextuales_explicitas": explicit_context_associations,
        "confianza_minima_asociacion_contextual": (
            round(min(association_confidences), 4) if association_confidences else None
        ),
        "umbral_asociacion_contextual_automatica": (
            _MINIMUM_STRUCTURAL_ASSOCIATION_CONFIDENCE
        ),
        "asociaciones_contextuales_bajo_umbral": (
            low_confidence_context_associations
        ),
        "fragmentos_contextuales_vinculados": linked_context_fragments,
        "secciones_contextuales_vinculadas": sum(
            len(row.get("contenido_relacionado", [])) for row in rows
        ),
        "contenido_documental_general": len(document_general),
        "fragmentos_documentales_generales": sum(
            int(value.get("cantidad_fragmentos") or 1) for value in document_general
        ),
        "contenido_contextual_sin_destino_estructural": unlinked_related_count,
        "contenido_documental_general_sin_justificacion": sum(
            not value.get("motivo_contenido_documental_general")
            for value in document_general
        ),
        "inconsistencias_estado_evidencia": state_inconsistencies,
        "procedimientos_no_vinculados": unlinked_testing_count,
    }
    passed = (
        continuations == 0
        and single_word_evidence == 0
        and dangling_evidence == 0
        and suspicious_actions == 0
        and temporal_without_frequency == 0
        and duplicated_procedures == 0
        and cross_scope_related == 0
        and related_without_traceability == 0
        and related_reference_mismatches == 0
        and low_confidence_context_associations == 0
        and unlinked_related_count == 0
        and result["contenido_documental_general_sin_justificacion"] == 0
        and state_inconsistencies == 0
    )

    if document_profile == "pci_dss":
        expected = int(structure.get("cantidad_referencias_esperada", 280))
        expected_set = {
            str(value) for value in structure.get("referencias_esperadas", [])
        }
        result.update(
            {
                "referencias_esperadas": expected,
                "cobertura_referencias": len(references) / expected if expected else 0.0,
                "referencias_faltantes": sorted(expected_set - references),
                "referencias_inesperadas": sorted(references - expected_set),
                "fragmentos_fuera_del_catalogo": sum(
                    page < int(structure.get("pagina_inicio_catalogo", 44))
                    or page > int(structure.get("pagina_fin_catalogo", 372))
                    for row in rows
                    for page in {
                        int(row.get("fuente", {}).get("pagina_pdf") or 0),
                        *(
                            int(fragment.get("pagina_pdf") or 0)
                            for fragment in row.get("fuente", {}).get("fragmentos", [])
                        ),
                    }
                ),
            }
        )
        passed = (
            passed
            and len(expected_set) == expected
            and references == expected_set
            and empty_actions == 0
            and result["fragmentos_fuera_del_catalogo"] == 0
        )
        passed = passed and unlinked_testing_count == 0
    elif document_profile == "bcra_a7724":
        expected_set = set(structure.get("referencias_esperadas", []))
        observed = {
            str(row.get("fuente", {}).get("referencia"))
            for row in rows
            if row.get("fuente", {}).get("ambito_normativo")
            == "technical_operational_requirements"
        }
        result.update(
            {
                "requisitos_tecnico_operativos_esperados": len(expected_set),
                "requisitos_tecnico_operativos_detectados": len(observed),
                "requisitos_tecnico_operativos_faltantes": sorted(expected_set - observed),
                "escenarios_estructurados": len(structure.get("matriz_escenarios", [])),
                "requisitos_generales_esperados": len(
                    structure.get("referencias_generales_esperadas", [])
                ),
                "requisitos_generales_detectados": len(
                    references
                    & set(structure.get("referencias_generales_esperadas", []))
                ),
                "requisitos_generales_faltantes": sorted(
                    set(structure.get("referencias_generales_esperadas", [])) - references
                ),
                "identidades_sin_accion_no_justificadas": [
                    {"ambito": scope, "referencia": reference}
                    for scope, reference in sorted(
                        actionless_identities
                        - {("technical_operational_requirements", "RGI004")}
                    )
                ],
            }
        )
        passed = (
            passed
            and observed == expected_set
            and set(structure.get("referencias_generales_esperadas", [])) <= references
            and len(structure.get("matriz_escenarios", [])) == 19
            and not result["identidades_sin_accion_no_justificadas"]
        )
    elif document_profile == "swift_cscf":
        expected_set = {value.upper() for value in structure.get("referencias_esperadas", [])}
        observed = {value.upper() for value in references}
        controls_with_metadata = sum(
            bool(row.get("atributos_control", {}).get("arquitecturas_aplicables"))
            and row.get("atributos_control", {}).get("tipo_control_original")
            not in {None, "", "no identificado"}
            for row in rows
        )
        result.update(
            {
                "controles_esperados": len(expected_set),
                "controles_detectados": len(observed),
                "controles_faltantes": sorted(expected_set - observed),
                "controles_inesperados": sorted(observed - expected_set),
                "controles_con_tipo_y_arquitectura": controls_with_metadata,
            }
        )
        passed = (
            passed
            and observed == expected_set
            and controls_with_metadata == len(expected_set)
        )
    elif document_profile == "pci_pin":
        cross_scope = sum(len(_row_scopes(row)) > 1 for row in rows)
        forbidden = sorted(reference for reference in references if reference in {"80", "112"})
        expected_identities = {
            (str(value["ambito"]), str(value["referencia"]))
            for value in structure.get("identidades_esperadas", [])
        }
        missing_identities = sorted(expected_identities - reference_identities)
        unexpected_identities = sorted(reference_identities - expected_identities)
        scope_counts: dict[str, int] = defaultdict(int)
        for row in rows:
            scope_counts[str(row.get("fuente", {}).get("ambito_normativo") or "document")] += 1
        matrix_pairs = {
            (str(scope), str(value.get("referencia")))
            for value in structure.get("matriz_aplicabilidad", [])
            for scope in value.get("ambitos_aplicables", [])
        }
        def matrix_pair_resolved(scope: str, reference: str) -> bool:
            # The applicability matrix reuses transaction-processing clauses in
            # Annex A and, for a few parent rows, points to numbered descendants.
            # Both are normative links; requiring a duplicated row in every
            # scope incorrectly reports almost the whole matrix as missing.
            return (
                (scope, reference) in reference_identities
                or ("transaction_processing", reference) in reference_identities
                or any(
                    candidate_scope == scope
                    and candidate_reference.startswith(f"{reference}.")
                    for candidate_scope, candidate_reference in reference_identities
                )
            )

        missing_matrix_pairs = sorted(
            (scope, reference)
            for scope, reference in matrix_pairs
            if not matrix_pair_resolved(scope, reference)
        )
        excessive_page_spans: list[dict[str, Any]] = []
        justified_actionless = {
            ("transaction_processing", "Requirement 9"),
            ("transaction_processing", "Requirement 13"),
            ("transaction_processing", "13-4"),
            ("transaction_processing", "Requirement 20"),
            ("transaction_processing", "Requirement 21"),
            ("annex_a_remote_key_distribution", "Requirement 21"),
            (
                "annex_a_certification_registration_authority",
                "Requirement 21",
            ),
            ("normative_annex_b", "13-4"),
            ("normative_annex_b", "13-9.4"),
            ("normative_annex_b", "Requirement 20"),
        }
        unjustified_actionless = sorted(actionless_identities - justified_actionless)
        for row in rows:
            pages = {
                int(row.get("fuente", {}).get("pagina_pdf") or 0),
                *(
                    int(fragment.get("pagina_pdf") or 0)
                    for fragment in row.get("fuente", {}).get("fragmentos", [])
                ),
            }
            pages.discard(0)
            if pages and max(pages) - min(pages) > 3:
                excessive_page_spans.append(
                    {
                        "ambito": row.get("fuente", {}).get("ambito_normativo"),
                        "referencia": row.get("fuente", {}).get("referencia"),
                        "pagina_inicial": min(pages),
                        "pagina_final": max(pages),
                    }
                )
        result.update(
            {
                "filas_fusionadas_entre_ambitos": cross_scope,
                "referencias_criptograficas_erroneas": forbidden,
                "identidades_normativas_esperadas": len(expected_identities),
                "identidades_normativas_faltantes": [
                    {"ambito": scope, "referencia": reference}
                    for scope, reference in missing_identities
                ],
                "identidades_normativas_inesperadas": [
                    {"ambito": scope, "referencia": reference}
                    for scope, reference in unexpected_identities
                ],
                "requisitos_por_ambito": dict(sorted(scope_counts.items())),
                "filas_matriz_aplicabilidad": len(structure.get("matriz_aplicabilidad", [])),
                "pares_matriz_sin_requisito": [
                    {"ambito": scope, "referencia": reference}
                    for scope, reference in missing_matrix_pairs
                ],
                "identidades_con_extension_excesiva_de_paginas": excessive_page_spans,
                "identidades_sin_accion_no_justificadas": [
                    {"ambito": scope, "referencia": reference}
                    for scope, reference in unjustified_actionless
                ],
            }
        )
        passed = (
            passed
            and cross_scope == 0
            and not forbidden
            and unlinked_testing_count == 0
            and reference_identities == expected_identities
            and len(structure.get("matriz_aplicabilidad", [])) == 152
            and dict(scope_counts) == structure.get("conteos_esperados_por_ambito", {})
            and not missing_matrix_pairs
            and not excessive_page_spans
            and not unjustified_actionless
        )

    result["pasa_controles_estructurales"] = passed
    return result


def extract_requirements(
    pdf_path: str | Path,
    model: ModelBundle,
    minimum_clause_confidence: float = 0.65,
) -> dict[str, Any]:
    blocks = PdfBlockReader().read(pdf_path)
    document_profile = detect_document_profile(pdf_path, blocks)
    segments = segments_for_document(pdf_path, blocks, document_profile)
    structure = extract_document_structure(
        pdf_path,
        blocks,
        document_profile,
        segments,
    )
    _mark_cross_page_context_continuations(segments, document_profile)
    association_engine = StructuralAssociationEngine(
        segments,
        document_profile,
        general_pages=detect_document_general_pages(blocks, document_profile),
    )

    requirement_rows: list[dict[str, Any]] = []
    general_rows: list[dict[str, Any]] = []
    testing_by_reference: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unlinked_testing: list[dict[str, Any]] = []
    related_by_reference: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unlinked_related: list[dict[str, Any]] = []
    document_general_raw: list[dict[str, Any]] = []
    excluded_hard_context = 0
    discarded_duplicate_testing = 0
    front_matter_limit = {
        "pci_dss": 43,
        "pci_pin": 13,
    }.get(document_profile, 0)

    prepared_segments: list[tuple[Any, dict[str, Any], str, str, float, bool]] = []
    for segment in segments:
        if (
            document_profile == "pci_pin"
            and _scope(segment) == "appendix_a_applicability"
        ):
            excluded_hard_context += 1
            continue
        if (
            segment.source.page <= front_matter_limit
            or is_hard_context(segment.text)
            or (
                document_profile == "pci_dss"
                and re.match(
                    r"^Requirement\s+\d+\s*:\s*\S",
                    segment.text,
                    re.IGNORECASE,
                )
            )
        ):
            excluded_hard_context += 1
            continue
        source_context = _source_context(segment, document_profile)
        structural_type, structural_modality, structural_confidence = weak_clause_type(
            segment.text,
            context_role=segment.context_role,
            column_band=source_context["column_band"],
            reference=segment.reference,
            filename=segment.source.filename,
            document_profile=document_profile,
        )
        structural_override = _should_override_clause_type(
            structural_type,
            structural_confidence,
            segment.text,
        )
        prepared_segments.append(
            (
                segment,
                source_context,
                structural_type,
                structural_modality,
                structural_confidence,
                structural_override,
            )
        )

    predictions = model.predict_many(
        [values[0].text for values in prepared_segments],
        [values[1] for values in prepared_segments],
        clause_type_overrides=[
            values[2] if values[5] else None for values in prepared_segments
        ],
        modality_overrides=[
            values[3] if values[5] else None for values in prepared_segments
        ],
    )
    for (
        segment,
        source_context,
        structural_type,
        _structural_modality,
        structural_confidence,
        structural_override,
    ), prediction in zip(prepared_segments, predictions, strict=True):
        model_clause_type = prediction["model_clause_type"]
        model_clause_confidence = float(prediction["confidence"]["clause"])
        if structural_override:
            clause_type = structural_type
            effective_clause_confidence = max(
                model_clause_confidence if model_clause_type == structural_type else 0.0,
                structural_confidence * 0.97,
            )
        else:
            clause_type = model_clause_type
            effective_clause_confidence = model_clause_confidence
            if clause_type == structural_type:
                effective_clause_confidence = max(
                    model_clause_confidence,
                    structural_confidence * 0.90,
                )

        fields = prediction["fields"]
        confidence = {
            **prediction["confidence"],
            "clause": effective_clause_confidence,
            "model_clause": model_clause_confidence,
            "structural_signal": structural_confidence,
        }
        if clause_type == "testing_procedure" or is_testing_reference(segment.reference):
            association = association_engine.associate(segment)
            associated_reference = _automatic_requirement_association(association)
            payload = _testing_payload(segment, fields, document_profile)
            if associated_reference:
                existing, duplicates = _deduplicate_reference_payloads(
                    [*testing_by_reference[associated_reference], payload]
                )
                testing_by_reference[associated_reference] = existing
                discarded_duplicate_testing += duplicates
            else:
                unlinked_testing.append(payload)
            continue

        related_kind = (
            _structural_related_content_kind(segment, document_profile)
            or related_content_kind(segment.text, segment.context_role)
            or _section_related_content_kind(segment.section, segment.text)
        )
        if clause_type == "guidance" or related_kind:
            association = association_engine.associate(segment)
            associated_reference = _automatic_requirement_association(association)
            payload = _related_payload(
                segment,
                related_kind or "guidance",
                document_profile,
                association,
            )
            if associated_reference:
                related_by_reference[associated_reference].append(payload)
            elif association.destination == "document_general":
                document_general_raw.append(payload)
            else:
                unlinked_related.append(payload)
            continue

        if (
            document_profile == "pci_pin"
            and segment.reference_inherited
            and is_primary_reference(document_profile, segment.reference)
            and not segment.context_prefix
            and not _explicit_normative_signal(segment.text)
        ):
            association = association_engine.associate(segment)
            associated_reference = _automatic_requirement_association(association)
            payload = _related_payload(
                segment,
                "requirement_detail",
                document_profile,
                association,
            )
            if associated_reference:
                related_by_reference[associated_reference].append(payload)
            elif association.destination == "document_general":
                document_general_raw.append(payload)
            else:
                unlinked_related.append(payload)
            continue

        if clause_type != "requirement" or effective_clause_confidence < minimum_clause_confidence:
            continue

        if _should_emit_requirement(document_profile, segment, fields):
            if document_profile == "bcra_a7724" and not segment.reference:
                general_rows.append(
                    _requirement_payload(
                        segment,
                        prediction,
                        confidence,
                        document_profile,
                        category="general_normative_disposition",
                    )
                )
                continue
            if document_profile == "pci_pin" and not segment.reference:
                general_rows.append(
                    _requirement_payload(
                        segment,
                        prediction,
                        confidence,
                        document_profile,
                        category="general_normative_disposition",
                    )
                )
                continue
            requirement_rows.append(
                _requirement_payload(
                    segment,
                    prediction,
                    confidence,
                    document_profile,
                )
            )
            continue

        if (
            document_profile in {"pci_dss", "pci_pin"}
            and (
                document_profile != "pci_pin"
                or source_context["column_band"] == "left"
            )
            and _explicit_modal_signal(segment.text)
            and (fields["action"] or fields["object"])
        ):
            general_rows.append(
                _requirement_payload(
                    segment,
                    prediction,
                    confidence,
                    document_profile,
                    category="scope_or_applicability_disposition",
                )
            )

    requirement_rows = _merge_requirement_rows(requirement_rows)
    general_rows = _merge_requirement_rows(general_rows)
    emitted_reference_keys = {
        str(row.get("_base_reference"))
        for row in [*requirement_rows, *general_rows]
        if row.get("_base_reference")
    }
    for reference_key in list(testing_by_reference):
        if reference_key not in emitted_reference_keys:
            unlinked_testing.extend(testing_by_reference.pop(reference_key))
    for reference_key in list(related_by_reference):
        if reference_key not in emitted_reference_keys:
            for value in related_by_reference.pop(reference_key):
                if re.search(
                    r"\bnot used in .{0,100}\bprocedures\b",
                    str(value.get("texto_original") or ""),
                    re.IGNORECASE,
                ):
                    general_value = {
                        **value,
                        "referencia_asociada": None,
                        "ambito_asociado": None,
                        "metodo_asociacion": "clasificacion_estructural_documental",
                        "confianza_asociacion": 0.99,
                        "asociacion_inferida": False,
                        "senales_asociacion": [
                            "declaracion_explicita_de_no_aplicabilidad",
                            "identidad_no_emitida_por_no_aplicabilidad",
                        ],
                        "motivo_contenido_documental_general": (
                            "declaracion_de_no_aplicabilidad_del_catalogo"
                        ),
                    }
                    document_general_raw.append(general_value)
                else:
                    unlinked_related.append(value)
    document_general, _discarded_duplicate_general = _group_related_content(
        document_general_raw
    )
    _attach_related_content(requirement_rows, testing_by_reference, related_by_reference)
    _attach_related_content(general_rows, testing_by_reference, related_by_reference)
    _enrich_profile_rows(requirement_rows, document_profile, structure)
    _enrich_profile_rows(general_rows, document_profile, structure)

    referenced_identities = [
        (
            row["fuente"].get("ambito_normativo"),
            row["fuente"].get("referencia"),
        )
        for row in requirement_rows
        if row["fuente"].get("referencia")
    ]
    profile_quality = _profile_quality_gates(
        document_profile,
        requirement_rows,
        structure,
        len(unlinked_testing),
        discarded_duplicate_testing,
        len(unlinked_related),
        document_general,
    )
    result = {
        "schema_version": "7.0",
        "pipeline_version": "0.9.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "documento": Path(pdf_path).name,
        "perfil_documental": document_profile,
        "modelo": model.metadata,
        "total_requisitos": len(requirement_rows),
        "total_disposiciones_generales": len(general_rows),
        "requisitos": requirement_rows,
        "disposiciones_generales": general_rows,
        "procedimientos_verificacion_no_vinculados": unlinked_testing,
        "contenido_relacionado_no_vinculado": unlinked_related,
        "contenido_contextual_pendiente_revision": unlinked_related,
        "contenido_documental_general": document_general,
        "control_calidad": {
            "identidades_normativas_unicas": len(set(referenced_identities)),
            "requisitos_sin_referencia": sum(
                not row["fuente"].get("referencia") for row in requirement_rows
            ),
            "procedimientos_vinculados": sum(
                len(row["procedimientos_verificacion"]) for row in requirement_rows
            ),
            "procedimientos_no_vinculados": len(unlinked_testing),
            "contenido_relacionado_vinculado": sum(
                len(row["contenido_relacionado"]) for row in requirement_rows
            ),
            "contenido_relacionado_no_vinculado": len(unlinked_related),
            "contenido_contextual_pendiente_revision": len(unlinked_related),
            "contenido_documental_general": len(document_general),
            "fragmentos_contextuales_descartados": excluded_hard_context,
            **profile_quality,
        },
    }
    if document_profile == "bcra_a7724":
        result["matriz_escenarios"] = structure.get("matriz_escenarios", [])
    elif document_profile == "pci_pin":
        result["matriz_aplicabilidad"] = structure.get("matriz_aplicabilidad", [])
    elif document_profile == "swift_cscf":
        result["catalogo_controles"] = list(structure.get("controles", {}).values())
    return result


def write_extraction(path: str | Path, result: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
