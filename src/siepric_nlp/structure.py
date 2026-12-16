from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pdfplumber

from .profiles import is_primary_reference
from .schemas import Segment, SourceBlock
from .segmenter import segment_blocks
from .text import normalize_block_text, slugify_filename, stable_id


_BCRA_CODE_RE = re.compile(r"^(?:RCC|RCA|RIR|RMC|RGI)\d{3}$")
_BCRA_CODE_IN_TEXT_RE = re.compile(r"\b(?:RCC|RCA|RIR|RMC|RGI)\d{3}\b")
_BCRA_SCENARIO_RE = re.compile(r"^E(?:CM|DA|TR)\d{3}$")
_BCRA_CHANNEL_RE = re.compile(r"\b(?:ATM|TAS|POS|BI|BT|PPM|BM)\b")
_PCI_PIN_MATRIX_REFERENCE_RE = re.compile(r"^\d+(?:-\d+)+(?:\.\d+)*$")
_PCI_PIN_FULL_REFERENCE_RE = re.compile(
    r"(?=(?:Control Objective|Requirement)\s+\d+(?:\.\d+)*\s*:)",
    re.IGNORECASE,
)
_PCI_PIN_CONTINUATION_SUFFIX_RE = re.compile(
    r"\s*\(\s*continued(?:\s+on\s+(?:the\s+)?next\s+page)?\s*\)\s*$",
    re.IGNORECASE,
)
_SWIFT_TITLE_RE = re.compile(r"^(\d+\.\d+A?)\s+(.+)$", re.IGNORECASE)


def _compact_cell(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", normalize_block_text(value)).strip()


def _bcra_family(code: str) -> str:
    return {
        "RCC": "concientizacion_y_capacitacion",
        "RCA": "control_de_acceso",
        "RIR": "integridad_y_registro",
        "RMC": "monitoreo_y_control",
        "RGI": "gestion_de_incidentes",
    }[code[:3]]


def _bcra_table_segments(path: str | Path) -> list[Segment]:
    pdf_path = Path(path)
    document_id = slugify_filename(pdf_path)
    output: list[Segment] = []
    with pdfplumber.open(pdf_path) as document:
        for page_index in range(58, min(71, len(document.pages))):
            page = document.pages[page_index]
            for table_index, table in enumerate(page.find_tables()):
                extracted = table.extract()
                section = next(
                    (
                        _compact_cell(cell)
                        for row in extracted[:3]
                        for cell in row
                        if cell and "tabla de requisito" in cell.lower()
                    ),
                    "11.7. Tablas de requisitos técnico-operativos",
                )
                for row_index, (row, row_layout) in enumerate(
                    zip(extracted, table.rows, strict=False)
                ):
                    cells = [_compact_cell(cell) for cell in row]
                    code_index = next(
                        (index for index, cell in enumerate(cells) if _BCRA_CODE_RE.fullmatch(cell)),
                        None,
                    )
                    if code_index is None:
                        continue
                    code = cells[code_index]
                    description = cells[3] if len(cells) > 3 else ""
                    applicability = cells[4] if len(cells) > 4 else ""
                    if not description:
                        continue
                    code_bbox = row_layout.cells[code_index]
                    if code_bbox is None:
                        code_bbox = row_layout.bbox
                    x0, top, _, bottom = code_bbox
                    bbox = (float(x0), float(top), float(table.bbox[2]), float(bottom))
                    source = SourceBlock(
                        document_id=document_id,
                        filename=pdf_path.name,
                        page=page_index + 1,
                        bbox=bbox,
                        text=description,
                        block_index=10_000 + table_index * 1_000 + row_index,
                        page_width=float(page.width),
                        page_height=float(page.height),
                    )
                    output.append(
                        Segment(
                            segment_id=stable_id(document_id, code, page_index + 1, description),
                            source=source,
                            text=description,
                            section=section,
                            reference=code,
                            base_reference=code,
                            context_role="requirement",
                            metadata={
                                "identity_scope": "technical_operational_requirements",
                                "table_family": _bcra_family(code),
                                "applicability_text": applicability or None,
                                "assembled_from_table": True,
                            },
                        )
                    )
    return sorted(output, key=lambda item: (item.source.page, item.source.bbox[1], item.reference or ""))


def _pci_pin_scope(page_number: int) -> str:
    if page_number >= 203:
        return "normative_annex_c"
    if page_number >= 123:
        return "normative_annex_b"
    if page_number >= 93:
        return "annex_a_certification_registration_authority"
    if page_number >= 88:
        return "annex_a_remote_key_distribution"
    if page_number >= 86:
        return "normative_annex_a_introduction"
    return "transaction_processing"


def _pci_pin_annex_c_role(text: str) -> str | None:
    compact = re.sub(r"\s+", " ", text).strip()
    if re.match(
        r"^(?:Hash functions|Symmetric-Key Algorithms|Message Authentication Codes|"
        r"Signature algorithms|Approved key establishment schemes)\s*:",
        compact,
        re.IGNORECASE,
    ):
        return "annex_c_requirement"
    if re.search(
        r"\b(?:must|shall|may|can\s+be\s+used|are\s+allowed|is\s+allowed)\b",
        compact,
        re.IGNORECASE,
    ) and not re.match(r"^Because of rapid progress\b", compact, re.IGNORECASE):
        return "annex_c_requirement"
    return None


def _pci_pin_full_width_pieces(raw_text: str) -> list[str]:
    text = re.sub(
        r"\bPIN Security Requirements\s+Testing Procedures\b",
        " ",
        raw_text,
        flags=re.IGNORECASE,
    )
    text = normalize_block_text(text)
    starts = [match.start() for match in _PCI_PIN_FULL_REFERENCE_RE.finditer(text)]
    if not starts:
        return []
    starts.append(len(text))
    output: list[str] = []
    for start, end in zip(starts, starts[1:], strict=False):
        piece = re.sub(r"\s+", " ", text[start:end]).strip()
        piece = _PCI_PIN_CONTINUATION_SUFFIX_RE.sub("", piece).strip()
        applicability = re.search(
            r"\bNo additional security requirements? (?:were )?added\b",
            piece,
            re.IGNORECASE,
        )
        if applicability:
            normative = piece[: applicability.start()].strip()
            note = piece[applicability.start() :].strip()
            if normative:
                output.append(normative)
            if note:
                output.append(note)
        elif piece:
            output.append(piece)
    return output


def _pci_pin_table_parts(
    table: Any,
) -> tuple[list[tuple[str, tuple[float, float, float, float]]], list[tuple[float, float]]]:
    """Separate true spanning headers from the two-column body of a PIN table."""

    extracted = table.extract(x_tolerance=1, y_tolerance=3)
    spanning: list[tuple[str, tuple[float, float, float, float]]] = []
    excluded_rows: list[tuple[float, float]] = []
    for row, row_layout in zip(extracted, table.rows, strict=False):
        cells = [_compact_cell(cell) for cell in row]
        row_text = " ".join(value for value in cells if value)
        pieces: list[str] = []
        for cell in cells:
            if _PCI_PIN_FULL_REFERENCE_RE.search(cell):
                pieces.extend(_pci_pin_full_width_pieces(cell))
        is_column_header = bool(
            re.search(r"\bPIN Security Requirements\b", row_text, re.IGNORECASE)
            and re.search(r"\bTesting Procedures\b", row_text, re.IGNORECASE)
        )
        if pieces or is_column_header:
            top, bottom = float(row_layout.bbox[1]), float(row_layout.bbox[3])
            excluded_rows.append((top, bottom))
            for piece in pieces:
                spanning.append(
                    (
                        piece,
                        tuple(float(value) for value in row_layout.bbox),
                    )
                )

    if not spanning:
        # Some renderers do not expose the spanning row as a distinct cell.
        # Keep only the referenced line; never absorb the following columns.
        raw = table.page.crop(table.bbox).extract_text(x_tolerance=1, y_tolerance=3) or ""
        first_line = next(
            (
                line
                for line in raw.splitlines()
                if _PCI_PIN_FULL_REFERENCE_RE.search(line)
            ),
            "",
        )
        for piece in _pci_pin_full_width_pieces(first_line):
            spanning.append((piece, tuple(float(value) for value in table.bbox)))

    body_intervals: list[tuple[float, float]] = []
    cursor = float(table.bbox[1])
    table_bottom = float(table.bbox[3])
    for top, bottom in sorted(excluded_rows):
        if top - cursor >= 5.0:
            body_intervals.append((cursor, top))
        cursor = max(cursor, bottom)
    if table_bottom - cursor >= 5.0:
        body_intervals.append((cursor, table_bottom))
    return spanning, body_intervals


def _pci_pin_column_blocks(
    page: Any,
    *,
    pdf_path: Path,
    document_id: str,
    page_number: int,
    intervals: list[tuple[float, float]],
    block_index_start: int,
    content_left: float,
    divider: float,
    content_right: float,
) -> list[SourceBlock]:
    output: list[SourceBlock] = []
    block_index = block_index_start
    words = page.extract_words(x_tolerance=1, y_tolerance=2, use_text_flow=False)
    for top, bottom in intervals:
        if bottom - top < 5.0:
            continue
        for x0, x1 in (
            (content_left, divider),
            (divider, content_right),
        ):
            selected = [
                word
                for word in words
                if top <= (float(word["top"]) + float(word["bottom"])) / 2 < bottom
                and x0 <= (float(word["x0"]) + float(word["x1"])) / 2 < x1
            ]
            selected.sort(key=lambda word: (round(float(word["top"]), 1), float(word["x0"])))
            lines: list[list[dict[str, Any]]] = []
            line_tops: list[float] = []
            for word in selected:
                word_top = float(word["top"])
                if not lines or abs(word_top - line_tops[-1]) > 2.0:
                    lines.append([word])
                    line_tops.append(word_top)
                else:
                    lines[-1].append(word)
                    line_tops[-1] = sum(float(item["top"]) for item in lines[-1]) / len(lines[-1])
            raw = "\n".join(
                " ".join(str(word["text"]) for word in sorted(line, key=lambda item: float(item["x0"])))
                for line in lines
            )
            text = normalize_block_text(raw)
            text = _PCI_PIN_CONTINUATION_SUFFIX_RE.sub("", text).strip()
            if not text:
                continue
            output.append(
                SourceBlock(
                    document_id=document_id,
                    filename=pdf_path.name,
                    page=page_number,
                    bbox=(x0, top, x1, bottom),
                    text=text,
                    block_index=block_index,
                    page_width=float(page.width),
                    page_height=float(page.height),
                )
            )
            block_index += 1
    return output


def _pci_pin_column_geometry(
    page: Any,
    wide_tables: list[tuple[Any, str]],
) -> tuple[float, float, float]:
    page_width = float(page.width)
    left = min(
        (float(table.bbox[0]) for table, _ in wide_tables),
        default=page_width * 0.09,
    )
    right = max(
        (float(table.bbox[2]) for table, _ in wide_tables),
        default=page_width * 0.93,
    )
    candidates = sorted(
        (
            float(edge["x0"]),
            float(edge["bottom"]) - float(edge["top"]),
        )
        for edge in page.edges
        if edge.get("orientation") == "v"
        and left + (right - left) * 0.25 < float(edge["x0"]) < right - (right - left) * 0.25
        and float(edge["bottom"]) - float(edge["top"]) >= 20.0
    )
    groups: list[list[tuple[float, float]]] = []
    for candidate in candidates:
        if not groups or candidate[0] - groups[-1][-1][0] > 1.5:
            groups.append([candidate])
        else:
            groups[-1].append(candidate)
    if groups:
        best = max(groups, key=lambda values: sum(span for _, span in values))
        divider = sum(x * span for x, span in best) / sum(span for _, span in best)
    else:
        divider = (left + right) / 2.0
    return left, divider, right


def _pci_pin_table_segments(path: str | Path) -> list[Segment]:
    """Reconstruct PCI PIN v3.1 from its true left/right table columns.

    Positioned PDF blocks occasionally span both columns at page boundaries.
    Cropping the actual requirement and testing columns prevents a testing
    predicate from being retained as the normative statement with the same
    numeric reference.
    """

    pdf_path = Path(path)
    document_id = slugify_filename(pdf_path)
    blocks: list[SourceBlock] = []
    seen_full_width: set[tuple[str, str]] = set()
    scope_starts = {
        14: "Transaction Processing Operations",
        88: "A1 – Remote Key Distribution Using Asymmetric Techniques Operations",
        93: "A2 – Certification and Registration Authority Operations",
        123: "Normative Annex B",
    }
    table_pages = [
        *range(14, 86),
        *range(88, 122),
        *range(123, 203),
    ]
    with pdfplumber.open(pdf_path) as document:
        for page_number in table_pages:
            if page_number > len(document.pages):
                break
            page = document.pages[page_number - 1]
            page_width = float(page.width)
            page_height = float(page.height)
            scope = _pci_pin_scope(page_number)
            next_index = 20_000 + page_number * 100
            if page_number in scope_starts:
                for local_index, (text, x0) in enumerate(
                    (
                        (scope_starts[page_number], page_width * 0.09),
                        ("PIN Security Requirements", page_width * 0.09),
                        ("Testing Procedures", page_width * 0.51),
                    )
                ):
                    blocks.append(
                        SourceBlock(
                            document_id=document_id,
                            filename=pdf_path.name,
                            page=page_number,
                            bbox=(x0, 1.0 + local_index, x0 + 120.0, 2.0 + local_index),
                            text=text,
                            block_index=next_index + local_index,
                            page_width=page_width,
                            page_height=page_height,
                        )
                    )
                next_index += 3

            wide_tables: list[tuple[Any, str]] = []
            for table in page.find_tables():
                if float(table.bbox[2] - table.bbox[0]) < page_width * 0.75:
                    continue
                raw = page.crop(table.bbox).extract_text(x_tolerance=1, y_tolerance=3) or ""
                if not re.search(
                    r"PIN Security Requirements\s+Testing Procedures|"
                    r"(?:Control Objective|Requirement)\s+\d+\s*:",
                    raw,
                    re.IGNORECASE,
                ):
                    continue
                wide_tables.append((table, raw))

            exclusion_ranges: list[tuple[float, float]] = []
            internal_intervals: list[tuple[float, float]] = []
            for table, raw in wide_tables:
                top, bottom = float(table.bbox[1]), float(table.bbox[3])
                exclusion_ranges.append((top, bottom))
                spanning, table_intervals = _pci_pin_table_parts(table)
                internal_intervals.extend(table_intervals)
                for piece, piece_bbox in spanning:
                    key = (scope, piece)
                    if key in seen_full_width:
                        continue
                    seen_full_width.add(key)
                    blocks.append(
                        SourceBlock(
                            document_id=document_id,
                            filename=pdf_path.name,
                            page=page_number,
                            bbox=piece_bbox,
                            text=piece,
                            block_index=next_index,
                            page_width=page_width,
                            page_height=page_height,
                        )
                    )
                    next_index += 1

            body_bottom = page_height * 0.905
            cursor = min((top for top, _ in exclusion_ranges), default=page_height * 0.115)
            intervals: list[tuple[float, float]] = []
            for top, bottom in sorted(exclusion_ranges):
                if top > cursor:
                    intervals.append((cursor, min(top, body_bottom)))
                cursor = max(cursor, bottom)
            if cursor < body_bottom:
                intervals.append((cursor, body_bottom))
            content_left, divider, content_right = _pci_pin_column_geometry(page, wide_tables)
            for table_intervals in (internal_intervals, intervals):
                generated = _pci_pin_column_blocks(
                    page,
                    pdf_path=pdf_path,
                    document_id=document_id,
                    page_number=page_number,
                    intervals=table_intervals,
                    block_index_start=next_index,
                    content_left=content_left,
                    divider=divider,
                    content_right=content_right,
                )
                blocks.extend(generated)
                next_index += len(generated)

    reconstructed = segment_blocks(blocks, "pci_pin")
    output: list[Segment] = []
    for segment in reconstructed:
        in_testing_column = segment.source.bbox[0] >= segment.source.page_width * 0.40
        note = bool(
            re.match(
                r"^\s*(?:Note|Notes|For example|As an example)\s*[:;,]",
                segment.text,
                re.IGNORECASE,
            )
        )
        role = (
            "guidance"
            if in_testing_column and note
            else "testing_procedure"
            if in_testing_column
            else segment.context_role
        )
        output.append(
            replace(
                segment,
                context_role=role,
                metadata={
                    **segment.metadata,
                    "identity_scope": _pci_pin_scope(segment.source.page),
                    "assembled_from_table": True,
                    "column_reconstructed": True,
                    "table_column": "testing" if in_testing_column else "requirement",
                },
            )
        )
    return output


def segments_for_document(
    path: str | Path,
    blocks: Iterable[SourceBlock],
    document_profile: str,
) -> list[Segment]:
    """Return clauses after applying topology-specific reconstruction.

    BCRA's technical requirements are read from actual table rows.  The other
    layouts are reconstructed from positioned blocks by ``segment_blocks``.
    """

    base = segment_blocks(blocks, document_profile)
    if document_profile == "pci_dss":
        catalog_end = _pci_dss_catalog_end_page(base)
        return [
            replace(
                segment,
                metadata={
                    **segment.metadata,
                    "catalog_end_page": catalog_end,
                },
            )
            for segment in base
            if segment.source.page <= catalog_end
        ]
    if document_profile == "pci_pin":
        # The normative two-column catalog ends on page 202.  Annex C is
        # full-width prose; pages 207-223 are glossary material and the
        # applicability matrix is represented separately.
        retained = [segment for segment in base if segment.source.page <= 13]
        retained.extend(
            replace(
                segment,
                reference=None,
                base_reference=None,
                reference_inherited=False,
                context_role=(
                    segment.context_role
                    if segment.context_role in {"guidance", "requirement"}
                    else "guidance"
                ),
                metadata={
                    **segment.metadata,
                    "identity_scope": (
                        "normative_annex_b_introduction"
                        if segment.source.page == 122
                        else "normative_annex_a_introduction"
                    ),
                },
            )
            for segment in base
            if segment.source.page in {86, 87, 122}
        )
        retained.extend(_pci_pin_table_segments(path))
        retained.extend(
            replace(
                segment,
                reference=None,
                base_reference=None,
                reference_inherited=False,
                context_role=_pci_pin_annex_c_role(segment.text),
                metadata={
                    **segment.metadata,
                    "identity_scope": "normative_annex_c",
                },
            )
            for segment in base
            if 203 <= segment.source.page <= 206
        )
        return sorted(
            retained,
            key=lambda item: (
                item.source.document_id,
                item.source.page,
                item.source.bbox[1],
                item.source.bbox[0],
                item.source.block_index,
            ),
        )
    if document_profile != "bcra_a7724":
        return base

    # Pages 51-53 contain the scenario matrix and pages 54-58 / 72-76 are
    # glossaries.  They are structured separately and must not be learned as
    # normative prose.  Pages 59-71 are replaced with exact table rows.
    retained = [segment for segment in base if segment.source.page <= 50]
    retained.extend(_bcra_table_segments(path))
    return sorted(
        retained,
        key=lambda item: (
            item.source.document_id,
            item.source.page,
            item.source.bbox[1],
            item.source.bbox[0],
            item.source.block_index,
        ),
    )


def expected_bcra_references() -> list[str]:
    groups = (("RCC", 14), ("RCA", 48), ("RIR", 19), ("RMC", 13), ("RGI", 5))
    return [f"{prefix}{number:03d}" for prefix, total in groups for number in range(1, total + 1)]


def expected_bcra_general_references() -> list[str]:
    return [
        *(f"11.3.1.{number}" for number in range(1, 5)),
        "11.3.2.1",
        "11.3.2.2",
        *(f"11.3.2.2.{number}" for number in range(1, 6)),
        *(f"11.3.3.{number}" for number in range(1, 6)),
    ]


def _pci_dss_catalog_end_page(segments: Iterable[Segment]) -> int:
    appendix_b_pages = [
        segment.source.page
        for segment in segments
        if segment.source.page > 43
        and re.match(
            r"^Appendix B\s+Compensating Controls\b",
            re.sub(r"\s+", " ", segment.text).strip(),
            re.IGNORECASE,
        )
    ]
    return min(appendix_b_pages) - 1 if appendix_b_pages else 372


def expected_swift_references() -> list[str]:
    return [
        "1.1", "1.2", "1.3", "1.4", "1.5",
        "2.1", "2.2", "2.3", "2.4", "2.5A", "2.6", "2.7", "2.8", "2.9", "2.10", "2.11A",
        "3.1",
        "4.1", "4.2",
        "5.1", "5.2", "5.3A", "5.4",
        "6.1", "6.2", "6.3", "6.4", "6.5A",
        "7.1", "7.2", "7.3A", "7.4A",
    ]


def _scenario_category(code: str) -> str:
    return {
        "ECM": "credenciales_y_medios_de_pago",
        "EDA": "dispositivos_y_aplicaciones",
        "ETR": "transacciones",
    }[code[:3]]


def extract_bcra_scenario_matrix(path: str | Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    with pdfplumber.open(path) as document:
        for page_index in range(50, min(53, len(document.pages))):
            page = document.pages[page_index]
            for table in page.find_tables():
                extracted = table.extract()
                for row, row_layout in zip(extracted, table.rows, strict=False):
                    cells = [_compact_cell(cell) for cell in row]
                    code_index = next(
                        (index for index, cell in enumerate(cells) if _BCRA_SCENARIO_RE.fullmatch(cell)),
                        None,
                    )
                    if code_index is None:
                        continue
                    code = cells[code_index]
                    situation = cells[6] if len(cells) > 6 else ""
                    applicability = cells[9] if len(cells) > 9 else ""
                    criticality = cells[12] if len(cells) > 12 else ""
                    requirements_text = cells[15] if len(cells) > 15 else ""
                    code_bbox = row_layout.cells[code_index] or row_layout.bbox
                    output.append(
                        {
                            "escenario": code,
                            "categoria": _scenario_category(code),
                            "situacion": situation,
                            "canales_aplicables": list(dict.fromkeys(_BCRA_CHANNEL_RE.findall(applicability))),
                            "criticidad": int(criticality) if criticality in {"1", "2", "3"} else None,
                            "requisitos_aplicables": list(
                                dict.fromkeys(_BCRA_CODE_IN_TEXT_RE.findall(requirements_text))
                            ),
                            "fuente": {
                                "pagina_pdf": page_index + 1,
                                "bbox": [round(float(value), 2) for value in code_bbox],
                                "texto_aplicabilidad": applicability,
                                "texto_requisitos": requirements_text,
                            },
                        }
                    )
    return sorted(output, key=lambda item: item["escenario"])


def extract_pci_pin_applicability_matrix(path: str | Path) -> list[dict[str, Any]]:
    columns = (
        (250.0, "transaction_processing"),
        (370.0, "annex_a_remote_key_distribution"),
        (480.0, "annex_a_certification_registration_authority"),
        (10_000.0, "normative_annex_b"),
    )
    output: list[dict[str, Any]] = []
    with pdfplumber.open(path) as document:
        for page_index in range(223, min(230, len(document.pages))):
            page = document.pages[page_index]
            words = page.extract_words(x_tolerance=1, y_tolerance=2)
            references = [
                word
                for word in words
                if float(word["x0"]) < 170.0
                and _PCI_PIN_MATRIX_REFERENCE_RE.fullmatch(str(word["text"]))
            ]
            for reference in references:
                top = float(reference["top"])
                crosses = [
                    word
                    for word in words
                    if str(word["text"]).upper() == "X"
                    and abs(float(word["top"]) - top) <= 2.0
                ]
                scopes: list[str] = []
                for cross in crosses:
                    x0 = float(cross["x0"])
                    scope = next(name for boundary, name in columns if x0 < boundary)
                    scopes.append(scope)
                output.append(
                    {
                        "referencia": str(reference["text"]),
                        "ambitos_aplicables": list(dict.fromkeys(scopes)),
                        "fuente": {
                            "pagina_pdf": page_index + 1,
                            "bbox": [
                                round(float(reference["x0"]), 2),
                                round(top, 2),
                                round(float(reference["x1"]), 2),
                                round(float(reference["bottom"]), 2),
                            ],
                        },
                    }
                )
    return output


def extract_swift_control_metadata(blocks: Iterable[SourceBlock]) -> dict[str, dict[str, Any]]:
    block_list = list(blocks)
    output: dict[str, dict[str, Any]] = {}
    centers = {
        "A1": 0.703,
        "A2": 0.747,
        "A3": 0.789,
        "A4": 0.829,
        "B": 0.870,
    }
    for block in block_list:
        compact = re.sub(r"\s+", " ", block.text).strip()
        match = _SWIFT_TITLE_RE.fullmatch(compact)
        if not match or block.page < 20 or block.bbox[0] > block.page_width * 0.20:
            continue
        reference, title = match.groups()
        page_values = [value for value in block_list if value.page == block.page]
        type_block = min(
            (
                value
                for value in page_values
                if value.text.lower().startswith("control type:")
            ),
            key=lambda value: abs(value.bbox[1] - block.bbox[3]),
            default=None,
        )
        if type_block is None:
            continue
        raw_type = "no identificado"
        if type_block is not None:
            type_match = re.search(
                r"Control Type:\s*(.*?)(?:\s*Applies to architecture:|$)",
                type_block.text,
                re.IGNORECASE,
            )
            if type_match:
                raw_type = re.sub(r"\s+", " ", type_match.group(1)).strip()
        architectures: list[str] = []
        if type_block is not None:
            y_center = (type_block.bbox[1] + type_block.bbox[3]) / 2
            for value in page_values:
                if not re.fullmatch(r"[•●▪◦\uf0a7]", value.text.strip()):
                    continue
                candidate_y = (value.bbox[1] + value.bbox[3]) / 2
                if abs(candidate_y - y_center) > 8.0:
                    continue
                x_ratio = ((value.bbox[0] + value.bbox[2]) / 2) / value.page_width
                architecture = min(centers, key=lambda name: abs(centers[name] - x_ratio))
                if abs(centers[architecture] - x_ratio) <= 0.025:
                    architectures.append(architecture)

        lower_type = raw_type.lower()
        obligations: dict[str, str] = {}
        for architecture in dict.fromkeys(architectures):
            if "advisory" in lower_type and "mandatory" not in lower_type:
                obligations[architecture] = "advisory"
            elif re.search(rf"advisory\s+for\s+{re.escape(architecture)}\b", lower_type):
                obligations[architecture] = "advisory"
            else:
                obligations[architecture] = "mandatory"
        output[reference.upper()] = {
            "referencia": reference.upper(),
            "titulo": title,
            "tipo_control_original": raw_type,
            "arquitecturas_aplicables": list(dict.fromkeys(architectures)),
            "obligatoriedad_por_arquitectura": obligations,
            "pagina_inicio": block.page,
        }
    return output


def extract_document_structure(
    path: str | Path,
    blocks: Iterable[SourceBlock],
    document_profile: str,
    segments: Iterable[Segment] | None = None,
) -> dict[str, Any]:
    if document_profile == "bcra_a7724":
        return {
            "matriz_escenarios": extract_bcra_scenario_matrix(path),
            "referencias_esperadas": expected_bcra_references(),
            "referencias_generales_esperadas": expected_bcra_general_references(),
        }
    if document_profile == "pci_pin":
        expected_identities = sorted(
            {
                (
                    str(segment.metadata.get("identity_scope") or "document"),
                    str(segment.reference),
                )
                for segment in (segments or [])
                if segment.source.page > 13
                and segment.source.page <= 202
                and segment.metadata.get("table_column") == "requirement"
                and is_primary_reference("pci_pin", segment.reference)
                and not re.search(
                    r"\bnot\s+used\s+in\s+Transaction\s+Process(?:ing)?\s+Operations\s+procedures\b",
                    segment.text,
                    re.IGNORECASE,
                )
            }
        )
        return {
            "matriz_aplicabilidad": extract_pci_pin_applicability_matrix(path),
            "identidades_esperadas": [
                {"ambito": scope, "referencia": reference}
                for scope, reference in expected_identities
            ],
            "conteos_esperados_por_ambito": {
                "transaction_processing": 196,
                "annex_a_remote_key_distribution": 22,
                "annex_a_certification_registration_authority": 113,
                "normative_annex_b": 223,
            },
        }
    if document_profile == "swift_cscf":
        return {
            "controles": extract_swift_control_metadata(blocks),
            "referencias_esperadas": expected_swift_references(),
        }
    if document_profile == "pci_dss":
        catalog_end = _pci_dss_catalog_end_page(segments or [])
        expected_references = sorted(
            {
                str(segment.reference)
                for segment in (segments or [])
                if 43 < segment.source.page <= catalog_end
                and (segment.source.bbox[0] / segment.source.page_width) < 0.34
                and is_primary_reference("pci_dss", segment.reference)
            }
        )
        return {
            "cantidad_referencias_esperada": 280,
            "referencias_esperadas": expected_references,
            "pagina_inicio_catalogo": 44,
            "pagina_fin_catalogo": catalog_end,
        }
    return {}
