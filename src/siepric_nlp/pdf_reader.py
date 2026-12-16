from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import fitz

from .schemas import SourceBlock
from .text import marginal_signature, normalize_block_text, slugify_filename


_PCI_DSS_SPLIT_TRIGGER_RE = re.compile(
    r"^\s*(?:Applicability Notes?|Customized Approach Objective|"
    r"Defined Approach Requirements|Defined Approach Testing Procedures)(?:\s|$)",
    re.IGNORECASE,
)
_PCI_DSS_COLUMN_HEADING_RE = re.compile(
    r"^(?:Applicability Notes?|Customized Approach Objective|"
    r"Defined Approach Requirements|Defined Approach Testing Procedures|"
    r"Purpose|Good Practice|Definitions?|Examples?|Further Information|"
    r"Guidance|Notes?)\s*:?$",
    re.IGNORECASE,
)


class PdfExtractionError(RuntimeError):
    pass


class PdfBlockReader:
    """Extracts positioned text blocks while preserving page-level traceability."""

    def __init__(self, repeated_margin_ratio: float = 0.18) -> None:
        self.repeated_margin_ratio = repeated_margin_ratio

    @staticmethod
    def _pci_dss_column_parts(
        *,
        raw_text: str,
        bbox: tuple[float, float, float, float],
        block_index: int,
        words: list[tuple],
        width: float,
        height: float,
    ) -> list[
        tuple[tuple[float, float, float, float], str, int, float, float]
    ]:
        """Split a PyMuPDF block that incorrectly spans PCI DSS columns."""

        if (bbox[2] - bbox[0]) / max(width, 1.0) < 0.48:
            return []
        if not _PCI_DSS_SPLIT_TRIGGER_RE.match(raw_text):
            return []
        exact_words = [word for word in words if int(word[5]) == block_index]
        if not exact_words:
            return []
        lanes: dict[str, list[tuple]] = {"left": [], "middle": [], "right": []}
        for word in exact_words:
            center = (float(word[0]) + float(word[2])) / 2.0 / max(width, 1.0)
            lane = "left" if center < 0.37 else "middle" if center < 0.64 else "right"
            lanes[lane].append(word)
        populated = [lane for lane, values in lanes.items() if values]
        if len(populated) < 2:
            return []

        output: list[
            tuple[tuple[float, float, float, float], str, int, float, float]
        ] = []
        lane_index = {"left": 0, "middle": 1, "right": 2}
        for lane in ("left", "middle", "right"):
            values = sorted(lanes[lane], key=lambda word: (round(float(word[1]), 1), float(word[0])))
            if not values:
                continue
            lines: list[list[tuple]] = []
            line_tops: list[float] = []
            for word in values:
                top = float(word[1])
                if not lines or abs(top - line_tops[-1]) > 2.2:
                    lines.append([word])
                    line_tops.append(top)
                else:
                    lines[-1].append(word)
                    line_tops[-1] = sum(float(item[1]) for item in lines[-1]) / len(
                        lines[-1]
                    )

            chunks: list[list[list[tuple]]] = []
            current: list[list[tuple]] = []
            for line in lines:
                line_text = " ".join(
                    str(word[4]) for word in sorted(line, key=lambda word: float(word[0]))
                ).strip()
                if _PCI_DSS_COLUMN_HEADING_RE.fullmatch(line_text):
                    if current:
                        chunks.append(current)
                        current = []
                    chunks.append([line])
                else:
                    current.append(line)
            if current:
                chunks.append(current)

            for chunk_index, chunk in enumerate(chunks):
                chunk_words = [word for line in chunk for word in line]
                chunk_text = "\n".join(
                    " ".join(
                        str(word[4])
                        for word in sorted(line, key=lambda word: float(word[0]))
                    )
                    for line in chunk
                )
                chunk_bbox = (
                    min(float(word[0]) for word in chunk_words),
                    min(float(word[1]) for word in chunk_words),
                    max(float(word[2]) for word in chunk_words),
                    max(float(word[3]) for word in chunk_words),
                )
                output.append(
                    (
                        chunk_bbox,
                        chunk_text,
                        block_index * 100 + lane_index[lane] * 20 + chunk_index,
                        width,
                        height,
                    )
                )
        return output

    @staticmethod
    def _merge_page_continuations(
        blocks: list[tuple[tuple[float, float, float, float], str, int, float, float]],
    ) -> list[tuple[tuple[float, float, float, float], str, int, float, float]]:
        merged: list[tuple[tuple[float, float, float, float], str, int, float, float]] = []
        bullet_chars = ("•", "●", "▪", "◦", "", "\uf0a7")
        for bbox, text, block_index, width, height in blocks:
            if not merged:
                merged.append((bbox, text, block_index, width, height))
                continue
            previous_bbox, previous_text, previous_index, _, _ = merged[-1]
            px0, py0, px1, py1 = previous_bbox
            x0, y0, x1, y1 = bbox
            horizontal_overlap = max(0.0, min(px1, x1) - max(px0, x0))
            minimum_width = max(1.0, min(px1 - px0, x1 - x0))
            overlap_ratio = horizontal_overlap / minimum_width
            vertical_gap = y0 - py1
            previous_has_bullet = any(char in previous_text for char in bullet_chars)
            current_has_bullet = any(char in text for char in bullet_chars)
            continues_word = previous_text.rstrip().endswith("-") and text[:1].islower()
            continues_sentence = (
                text[:1].islower()
                and not previous_text.rstrip().endswith((".", ":", ";", "?", "!"))
            )
            continues_list = previous_has_bullet and current_has_bullet
            indented_centered_wrap = (
                continues_sentence
                and -2.0 <= vertical_gap <= 4.0
                and x0 >= px0
                and x1 <= px1 + 8.0
                and (x1 - x0) >= (px1 - px0) * 0.30
            )
            can_merge = (
                indented_centered_wrap
                or (
                    -2.0 <= vertical_gap <= 6.0
                    and overlap_ratio >= 0.72
                    and abs(px0 - x0) <= 24.0
                    and (continues_word or continues_sentence or continues_list)
                )
            )
            if not can_merge:
                merged.append((bbox, text, block_index, width, height))
                continue
            if continues_word:
                joined = previous_text.rstrip()[:-1] + text.lstrip()
            else:
                joined = previous_text.rstrip() + "\n" + text.lstrip()
            merged_bbox = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
            merged[-1] = (merged_bbox, joined, previous_index, width, height)
        return merged

    def read(self, path: str | Path) -> list[SourceBlock]:
        pdf_path = Path(path)
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:  # pragma: no cover - library-specific failures
            raise PdfExtractionError(f"Cannot open PDF {pdf_path}: {exc}") from exc
        if document.page_count < 1:
            document.close()
            raise PdfExtractionError(f"PDF has no readable pages: {pdf_path}")

        document_id = slugify_filename(pdf_path)
        page_blocks: list[
            list[tuple[tuple[float, float, float, float], str, int, float, float]]
        ] = []
        margin_counts: Counter[str] = Counter()

        for page_number, page in enumerate(document, start=1):
            height = float(page.rect.height)
            width = float(page.rect.width)
            page_words = page.get_text("words", sort=True)
            extracted: list[
                tuple[tuple[float, float, float, float], str, int, float, float]
            ] = []
            for block in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, raw_text, block_index, block_type = block[:7]
                if block_type != 0:
                    continue
                bbox = (float(x0), float(y0), float(x1), float(y1))
                candidates = []
                pci_dss_catalog = bool(
                    page_number >= 44
                    and re.search(r"pci[-_ ]?dss", pdf_path.name, re.IGNORECASE)
                )
                tightened_bbox = bbox
                if pci_dss_catalog:
                    exact_words = [
                        word for word in page_words if int(word[5]) == int(block_index)
                    ]
                    if exact_words:
                        tightened_bbox = (
                            min(float(word[0]) for word in exact_words),
                            min(float(word[1]) for word in exact_words),
                            max(float(word[2]) for word in exact_words),
                            max(float(word[3]) for word in exact_words),
                        )
                    candidates = self._pci_dss_column_parts(
                        raw_text=str(raw_text),
                        bbox=bbox,
                        block_index=int(block_index),
                        words=page_words,
                        width=width,
                        height=height,
                    )
                if not candidates:
                    candidates = [
                        (
                            tightened_bbox,
                            str(raw_text),
                            int(block_index),
                            width,
                            height,
                        )
                    ]
                for candidate_bbox, candidate_raw, candidate_index, _, _ in candidates:
                    text = normalize_block_text(candidate_raw)
                    if not text:
                        continue
                    extracted.append(
                        (candidate_bbox, text, candidate_index, width, height)
                    )
                    _, candidate_y0, _, candidate_y1 = candidate_bbox
                    if candidate_y1 <= height * 0.11 or candidate_y0 >= height * 0.88:
                        signature = marginal_signature(text)
                        if len(signature) >= 4:
                            margin_counts[signature] += 1
            page_blocks.append(self._merge_page_continuations(extracted))

        threshold = max(3, round(document.page_count * self.repeated_margin_ratio))
        repeated = {signature for signature, count in margin_counts.items() if count >= threshold}
        output: list[SourceBlock] = []
        for page_number, blocks in enumerate(page_blocks, start=1):
            for bbox, text, block_index, width, height in blocks:
                _, y0, _, y1 = bbox
                signature = marginal_signature(text)
                is_margin = y1 <= height * 0.11 or y0 >= height * 0.88
                is_page_number = is_margin and signature in {"#", "page #", "p[aá]gina #"}
                is_known_footer = is_margin and bool(
                    re.search(
                        r"(?:copyright|all rights reserved|payment card industry|pci (?:dss|pin).*page #|"
                        r"^\d{2} (?:january|february|march|april|may|june|july|august|september|october|november|december) #)",
                        signature,
                        re.I,
                    )
                )
                if is_margin and (signature in repeated or is_page_number or is_known_footer):
                    continue
                output.append(
                    SourceBlock(
                        document_id=document_id,
                        filename=pdf_path.name,
                        page=page_number,
                        bbox=bbox,
                        text=text,
                        block_index=block_index,
                        page_width=width,
                        page_height=height,
                    )
                )
        document.close()
        return output
