"""Small stable API for embedding SIEPRIC-NLP in an application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .model import ModelBundle, load_bundle
from .pipeline import _should_override_clause_type, extract_requirements
from .profiles import detect_document_profile
from .segmenter import weak_clause_type


class SiepricExtractor:
    """Load one model once and reuse it for clauses or complete PDF files."""

    def __init__(self, bundle: ModelBundle) -> None:
        self._bundle = bundle

    @classmethod
    def from_file(cls, model_path: str | Path) -> "SiepricExtractor":
        return cls(load_bundle(model_path))

    @property
    def model_info(self) -> dict[str, Any]:
        return dict(self._bundle.metadata)

    def extract_clause(
        self,
        text: str,
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = dict(source or {})
        profile = context.get("document_profile") or detect_document_profile(
            context.get("filename", "")
        )
        context["document_profile"] = profile
        structural_type, structural_modality, structural_confidence = weak_clause_type(
            text,
            context_role=context.get("context_role"),
            column_band=context.get("column_band"),
            reference=context.get("reference"),
            filename=context.get("filename", ""),
            document_profile=profile,
        )
        override = _should_override_clause_type(
            structural_type,
            structural_confidence,
            text,
        )
        prediction = self._bundle.predict(
            text,
            context,
            clause_type_override=structural_type if override else None,
            modality_override=structural_modality if override else None,
        )
        prediction["confidence"]["structural_signal"] = structural_confidence
        prediction["confidence"]["model_clause"] = prediction["confidence"]["clause"]
        if override:
            prediction["confidence"]["clause"] = max(
                prediction["confidence"]["clause"],
                structural_confidence * 0.97,
            )
        return prediction

    def extract_pdf(
        self,
        pdf_path: str | Path,
        *,
        minimum_confidence: float = 0.65,
    ) -> dict[str, Any]:
        return extract_requirements(pdf_path, self._bundle, minimum_confidence)
