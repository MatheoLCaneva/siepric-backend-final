from __future__ import annotations

from pathlib import Path
from typing import Any

from siepric_nlp.api import SiepricExtractor


class NlpService:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.extractor = SiepricExtractor.from_file(model_path)

    @property
    def model_info(self) -> dict[str, Any]:
        return self.extractor.model_info

    def extract_pdf(self, pdf_path: Path, minimum_confidence: float) -> dict[str, Any]:
        return self.extractor.extract_pdf(pdf_path, minimum_confidence=minimum_confidence)
