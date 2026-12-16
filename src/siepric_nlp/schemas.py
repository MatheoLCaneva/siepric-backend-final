from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CLAUSE_TYPES = (
    "requirement",
    "testing_procedure",
    "guidance",
    "context",
)

MODALITIES = (
    "obligation",
    "prohibition",
    "permission",
    "not_applicable",
)

SPAN_FIELDS = (
    "subject",
    "action",
    "object",
    "condition",
    "frequency",
    "control_expected",
    "evidence_required",
    "verification_method",
)


@dataclass(frozen=True)
class TextSpan:
    text: str
    start: int
    end: int

    def validate(self, source_text: str) -> None:
        if self.start < 0 or self.end <= self.start or self.end > len(source_text):
            raise ValueError(f"Invalid span offsets: {self.start}:{self.end}")
        if source_text[self.start : self.end] != self.text:
            raise ValueError(
                "Span is not anchored to source text: "
                f"{self.text!r} != {source_text[self.start:self.end]!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TextSpan":
        return cls(text=value["text"], start=int(value["start"]), end=int(value["end"]))


@dataclass
class Annotation:
    clause_type: str = "context"
    modality: str = "not_applicable"
    subject: list[TextSpan] = field(default_factory=list)
    action: list[TextSpan] = field(default_factory=list)
    object: list[TextSpan] = field(default_factory=list)
    condition: list[TextSpan] = field(default_factory=list)
    frequency: list[TextSpan] = field(default_factory=list)
    control_expected: list[TextSpan] = field(default_factory=list)
    evidence_required: list[TextSpan] = field(default_factory=list)
    verification_method: list[TextSpan] = field(default_factory=list)

    def validate(self, source_text: str) -> None:
        if self.clause_type not in CLAUSE_TYPES:
            raise ValueError(f"Unsupported clause_type: {self.clause_type}")
        if self.modality not in MODALITIES:
            raise ValueError(f"Unsupported modality: {self.modality}")
        for field_name in SPAN_FIELDS:
            for span in getattr(self, field_name):
                span.validate(source_text)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "clause_type": self.clause_type,
            "modality": self.modality,
        }
        for field_name in SPAN_FIELDS:
            result[field_name] = [span.to_dict() for span in getattr(self, field_name)]
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Annotation":
        kwargs: dict[str, Any] = {
            "clause_type": value.get("clause_type", "context"),
            "modality": value.get("modality", "not_applicable"),
        }
        for field_name in SPAN_FIELDS:
            kwargs[field_name] = [
                TextSpan.from_dict(item) for item in value.get(field_name, [])
            ]
        return cls(**kwargs)


@dataclass(frozen=True)
class SourceBlock:
    document_id: str
    filename: str
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    block_index: int
    page_width: float
    page_height: float


@dataclass(frozen=True)
class Segment:
    segment_id: str
    source: SourceBlock
    text: str
    section: str | None = None
    reference: str | None = None
    base_reference: str | None = None
    reference_inherited: bool = False
    context_role: str | None = None
    context_prefix: str | None = None
    context_source: SourceBlock | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
