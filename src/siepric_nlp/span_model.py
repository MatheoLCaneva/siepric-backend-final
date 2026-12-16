from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from .profiles import reference_depth, source_profile
from .schemas import Annotation, SPAN_FIELDS, TextSpan
from .tokenization import bio_to_spans, spans_to_bio, tokenize


FIELD_THRESHOLDS: dict[str, float] = {
    "subject": 0.57,
    "action": 0.54,
    "object": 0.56,
    "condition": 0.62,
    "frequency": 0.62,
    "control_expected": 0.68,
    "evidence_required": 0.68,
    "verification_method": 0.64,
}


def _shape(value: str) -> str:
    output: list[str] = []
    for char in value:
        if char.isupper():
            output.append("X")
        elif char.islower():
            output.append("x")
        elif char.isdigit():
            output.append("d")
        else:
            output.append(char)
    return re.sub(r"(.)\1{2,}", r"\1\1", "".join(output))


def _token_features(
    tokens: list[dict[str, Any]],
    index: int,
    source: dict[str, Any],
    clause_type: str,
) -> dict[str, Any]:
    token = tokens[index]["text"]
    lower = token.lower()
    profile = source_profile(source)
    length = max(1, len(tokens))
    features: dict[str, Any] = {
        "bias": 1.0,
        "token": lower,
        "shape": _shape(token),
        "prefix1": lower[:1],
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "prefix4": lower[:4],
        "suffix1": lower[-1:],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
        "suffix4": lower[-4:],
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "is_digit": token.isdigit(),
        "has_digit": any(char.isdigit() for char in token),
        "is_punctuation": bool(re.fullmatch(r"[^\w\s]", token)),
        "length_bucket": min(len(token), 12),
        "position_bucket": min(9, int(index / length * 10)),
        "BOS": index == 0,
        "EOS": index == length - 1,
        "profile": profile,
        "clause_type": clause_type,
        "context_role": str(source.get("context_role") or "none"),
        "column_band": str(source.get("column_band") or "unknown"),
        "reference_depth": reference_depth(source.get("reference")),
        "reference_inherited": bool(source.get("reference_inherited")),
        "assembled": bool(source.get("assembled")),
        "identity_scope": str(source.get("identity_scope") or "document"),
    }
    for distance in (1, 2):
        previous_index = index - distance
        next_index = index + distance
        if previous_index >= 0:
            previous = tokens[previous_index]["text"].lower()
            features[f"prev{distance}"] = previous
            features[f"prev{distance}_shape"] = _shape(tokens[previous_index]["text"])
        if next_index < length:
            following = tokens[next_index]["text"].lower()
            features[f"next{distance}"] = following
            features[f"next{distance}_shape"] = _shape(tokens[next_index]["text"])
    if index > 0:
        features["prev_bigram"] = f"{tokens[index - 1]['text'].lower()}_{lower}"
    if index + 1 < length:
        features["next_bigram"] = f"{lower}_{tokens[index + 1]['text'].lower()}"
    return features


def _record_weight(record: dict[str, Any]) -> float:
    if record.get("review", {}).get("status") == "reviewed":
        return 5.0
    explicit = record.get("training", {}).get("sample_weight")
    if explicit is not None:
        return max(0.1, float(explicit))
    confidence = float(record.get("suggestion", {}).get("clause_confidence", 0.7))
    return max(0.35, min(1.5, confidence))


@dataclass
class LearnedFieldPrediction:
    spans: list[TextSpan] = field(default_factory=list)
    confidence: float | None = None


class SpanExtractionModel:
    """Eight overlapping BIO taggers trained locally from literal spans."""

    def __init__(self, n_features: int = 65_536, seed: int = 42) -> None:
        self.n_features = n_features
        self.seed = seed
        self.hasher = FeatureHasher(
            n_features=n_features,
            input_type="dict",
            alternate_sign=False,
        )
        self.classifiers: dict[str, SGDClassifier] = {}
        self.training_summary: dict[str, Any] = {}

    def fit(self, records: list[dict[str, Any]]) -> "SpanExtractionModel":
        feature_rows: list[dict[str, Any]] = []
        token_weights: list[float] = []
        labels_by_field: dict[str, list[str]] = {field: [] for field in SPAN_FIELDS}
        included_records = 0

        for record in records:
            annotation = Annotation.from_dict(record["annotation"])
            if annotation.clause_type not in {"requirement", "testing_procedure"}:
                continue
            tokens = tokenize(record["text"])
            if not tokens:
                continue
            included_records += 1
            source = record.get("source", {})
            feature_rows.extend(
                _token_features(tokens, index, source, annotation.clause_type)
                for index in range(len(tokens))
            )
            token_weights.extend([_record_weight(record)] * len(tokens))
            for field_name in SPAN_FIELDS:
                tags = spans_to_bio(
                    tokens,
                    {field_name.upper(): getattr(annotation, field_name)},
                )
                labels_by_field[field_name].extend(
                    "O" if tag == "O" else tag.split("-", 1)[0]
                    for tag in tags
                )

        if not feature_rows:
            self.training_summary = {"records": 0, "tokens": 0, "fields": {}}
            return self

        matrix = self.hasher.transform(feature_rows)
        weights = np.asarray(token_weights, dtype=float)
        field_summary: dict[str, Any] = {}
        for field_name, labels in labels_by_field.items():
            positive = sum(label != "O" for label in labels)
            classes = sorted(set(labels))
            field_summary[field_name] = {
                "positive_tokens": positive,
                "classes": classes,
            }
            if positive < 8 or len(classes) < 2:
                continue
            classifier = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-5,
                max_iter=250,
                tol=1e-3,
                class_weight="balanced",
                random_state=self.seed,
                average=True,
            )
            classifier.fit(matrix, labels, sample_weight=weights)
            self.classifiers[field_name] = classifier

        self.training_summary = {
            "records": included_records,
            "tokens": len(feature_rows),
            "n_features": self.n_features,
            "fields": field_summary,
        }
        return self

    def predict(
        self,
        text: str,
        source: dict[str, Any] | None,
        clause_type: str,
    ) -> dict[str, LearnedFieldPrediction]:
        source = source or {}
        tokens = tokenize(text)
        output = {field: LearnedFieldPrediction() for field in SPAN_FIELDS}
        if not tokens:
            return output
        matrix = self.hasher.transform(
            [_token_features(tokens, index, source, clause_type) for index in range(len(tokens))]
        )
        for field_name, classifier in self.classifiers.items():
            probabilities = classifier.predict_proba(matrix)
            classes = [str(value) for value in classifier.classes_]
            threshold = FIELD_THRESHOLDS[field_name]
            tags: list[str] = []
            token_confidences: list[float] = []
            previous = "O"
            for row in probabilities:
                index = int(np.argmax(row))
                label = classes[index]
                confidence = float(row[index])
                if label != "O" and confidence < threshold:
                    label = "O"
                if label == "I" and previous == "O":
                    label = "B"
                tags.append("O" if label == "O" else f"{label}-{field_name.upper()}")
                token_confidences.append(confidence if label != "O" else 0.0)
                previous = label

            decoded = bio_to_spans(text, tokens, tags)
            spans = [span for _, span in decoded]
            positive_confidences = [value for value in token_confidences if value > 0]
            output[field_name] = LearnedFieldPrediction(
                spans=spans,
                confidence=(
                    float(sum(positive_confidences) / len(positive_confidences))
                    if positive_confidences
                    else None
                ),
            )
        return output
