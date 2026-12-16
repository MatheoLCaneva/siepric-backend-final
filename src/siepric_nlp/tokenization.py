from __future__ import annotations

import re
from typing import Any

from .schemas import TextSpan


TOKEN_RE = re.compile(
    r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+(?:[-'’][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+)*|[^\w\s]",
    re.UNICODE,
)


def tokenize(text: str) -> list[dict[str, Any]]:
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in TOKEN_RE.finditer(text)
    ]


def _shape(token: str) -> str:
    shaped = []
    for char in token:
        if char.isupper():
            shaped.append("X")
        elif char.islower():
            shaped.append("x")
        elif char.isdigit():
            shaped.append("d")
        else:
            shaped.append(char)
    return re.sub(r"(.)\1{2,}", r"\1\1", "".join(shaped))


def token_features(tokens: list[dict[str, Any]], index: int, previous_tag: str) -> dict[str, Any]:
    token = tokens[index]["text"]
    lower = token.lower()
    features: dict[str, Any] = {
        "bias": 1.0,
        "token.lower": lower,
        "token.shape": _shape(token),
        "token.prefix1": lower[:1],
        "token.prefix2": lower[:2],
        "token.prefix3": lower[:3],
        "token.suffix1": lower[-1:],
        "token.suffix2": lower[-2:],
        "token.suffix3": lower[-3:],
        "token.is_upper": token.isupper(),
        "token.is_title": token.istitle(),
        "token.is_digit": token.isdigit(),
        "token.has_digit": any(char.isdigit() for char in token),
        "position.first": index == 0,
        "position.last": index == len(tokens) - 1,
        "previous_tag": previous_tag,
    }
    if index > 0:
        previous = tokens[index - 1]["text"].lower()
        features.update({"prev.lower": previous, "prev.shape": _shape(tokens[index - 1]["text"])})
    else:
        features["BOS"] = True
    if index + 1 < len(tokens):
        following = tokens[index + 1]["text"].lower()
        features.update({"next.lower": following, "next.shape": _shape(tokens[index + 1]["text"])})
    else:
        features["EOS"] = True
    return features


def spans_to_bio(
    tokens: list[dict[str, Any]],
    spans_by_label: dict[str, list[TextSpan]],
) -> list[str]:
    tags = ["O"] * len(tokens)
    occupied = [False] * len(tokens)
    for label, spans in spans_by_label.items():
        for span in sorted(spans, key=lambda item: (item.start, item.end)):
            indices = [
                index
                for index, token in enumerate(tokens)
                if token["start"] < span.end and token["end"] > span.start
            ]
            for local_index, token_index in enumerate(indices):
                if occupied[token_index]:
                    continue
                tags[token_index] = f"{'B' if local_index == 0 else 'I'}-{label}"
                occupied[token_index] = True
    return tags


def bio_to_spans(text: str, tokens: list[dict[str, Any]], tags: list[str]) -> list[tuple[str, TextSpan]]:
    output: list[tuple[str, TextSpan]] = []
    current_label: str | None = None
    start_index: int | None = None
    for index in range(len(tokens) + 1):
        tag = tags[index] if index < len(tags) else "O"
        prefix, label = (tag.split("-", 1) + [None])[:2] if tag != "O" else ("O", None)
        starts_new = prefix == "B" or (prefix == "I" and label != current_label)
        ends_current = current_label is not None and (tag == "O" or starts_new or label != current_label)
        if ends_current and start_index is not None:
            start = tokens[start_index]["start"]
            end = tokens[index - 1]["end"]
            output.append((current_label, TextSpan(text[start:end], start, end)))
            current_label = None
            start_index = None
        if tag != "O" and (starts_new or current_label is None):
            current_label = label
            start_index = index
    return output

