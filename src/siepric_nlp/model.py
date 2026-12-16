from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .features import detect_language, language_distribution, regulatory_signal_tokens
from .profiles import reference_depth, source_profile
from .schemas import SPAN_FIELDS, TextSpan
from .span_model import LearnedFieldPrediction, SpanExtractionModel
from .weak_labels import extract_annotation_by_clause


_STRUCTURALLY_SUPPORTED_PROFILES = {
    "bcra_a7724",
    "pci_dss",
    "pci_pin",
    "swift_cscf",
}
_HIGH_PRECISION_LEARNED_FIELDS = {
    "frequency",
    "evidence_required",
    "verification_method",
}
GLOBAL_REGULARIZATION = 8.0
CANONICAL_REGULARIZATION = 1.5
CANONICAL_SEEN_LANGUAGE_WEIGHT = 0.30
RAW_SEEN_LANGUAGE_WEIGHT = 0.70
SPECIALIST_REGULARIZATION = 1.5
GLOBAL_ENSEMBLE_WEIGHT = 0.42
SPECIALIST_ENSEMBLE_WEIGHT = 0.58


def compose_classifier_input(text: str, source: dict[str, Any] | None = None) -> str:
    """Add stable structural tokens that are available on unseen documents."""

    source = source or {}
    role = source.get("context_role") or "none"
    column = source.get("column_band") or "unknown"
    profile = source_profile(source)
    reference = "yes" if source.get("reference") else "no"
    ref_depth = reference_depth(source.get("reference"))
    assembled = "yes" if source.get("assembled") else "no"
    inherited = "yes" if source.get("reference_inherited") else "no"
    identity_scope = str(source.get("identity_scope") or "document")
    bbox = source.get("bbox_normalized") or []
    y = float(bbox[1]) if len(bbox) >= 2 else 0.5
    page_band = "top" if y < 0.25 else "bottom" if y > 0.75 else "middle"
    return (
        f"__profile_{profile}__ __role_{role}__ __column_{column}__ "
        f"__reference_{reference}__ __refdepth_{ref_depth}__ "
        f"__inherited_{inherited}__ __assembled_{assembled}__ "
        f"__scope_{identity_scope}__ __pageband_{page_band}__ {text}"
    )


def _record_weight(record: dict[str, Any]) -> float:
    if record.get("review", {}).get("status") == "reviewed":
        return 5.0
    explicit = record.get("training", {}).get("sample_weight")
    if explicit is not None:
        return max(0.1, float(explicit))
    confidence = float(record.get("suggestion", {}).get("clause_confidence", 0.7))
    return max(0.35, min(1.5, confidence))


class ClauseClassifier:
    """Word/character classifier trained from scratch in the local corpus."""

    def __init__(
        self,
        regularization: float = GLOBAL_REGULARIZATION,
        *,
        seed: int = 42,
    ) -> None:
        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 3),
                        min_df=1,
                        max_features=100_000,
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        lowercase=True,
                        ngram_range=(2, 6),
                        min_df=1,
                        max_features=100_000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self.pipeline = Pipeline(
            [
                ("features", features),
                (
                    "classifier",
                    LogisticRegression(
                        C=regularization,
                        max_iter=2_000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weight: list[float] | None = None,
    ) -> "ClauseClassifier":
        if len(set(labels)) < 2:
            raise ValueError("Clause classifier needs at least two classes")
        fit_params: dict[str, Any] = {}
        if sample_weight is not None:
            fit_params["classifier__sample_weight"] = sample_weight
        self.pipeline.fit(texts, labels, **fit_params)
        return self

    def probability_maps(self, texts: list[str]) -> list[dict[str, float]]:
        probabilities = self.pipeline.predict_proba(texts)
        classes = [str(value) for value in self.pipeline.named_steps["classifier"].classes_]
        return [
            {label: float(probability) for label, probability in zip(classes, row)}
            for row in probabilities
        ]

    def predict(self, texts: list[str]) -> list[str]:
        return self.pipeline.predict(texts).tolist()


class CanonicalSignalClassifier:
    """Language-independent structural/semantic fallback classifier."""

    def __init__(self, *, seed: int = 42) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    TfidfVectorizer(
                        analyzer=regulatory_signal_tokens,
                        binary=True,
                        use_idf=False,
                        norm=None,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=CANONICAL_REGULARIZATION,
                        max_iter=2_000,
                        class_weight=None,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weight: list[float] | None = None,
    ) -> "CanonicalSignalClassifier":
        if len(set(labels)) < 2:
            raise ValueError("Canonical classifier needs at least two classes")
        fit_params: dict[str, Any] = {}
        if sample_weight is not None:
            fit_params["classifier__sample_weight"] = sample_weight
        self.pipeline.fit(texts, labels, **fit_params)
        return self

    def probability_maps(self, texts: list[str]) -> list[dict[str, float]]:
        probabilities = self.pipeline.predict_proba(texts)
        classes = [str(value) for value in self.pipeline.named_steps["classifier"].classes_]
        return [
            {label: float(probability) for label, probability in zip(classes, row)}
            for row in probabilities
        ]


class ProfileAwareClauseClassifier:
    """Global model plus specialists for each supported document layout."""

    def __init__(
        self,
        *,
        include_specialists: bool = True,
        seed: int = 42,
    ) -> None:
        self.include_specialists = include_specialists
        self.seed = seed
        self.global_classifier = ClauseClassifier(
            regularization=GLOBAL_REGULARIZATION,
            seed=seed,
        )
        self.canonical_classifier = CanonicalSignalClassifier(seed=seed)
        self.profile_classifiers: dict[str, ClauseClassifier] = {}
        self.training_languages: set[str] = set()
        self.training_summary: dict[str, Any] = {}

    def fit(self, records: list[dict[str, Any]]) -> "ProfileAwareClauseClassifier":
        texts = [compose_classifier_input(record["text"], record.get("source")) for record in records]
        labels = [record["annotation"]["clause_type"] for record in records]
        weights = [_record_weight(record) for record in records]
        self.global_classifier.fit(texts, labels, weights)
        self.canonical_classifier.fit(texts, labels, weights)
        detected_languages = language_distribution([record["text"] for record in records])
        self.training_languages = {
            language for language in detected_languages if language != "unknown"
        }

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[source_profile(record.get("source"))].append(record)
        profile_summary: dict[str, Any] = {}
        for profile, values in grouped.items():
            profile_labels = [value["annotation"]["clause_type"] for value in values]
            profile_summary[profile] = {
                "records": len(values),
                "classes": sorted(set(profile_labels)),
            }
            if (
                not self.include_specialists
                or len(values) < 40
                or len(set(profile_labels)) < 2
            ):
                continue
            classifier = ClauseClassifier(
                regularization=SPECIALIST_REGULARIZATION,
                seed=self.seed,
            )
            classifier.fit(
                [compose_classifier_input(value["text"], value.get("source")) for value in values],
                profile_labels,
                [_record_weight(value) for value in values],
            )
            self.profile_classifiers[profile] = classifier
        self.training_summary = {
            "records": len(records),
            "seed": self.seed,
            "profiles": profile_summary,
            "specialists": sorted(self.profile_classifiers),
            "specialists_enabled": self.include_specialists,
            "languages": detected_languages,
            "canonical_fallback": {
                "regularization_C": CANONICAL_REGULARIZATION,
                "class_weight": None,
                "activation": "detected_language_absent_from_training",
                "seen_language_weight": CANONICAL_SEEN_LANGUAGE_WEIGHT,
                "raw_seen_language_weight": RAW_SEEN_LANGUAGE_WEIGHT,
            },
            "hyperparameters": {
                "global_regularization_C": GLOBAL_REGULARIZATION,
                "specialist_regularization_C": SPECIALIST_REGULARIZATION,
                "global_ensemble_weight": GLOBAL_ENSEMBLE_WEIGHT,
                "specialist_ensemble_weight": SPECIALIST_ENSEMBLE_WEIGHT,
            },
        }
        return self

    def predict_with_confidence(
        self,
        texts: list[str],
        sources: list[dict[str, Any] | None] | None = None,
    ) -> list[tuple[str, float]]:
        sources = sources or [None] * len(texts)
        composed = [compose_classifier_input(text, source) for text, source in zip(texts, sources)]
        raw_global_maps = self.global_classifier.probability_maps(composed)
        canonical_maps = self.canonical_classifier.probability_maps(composed)
        global_maps = []
        for text, raw_map, canonical_map in zip(texts, raw_global_maps, canonical_maps):
            language = detect_language(text)
            use_canonical_fallback = (
                language != "unknown" and language not in self.training_languages
            )
            if use_canonical_fallback:
                global_maps.append(canonical_map)
                continue
            labels = set(raw_map) | set(canonical_map)
            global_maps.append(
                {
                    label: RAW_SEEN_LANGUAGE_WEIGHT * raw_map.get(label, 0.0)
                    + CANONICAL_SEEN_LANGUAGE_WEIGHT * canonical_map.get(label, 0.0)
                    for label in labels
                }
            )
        output: list[tuple[str, float]] = []
        for text, source, global_map in zip(composed, sources, global_maps):
            profile = source_profile(source)
            specialist = self.profile_classifiers.get(profile)
            if specialist is None:
                combined = global_map
            else:
                profile_map = specialist.probability_maps([text])[0]
                labels = set(global_map) | set(profile_map)
                combined = {
                    label: GLOBAL_ENSEMBLE_WEIGHT * global_map.get(label, 0.0)
                    + SPECIALIST_ENSEMBLE_WEIGHT * profile_map.get(label, 0.0)
                    for label in labels
                }
            label = max(combined, key=combined.get)
            output.append((label, float(combined[label])))
        return output

    def predict(
        self,
        texts: list[str],
        sources: list[dict[str, Any] | None] | None = None,
    ) -> list[str]:
        return [label for label, _ in self.predict_with_confidence(texts, sources)]


def _overlaps(first: TextSpan, second: TextSpan) -> bool:
    return first.start < second.end and second.start < first.end


def _plausible_span(field_name: str, span: TextSpan) -> bool:
    words = span.text.split()
    normalized = span.text.strip(" ,.;:-").lower()
    if not words or not span.text.strip(" ,.;:-"):
        return False
    if re.fullmatch(r"[\d.\-:]+", span.text.strip()):
        return False
    if field_name in {"subject", "action"} and re.match(r"^[\d.\-:]", span.text.strip()):
        return False
    if field_name == "action" and (
        len(normalized) < 3
        or normalized in {"control", "controls"}
        or normalized
        in {
            "a",
            "an",
            "and",
            "as",
            "at",
            "be",
            "by",
            "de",
            "del",
            "el",
            "en",
            "for",
            "from",
            "la",
            "las",
            "los",
            "of",
            "or",
            "para",
            "por",
            "the",
            "to",
            "un",
            "una",
            "with",
            "y",
        }
    ):
        return False
    if field_name in {"subject", "object"} and len(words) == 1 and (
        len(normalized) < 3
        or normalized
        in {
            "a",
            "an",
            "and",
            "as",
            "at",
            "by",
            "de",
            "del",
            "el",
            "en",
            "for",
            "from",
            "la",
            "las",
            "los",
            "of",
            "or",
            "para",
            "por",
            "the",
            "to",
            "un",
            "una",
            "with",
            "y",
        }
    ):
        return False
    maximum_words = {
        "subject": 35,
        "action": 10,
        "object": 80,
        "condition": 60,
        "frequency": 16,
        "control_expected": 40,
        "evidence_required": 40,
        "verification_method": 5,
    }[field_name]
    if len(words) > maximum_words:
        return False
    if field_name == "frequency" and not re_search_time(span.text):
        return False
    if field_name == "condition" and not re.search(
        r"\b(?:if|when|whenever|where|unless|before|after|for|provided that|"
        r"cuando|siempre que|si|salvo que|antes de|despu[eé]s de|para|en caso de)\b",
        span.text,
        re.IGNORECASE,
    ):
        return False
    if field_name == "verification_method" and not re.fullmatch(
        r"(?:examine|interview|observe|inspect|obtain|determine|conduct|check|compare|review|test|sample|"
        r"verify|confirm|"
        r"examinar|entrevistar|observar|inspeccionar|obtener|determinar|realizar|comprobar|comparar|"
        r"revisar|probar|muestrear|verificar|confirmar)",
        span.text.strip(),
        re.IGNORECASE,
    ):
        return False
    if field_name == "evidence_required" and not re.search(
        r"\b(?:evidence|records?|logs?|audit trails?|documentation|documents?|policies|procedures|"
        r"reports?|minutes|configurations?|standards?|inventor(?:y|ies)|lists?|approvals?|tickets?|"
        r"screenshots?|results?|source code|schematics?|files?|evidencias?|registros?|documentaci[oó]n|"
        r"documentos?|pol[ií]ticas|procedimientos?|informes?|actas|configuraciones?|est[aá]ndares|"
        r"inventarios?|listas?|aprobaciones?|capturas|resultados?|c[oó]digo fuente|diagramas?|archivos?)\b",
        span.text,
        re.IGNORECASE,
    ):
        return False
    if field_name == "evidence_required" and len(words) < 2:
        return False
    if field_name == "evidence_required" and re.search(
        r"\b(?:and|or|of|for|to|with|de|del|para|con|y|o)$",
        normalized,
        re.IGNORECASE,
    ):
        return False
    if field_name == "control_expected":
        distinctive = re.search(
            r"\b(?:MFA|2FA|firewalls?|cortafuegos|encryption|cifrado|segmentation|segmentaci[oó]n|"
            r"anti-malware|secure zones?|zonas? seguras?)\b",
            span.text,
            re.IGNORECASE,
        )
        generic_control = re.search(
            r"\b(?:controls?|access controls?|frameworks?|policies|procedures|processes|mechanisms?|"
            r"systems?|measures?|plans?|risk assessments?|monitoring|authentication|"
            r"controles?|marcos?|pol[ií]ticas|procedimientos?|procesos?|mecanismos?|sistemas?|"
            r"medidas?|planes?|evaluaciones? de riesgos?|monitoreo|autenticaci[oó]n)\b",
            span.text,
            re.IGNORECASE,
        )
        if not distinctive and (not generic_control or len(words) < 2):
            return False
    return True


def re_search_time(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:daily|weekly|monthly|quarterly|annual(?:ly)?|periodically|continuous(?:ly)?|regularly|"
            r"ongoing|regular|every|"
            r"within|hours?|days?|weeks?|months?|years?|diariamente|semanalmente|mensualmente|"
            r"trimestralmente|semestralmente|anualmente|anual|peri[oó]dicamente|peri[oó]dica|"
            r"periodicidad|regularmente|continuamente|permanente|cada|dentro|horas?|"
            r"d[ií]as?|semanas?|mes(?:es)?|años?)\b",
            text,
            re.IGNORECASE,
        )
    )


def _merge_spans(
    field_name: str,
    deterministic: list[TextSpan],
    learned: LearnedFieldPrediction,
    text: str,
) -> list[TextSpan]:
    output = list(deterministic)
    learned_candidates = [span for span in learned.spans if _plausible_span(field_name, span)]
    fill_only_fields = {"subject", "action", "object", "condition", "frequency"}
    if field_name in fill_only_fields and output:
        return sorted(output, key=lambda item: (item.start, item.end))
    if field_name == "subject":
        modal = re.search(
            r"\b(?:must|shall|may|is required to|are required to|deber[aá]n?|"
            r"(?:se\s+)?debe(?:n)?|"
            r"tendr[aá]n?|podr[aá]n?)\b",
            text,
            re.IGNORECASE,
        )
        if modal is None:
            learned_candidates = []
        else:
            learned_candidates = [span for span in learned_candidates if span.end <= modal.start()]
    for candidate in learned_candidates:
        if any(_overlaps(candidate, existing) for existing in output):
            continue
        output.append(candidate)
    ordered = sorted(output, key=lambda item: (item.start, item.end))
    if field_name not in {"control_expected", "evidence_required"}:
        return ordered
    selected: list[TextSpan] = []
    for candidate in sorted(
        ordered,
        key=lambda item: (-(item.end - item.start), item.start),
    ):
        if any(
            existing.start <= candidate.start and existing.end >= candidate.end
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda item: (item.start, item.end))


@dataclass
class ModelBundle:
    clause_classifier: ProfileAwareClauseClassifier
    span_extractor: SpanExtractionModel
    metadata: dict[str, Any]

    def predict(
        self,
        text: str,
        source: dict[str, Any] | None = None,
        *,
        clause_type_override: str | None = None,
        modality_override: str | None = None,
    ) -> dict[str, Any]:
        return self.predict_many(
            [text],
            [source or {}],
            clause_type_overrides=[clause_type_override],
            modality_overrides=[modality_override],
        )[0]

    def _assemble_prediction(
        self,
        text: str,
        source: dict[str, Any],
        model_clause_type: str,
        clause_confidence: float,
        clause_type_override: str | None,
        modality_override: str | None,
    ) -> dict[str, Any]:
        clause_type = clause_type_override or model_clause_type
        profile = source_profile(source)
        annotation = extract_annotation_by_clause(
            text,
            clause_type,
            modality_override,
            document_profile=profile,
            context_role=source.get("context_role"),
        )
        learned = self.span_extractor.predict(text, source, clause_type)
        merged_fields: dict[str, list[TextSpan]] = {}
        field_confidences: dict[str, float | None] = {}
        for field_name in SPAN_FIELDS:
            learned_prediction = learned[field_name]
            if (
                profile in _STRUCTURALLY_SUPPORTED_PROFILES
                and (
                    field_name not in _HIGH_PRECISION_LEARNED_FIELDS
                    or (
                        clause_type == "requirement"
                        and field_name == "evidence_required"
                    )
                )
            ):
                # For the four known layouts, deterministic literal extraction is
                # more precise than cross-domain BIO completion for semantic roles
                # and controls.  The learned taggers remain available for generic
                # documents and for high-precision frequency/audit fields.
                learned_prediction = LearnedFieldPrediction()
            merged_fields[field_name] = _merge_spans(
                field_name,
                list(getattr(annotation, field_name)),
                learned_prediction,
                text,
            )
            field_confidences[field_name] = learned_prediction.confidence

        fields_by_clause_type = {
            "requirement": {
                "subject",
                "action",
                "object",
                "condition",
                "frequency",
                "control_expected",
                "evidence_required",
            },
            "testing_procedure": {
                "condition",
                "evidence_required",
                "verification_method",
            },
        }
        allowed_fields = fields_by_clause_type.get(clause_type, set())
        for field_name in SPAN_FIELDS:
            if field_name not in allowed_fields:
                merged_fields[field_name] = []
                field_confidences[field_name] = None

        role_values = [
            value
            for name in ("subject", "action", "object", "condition", "frequency")
            if (value := field_confidences[name]) is not None
        ]
        return {
            "clause_type": clause_type,
            "model_clause_type": model_clause_type,
            "modality": annotation.modality,
            "fields": {
                field: [span.to_dict() for span in merged_fields[field]]
                for field in SPAN_FIELDS
            },
            "confidence": {
                "clause": clause_confidence,
                "roles": float(np.mean(role_values)) if role_values else None,
                "controls": field_confidences["control_expected"],
                "evidence": field_confidences["evidence_required"],
                "verification_methods": field_confidences["verification_method"],
                "fields": field_confidences,
            },
            "document_profile": profile,
            "extraction_method": "hierarchical_profile_classifier_plus_learned_bio_and_literal_validator_v8_refined",
        }

    def predict_many(
        self,
        texts: list[str],
        sources: list[dict[str, Any] | None] | None = None,
        *,
        clause_type_overrides: list[str | None] | None = None,
        modality_overrides: list[str | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Predict several clauses while vectorizing their class features once."""

        sources = sources or [None] * len(texts)
        clause_type_overrides = clause_type_overrides or [None] * len(texts)
        modality_overrides = modality_overrides or [None] * len(texts)
        if not (
            len(texts)
            == len(sources)
            == len(clause_type_overrides)
            == len(modality_overrides)
        ):
            raise ValueError("texts, sources and overrides must have the same length")
        normalized_sources = [source or {} for source in sources]
        classifications = self.clause_classifier.predict_with_confidence(
            texts,
            normalized_sources,
        )
        return [
            self._assemble_prediction(
                text,
                source,
                model_clause_type,
                clause_confidence,
                clause_type_override,
                modality_override,
            )
            for (
                text,
                source,
                (model_clause_type, clause_confidence),
                clause_type_override,
                modality_override,
            ) in zip(
                texts,
                normalized_sources,
                classifications,
                clause_type_overrides,
                modality_overrides,
                strict=True,
            )
        ]


def fit_bundle(
    records: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    *,
    seed: int = 42,
    span_records: list[dict[str, Any]] | None = None,
) -> ModelBundle:
    if not records:
        raise ValueError("No training records were supplied")
    clause_classifier = ProfileAwareClauseClassifier(seed=seed).fit(records)
    effective_span_records = span_records if span_records is not None else records
    span_extractor = SpanExtractionModel(seed=seed).fit(effective_span_records)
    bundle_metadata = {
        "schema_version": "6.0",
        "release_version": "0.9.0",
        "span_refinement_version": "0.9.0",
        "architecture": (
            "profile_aware_tfidf_word_char_logistic_regression_plus_"
            "language_independent_canonical_fallback_plus_"
            "eight_hashed_bio_taggers_plus_hierarchical_structure_and_literal_validator"
        ),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "training_records": len(records),
        "span_training_records_supplied": len(effective_span_records),
        "document_profiles": clause_classifier.training_summary,
        "span_training": span_extractor.training_summary,
        **(metadata or {}),
    }
    return ModelBundle(
        clause_classifier=clause_classifier,
        span_extractor=span_extractor,
        metadata=bundle_metadata,
    )


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)


def load_bundle(path: str | Path) -> ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("File does not contain a SIEPRIC NLP model bundle")
    return bundle
