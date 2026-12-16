from __future__ import annotations

from collections import Counter
import re
import unicodedata

from .weak_labels import (
    _ACTIVE_ACTION_RE,
    _FREQUENCY_RE,
    _IMPERATIVE_ACTION_RE,
    _LEADING_GERUND_ACTION_RE,
    _LEADING_PARTICIPLE_ACTION_RE,
    _MODAL_RE,
    _PASSIVE_ACTION_RE,
)


_META_PREFIX_RE = re.compile(
    r"^(?P<meta>(?:__[a-z0-9_]+__\s+)+)(?P<text>.*)$",
    re.DOTALL,
)
_META_TOKEN_RE = re.compile(r"__(?P<name>[a-z]+)_(?P<value>[a-z0-9_]+)__")
_PROHIBITION_RE = re.compile(
    r"\b(?:must\s+(?:not|never)|shall\s+not|may\s+not|cannot|can\s+not|"
    r"no\s+(?:deber[aá]n?|debe(?:n)?|podr[aá]n?|puede(?:n)?))\b",
    re.IGNORECASE,
)
_PERMISSION_RE = re.compile(
    r"\b(?:may|can|allowed|permitted|podr[aá]n?|(?:se\s+)?puede(?:n)?|permitid[oa]s?)\b",
    re.IGNORECASE,
)
_GUIDANCE_RE = re.compile(
    r"\b(?:guidance|guideline|good practice|best practice|purpose|example|examples|"
    r"intended|helps? to|further information|explanation|recommend(?:ed|ation)?|should|"
    r"orientaci[oó]n|lineamiento|buena pr[aá]ctica|mejor pr[aá]ctica|prop[oó]sito|"
    r"ejemplos?|tiene por objeto|informaci[oó]n adicional|explicaci[oó]n|recomendad[oa]s?)\b",
    re.IGNORECASE,
)
_CONTEXT_RE = re.compile(
    r"(?:\b(?:table of contents|revision history|tabla de contenidos|historial de revisiones|"
    r"derechos reservados)\b|^\s*(?:contents|introduction|overview|glossary|definitions?|"
    r"bibliography|references|copyright|acknowledgements?|[ií]ndice|introducci[oó]n|"
    r"descripci[oó]n general|glosario|definiciones?|bibliograf[ií]a|referencias)\b)",
    re.IGNORECASE,
)
_STRONG_TESTING_RE = re.compile(
    r"\b(?:examine|interview|observe|inspect|obtain|determine|check|test|sample|"
    r"examinar|entrevistar|observar|inspeccionar|obtener|comprobar|probar|muestrear)\b",
    re.IGNORECASE,
)
_EVIDENCE_RE = re.compile(
    r"\b(?:evidence|records?|logs?|audit trails?|documentation|documents?|reports?|"
    r"minutes|approvals?|tickets?|screenshots?|test results?|evidencias?|registros?|"
    r"documentaci[oó]n|documentos?|informes?|actas|aprobaciones?|capturas|resultados? de pruebas?)\b",
    re.IGNORECASE,
)
_CONTROL_RE = re.compile(
    r"\b(?:controls?|firewalls?|segmentation|multi-factor authentication|mfa|2fa|"
    r"anti-malware|encryption|access controls?|risk assessments?|policies|procedures|"
    r"controles?|cortafuegos|segmentaci[oó]n|autenticaci[oó]n multifactor|cifrado|"
    r"control de accesos?|evaluaciones? de riesgos?|pol[ií]ticas|procedimientos?)\b",
    re.IGNORECASE,
)
_SUBJECT_RE = re.compile(
    r"\b(?:the (?:entity|organization|assessor|customer|user)|organizations?|entities|users?|"
    r"las entidades|la entidad|los sujetos obligados|el sujeto obligado|el directorio|"
    r"la gerencia|la alta gerencia|los responsables)\b",
    re.IGNORECASE,
)
_MULTIPLE_REFERENCES_RE = re.compile(
    r"(?:^|\s)(?:[A-Z]\s*)?\d+(?:[.-]\d+){1,5}[.:]?\s"
)

_SPANISH_WORDS = {
    "al",
    "como",
    "con",
    "de",
    "debe",
    "deben",
    "debera",
    "deberan",
    "del",
    "el",
    "en",
    "entidad",
    "entidades",
    "esta",
    "estas",
    "este",
    "estos",
    "la",
    "las",
    "los",
    "no",
    "o",
    "para",
    "por",
    "que",
    "se",
    "ser",
    "son",
    "su",
    "sus",
    "un",
    "una",
    "y",
}
_ENGLISH_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "entities",
    "entity",
    "for",
    "in",
    "is",
    "may",
    "must",
    "not",
    "of",
    "on",
    "organization",
    "organizations",
    "shall",
    "that",
    "the",
    "these",
    "this",
    "those",
    "to",
    "users",
    "with",
}


def detect_language(text: str) -> str:
    """Return ``es``, ``en`` or ``unknown`` using transparent local cues."""

    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    words = re.findall(r"[a-z]+", ascii_text)
    spanish_score = sum(word in _SPANISH_WORDS for word in words)
    english_score = sum(word in _ENGLISH_WORDS for word in words)
    has_spanish_character = bool(re.search(r"[áéíóúüñ¿¡]", text.lower()))
    if (
        (spanish_score >= 2 or (has_spanish_character and spanish_score >= 1))
        and spanish_score >= english_score * 1.25
    ):
        return "es"
    if english_score >= 2 and english_score >= spanish_score * 1.25:
        return "en"
    return "unknown"


def language_distribution(texts: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(detect_language(text) for text in texts).items()))


def _split_composed(value: str) -> tuple[dict[str, str], str]:
    match = _META_PREFIX_RE.match(value)
    if match is None:
        return {}, value
    metadata = {
        token.group("name"): token.group("value")
        for token in _META_TOKEN_RE.finditer(match.group("meta"))
    }
    return metadata, match.group("text")


def regulatory_signal_tokens(value: str) -> list[str]:
    """Create canonical bilingual features without using a training label."""

    metadata, text = _split_composed(value)
    role = metadata.get("role", "none")
    role_group = {
        "requirement": "requirement",
        "control_definition": "requirement",
        "control_objective": "requirement",
        "control_statement": "requirement",
        "annex_c_requirement": "requirement",
        "testing_procedure": "testing",
        "guidance": "guidance",
        "customized_objective": "guidance",
        "context": "context",
    }.get(role, "none")
    reference = metadata.get("reference", "no")
    column = metadata.get("column", "unknown")
    signals = [
        f"meta_role={role_group}",
        f"meta_column={column}",
        f"meta_reference={reference}",
        f"meta_refdepth={metadata.get('refdepth', '0')}",
        f"meta_inherited={metadata.get('inherited', 'no')}",
        f"meta_assembled={metadata.get('assembled', 'no')}",
        f"meta_pageband={metadata.get('pageband', 'middle')}",
        f"meta_role_reference={role_group}:{reference}",
        f"meta_column_reference={column}:{reference}",
    ]

    has_modal = bool(_MODAL_RE.search(text))
    has_imperative = bool(
        _IMPERATIVE_ACTION_RE.search(text)
        or _LEADING_GERUND_ACTION_RE.search(text)
        or _LEADING_PARTICIPLE_ACTION_RE.search(text)
    )
    has_passive = bool(_PASSIVE_ACTION_RE.search(text))
    has_active = bool(_ACTIVE_ACTION_RE.search(text))
    has_action = has_imperative or has_passive or has_active
    has_testing = bool(_STRONG_TESTING_RE.search(text))
    has_subject = bool(_SUBJECT_RE.search(text))
    binary_signals = {
        "lex_modal": has_modal,
        "lex_prohibition": bool(_PROHIBITION_RE.search(text)),
        "lex_permission": bool(_PERMISSION_RE.search(text)),
        "lex_imperative": has_imperative,
        "lex_passive": has_passive,
        "lex_active": has_active,
        "lex_action": has_action,
        "lex_normative_predicate": has_modal or has_action,
        "lex_testing": has_testing,
        "lex_guidance": bool(_GUIDANCE_RE.search(text)),
        "lex_context": bool(_CONTEXT_RE.search(text)),
        "lex_frequency": bool(_FREQUENCY_RE.search(text)),
        "lex_evidence": bool(_EVIDENCE_RE.search(text)),
        "lex_control": bool(_CONTROL_RE.search(text)),
        "lex_subject": has_subject,
        "shape_short": len(text.split()) <= 8,
        "shape_long": len(text.split()) >= 80,
        "shape_all_caps": bool(text.strip()) and text.strip() == text.strip().upper(),
        "shape_many_references": len(_MULTIPLE_REFERENCES_RE.findall(text)) >= 2,
        "shape_ends_colon": text.rstrip().endswith(":"),
    }
    signals.extend(name for name, present in binary_signals.items() if present)

    if has_testing and has_action:
        signals.append("interaction_testing_action")
    if has_modal and has_action:
        signals.append("interaction_modal_action")
    if has_modal and has_subject:
        signals.append("interaction_modal_subject")
    if has_modal and reference == "no":
        signals.append("interaction_modal_no_reference")
    if has_modal and column == "left":
        signals.append("interaction_modal_left")
    if (has_modal or has_action) and reference == "no":
        signals.append("interaction_predicate_no_reference")
    if (has_modal or has_action) and column == "left":
        signals.append("interaction_predicate_left")
    if role_group == "requirement" and (has_modal or has_action):
        signals.append("interaction_requirement_role_predicate")
    if role_group == "requirement" and has_imperative:
        signals.append("interaction_requirement_role_imperative")
    if role_group == "guidance" and _GUIDANCE_RE.search(text):
        signals.append("interaction_guidance_role_lexeme")
    if reference == "yes" and len(text.split()) <= 12 and not (
        has_modal or has_action or has_testing
    ):
        signals.append("interaction_reference_heading")
    return signals
