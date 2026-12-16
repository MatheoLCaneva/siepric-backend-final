"""Refinamiento lingüístico de spans literales (v0.8.0).

Se aplica después de la extracción determinística por cláusula y antes de la
fusión con los taggers aprendidos. Todas las transformaciones son literales:
recortan, mueven o descartan spans, nunca generan texto que no exista en la
cláusula. Las reglas implementan la convención de anotación documentada en
``data/annotations/LABELING_GUIDE.md`` (sección «Convenciones v0.8»):

1. Voz pasiva: el sintagma paciente es el ``subject`` gramatical y la ``action``
   incluye el auxiliar y los adverbios («is physically secured»).
2. El ``subject`` no comienza con conectores, preposiciones ni subordinantes y
   no contiene verbos finitos ni pronombres relativos colgantes.
3. La ``condition`` termina en «;» y antes de la operación del evaluador
   («If X, examine ...» → «If X»). «upon»/«ante» sólo abren condición al
   comienzo de una proposición.
4. La ``evidence_required`` es el artefacto examinado, sin la finalidad
   («... to verify that ...») ni texto de relleno («the following»).
5. El ``control_expected`` es el mecanismo, sin determinante inicial ni la
   finalidad introducida por «para»/«to»/«for the purpose».
"""

from __future__ import annotations

import re

from .schemas import Annotation, TextSpan

REFINEMENT_VERSION = "0.9.0"

_AUX_BEFORE_ACTION_RE = re.compile(
    r"\b(?P<aux>is|are|was|were|be|been|son|est[aá]n|ser[aá]n?|es)\s*:?\s+"
    r"(?:(?:not|never|only|immediately|physically|regularly|appropriately|periodically|"
    r"promptly|securely|formally|specifically|strictly|also|always|properly|"
    r"no|nunca|solamente|s[oó]lo|inmediatamente|f[ií]sicamente|peri[oó]dicamente|"
    r"debidamente|formalmente)\s+){0,4}$",
    re.IGNORECASE,
)

_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:además|asimismo|adicionalmente|por\s+otra\s+parte|por\s+lo\s+tanto|"
    r"en\s+consecuencia|sin\s+embargo|no\s+obstante|"
    r"however|moreover|furthermore|additionally|in\s+addition|also|likewise|"
    r"therefore|thus|consequently|similarly)\s*,\s*",
    re.IGNORECASE,
)

_LEADING_ADVERBIAL_RE = re.compile(
    r"^(?:en|durante|para|por|con|sin|ante|tras|desde|hasta|cuando|si|siempre\s+que|"
    r"salvo|excepto|a\s+fin\s+de|respecto\s+de|"
    r"for|in|on|at|during|within|after|before|upon|when|whenever|where|if|unless|"
    r"subsequent\s+to|prior\s+to|as\s+part\s+of|with|without|by)\b",
    re.IGNORECASE,
)

_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|will|would|must|shall|should|can|could|may|might|"
    r"does|do|did|has|have|had|"
    r"debe|deben|deber[aá]n?|podr[aá]n?|puede|pueden|ser[aá]n?|es|son|est[aá]n?|"
    r"tendr[aá]n?|haya|hay)\b",
    re.IGNORECASE,
)

_DANGLING_TAIL_RE = re.compile(
    r"\b(?:to|that|which|who|whose|que|quien|quienes|cuyo|cuya|se|of|de|del|"
    r"the|a|an|el|la|los|las|un|una|and|or|y|o)\s*$",
    re.IGNORECASE,
)

_FUNCTION_WORDS = {
    "the", "a", "an", "this", "that", "these", "those", "it", "they",
    "el", "la", "los", "las", "un", "una", "se", "no", "not", "lo", "le", "les",
}

_EVALUATOR_OPERATION_RE = re.compile(
    r",\s*(?=(?:examine|observe|interview|inspect|review|verify|confirm|identify|"
    r"compare|perform|select|obtain|trace|test|witness|"
    r"examinar|observar|entrevistar|inspeccionar|revisar|verificar|confirmar)\b)",
    re.IGNORECASE,
)

_LATE_CONDITION_MARKERS_RE = re.compile(r"^(?:upon|ante)\b", re.IGNORECASE)

_PURPOSE_CLAUSE_RE = re.compile(
    r"\s+(?:to\s+(?:verify|determine|confirm|ensure|identify|validate|establish)|"
    r"para\s+(?:verificar|determinar|confirmar|asegurar|identificar|validar))\b",
    re.IGNORECASE,
)

_EVIDENCE_FILLER = {
    "the following", "following", "as follows", "the record", "the records",
    "lo siguiente", "los siguientes", "las siguientes", "el registro",
}

_CONTROL_DETERMINER_RE = re.compile(
    r"^(?:the|a|an|un|una|el|la|los|las)\s+", re.IGNORECASE
)
_CONTROL_PURPOSE_RE = re.compile(
    r"\s+(?:para|to|in\s+order\s+to|with\s+the\s+purpose)\s+\S", re.IGNORECASE
)


def _strip(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in " \t\n,;:.-–—":
        start += 1
    while end > start and text[end - 1] in " \t\n,;:-–—":
        end -= 1
    # Close an unmatched parenthesis only by dropping a dangling one.
    span = text[start:end]
    if span.count(")") > span.count("(") and span.endswith(")"):
        end -= 1
    if span.count("(") > span.count(")") and span.endswith("("):
        end -= 1
    return start, end


def _make(text: str, start: int, end: int) -> TextSpan | None:
    start, end = _strip(text, start, end)
    if end <= start:
        return None
    return TextSpan(text[start:end], start, end)


def _dedupe(spans: list[TextSpan]) -> list[TextSpan]:
    seen: set[tuple[int, int]] = set()
    output: list[TextSpan] = []
    for span in sorted(spans, key=lambda item: (item.start, -item.end)):
        key = (span.start, span.end)
        if key in seen:
            continue
        seen.add(key)
        output.append(span)
    return output


def _overlaps(first: TextSpan, second: TextSpan) -> bool:
    return first.start < second.end and second.start < first.end


def _passive_convention(text: str, annotation: Annotation) -> None:
    """Promote the passive patient to subject and include the auxiliary."""

    new_actions: list[TextSpan] = []
    for action in annotation.action:
        prefix = text[max(0, action.start - 80) : action.start]
        match = _AUX_BEFORE_ACTION_RE.search(prefix)
        if not match:
            new_actions.append(action)
            continue
        aux_start = action.start - len(prefix) + match.start("aux")
        extended = TextSpan(text[aux_start : action.end], aux_start, action.end)
        new_actions.append(extended)
        if any(_overlaps(subject, extended) or subject.end <= aux_start and
               not text[subject.end:aux_start].strip(" ,") for subject in annotation.subject):
            continue
        # The noun phrase that ends right before the auxiliary is the
        # grammatical subject of the passive predicate.
        for obj in list(annotation.object):
            gap = text[obj.end : aux_start]
            if obj.end <= aux_start and not gap.strip(" ,"):
                annotation.object.remove(obj)
                annotation.subject.append(obj)
                break
    annotation.action = _dedupe(new_actions)


def _refine_subject(text: str, span: TextSpan) -> TextSpan | None:
    start, end = span.start, span.end
    value = text[start:end]
    connector = _LEADING_CONNECTOR_RE.match(value)
    if connector:
        start += connector.end()
        value = text[start:end]
    if _LEADING_ADVERBIAL_RE.match(value):
        comma = value.rfind(",")
        if comma < 0:
            return None
        start += comma + 1
        value = text[start:end]
    candidate = _make(text, start, end)
    if candidate is None:
        return None
    if _FINITE_VERB_RE.search(candidate.text):
        return None
    if _DANGLING_TAIL_RE.search(candidate.text):
        return None
    words = re.findall(r"[\wÁÉÍÓÚÜÑáéíóúüñ-]+", candidate.text.lower())
    if not words or all(word in _FUNCTION_WORDS for word in words):
        return None
    if _LEADING_ADVERBIAL_RE.match(candidate.text):
        return None
    return candidate


def _refine_condition(text: str, span: TextSpan) -> TextSpan | None:
    value = span.text
    if _LATE_CONDITION_MARKERS_RE.match(value):
        before = text[: span.start].rstrip()
        if before and before[-1] not in ",:;(" :
            return None
    end = span.end
    semicolon = value.find(";")
    if semicolon > 0:
        end = span.start + semicolon
    operation = _EVALUATOR_OPERATION_RE.search(text, span.start, end)
    if operation and operation.start() > span.start:
        end = operation.start()
    return _make(text, span.start, end)


def _refine_evidence(text: str, span: TextSpan, purpose_regions: list[tuple[int, int]]) -> TextSpan | None:
    for region_start, region_end in purpose_regions:
        if region_start <= span.start < region_end:
            return None
    end = span.end
    purpose = _PURPOSE_CLAUSE_RE.search(text, span.start, span.end)
    if purpose and purpose.start() > span.start:
        end = purpose.start()
    candidate = _make(text, span.start, end)
    while candidate is not None:
        trimmed = re.sub(r"(?:[\s,]+(?:and|or|y|o|u|e|as\s+well\s+as))+$", "", candidate.text, flags=re.IGNORECASE)
        if trimmed == candidate.text:
            break
        candidate = _make(text, candidate.start, candidate.start + len(trimmed))
    if candidate is None:
        return None
    if candidate.text.lower().strip(" .:") in _EVIDENCE_FILLER:
        return None
    # A single bare noun («systems», «documentation») is not an identifiable artifact.
    if len(candidate.text.split()) < 2:
        return None
    return candidate


def _purpose_regions(text: str) -> list[tuple[int, int]]:
    regions: list[tuple[int, int]] = []
    for match in _PURPOSE_CLAUSE_RE.finditer(text):
        sentence_end = len(text)
        for boundary in re.finditer(r"[.;](?:\s|$)", text[match.end() :]):
            sentence_end = match.end() + boundary.start()
            break
        regions.append((match.start(), sentence_end))
    return regions


def _refine_control(text: str, span: TextSpan) -> TextSpan | None:
    start, end = span.start, span.end
    determiner = _CONTROL_DETERMINER_RE.match(text[start:end])
    if determiner:
        start += determiner.end()
    purpose = _CONTROL_PURPOSE_RE.search(text, start, end)
    if purpose and purpose.start() > start:
        end = purpose.start()
    return _make(text, start, end)


def _keep_maximal(spans: list[TextSpan]) -> list[TextSpan]:
    ordered = _dedupe(spans)
    output: list[TextSpan] = []
    for span in ordered:
        if any(other.start <= span.start and span.end <= other.end and other is not span
               and (other.start, other.end) != (span.start, span.end) for other in ordered):
            continue
        output.append(span)
    return output


_ES_MODAL_RE = re.compile(
    r"\b(?:no\s+)?(?:se\s+)?(?:podr[aá]n?|deber[aá]n?|debe(?:n)?|puede(?:n)?|tendr[aá]n?\s+que)\s+"
    r"(?P<verb>[a-záéíóúñ]+(?:ar|er|ir)(?:se)?)\b",
    re.IGNORECASE,
)
_NON_VERB_INFINITIVE_LIKE = {
    "lugar", "similar", "particular", "regular", "titular", "auxiliar", "popular",
    "singular", "modular", "celular", "militar", "nuclear", "peculiar", "familiar",
    "exterior", "interior", "anterior", "posterior", "superior", "inferior", "mayor",
    "menor", "mejor", "peor", "valor", "nivel", "mujer", "ayer", "placer", "poder",
}
_ES_COORDINATED_INFINITIVE_RE = re.compile(
    r"(?:,\s*)?\b(?:y|e)\s+(?P<verb>[a-záéíóúñ]+(?:ar|er|ir)(?:se)?)\s+(?=\S)",
)


def _spanish_modal_actions(text: str, annotation: Annotation) -> None:
    """Recover the infinitive governed by a Spanish modal when no action covers it."""

    for match in _ES_MODAL_RE.finditer(text):
        verb_start, verb_end = match.span("verb")
        if match.group("verb").lower() in _NON_VERB_INFINITIVE_LIKE:
            continue
        if any(action.start <= verb_start < action.end + 1 for action in annotation.action):
            continue
        annotation.action.append(TextSpan(text[verb_start:verb_end], verb_start, verb_end))
        if any(obj.start >= verb_end and obj.start - verb_end < 40 for obj in annotation.object):
            continue
        sentence_end = len(text)
        boundary = re.search(r"\.(?:\s|$)", text[verb_end:])
        if boundary:
            sentence_end = verb_end + boundary.start()
        for condition in annotation.condition:
            if verb_end < condition.start < sentence_end:
                sentence_end = condition.start
        candidate = _make(text, verb_end, sentence_end)
        if candidate and len(candidate.text) > 2:
            annotation.object.append(candidate)


def _split_coordinated_infinitives(text: str, annotation: Annotation) -> None:
    """Split «Diseñar X y definir Y» into two actions with their own objects."""

    new_objects: list[TextSpan] = []
    for obj in annotation.object:
        match = _ES_COORDINATED_INFINITIVE_RE.search(text, obj.start, obj.end)
        if not match or match.group("verb").lower() in _NON_VERB_INFINITIVE_LIKE:
            new_objects.append(obj)
            continue
        verb_start, verb_end = match.span("verb")
        first = _make(text, obj.start, match.start())
        second = _make(text, verb_end, obj.end)
        if first is None or second is None:
            new_objects.append(obj)
            continue
        new_objects.extend([first, second])
        if not any(action.start == verb_start for action in annotation.action):
            annotation.action.append(TextSpan(text[verb_start:verb_end], verb_start, verb_end))
    annotation.object = _dedupe(new_objects)
    annotation.action = _dedupe(annotation.action)


_TRAILING_CONDITION_RE = re.compile(
    r"(?:(?<=[;,])\s*|\s+)(?P<condition>(?:such\s+that|provided\s+that|only\s+if|unless|whenever|"
    r"siempre\s+y\s+cuando|siempre\s+que|salvo\s+que|"
    r"(?<=[;,]\s)(?:where|when|if|cuando|si))\b[^;.]*)",
    re.IGNORECASE,
)


def _trailing_conditions(text: str, annotation: Annotation) -> None:
    """Add explicit mid-sentence conditions not captured by the clause rules."""

    for match in _TRAILING_CONDITION_RE.finditer(text):
        start, end = match.span("condition")
        if any(condition.start <= start < condition.end for condition in annotation.condition):
            continue
        comma = text.find(",", start, end)
        if comma > start:
            end = comma
        for frequency in annotation.frequency:
            if start < frequency.start < end:
                end = frequency.start
        candidate = _make(text, start, end)
        if candidate is None or len(candidate.text.split()) < 3:
            continue
        candidate_end = re.sub(r"\s+(?:and|y|or|o)$", "", candidate.text)
        candidate = TextSpan(candidate_end, candidate.start, candidate.start + len(candidate_end))
        annotation.condition.append(candidate)


_ES_ARTIFACT_HEAD = (
    r"programas?|plan(?:es)?|procedimientos?|pol[ií]ticas?|registros?|informes?|listas?|inventarios?|"
    r"an[aá]lisis|matri(?:z|ces)|documentaci[oó]n|n[oó]mina|propuestas?|comprobantes?|metodolog[ií]as?|"
    r"manuales?|actas?|contratos?|acuerdos?|certificados?|diagramas?|reportes?|bit[aá]coras?|evaluaci[oó]n(?:es)?\s+de\s+riesgos?"
)
_ES_ARTIFACT_RE = re.compile(
    rf"\b(?P<head>{_ES_ARTIFACT_HEAD})\b"
    r"(?P<tail>(?:\s+(?:org[aá]nica|formal(?:es)?|documentad[oa]s?|diferenciad[oa]s?|digitalizad[oa]s?|impres[oa]s?))?"
    r"(?:\s+(?:de|del)(?:\s+(?:la|las|los|el))?\s+(?!que\b|su\b|sus\b)[a-záéíóúüñ]{3,}"
    r"(?:\s+(?:y|e)\s+[a-záéíóúüñ]{3,}|\s+(?!que\b|para\b|con\b|en\b|de\b|del\b|a\b|al\b|sobre\b|efectuad|realizad)[a-záéíóúüñ]{3,})?)?)",
    re.IGNORECASE,
)
_EN_ARTIFACT_RE = re.compile(
    r"\b(?P<phrase>(?:(?:documented|formal|written|approved|up-to-date|current)\s+(?:and\s+(?:up-to-date|current|approved)\s+)?)"
    r"(?:[a-z-]+\s+){0,2}(?:process|procedures?|polic(?:y|ies)|plan|assessment|inventory|records?|logs?|reports?|diagrams?|list(?:ing)?))\b",
    re.IGNORECASE,
)


def _requirement_artifacts(text: str, annotation: Annotation) -> None:
    """Documentary artifacts named in a mandate are the evidence it requires."""

    candidates: list[TextSpan] = []
    for match in _ES_ARTIFACT_RE.finditer(text):
        candidate = _make(text, match.start(), match.end())
        if candidate and len(candidate.text.split()) >= 2:
            candidates.append(candidate)
    for match in _EN_ARTIFACT_RE.finditer(text):
        candidate = _make(text, match.start("phrase"), match.end("phrase"))
        if candidate and len(candidate.text.split()) >= 2:
            candidates.append(candidate)
    existing = list(annotation.evidence_required)
    for candidate in candidates:
        if any(_overlaps(candidate, span) for span in existing):
            continue
        existing.append(candidate)
    annotation.evidence_required = _dedupe(existing)


_ES_COPULA_RE = re.compile(
    r"\b(?P<verb>ser|estar|encontrarse|quedar|formar|tenerse|mantener|mantenerse)\s+"
    r"(?P<comp>parte|en\s+cuenta|[a-záéíóúñ]+(?:ad|id|ech|uest|ert|ism|ript)[oa]s?(?:\s+(?:y|e)\s+[a-záéíóúñ]+(?:ad|id)[oa]s?)?)\b",
    re.IGNORECASE,
)
_ES_COMMA_INFINITIVES_RE = re.compile(
    r"\b(?P<first>[a-záéíóúñ]+(?:ar|er|ir)),\s+(?P<second>[a-záéíóúñ]+(?:ar|er|ir))\s+(?:y|e)\s+(?P<third>[a-záéíóúñ]+(?:ar|er|ir))\b",
    re.IGNORECASE,
)


def _spanish_predicates(text: str, annotation: Annotation) -> None:
    """Copular predicates keep their complement; comma-coordinated infinitives are all actions."""

    actions = list(annotation.action)
    for match in _ES_COPULA_RE.finditer(text):
        verb_start = match.start("verb")
        for index, action in enumerate(actions):
            if action.start == verb_start and action.end <= match.end():
                actions[index] = TextSpan(text[verb_start:match.end()], verb_start, match.end())
                annotation.object = [obj for obj in annotation.object
                                     if not (obj.start >= action.end and obj.end <= match.end())]
    for match in _ES_COMMA_INFINITIVES_RE.finditer(text):
        verbs = [match.span("first"), match.span("second"), match.span("third")]
        if sum(any(a.start == s for a in actions) for s, _ in verbs) < 1:
            continue
        for start, end in verbs:
            if match.group(0)[start - match.start():end - match.start()].lower() in _NON_VERB_INFINITIVE_LIKE:
                break
        else:
            for start, end in verbs:
                if not any(a.start == start for a in actions):
                    actions.append(TextSpan(text[start:end], start, end))
                annotation.object = [obj for obj in annotation.object if not (obj.start == start and obj.end == end)]
    annotation.action = _dedupe(actions)


def refine_annotation(text: str, annotation: Annotation) -> Annotation:
    """Return a refined copy; the input annotation is not modified."""

    refined = Annotation.from_dict(annotation.to_dict())
    if refined.clause_type == "requirement":
        _passive_convention(text, refined)
        _spanish_modal_actions(text, refined)
        _split_coordinated_infinitives(text, refined)
        _spanish_predicates(text, refined)
        _trailing_conditions(text, refined)
        _requirement_artifacts(text, refined)
        refined.subject = _dedupe(
            [span for raw in refined.subject if (span := _refine_subject(text, raw))]
        )
        # A subject never contains the condition that precedes it.
        for condition in refined.condition:
            refined.subject = [
                span for span in refined.subject
                if not (span.start <= condition.start and condition.end <= span.end)
            ]
    refined.condition = _dedupe(
        [span for raw in refined.condition if (span := _refine_condition(text, raw))]
    )
    regions = _purpose_regions(text) if refined.clause_type == "testing_procedure" else []
    refined.evidence_required = _keep_maximal(
        [span for raw in refined.evidence_required
         if (span := _refine_evidence(text, raw, regions))]
    )
    refined.control_expected = _dedupe(
        [span for raw in refined.control_expected if (span := _refine_control(text, raw))]
    )
    refined.validate(text)
    return refined
