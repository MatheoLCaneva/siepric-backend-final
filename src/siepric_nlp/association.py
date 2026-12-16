"""Structural association of contextual clauses with normative requirements.

The statistical model decides what a clause is.  This module decides where the
clause belongs in the reconstructed document.  Keeping both responsibilities
separate makes association decisions auditable and allows the topology rules to
evolve without retraining the NLP model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Any, Iterable, Literal

from .profiles import column_band, is_primary_reference, is_testing_reference


AssociationDestination = Literal["requirement", "document_general"]


@dataclass(frozen=True)
class ReferenceAnchor:
    """A positioned, explicit link to one normative identity."""

    scope: str
    reference: str
    page: int
    y_center: float
    page_height: float
    lane: str
    kind: str

    @property
    def reference_key(self) -> str:
        return f"{self.scope}::{self.reference}"


@dataclass(frozen=True)
class AssociationDecision:
    """One explainable destination for a contextual clause."""

    destination: AssociationDestination
    scope: str
    reference: str | None
    method: str
    confidence: float
    inferred: bool
    signals: tuple[str, ...]
    general_reason: str | None = None

    @property
    def reference_key(self) -> str | None:
        if self.reference is None:
            return None
        return f"{self.scope}::{self.reference}"

    def to_payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "referencia_asociada": self.reference,
            "ambito_asociado": self.scope if self.reference is not None else None,
            "metodo_asociacion": self.method,
            "confianza_asociacion": round(self.confidence, 4),
            "asociacion_inferida": self.inferred,
            "senales_asociacion": list(self.signals),
        }
        if self.general_reason is not None:
            result["motivo_contenido_documental_general"] = self.general_reason
        return result


def _scope(segment: Any) -> str:
    return str(segment.metadata.get("identity_scope") or "document")


def _canonical_reference(segment: Any, profile: str) -> str | None:
    """Resolve a testing/continuation reference to its normative parent."""

    lane = column_band(
        profile,
        float(segment.source.bbox[0]) / max(1.0, float(segment.source.page_width)),
    )
    citation_shaped_reference = bool(
        profile in {"pci_dss", "pci_pin"}
        and lane != "left"
        and is_primary_reference(profile, segment.reference)
        and not is_testing_reference(segment.reference)
        and not segment.metadata.get("continued_reference")
    )
    candidates = (segment.base_reference, segment.reference)
    for value in candidates:
        if citation_shaped_reference and value == segment.reference:
            continue
        if value and is_primary_reference(profile, value):
            return str(value)
    if profile == "swift_cscf":
        # SWIFT control headings are also accepted by is_primary_reference,
        # but retaining this fallback makes section-derived anchors explicit.
        for value in candidates:
            if value and re.fullmatch(r"\d+\.\d+(?:\.\d+)?A?", str(value), re.I):
                return str(value).upper()
    return None


def detect_document_general_pages(
    blocks: Iterable[Any],
    profile: str,
) -> set[int]:
    """Identify pages that are structurally outside a requirement record.

    PCI DSS places an overview page between each top-level Requirement.  A
    cross-reference or explanatory note on that page is document-level content,
    even when requirement pages exist immediately before and after it.
    """

    if profile != "pci_dss":
        return set()
    output: set[int] = set()
    for block in blocks:
        compact = re.sub(r"\s+", " ", str(block.text)).strip()
        if re.match(r"^Requirement\s+\d+\s*:\s*\S", compact, re.I):
            output.add(int(block.page))
    return output


def build_reference_anchors(
    segments: Iterable[Any],
    profile: str,
) -> list[ReferenceAnchor]:
    """Build a de-duplicated index of positioned normative anchors."""

    output: list[ReferenceAnchor] = []
    seen: set[tuple[str, str, int, float, str, str]] = set()
    for segment in segments:
        reference = _canonical_reference(segment, profile)
        if reference is None:
            continue
        lane = column_band(
            profile,
            float(segment.source.bbox[0]) / max(1.0, float(segment.source.page_width)),
        )
        if (
            profile in {"pci_dss", "pci_pin"}
            and is_primary_reference(profile, segment.reference)
            and not is_testing_reference(segment.reference)
            and lane != "left"
        ):
            # Numeric standards and appendix citations in guidance must never
            # become requirement anchors merely because their shape matches.
            continue
        if is_testing_reference(segment.reference):
            kind = "procedimiento_verificacion"
        elif segment.metadata.get("continued_reference"):
            kind = "continuacion_referenciada"
        elif is_primary_reference(profile, segment.reference):
            kind = "requisito_explicito"
        else:
            kind = "referencia_de_seccion"
        page_height = max(1.0, float(segment.source.page_height))
        y_center = (
            float(segment.source.bbox[1]) + float(segment.source.bbox[3])
        ) / 2.0
        anchor = ReferenceAnchor(
            scope=_scope(segment),
            reference=reference,
            page=int(segment.source.page),
            y_center=y_center,
            page_height=page_height,
            lane=lane,
            kind=kind,
        )
        identity = (
            anchor.scope,
            anchor.reference,
            anchor.page,
            round(anchor.y_center, 2),
            anchor.lane,
            anchor.kind,
        )
        if identity not in seen:
            output.append(anchor)
            seen.add(identity)
    return sorted(
        output,
        key=lambda value: (value.scope, value.page, value.y_center, value.reference),
    )


class StructuralAssociationEngine:
    """Associate context by explicit identity, topology and page continuity."""

    _GENERAL_SCOPES = {
        "pci_pin": {
            "front_matter",
            "normative_annex_a_introduction",
            "normative_annex_b_introduction",
            "appendix_a_applicability",
        },
        "swift_cscf": {"front_matter", "supporting_material", "appendix"},
    }

    def __init__(
        self,
        segments: Iterable[Any],
        profile: str,
        *,
        general_pages: set[int] | None = None,
    ) -> None:
        self.profile = profile
        self.general_pages = set(general_pages or set())
        self.anchors = build_reference_anchors(segments, profile)
        self._context_run_cache: dict[str, AssociationDecision] = {}
        self.anchors_by_scope: dict[str, list[ReferenceAnchor]] = defaultdict(list)
        for anchor in self.anchors:
            self.anchors_by_scope[anchor.scope].append(anchor)

    def associate(self, segment: Any) -> AssociationDecision:
        scope = _scope(segment)
        context_run = str(segment.metadata.get("context_heading_token") or "")
        general_reason = self._general_reason(segment, scope)
        if general_reason is not None:
            return AssociationDecision(
                destination="document_general",
                scope=scope,
                reference=None,
                method="clasificacion_estructural_documental",
                confidence=0.995,
                inferred=False,
                signals=("ambito_o_pagina_documental_general",),
                general_reason=general_reason,
            )

        explicit = _canonical_reference(segment, self.profile)
        if explicit is not None:
            if segment.metadata.get("continued_reference"):
                method = "continuidad_referenciada"
                confidence = 0.995
                signals = ("referencia_de_continuacion", "mismo_ambito_normativo")
            elif segment.reference_inherited:
                method = "referencia_heredada_en_estructura"
                confidence = 0.985
                signals = ("referencia_heredada", "mismo_ambito_normativo")
            elif is_primary_reference(self.profile, segment.reference):
                method = "referencia_explicita"
                confidence = 1.0
                signals = ("referencia_normativa_explicita",)
            else:
                method = "referencia_de_seccion"
                confidence = 0.99
                signals = ("encabezado_normativo_activo", "mismo_ambito_normativo")
            decision = AssociationDecision(
                destination="requirement",
                scope=scope,
                reference=explicit,
                method=method,
                confidence=confidence,
                inferred=method not in {"referencia_explicita", "continuidad_referenciada"},
                signals=signals,
            )
            if context_run:
                self._context_run_cache[context_run] = decision
            return decision

        if context_run and context_run in self._context_run_cache:
            previous = self._context_run_cache[context_run]
            return AssociationDecision(
                destination=previous.destination,
                scope=previous.scope,
                reference=previous.reference,
                method="continuidad_de_seccion_contextual",
                confidence=min(previous.confidence, 0.97),
                inferred=True,
                signals=tuple(
                    dict.fromkeys(
                        [
                            *previous.signals,
                            "mismo_encabezado_contextual_activo",
                            "sin_nuevo_encabezado_contextual",
                        ]
                    )
                ),
                general_reason=previous.general_reason,
            )

        same_page = [
            anchor
            for anchor in self.anchors_by_scope.get(scope, [])
            if anchor.page == int(segment.source.page)
        ]
        if same_page:
            decision = self._same_page_decision(segment, scope, same_page)
            if context_run:
                self._context_run_cache[context_run] = decision
            return decision

        continuity = self._cross_page_decision(segment, scope)
        if continuity is not None:
            if context_run:
                self._context_run_cache[context_run] = continuity
            return continuity

        return AssociationDecision(
            destination="document_general",
            scope=scope,
            reference=None,
            method="clasificacion_estructural_documental",
            confidence=0.90,
            inferred=True,
            signals=("sin_ancla_normativa_en_el_ambito",),
            general_reason="contenido_transversal_sin_identidad_normativa_candidata",
        )

    def _general_reason(self, segment: Any, scope: str) -> str | None:
        if scope in self._GENERAL_SCOPES.get(self.profile, set()):
            return {
                "front_matter": "contenido_preliminar_del_documento",
                "supporting_material": "material_de_soporte_transversal",
                "appendix": "contenido_general_de_apendice",
                "appendix_a_applicability": "matriz_general_de_aplicabilidad",
                "normative_annex_a_introduction": "introduccion_general_del_anexo_normativo_a",
                "normative_annex_b_introduction": "introduccion_general_del_anexo_normativo_b",
            }.get(scope, "contenido_documental_transversal")
        if (
            self.profile == "pci_dss"
            and int(segment.source.page) in self.general_pages
        ):
            return "pagina_introductoria_o_resumen_de_requisito_principal"
        return None

    def _same_page_decision(
        self,
        segment: Any,
        scope: str,
        anchors: list[ReferenceAnchor],
    ) -> AssociationDecision:
        context_y = (
            float(segment.source.bbox[1]) + float(segment.source.bbox[3])
        ) / 2.0
        page_height = max(1.0, float(segment.source.page_height))
        context_lane = column_band(
            self.profile,
            float(segment.source.bbox[0]) / max(1.0, float(segment.source.page_width)),
        )
        grouped: dict[str, list[ReferenceAnchor]] = defaultdict(list)
        for anchor in anchors:
            grouped[anchor.reference].append(anchor)

        ranked: list[tuple[float, float, str, list[ReferenceAnchor]]] = []
        for reference, values in grouped.items():
            distance = min(abs(value.y_center - context_y) / page_height for value in values)
            has_primary = any(value.kind == "requisito_explicito" for value in values)
            same_lane = any(value.lane == context_lane for value in values)
            cross_column_row = context_lane == "right" and any(
                value.lane in {"left", "middle"} for value in values
            )
            score = 0.79 + 0.15 * (1.0 - min(distance / 0.55, 1.0))
            score += 0.025 if has_primary else 0.0
            score += 0.02 if same_lane else 0.0
            score += 0.015 if cross_column_row else 0.0
            ranked.append((min(score, 0.99), distance, reference, values))

        ranked.sort(key=lambda value: (-value[0], value[1], value[2]))
        score, distance, reference, values = ranked[0]
        signals = [
            "misma_pagina",
            "mismo_ambito_normativo",
            "alineacion_vertical_multicolumna",
            "sin_requisito_intermedio_mas_cercano",
        ]
        if any(value.kind == "procedimiento_verificacion" for value in values):
            signals.append("ancla_de_procedimiento_con_referencia")
        if any(value.kind == "requisito_explicito" for value in values):
            signals.append("ancla_de_requisito_explicito")
        if len(ranked) > 1 and ranked[1][0] - score > -0.015:
            score = min(score, 0.88)
            signals.append("candidatos_proximos_resueltos_por_orden_documental")
        signals.append(f"distancia_vertical_normalizada:{distance:.4f}")
        return AssociationDecision(
            destination="requirement",
            scope=scope,
            reference=reference,
            method="alineacion_estructural_misma_pagina",
            confidence=score,
            inferred=True,
            signals=tuple(signals),
        )

    def _cross_page_decision(
        self,
        segment: Any,
        scope: str,
    ) -> AssociationDecision | None:
        page = int(segment.source.page)
        max_gap = 3 if self.profile == "pci_dss" else 1
        candidates = [
            anchor
            for anchor in self.anchors_by_scope.get(scope, [])
            if 0 < abs(anchor.page - page) <= max_gap
            and anchor.page not in self.general_pages
        ]
        if not candidates:
            return None

        previous = [anchor for anchor in candidates if anchor.page < page]
        following = [anchor for anchor in candidates if anchor.page > page]
        previous_anchor = max(
            previous,
            key=lambda value: (value.page, value.y_center),
            default=None,
        )
        following_anchor = min(
            following,
            key=lambda value: (value.page, value.y_center),
            default=None,
        )
        same_boundary = bool(
            previous_anchor
            and following_anchor
            and previous_anchor.reference == following_anchor.reference
        )
        if same_boundary:
            selected = previous_anchor
            assert selected is not None
            method = "continuidad_estructural_entre_paginas"
            confidence = 0.96
            signals = [
                "misma_referencia_antes_y_despues",
                "mismo_ambito_normativo",
                "sin_nuevo_requisito_intermedio",
            ]
        elif previous_anchor is not None:
            selected = previous_anchor
            gap = page - selected.page
            method = "continuidad_estructural_desde_pagina_anterior"
            confidence = {1: 0.92, 2: 0.86, 3: 0.80}[gap]
            signals = [
                "ultimo_requisito_activo",
                "mismo_ambito_normativo",
                "sin_nuevo_requisito_intermedio",
            ]
        elif following_anchor is not None:
            selected = following_anchor
            gap = selected.page - page
            method = "continuidad_estructural_hacia_pagina_siguiente"
            confidence = {1: 0.88, 2: 0.82, 3: 0.76}[gap]
            signals = [
                "primer_requisito_siguiente",
                "mismo_ambito_normativo",
                "sin_requisito_previo_en_ventana",
            ]
        else:
            return None

        signals.append(f"salto_paginas:{abs(selected.page - page)}")
        return AssociationDecision(
            destination="requirement",
            scope=scope,
            reference=selected.reference,
            method=method,
            confidence=confidence,
            inferred=True,
            signals=tuple(signals),
        )
