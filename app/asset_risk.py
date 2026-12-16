from __future__ import annotations

import csv
import io
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5_000
RISK_METHOD = "contexto-activo-ecdo"
CONTEXT_METHOD = RISK_METHOD

# Pesos del modelo de priorización correspondientes al activo.
W_EXPOSICION = Decimal("0.20")
W_CRITICIDAD = Decimal("0.20")
W_SENSIBILIDAD = Decimal("0.15")
W_IMPACTO = Decimal("0.10")
PESO_ACTIVO = W_EXPOSICION + W_CRITICIDAD + W_SENSIBILIDAD + W_IMPACTO  # 0,65

CSV_HEADERS = (
    "codigo_activo",
    "nombre",
    "tipo_activo",
    "area_responsable",
    "ambiente",
    "nivel_exposicion",
    "criticidad_negocio",
    "sensibilidad_datos",
    "confidencialidad",
    "integridad",
    "disponibilidad",
    "cobertura_controles",
    "controles_implementados",
    "descripcion",
)

HEADER_ALIASES = {
    "asset_code": "codigo_activo",
    "name": "nombre",
    "asset_type": "tipo_activo",
    "owner_area": "area_responsable",
    "environment": "ambiente",
    "exposure_level": "nivel_exposicion",
    "business_criticality": "criticidad_negocio",
    "data_sensitivity": "sensibilidad_datos",
    "confidentiality": "confidencialidad",
    "integrity": "integridad",
    "availability": "disponibilidad",
    "control_coverage": "cobertura_controles",
    "implemented_controls": "controles_implementados",
    "description": "descripcion",
}

CSV_TEMPLATE = (",".join(CSV_HEADERS) + "\n").encode("utf-8")


class AssetCsvError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _score_level(score: Decimal) -> str:
    """
    Bandas calibradas sobre la distribución observada del inventario.

    En una entidad financiera casi todo activo es crítico y de alta
    disponibilidad, así que los valores se concentran arriba: sobre un
    inventario real de ~1500 activos la mediana fue 75 y el cuartil inferior
    67. Cortar en 25/50/75 dejaría el 93 % en las dos bandas superiores y la
    tabla no serviría para ordenar el trabajo.

    Los cortes siguen los cuartiles observados (p25 67 · p50 75 · p75 82).

    Aun así, el contexto por sí solo no dice qué atender: un activo de contexto
    alto sin brechas abiertas no requiere acción. La discriminación real surge
    al combinarlo con la severidad normativa y la insuficiencia de evidencia.
    """
    if score < Decimal("67"):
        return "low"
    if score < Decimal("75"):
        return "medium"
    if score < Decimal("82"):
        return "high"
    return "critical"


def calculate_asset_context(
    *,
    exposure_level: int,
    business_criticality: int,
    data_sensitivity: int,
    confidentiality: int,
    integrity: int,
    availability: int,
    control_coverage: Decimal | float | int,
) -> dict[str, Any]:
    """
    Contexto del activo: la porción [E, C, D, O] del vector de priorización.

    NO es una medida de riesgo ni un dictamen de cumplimiento. Es el aporte que
    el activo hace a la prioridad de una brecha; las dos dimensiones restantes
    del modelo -severidad normativa del requisito e insuficiencia de evidencia-
    se evalúan sobre el requisito, no acá.

    Pesos según el modelo de priorización:
        E exposición 0,20 · C criticidad 0,20 · D sensibilidad 0,15 · O impacto 0,10
    Suman 0,65; se renormalizan a 1 para expresar el contexto en escala 0-100.

    O (impacto sobre el proceso de negocio) se deriva como promedio de
    confidencialidad, integridad y disponibilidad.

    La cobertura de controles NO interviene: es autodeclarada y no verificable.
    Lo que atenúa una brecha es la evidencia aceptada, no un porcentaje escrito
    en una planilla. Se conserva como dato informativo del inventario.
    """
    ratings = (
        exposure_level,
        business_criticality,
        data_sensitivity,
        confidentiality,
        integrity,
        availability,
    )
    if any(value < 1 or value > 5 for value in ratings):
        raise ValueError("Las escalas de contexto deben estar entre 1 y 5")

    coverage = Decimal(str(control_coverage))
    if coverage < 0 or coverage > 100:
        raise ValueError("La cobertura de controles debe estar entre 0 y 100")

    # Cada escala 1-5 se lleva a 0-1 antes de ponderar.
    def norm(value: int) -> Decimal:
        return Decimal(value) / Decimal("5")

    impacto = (
        norm(confidentiality) + norm(integrity) + norm(availability)
    ) / Decimal("3")

    ponderado = (
        norm(exposure_level) * W_EXPOSICION
        + norm(business_criticality) * W_CRITICIDAD
        + norm(data_sensitivity) * W_SENSIBILIDAD
        + impacto * W_IMPACTO
    )
    contexto = (ponderado / PESO_ACTIVO * Decimal("100")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )

    return {
        "context_score": float(contexto),
        "context_level": _score_level(contexto),
        "business_impact": float(
            (impacto * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        ),
    }


# Alias para compatibilidad con código/tests anteriores.
calculate_asset_risk = calculate_asset_context


def _clean_header(value: str) -> str:
    normalized = value.strip().lower().replace(" ", "_")
    return HEADER_ALIASES.get(normalized, normalized)


def _required_text(
    row: dict[str, str], field: str, row_number: int, *, maximum: int
) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"fila {row_number}: {field} es obligatorio")
    if len(value) > maximum:
        raise ValueError(f"fila {row_number}: {field} supera los {maximum} caracteres")
    return value


def _rating(row: dict[str, str], field: str, row_number: int) -> int:
    raw = (row.get(field) or "").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"fila {row_number}: {field} debe ser un entero entre 1 y 5"
        ) from exc
    if value < 1 or value > 5:
        raise ValueError(f"fila {row_number}: {field} debe estar entre 1 y 5")
    return value


def _coverage(row: dict[str, str], row_number: int) -> Decimal:
    raw = (row.get("cobertura_controles") or "").strip().replace(",", ".")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(
            f"fila {row_number}: cobertura_controles debe ser un número entre 0 y 100"
        ) from exc
    if value < 0 or value > 100:
        raise ValueError(
            f"fila {row_number}: cobertura_controles debe estar entre 0 y 100"
        )
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def parse_asset_csv(content: bytes) -> list[dict[str, Any]]:
    if not content:
        raise AssetCsvError(["El CSV está vacío"])
    if len(content) > MAX_CSV_BYTES:
        raise AssetCsvError(["El CSV supera el máximo de 5 MB"])
    try:
        source = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AssetCsvError(["El CSV debe estar codificado en UTF-8"]) from exc

    sample = source[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;")
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(io.StringIO(source), dialect=dialect)
    if reader.fieldnames is None:
        raise AssetCsvError(["El CSV no contiene encabezados"])

    normalized_headers = [_clean_header(value or "") for value in reader.fieldnames]
    missing = [header for header in CSV_HEADERS if header not in normalized_headers]
    if missing:
        raise AssetCsvError(["Faltan columnas obligatorias: " + ", ".join(missing)])
    reader.fieldnames = normalized_headers

    parsed: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_codes: set[str] = set()
    for row_number, row in enumerate(reader, start=2):
        if row_number > MAX_CSV_ROWS + 1:
            errors.append(f"El CSV supera el máximo de {MAX_CSV_ROWS} activos")
            break
        if not any((value or "").strip() for value in row.values()):
            continue
        try:
            asset_code = _required_text(
                row, "codigo_activo", row_number, maximum=80
            ).upper()
            normalized_code = asset_code.casefold()
            if normalized_code in seen_codes:
                raise ValueError(
                    f"fila {row_number}: codigo_activo duplicado dentro del CSV"
                )
            seen_codes.add(normalized_code)

            ratings = {
                "exposure_level": _rating(row, "nivel_exposicion", row_number),
                "business_criticality": _rating(row, "criticidad_negocio", row_number),
                "data_sensitivity": _rating(row, "sensibilidad_datos", row_number),
                "confidentiality": _rating(row, "confidencialidad", row_number),
                "integrity": _rating(row, "integridad", row_number),
                "availability": _rating(row, "disponibilidad", row_number),
            }
            coverage = _coverage(row, row_number)
            risk = calculate_asset_context(
                **ratings,
                control_coverage=coverage,
            )
            parsed.append(
                {
                    "asset_code": asset_code,
                    "name": _required_text(row, "nombre", row_number, maximum=180),
                    "asset_type": _required_text(
                        row, "tipo_activo", row_number, maximum=100
                    ),
                    "owner_area": _required_text(
                        row, "area_responsable", row_number, maximum=120
                    ),
                    "environment": _required_text(
                        row, "ambiente", row_number, maximum=80
                    ),
                    "description": (row.get("descripcion") or "").strip()[:2000],
                    **ratings,
                    "control_coverage": float(coverage),
                    "implemented_controls": (
                        row.get("controles_implementados") or ""
                    ).strip()[:4000],
                    **risk,
                }
            )
        except ValueError as exc:
            errors.append(str(exc))
            if len(errors) >= 50:
                errors.append("Se detuvo la validación después de 50 errores")
                break

    if errors:
        raise AssetCsvError(errors)
    if not parsed:
        raise AssetCsvError(["El CSV no contiene filas de activos"])
    return parsed
