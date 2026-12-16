"""Modelo NLP y PDF regulatorio sintéticos para las pruebas.

El artefacto productivo (``siepric_nlp.joblib``) vive en S3 y no se versiona.
Las pruebas entrenan en segundos un bundle pequeño con el mismo contrato
(``fit_bundle``) a partir de cláusulas etiquetadas por las reglas débiles del
propio paquete, y generan un PDF con requisitos numerados para recorrer el
pipeline completo de extracción.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fitz

from siepric_nlp.model import ModelBundle, fit_bundle, save_bundle
from siepric_nlp.weak_labels import extract_annotation_by_clause

REQUIREMENTS = (
    "La entidad debe implementar autenticación multifactor para todo acceso remoto a la red interna.",
    "La entidad debe documentar y aprobar anualmente la política de seguridad de la información.",
    "El responsable de seguridad debe revisar trimestralmente los registros de auditoría de los servidores críticos.",
    "La entidad deberá cifrar los datos sensibles almacenados mediante algoritmos robustos.",
    "Se debe mantener un inventario actualizado de los activos de información.",
    "La entidad debe restringir el acceso a los datos de tarjetahabientes según la necesidad de conocer.",
    "Los administradores deben cambiar las contraseñas por defecto antes de instalar un sistema en producción.",
    "La entidad debe realizar análisis de vulnerabilidades internos al menos una vez por trimestre.",
    "The entity must implement multi-factor authentication for all remote network access.",
    "Personnel must review audit logs for all critical system components at least daily.",
    "The organization shall maintain an inventory of system components that are in scope.",
    "All media with cardholder data is physically secured.",
    "The entity must encrypt cardholder data transmitted over open public networks.",
    "Security policies must be reviewed at least once every twelve months and updated as needed.",
)

TESTING = (
    "Examine documentation and interview personnel to verify that multi-factor authentication is implemented.",
    "Examinar la documentación y entrevistar al personal para verificar que la política fue aprobada.",
    "Observe system configurations to verify that default passwords are changed.",
    "Inspeccionar los registros de auditoría para verificar que se revisan trimestralmente.",
    "Review the inventory of system components to verify it is current.",
    "Verificar mediante muestreo que los datos sensibles se encuentran cifrados.",
)

GUIDANCE = (
    "Multi-factor authentication reduces the likelihood that an attacker can gain access with stolen credentials.",
    "Una política documentada facilita que el personal comprenda sus responsabilidades.",
    "Good practice includes reviewing logs with automated tools to identify anomalies.",
    "Es recomendable que el inventario incluya el responsable de cada activo.",
    "Purpose: keeping software current helps protect against known vulnerabilities.",
    "Las buenas prácticas sugieren segregar los ambientes de desarrollo y producción.",
)

CONTEXT = (
    "Capítulo 1. Disposiciones generales",
    "Índice de contenidos",
    "Table of Contents",
    "Esta sección describe el alcance del documento y los términos utilizados.",
    "Introduction and overview of the standard",
    "Glosario de términos",
)


def training_records() -> list[dict]:
    records: list[dict] = []
    groups = (
        ("requirement", REQUIREMENTS),
        ("testing_procedure", TESTING),
        ("guidance", GUIDANCE),
        ("context", CONTEXT),
    )
    for clause_type, texts in groups:
        for index, text in enumerate(texts):
            annotation = extract_annotation_by_clause(text, clause_type)
            records.append(
                {
                    "id": f"{clause_type}-{index}",
                    "text": text,
                    "source": {"document_profile": "generic", "filename": "fixture.pdf"},
                    "annotation": annotation.to_dict(),
                    "review": {"status": "reviewed"},
                }
            )
    return records


@lru_cache(maxsize=1)
def fixture_bundle() -> ModelBundle:
    return fit_bundle(training_records(), {"dataset": "fixture-tests"})


def write_fixture_model(path: Path) -> Path:
    save_bundle(fixture_bundle(), path)
    return path


GENERIC_PAGES = (
    (
        "Norma de seguridad de la información",
        "1. Disposiciones generales",
        "Esta sección describe el alcance del documento y los términos utilizados.",
        "1.1 Gestión de accesos",
        "1.1.1 La entidad debe implementar autenticación multifactor para todo acceso remoto a la red interna.",
        "1.1.2 Los administradores deben cambiar las contraseñas por defecto antes de instalar un sistema en producción.",
        "Una política documentada facilita que el personal comprenda sus responsabilidades.",
    ),
    (
        "1.2 Registro y monitoreo",
        "1.2.1 El responsable de seguridad debe revisar trimestralmente los registros de auditoría de los servidores críticos.",
        "1.2.1.a Inspeccionar los registros de auditoría para verificar que se revisan trimestralmente.",
        "1.2.2 La entidad deberá cifrar los datos sensibles almacenados mediante algoritmos robustos.",
        "1.2.3 Se debe mantener un inventario actualizado de los activos de información.",
    ),
)


def write_regulatory_pdf(path: Path, pages: tuple[tuple[str, ...], ...] = GENERIC_PAGES) -> Path:
    document = fitz.open()
    for lines in pages:
        page = document.new_page(width=595, height=842)
        y = 72.0
        for line in lines:
            box = fitz.Rect(56, y, 540, y + 60)
            page.insert_textbox(box, line, fontsize=10, fontname="helv")
            y += 64.0
    document.save(path)
    document.close()
    return path
