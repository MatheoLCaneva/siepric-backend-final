# Migraciones

Esta carpeta versiona únicamente la estructura que necesita la API. La base y
los datos viven en Aurora PostgreSQL, creado desde `siepric-infra`.

Las migraciones se aplicarán en orden desde el pipeline autorizado por OIDC. El
pipeline usará RDS Data API y el secreto administrado por RDS; ninguna clave se
guarda en este repositorio ni en GitHub Actions.

El ejecutor es `python -m tools.apply_migrations`. Recibe los ARN mediante
variables del entorno protegido de GitHub, registra el checksum de cada archivo
y aplica cada migración dentro de una transacción.

Cada cambio nuevo debe agregarse en otro archivo numerado. No se modifica una
migración que ya fue aplicada en AWS.

## 003_cognito_sso.sql

Agrega la asociación confiable entre una identidad federada y una membresía,
además de los campos necesarios para sesiones Cognito, CSRF y revocación. Debe
aplicarse antes de desplegar una imagen que use `SIEPRIC_AUTH_MODE=hybrid` o
`cognito`.

## 004_cognito_invitations.sql

Permite usar un email como identificador local, garantiza su unicidad sin
distinguir mayúsculas y guarda el nombre interno devuelto por Cognito. Se usa
para invitar y, si hace falta, reenviar una invitación sin aceptar un tenant
desde el navegador.

## 005_platform_administration.sql

Separa la administración global de las membresías de cada entidad. Crea los
administradores, sesiones y eventos de auditoría de plataforma, y registra qué
administrador creó cada organización. Un administrador de plataforma no recibe
acceso automático a documentos ni datos privados de ningún tenant.

## 006_compliance_workflow.sql

Agrega la capa operativa de cumplimiento:

- rol `operative`;
- requisitos editables con copia original inmutable;
- asignaciones y respuestas;
- metadatos de evidencias privadas;
- inventario de activos y asociaciones requisito-activo;
- políticas RLS forzadas para todas las tablas nuevas.

También normaliza los requisitos de documentos existentes usando el JSON ya
guardado. El ejecutor aplica el archivo dentro de una única transacción; si una
sentencia falla, no queda un esquema a medias.

## 007_processing_jobs.sql

Agrega `processing_jobs`, que registra cada intento de procesamiento disparado
por `POST /api/documents/process`. El job vive aparte del estado del documento
para rastrear reintentos, mensajes de SQS y el motivo de un fallo sin
sobrescribir la fila de `documents`. Debe aplicarse antes de desplegar una
imagen de API o de `siepric-worker` que use `SIEPRIC_PROCESSING_QUEUE_URL`.

## 010_evaluacion_brechas_priorizacion.sql

Bloque final del modelo: severidad normativa por requisito, controles como
entidad (`requirement_controls`, con backfill desde el JSON del NLP), estado del
control por activo, evaluación estructurada de evidencia (Q), reglas aprobadas y
versionadas, corridas e ítems de evaluación con snapshot, brechas, histórico de
priorizaciones, remediación, historial de gestión (RF020), corridas de
procesamiento (reproceso), archivado lógico de documentos y `error_code`.
Renombra `assets.risk_score/risk_level` a `context_score/context_level` y
elimina `inherent_score`: una imagen anterior a esta migración no puede
consultar activos una vez aplicada. Ya está aplicada en dev (2026-09-04).
