# SIEPRIC-F · Backend

API y módulo de procesamiento de documentos de SIEPRIC-F. El backend recibe
documentos regulatorios, ejecuta el pipeline NLP y conserva los requisitos para
que puedan ser revisados y gestionados desde la interfaz.

Este repositorio contiene:

- API desarrollada con FastAPI;
- acceso a PostgreSQL;
- almacenamiento privado de documentos en S3;
- pipeline NLP de SIEPRIC;
- control de permisos por rol;
- registro de acciones relevantes.

## Flujo de cumplimiento

El sistema incluye un flujo de trabajo por requisito que no altera el resultado
original del NLP:

- el auditor puede corregir el texto, la referencia, la sección, los controles
  esperados y las evidencias requeridas, además de reordenar los requisitos;
- cada corrección se conserva en `requirements.content_json`, mientras que
  `original_content_json` queda protegido por un trigger de base de datos;
- el auditor o el administrador asigna responsables operativos, una consigna y
  una fecha objetivo;
- el usuario operativo solo recibe documentos que tengan requisitos asignados
  a su usuario, puede responder observaciones y adjuntar evidencias;
- las evidencias se almacenan en el bucket privado existente bajo
  `tenants/<tenant_id>/evidence/` y se descargan por una ruta autenticada;
- el inventario de activos se importa de forma atómica desde CSV y puede
  asociarse a cada requisito.

El **indicador de contexto** del activo (`context_score`, 0-100) renormaliza la
porción [E, C, D, O] del vector de priorización: exposición 0,20, criticidad
0,20, sensibilidad 0,15 e impacto 0,10 (promedio de confidencialidad,
integridad y disponibilidad), con cada escala 1-5 llevada a 0-1. La cobertura
de controles declarada en el CSV **no interviene**: es autodeclarada y no
verificable; lo que atenúa una brecha es la evidencia evaluada. Las bandas
(baja/media/alta/crítica) se calibran sobre los cuartiles observados del
inventario, por lo que expresan una posición relativa dentro de cada entidad.
El contexto no es una medida de riesgo ni un dictamen de cumplimiento: es un
insumo de la priorización de brechas.

### Roles del tenant

| Rol | Alcance |
|---|---|
| `auditor` | Administra la entidad: usuarios, documentos, requisitos, severidad normativa, controles, reglas, evaluaciones, revisión de evidencias y prioridades, remediaciones y auditoría. |
| `operative` | Solo requisitos y remediaciones asignados; responde observaciones, adjunta evidencias y registra avances. |

### Tres modelos separados

| Componente | Qué produce | Versión que se conserva |
|---|---|---|
| Modelo NLP (`src/siepric_nlp`) | Estructura normativa: requisitos, controles esperados, evidencias requeridas | `pipeline_version` y metadata en `document_processing_runs` |
| Motor determinista (`app/evaluation/engine.py`) | Cumple / B1-B9 y la variable G | `rule_engine_version` + `rule_version` en cada `evaluation_item` |
| Modelo de priorización (`app/prioritization`) | Prioridad sugerida a partir de E, C, D, O, N, Q | `model_version`, `algorithm`, `model_sha256` y `feature_schema_version` en `gap_prioritizations` |

Sus versiones no se mezclan: un reproceso NLP no altera evaluaciones previas,
una regla nueva no reescribe ítems ya evaluados y una versión nueva del modelo
agrega una fila al histórico de priorizaciones sin borrar la anterior. La
decisión humana (`final_priority`, `override_reason`) se guarda al lado de la
predicción, nunca encima.

### Flujo completo

```text
normativa → NLP → validación del auditor → severidad N → controles → activos
→ evidencia del operativo → evaluación estructurada de la evidencia (Q)
→ regla aprobada → motor determinista → cumple / B1-B9 → brecha
→ Feature Builder [E C D O N Q] → modelo (o baseline) → prioridad sugerida
→ explicación + versión → confirmación/ajuste del auditor
→ acción correctiva → avance y evidencia del operativo → verificación → brecha resuelta
```

Los endpoints del bloque viven en `app/api_evaluation.py`, `app/api_gaps.py`,
`app/api_remediation.py` y `app/api_governance.py`. El entrenamiento y
empaquetado del modelo de priorización está en `ml/` (ver `ml/README.md`).

## Autenticación

La API se publica como contenedor ARM64 en ECS Fargate. Se conecta al writer
privado de Aurora con IAM Database Authentication y guarda los documentos y el
modelo en buckets S3 distintos. Las migraciones usan RDS Data API desde GitHub
Actions, sin exponer PostgreSQL a Internet.

En AWS se usa Amazon Cognito con Authorization Code y PKCE. El backend valida
la firma y los claims de los tokens, resuelve la entidad desde PostgreSQL y
entrega una sesión propia en una cookie `Secure`, `HttpOnly` y `SameSite=Lax`.
Los tokens de Cognito no quedan disponibles para JavaScript ni se guardan en
`localStorage`.

Cognito prueba la identidad. La autorización sigue en la aplicación: la tabla
`federated_identities` asocia de manera explícita el par `(issuer, subject)` con
una membresía local. El tenant nunca se toma de un header, un formulario o un
claim enviado por el usuario.

Los administradores de una entidad pueden invitar usuarios desde
`Usuarios > Invitar usuario`. El backend toma el tenant de la sesión, solicita
el alta a Cognito y registra usuario, membresía e identidad federada en una
transacción. La contraseña temporal la genera y envía Cognito; no pasa por el
navegador ni queda guardada por SIEPRIC. Si la transacción local falla, el alta
externa se compensa para evitar cuentas huérfanas.

La administración global utiliza un plano separado. Un usuario incluido en el
grupo Cognito `siepric-platform-admins` puede ingresar desde **Administración
SIEPRIC**, crear organizaciones, invitar al primer administrador institucional,
reenviar invitaciones y activar o desactivar entidades. Esa sesión se guarda en
`platform_sessions` y no contiene un `tenant_id`, por lo que no permite consultar
documentos privados de las organizaciones.

## Requisitos

- Python 3.13
- modelo `siepric_nlp.joblib`

## Preparación local

```bash
chmod +x setup_mac.sh run.sh
PYTHON_BIN=python3.13 ./setup_mac.sh
cp .env.example .env
```

El archivo `.env` es local y nunca debe subirse a GitHub. La configuración
incluida sirve para revisar el código; la ejecución integrada se realizará
contra los servicios del entorno `dev` de AWS.

La base operativa no se ejecuta dentro de este repositorio. Aurora PostgreSQL,
sus backups, cifrado y permisos se crean desde `siepric-infra`. La carpeta
`migrations/` contiene la evolución del esquema y GitHub Actions la aplica por
RDS Data API antes de publicar una imagen nueva.

Una vez desplegado el entorno de AWS, la API se inicia con:

```bash
source .venv/bin/activate
./run.sh
```

Servicios locales:

- API: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/api/health/live`

## Pruebas y cobertura

La meta es 85 % de cobertura de líneas y ramas sobre la aplicación FastAPI
(`app/`), sumando pruebas unitarias e integración. `SIEPRIC-NLP`
(`src/siepric_nlp`) se mide en la misma corrida y se informa por separado.

- `tests/unit/`: funciones y clases aisladas, sin base de datos ni red.
- `tests/integration/`: la API y el worker contra PostgreSQL 16 con las
  migraciones y las políticas RLS aplicadas, usando el rol `siepric_app`.
  S3 y SQS se emulan con moto; Cognito se reemplaza por dobles. El modelo NLP
  se entrena en segundos con datos de prueba y la priorización usa el
  artefacto versionado `prioritization-v1.2.0.joblib`.

```bash
python -m pip install -r requirements-dev.txt
export SIEPRIC_TEST_POSTGRES_URL=postgresql://<usuario>:<clave>@127.0.0.1:5432/postgres
./scripts/cobertura.sh
```

La suite de integración recrea la base `siepric` en ese servidor: usar un
PostgreSQL local o descartable, nunca Aurora. Sin la variable, esas pruebas se
omiten y el umbral no se alcanza. El workflow `pruebas.yml` corre en cada pull
request y antes de cada despliegue, falla si la cobertura baja del 85 % y
publica `coverage.xml` y el reporte HTML como artifact.

## Modelo NLP

El archivo `artifacts/siepric_nlp.joblib` queda disponible en la copia local,
pero `.gitignore` evita que se publique. Se puede verificar con:

```bash
cd artifacts
shasum -a 256 -c MODEL.sha256
```

En AWS el modelo se almacenará de forma privada y se accederá mediante permisos
IAM. No se incluirá en una imagen pública ni en el historial de Git.

## Variables principales

La lista completa está en `.env.example`.

| Variable | Uso |
|---|---|
| `SIEPRIC_DATABASE_URL` | conexión PostgreSQL para desarrollo local |
| `SIEPRIC_DATABASE_HOST` | endpoint privado del writer de Aurora |
| `SIEPRIC_DATABASE_USER` | rol PostgreSQL de la aplicación |
| `SIEPRIC_DB_IAM_AUTH` | genera tokens temporales de conexión en AWS |
| `SIEPRIC_DB_SECRET_ID` | alternativa local basada en Secrets Manager |
| `SIEPRIC_DATA_BUCKET` | bucket privado de documentos |
| `SIEPRIC_MODEL_BUCKET` | bucket privado del modelo |
| `SIEPRIC_MODEL_KEY` | versión del modelo dentro del bucket |
| `SIEPRIC_MODEL_SHA256` | checksum usado antes de cargar el modelo |
| `SIEPRIC_MODEL_PATH` | ubicación local del modelo |
| `SIEPRIC_PRIORITY_MODEL_BUCKET` | bucket del modelo de priorización (por defecto el del NLP) |
| `SIEPRIC_PRIORITY_MODEL_KEY` | `models/prioritization/v<versión>/prioritization.joblib` |
| `SIEPRIC_PRIORITY_MODEL_SHA256` | checksum del artefacto; si no coincide, la API degrada a baseline |
| `SIEPRIC_PRIORITY_MODEL_PATH` | ubicación local del artefacto |
| `SIEPRIC_PROCESSING_MAX_ATTEMPTS` | intentos del worker antes de marcar el job como fallido (igual al `maxReceiveCount` de la cola) |
| `SIEPRIC_AUTH_MODE` | `legacy`, `hybrid` o `cognito` |
| `SIEPRIC_PUBLIC_BASE_URL` | URL pública exacta de la aplicación |
| `SIEPRIC_AUTH_SECRET_ID` | secreto con la clave maestra de sesiones |
| `SIEPRIC_COGNITO_USER_POOL_ID` | identificador del User Pool |
| `SIEPRIC_COGNITO_CLIENT_ID` | cliente público OAuth |
| `SIEPRIC_COGNITO_DOMAIN` | dominio HTTPS de Managed Login |
| `SIEPRIC_PLATFORM_ADMIN_GROUP` | grupo Cognito autorizado para administrar la plataforma |

Para revisar una asociación antes de escribirla:

```bash
python -m tools.link_cognito_identity \
  --cognito-username usuario@entidad.test \
  --tenant-slug entidad-demo \
  --local-username admin \
  --dry-run
```

La misma orden sin `--dry-run` crea el vínculo. Si el `sub` ya apunta a otra
entidad, la herramienta se detiene y no lo reasigna.

## Repositorios relacionados

- `siepric-frontend`: interfaz web React.
- `siepric-infra`: recursos de AWS definidos con Terraform.

## Cuidado con los datos

En este proyecto se trabaja únicamente con normativa pública y datos de prueba.
No deben subirse PDFs internos, inventarios reales, credenciales ni información
de una entidad financiera.

## Despliegue continuo

El workflow `Desplegar backend en dev` aplica migraciones, verifica el modelo,
construye una imagen inmutable, la publica en ECR y actualiza las dos tareas de
ECS mediante un rolling deployment. El servicio conserva el 100 % de las tareas
sanas durante el cambio y tiene rollback automático por circuit breaker.
GitHub obtiene credenciales temporales por OIDC; no se guarda una Access Key en
el repositorio.

La migración `006_compliance_workflow.sql` se ejecuta antes del rolling deploy.
Además de crear las tablas operativas, incorpora el rol `operative`, migra los
requisitos de documentos ya procesados y obliga RLS en todas las tablas nuevas.
No requiere crear otro servicio de AWS ni otra base de datos.
