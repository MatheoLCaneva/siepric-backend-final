-- 010_evaluacion_brechas_priorizacion.sql
--
-- Bloque final del modelo SIEPRIC-F:
--   evaluación determinista -> brecha -> priorización IA -> decisión humana ->
--   remediación -> cierre.
--
-- Todo lo nuevo lleva tenant_id y RLS forzada, igual que el resto del esquema.
-- La migración es idempotente donde el costo es bajo (IF NOT EXISTS) para poder
-- reintentarla si el ejecutor cortara a mitad de camino.

-- ---------------------------------------------------------------------------
-- 1. Contexto del activo: dejar de llamarlo "riesgo".
--    El indicador E+C+D+O es contexto, no una medida de riesgo de la brecha.
-- ---------------------------------------------------------------------------
ALTER TABLE assets DROP CONSTRAINT IF EXISTS assets_scores;
ALTER TABLE assets DROP CONSTRAINT IF EXISTS assets_risk_level;
ALTER TABLE assets DROP COLUMN IF EXISTS inherent_score;

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
         WHERE table_name = 'assets' AND column_name = 'risk_score'
    ) THEN
        ALTER TABLE assets RENAME COLUMN risk_score TO context_score;
    END IF;
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
         WHERE table_name = 'assets' AND column_name = 'risk_level'
    ) THEN
        ALTER TABLE assets RENAME COLUMN risk_level TO context_level;
    END IF;
END
$$;

ALTER TABLE assets
    ADD CONSTRAINT assets_context_score CHECK (context_score BETWEEN 0 AND 100),
    ADD CONSTRAINT assets_context_level
        CHECK (context_level IN ('low', 'medium', 'high', 'critical'));

DROP INDEX IF EXISTS assets_tenant_risk_idx;
CREATE INDEX IF NOT EXISTS assets_tenant_context_idx
    ON assets (tenant_id, context_score DESC, asset_code);

-- ---------------------------------------------------------------------------
-- 2. Severidad normativa N sobre el requisito. La define el Auditor, no el NLP.
-- ---------------------------------------------------------------------------
ALTER TABLE requirements
    ADD COLUMN IF NOT EXISTS normative_severity      TEXT,
    ADD COLUMN IF NOT EXISTS severity_reason         TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS severity_set_by         BIGINT,
    ADD COLUMN IF NOT EXISTS severity_set_at         TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS evidence_validity_days  INTEGER NOT NULL DEFAULT 365;

ALTER TABLE requirements DROP CONSTRAINT IF EXISTS requirements_normative_severity;
ALTER TABLE requirements
    ADD CONSTRAINT requirements_normative_severity
        CHECK (normative_severity IS NULL
               OR normative_severity IN ('low', 'medium', 'high', 'critical'));
ALTER TABLE requirements DROP CONSTRAINT IF EXISTS requirements_evidence_validity;
ALTER TABLE requirements
    ADD CONSTRAINT requirements_evidence_validity
        CHECK (evidence_validity_days BETWEEN 1 AND 3660);

-- ---------------------------------------------------------------------------
-- 3. Controles esperados como entidad real (antes: texto dentro del JSON).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS requirement_controls (
    id              UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id       UUID NOT NULL,
    document_id     UUID NOT NULL,
    requirement_id  TEXT NOT NULL,
    description     TEXT NOT NULL,
    sort_order      INTEGER NOT NULL DEFAULT 0,
    source          TEXT NOT NULL DEFAULT 'manual',
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_by      BIGINT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT requirement_controls_description
        CHECK (LENGTH(BTRIM(description)) BETWEEN 1 AND 1000),
    CONSTRAINT requirement_controls_source
        CHECK (source IN ('nlp', 'manual'))
);

CREATE INDEX IF NOT EXISTS requirement_controls_requirement_idx
    ON requirement_controls (tenant_id, document_id, requirement_id, sort_order);

-- Backfill: los controles ya identificados por el NLP (o corregidos por el
-- auditor) se convierten en filas. Se conserva el texto tal cual.
INSERT INTO requirement_controls
    (tenant_id, document_id, requirement_id, description, sort_order, source,
     created_by, created_at, updated_at)
SELECT
    r.tenant_id,
    r.document_id,
    r.requirement_id,
    LEFT(BTRIM(COALESCE(
        CASE WHEN JSONB_TYPEOF(item.value) = 'string' THEN item.value #>> '{}' END,
        item.value ->> 'text',
        item.value ->> 'texto'
    )), 1000),
    item.ordinality::INTEGER - 1,
    'nlp',
    r.updated_by,
    r.created_at,
    r.updated_at
FROM requirements r
CROSS JOIN LATERAL JSONB_ARRAY_ELEMENTS(
    CASE
        WHEN JSONB_TYPEOF(r.content_json -> 'controles_esperados') = 'array'
            THEN r.content_json -> 'controles_esperados'
        ELSE '[]'::JSONB
    END
) WITH ORDINALITY AS item(value, ordinality)
WHERE r.is_active
  AND LENGTH(BTRIM(COALESCE(
        CASE WHEN JSONB_TYPEOF(item.value) = 'string' THEN item.value #>> '{}' END,
        item.value ->> 'text',
        item.value ->> 'texto', ''))) > 0
  AND NOT EXISTS (
        SELECT 1 FROM requirement_controls rc
         WHERE rc.tenant_id = r.tenant_id
           AND rc.document_id = r.document_id
           AND rc.requirement_id = r.requirement_id
  );

-- ---------------------------------------------------------------------------
-- 4. Estado del control por activo (relevado por el Auditor). Genera B1/B2.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS control_assessments (
    id            UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id     UUID NOT NULL,
    control_id    UUID NOT NULL,
    asset_id      UUID NOT NULL,
    status        TEXT NOT NULL,
    note          TEXT NOT NULL DEFAULT '',
    assessed_by   BIGINT NOT NULL,
    assessed_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, control_id, asset_id),
    FOREIGN KEY (tenant_id, control_id)
        REFERENCES requirement_controls(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, asset_id)
        REFERENCES assets(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, assessed_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT control_assessments_status
        CHECK (status IN ('implemented', 'partial', 'not_implemented', 'unknown'))
);

-- ---------------------------------------------------------------------------
-- 5. Evaluación estructurada de evidencia por (control, activo). Define Q.
--    El estado por archivo (submitted/accepted/observed/rejected) se conserva.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evidence_assessments (
    id               UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id        UUID NOT NULL,
    document_id      UUID NOT NULL,
    requirement_id   TEXT NOT NULL,
    control_id       UUID NOT NULL,
    asset_id         UUID NOT NULL,
    quality_level    TEXT NOT NULL,
    quality_value    NUMERIC(3, 2) NOT NULL,
    asset_scope      TEXT NOT NULL DEFAULT 'yes',
    control_scope    TEXT NOT NULL DEFAULT 'yes',
    is_current       BOOLEAN NOT NULL DEFAULT TRUE,
    period_coverage  TEXT NOT NULL DEFAULT 'yes',
    traceable        BOOLEAN NOT NULL DEFAULT TRUE,
    attributable     BOOLEAN NOT NULL DEFAULT TRUE,
    review_note      TEXT NOT NULL DEFAULT '',
    reviewed_by      BIGINT NOT NULL,
    reviewed_at      TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, control_id, asset_id),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, control_id)
        REFERENCES requirement_controls(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, asset_id)
        REFERENCES assets(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, reviewed_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT evidence_assessments_quality
        CHECK (quality_level IN ('complete', 'minor_observations', 'insufficient', 'invalid')),
    CONSTRAINT evidence_assessments_quality_value
        CHECK (quality_value BETWEEN 0 AND 1),
    CONSTRAINT evidence_assessments_scopes
        CHECK (asset_scope IN ('yes', 'partial', 'no')
               AND control_scope IN ('yes', 'partial', 'no')
               AND period_coverage IN ('yes', 'partial', 'no'))
);

CREATE TABLE IF NOT EXISTS evidence_assessment_files (
    tenant_id      UUID NOT NULL,
    assessment_id  UUID NOT NULL,
    evidence_id    UUID NOT NULL,
    PRIMARY KEY (tenant_id, assessment_id, evidence_id),
    FOREIGN KEY (tenant_id, assessment_id)
        REFERENCES evidence_assessments(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, evidence_id)
        REFERENCES requirement_evidence(tenant_id, id) ON DELETE CASCADE
);

-- ---------------------------------------------------------------------------
-- 6. Reglas de evaluación aprobadas y versionadas por requisito.
--    Una regla es una configuración estructurada (severidad, controles,
--    vigencia de evidencia) que el motor interpreta. Sin regla aprobada,
--    el requisito es NO EVALUABLE (B7).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evaluation_rules (
    id                      UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id               UUID NOT NULL,
    document_id             UUID NOT NULL,
    requirement_id          TEXT NOT NULL,
    version                 INTEGER NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'approved',
    normative_severity      TEXT NOT NULL,
    severity_value          NUMERIC(3, 2) NOT NULL,
    evidence_validity_days  INTEGER NOT NULL,
    controls_json           JSONB NOT NULL DEFAULT '[]'::JSONB,
    created_by              BIGINT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    approved_by             BIGINT,
    approved_at             TIMESTAMPTZ,
    retired_at              TIMESTAMPTZ,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, document_id, requirement_id, version),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT evaluation_rules_status
        CHECK (status IN ('draft', 'approved', 'retired')),
    CONSTRAINT evaluation_rules_severity
        CHECK (normative_severity IN ('low', 'medium', 'high', 'critical'))
);

CREATE UNIQUE INDEX IF NOT EXISTS evaluation_rules_one_approved_idx
    ON evaluation_rules (tenant_id, document_id, requirement_id)
    WHERE status = 'approved';

-- ---------------------------------------------------------------------------
-- 7. Ejecuciones de evaluación e ítems (una fila por requisito+control+activo)
--    con snapshot de los insumos: activos y requisitos son mutables.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id                   UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id            UUID NOT NULL,
    document_id          UUID NOT NULL,
    status               TEXT NOT NULL DEFAULT 'running',
    rule_engine_version  TEXT NOT NULL,
    total_items          INTEGER NOT NULL DEFAULT 0,
    total_gaps           INTEGER NOT NULL DEFAULT 0,
    summary_json         JSONB NOT NULL DEFAULT '{}'::JSONB,
    started_by           BIGINT NOT NULL,
    started_at           TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at         TIMESTAMPTZ,
    error                TEXT,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, started_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT evaluation_runs_status
        CHECK (status IN ('running', 'completed', 'failed'))
);

CREATE INDEX IF NOT EXISTS evaluation_runs_document_idx
    ON evaluation_runs (tenant_id, document_id, started_at DESC);

CREATE TABLE IF NOT EXISTS evaluation_items (
    id                   UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id            UUID NOT NULL,
    evaluation_run_id    UUID NOT NULL,
    document_id          UUID NOT NULL,
    requirement_id       TEXT NOT NULL,
    control_id           UUID,
    asset_id             UUID,
    result               TEXT NOT NULL,
    g                    SMALLINT NOT NULL,
    primary_gap_type     TEXT,
    gap_reasons          JSONB NOT NULL DEFAULT '[]'::JSONB,
    rule_id              UUID,
    rule_version         INTEGER,
    rule_engine_version  TEXT NOT NULL,
    input_snapshot       JSONB NOT NULL,
    evidence_snapshot    JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, evaluation_run_id)
        REFERENCES evaluation_runs(tenant_id, id) ON DELETE CASCADE,
    CONSTRAINT evaluation_items_result
        CHECK (result IN ('compliant', 'non_compliant', 'evidence_insufficient', 'not_evaluable')),
    CONSTRAINT evaluation_items_g CHECK (g IN (0, 1)),
    CONSTRAINT evaluation_items_gap_type
        CHECK (primary_gap_type IS NULL
               OR primary_gap_type IN ('B1','B2','B3','B4','B5','B6','B7','B8','B9'))
);

CREATE INDEX IF NOT EXISTS evaluation_items_run_idx
    ON evaluation_items (tenant_id, evaluation_run_id);
CREATE INDEX IF NOT EXISTS evaluation_items_unit_idx
    ON evaluation_items (tenant_id, document_id, requirement_id, control_id, asset_id);

-- ---------------------------------------------------------------------------
-- 8. Brechas (G = 1). Una brecha es la unidad requisito+control+activo con
--    incumplimiento vigente. Se conserva la brecha entre evaluaciones: si la
--    unidad vuelve a fallar se actualiza el ítem que la sostiene; si cumple,
--    se cierra con motivo "reevaluated_compliant".
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS compliance_gaps (
    id                          UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id                   UUID NOT NULL,
    evaluation_item_id          UUID NOT NULL,
    evaluation_run_id           UUID NOT NULL,
    document_id                 UUID NOT NULL,
    requirement_id              TEXT NOT NULL,
    control_id                  UUID,
    asset_id                    UUID,
    gap_type                    TEXT NOT NULL,
    gap_reasons                 JSONB NOT NULL DEFAULT '[]'::JSONB,
    result                      TEXT NOT NULL,
    status                      TEXT NOT NULL DEFAULT 'open',
    detected_at                 TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_evaluated_at           TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at                 TIMESTAMPTZ,
    resolved_by                 BIGINT,
    resolution_reason           TEXT,
    current_prioritization_id   UUID,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, evaluation_item_id)
        REFERENCES evaluation_items(tenant_id, id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id) ON DELETE CASCADE,
    CONSTRAINT compliance_gaps_type
        CHECK (gap_type IN ('B1','B2','B3','B4','B5','B6','B7','B8','B9')),
    CONSTRAINT compliance_gaps_status
        CHECK (status IN ('open', 'in_treatment', 'resolved'))
);

CREATE UNIQUE INDEX IF NOT EXISTS compliance_gaps_open_unit_idx
    ON compliance_gaps (tenant_id, document_id, requirement_id,
                        COALESCE(control_id, '00000000-0000-0000-0000-000000000000'::UUID),
                        COALESCE(asset_id,   '00000000-0000-0000-0000-000000000000'::UUID))
    WHERE status <> 'resolved';

CREATE INDEX IF NOT EXISTS compliance_gaps_status_idx
    ON compliance_gaps (tenant_id, status, detected_at DESC);
CREATE INDEX IF NOT EXISTS compliance_gaps_asset_idx
    ON compliance_gaps (tenant_id, asset_id);

-- ---------------------------------------------------------------------------
-- 9. Priorizaciones: histórico por brecha. Nunca se sobrescribe la IA; la
--    decisión humana se guarda al lado (final_priority + override_reason).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gap_prioritizations (
    id                       UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id                UUID NOT NULL,
    gap_id                   UUID NOT NULL,
    model_version            TEXT NOT NULL,
    model_sha256             TEXT,
    feature_schema_version   TEXT NOT NULL,
    algorithm                TEXT NOT NULL,
    e                        NUMERIC(4, 3) NOT NULL,
    c                        NUMERIC(4, 3) NOT NULL,
    d                        NUMERIC(4, 3) NOT NULL,
    o                        NUMERIC(4, 3) NOT NULL,
    n                        NUMERIC(4, 3) NOT NULL,
    q                        NUMERIC(4, 3) NOT NULL,
    baseline_score           NUMERIC(5, 4) NOT NULL,
    baseline_level           TEXT NOT NULL,
    predicted_priority       TEXT NOT NULL,
    confidence               NUMERIC(5, 4) NOT NULL,
    probabilities_json       JSONB NOT NULL,
    explanation_json         JSONB NOT NULL DEFAULT '{}'::JSONB,
    final_priority           TEXT,
    override_reason          TEXT,
    reviewed_by              BIGINT,
    reviewed_at              TIMESTAMPTZ,
    created_by               BIGINT NOT NULL,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, gap_id)
        REFERENCES compliance_gaps(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT gap_prioritizations_levels
        CHECK (baseline_level IN ('low','medium','high','critical')
               AND predicted_priority IN ('low','medium','high','critical')
               AND (final_priority IS NULL
                    OR final_priority IN ('low','medium','high','critical'))),
    CONSTRAINT gap_prioritizations_features
        CHECK (e BETWEEN 0 AND 1 AND c BETWEEN 0 AND 1 AND d BETWEEN 0 AND 1
               AND o BETWEEN 0 AND 1 AND n BETWEEN 0 AND 1 AND q BETWEEN 0 AND 1)
);

CREATE INDEX IF NOT EXISTS gap_prioritizations_gap_idx
    ON gap_prioritizations (tenant_id, gap_id, created_at DESC);

ALTER TABLE compliance_gaps
    DROP CONSTRAINT IF EXISTS compliance_gaps_current_prioritization_fk;
ALTER TABLE compliance_gaps
    ADD CONSTRAINT compliance_gaps_current_prioritization_fk
        FOREIGN KEY (tenant_id, current_prioritization_id)
        REFERENCES gap_prioritizations(tenant_id, id)
        DEFERRABLE INITIALLY DEFERRED;

-- ---------------------------------------------------------------------------
-- 10. Remediación: acción -> avances -> evidencia de remediación -> verificación.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS remediation_actions (
    id                 UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id          UUID NOT NULL,
    gap_id             UUID NOT NULL,
    title              TEXT NOT NULL,
    description        TEXT NOT NULL DEFAULT '',
    assigned_to        BIGINT,
    due_date           DATE,
    status             TEXT NOT NULL DEFAULT 'pending',
    created_by         BIGINT NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    verified_by        BIGINT,
    verified_at        TIMESTAMPTZ,
    verification_note  TEXT NOT NULL DEFAULT '',
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, gap_id)
        REFERENCES compliance_gaps(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, assigned_to)
        REFERENCES tenant_memberships(tenant_id, user_id),
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT remediation_actions_title
        CHECK (LENGTH(BTRIM(title)) BETWEEN 1 AND 200),
    CONSTRAINT remediation_actions_status
        CHECK (status IN ('pending', 'in_progress', 'in_review', 'completed', 'reopened'))
);

CREATE INDEX IF NOT EXISTS remediation_actions_gap_idx
    ON remediation_actions (tenant_id, gap_id, created_at);
CREATE INDEX IF NOT EXISTS remediation_actions_assignee_idx
    ON remediation_actions (tenant_id, assigned_to, status, due_date);

CREATE TABLE IF NOT EXISTS remediation_updates (
    id          UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id   UUID NOT NULL,
    action_id   UUID NOT NULL,
    author_id   BIGINT NOT NULL,
    status      TEXT NOT NULL,
    comment     TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (tenant_id, action_id)
        REFERENCES remediation_actions(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, author_id)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT remediation_updates_status
        CHECK (status IN ('pending', 'in_progress', 'in_review', 'completed', 'reopened'))
);

CREATE INDEX IF NOT EXISTS remediation_updates_action_idx
    ON remediation_updates (tenant_id, action_id, created_at);

CREATE TABLE IF NOT EXISTS remediation_evidence (
    id                 UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id          UUID NOT NULL,
    action_id          UUID NOT NULL,
    uploaded_by        BIGINT NOT NULL,
    original_filename  TEXT NOT NULL,
    stored_filename    TEXT NOT NULL,
    content_type       TEXT NOT NULL,
    size_bytes         BIGINT NOT NULL,
    sha256             CHAR(64) NOT NULL,
    description        TEXT NOT NULL DEFAULT '',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, stored_filename),
    FOREIGN KEY (tenant_id, action_id)
        REFERENCES remediation_actions(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, uploaded_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT remediation_evidence_size
        CHECK (size_bytes > 0 AND size_bytes <= 26214400),
    CONSTRAINT remediation_evidence_sha256
        CHECK (sha256 ~ '^[0-9a-f]{64}$')
);

-- ---------------------------------------------------------------------------
-- 11. Historial de observaciones de gestión (RF020). Hoy solo quedaba la nota
--     vigente; el trigger conserva cada cambio.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS requirement_management_history (
    id              BIGSERIAL PRIMARY KEY,
    tenant_id       UUID NOT NULL,
    document_id     UUID NOT NULL,
    requirement_id  TEXT NOT NULL,
    status          TEXT NOT NULL,
    note            TEXT NOT NULL DEFAULT '',
    changed_by      BIGINT NOT NULL,
    changed_at      TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS requirement_management_history_idx
    ON requirement_management_history (tenant_id, document_id, requirement_id, changed_at DESC);

CREATE OR REPLACE FUNCTION record_requirement_management_history()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    INSERT INTO requirement_management_history
        (tenant_id, document_id, requirement_id, status, note, changed_by, changed_at)
    VALUES (NEW.tenant_id, NEW.document_id, NEW.requirement_id,
            NEW.status, NEW.note, NEW.updated_by, NEW.updated_at);
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS requirement_management_history_trigger ON requirement_management;
CREATE TRIGGER requirement_management_history_trigger
    AFTER INSERT OR UPDATE ON requirement_management
    FOR EACH ROW
    EXECUTE FUNCTION record_requirement_management_history();

-- Estado actual como primer punto del historial.
INSERT INTO requirement_management_history
    (tenant_id, document_id, requirement_id, status, note, changed_by, changed_at)
SELECT tenant_id, document_id, requirement_id, status, note, updated_by, updated_at
  FROM requirement_management rm
 WHERE NOT EXISTS (
        SELECT 1 FROM requirement_management_history h
         WHERE h.tenant_id = rm.tenant_id
           AND h.document_id = rm.document_id
           AND h.requirement_id = rm.requirement_id
 );

-- ---------------------------------------------------------------------------
-- 12. Documentos: archivado (T1), error para el usuario separado del técnico
--     (V1) y reprocesamiento con historial (S1-S4).
-- ---------------------------------------------------------------------------
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS archived_at                TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS archived_by                BIGINT,
    ADD COLUMN IF NOT EXISTS error_code                 TEXT,
    ADD COLUMN IF NOT EXISTS current_processing_run_id  UUID;

CREATE TABLE IF NOT EXISTS document_processing_runs (
    id                  UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id           UUID NOT NULL,
    document_id         UUID NOT NULL,
    job_id              UUID,
    pipeline_version    TEXT,
    model_metadata      JSONB NOT NULL DEFAULT '{}'::JSONB,
    minimum_confidence  NUMERIC(4, 3) NOT NULL,
    result_json         JSONB,
    status              TEXT NOT NULL DEFAULT 'running',
    error               TEXT,
    error_code          TEXT,
    total_requirements  INTEGER NOT NULL DEFAULT 0,
    processing_seconds  DOUBLE PRECISION,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at        TIMESTAMPTZ,
    created_by          BIGINT NOT NULL,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT document_processing_runs_status
        CHECK (status IN ('running', 'completed', 'failed'))
);

CREATE INDEX IF NOT EXISTS document_processing_runs_document_idx
    ON document_processing_runs (tenant_id, document_id, started_at DESC);

-- Backfill: cada documento completado tiene su primer procesamiento.
INSERT INTO document_processing_runs
    (tenant_id, document_id, pipeline_version, model_metadata, minimum_confidence,
     result_json, status, total_requirements, processing_seconds,
     started_at, completed_at, created_by)
SELECT d.tenant_id, d.id,
       d.result_json ->> 'pipeline_version',
       COALESCE(d.result_json -> 'modelo', '{}'::JSONB),
       d.minimum_confidence,
       d.result_json,
       'completed',
       d.total_requirements,
       d.processing_seconds,
       d.created_at,
       COALESCE(d.completed_at, d.created_at),
       d.created_by
  FROM documents d
 WHERE d.status = 'completed'
   AND d.current_processing_run_id IS NULL;

UPDATE documents d
   SET current_processing_run_id = r.id
  FROM document_processing_runs r
 WHERE r.tenant_id = d.tenant_id
   AND r.document_id = d.id
   AND d.current_processing_run_id IS NULL;

-- Un documento puede tener varios jobs (reproceso).
DO $$
DECLARE
    constraint_name TEXT;
BEGIN
    SELECT conname INTO constraint_name
      FROM pg_constraint
     WHERE conrelid = 'processing_jobs'::regclass
       AND contype = 'u'
       AND pg_get_constraintdef(oid) = 'UNIQUE (tenant_id, document_id)';
    IF constraint_name IS NOT NULL THEN
        EXECUTE FORMAT('ALTER TABLE processing_jobs DROP CONSTRAINT %I', constraint_name);
    END IF;
END
$$;

ALTER TABLE processing_jobs
    ADD COLUMN IF NOT EXISTS error_code TEXT,
    ADD COLUMN IF NOT EXISTS processing_run_id UUID;

ALTER TABLE processing_jobs DROP CONSTRAINT IF EXISTS processing_jobs_status;
ALTER TABLE processing_jobs
    ADD CONSTRAINT processing_jobs_status
        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'enqueue_failed'));

-- ---------------------------------------------------------------------------
-- 13. Auditoría consultable: índices para los filtros de GET /api/audit-log.
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS audit_log_entity_idx
    ON audit_log (tenant_id, entity_type, entity_id, created_at DESC);
CREATE INDEX IF NOT EXISTS audit_log_action_idx
    ON audit_log (tenant_id, action, created_at DESC);

-- ---------------------------------------------------------------------------
-- 14. RLS forzada en todas las tablas nuevas.
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'requirement_controls',
        'control_assessments',
        'evidence_assessments',
        'evidence_assessment_files',
        'evaluation_rules',
        'evaluation_runs',
        'evaluation_items',
        'compliance_gaps',
        'gap_prioritizations',
        'remediation_actions',
        'remediation_updates',
        'remediation_evidence',
        'requirement_management_history',
        'document_processing_runs'
    ] LOOP
        EXECUTE FORMAT('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE FORMAT('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE FORMAT('DROP POLICY IF EXISTS %I ON %I', t || '_tenant_policy', t);
        EXECUTE FORMAT(
            'CREATE POLICY %I ON %I USING (tenant_id = NULLIF(CURRENT_SETTING(''app.current_tenant'', TRUE), '''')::UUID) '
            'WITH CHECK (tenant_id = NULLIF(CURRENT_SETTING(''app.current_tenant'', TRUE), '''')::UUID)',
            t || '_tenant_policy', t
        );
        EXECUTE FORMAT('GRANT SELECT, INSERT, UPDATE, DELETE ON %I TO siepric_app', t);
    END LOOP;
END
$$;

GRANT USAGE, SELECT ON SEQUENCE requirement_management_history_id_seq TO siepric_app;
