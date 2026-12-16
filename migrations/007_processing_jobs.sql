CREATE TABLE processing_jobs (
    id                  UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id           UUID NOT NULL,
    document_id         UUID NOT NULL,
    status              TEXT NOT NULL DEFAULT 'queued',
    minimum_confidence  NUMERIC(4, 3) NOT NULL,
    queue_message_id    TEXT,
    attempts            INTEGER NOT NULL DEFAULT 0,
    error               TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    created_by          BIGINT NOT NULL,
    UNIQUE (tenant_id, document_id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT processing_jobs_status
        CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    CONSTRAINT processing_jobs_confidence
        CHECK (minimum_confidence BETWEEN 0 AND 1),
    CONSTRAINT processing_jobs_attempts
        CHECK (attempts >= 0)
);

CREATE INDEX processing_jobs_document_idx
    ON processing_jobs (tenant_id, document_id);

CREATE INDEX processing_jobs_status_idx
    ON processing_jobs (status, created_at);

ALTER TABLE processing_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE processing_jobs FORCE ROW LEVEL SECURITY;
CREATE POLICY processing_jobs_tenant_policy ON processing_jobs
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

GRANT SELECT, INSERT, UPDATE ON processing_jobs TO siepric_app;
