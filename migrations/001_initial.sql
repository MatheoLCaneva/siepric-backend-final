CREATE TABLE tenants (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL,
    slug        TEXT NOT NULL UNIQUE,
    is_active   BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT tenants_slug_format
        CHECK (slug ~ '^[a-z0-9]+(?:-[a-z0-9]+)*$')
);

CREATE TABLE users (
    id             BIGSERIAL PRIMARY KEY,
    username       TEXT NOT NULL UNIQUE,
    display_name   TEXT NOT NULL,
    password_hash  TEXT NOT NULL,
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT users_username_format
        CHECK (username ~ '^[A-Za-z0-9._-]{3,80}$')
);

CREATE TABLE tenant_memberships (
    tenant_id  UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    is_active  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (tenant_id, user_id),
    CONSTRAINT tenant_memberships_role
        CHECK (role IN ('admin', 'auditor', 'read_only'))
);

CREATE TABLE sessions (
    token_hash  CHAR(64) PRIMARY KEY,
    user_id     BIGINT NOT NULL,
    tenant_id   UUID NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at  TIMESTAMPTZ NOT NULL,
    FOREIGN KEY (tenant_id, user_id)
        REFERENCES tenant_memberships(tenant_id, user_id)
        ON DELETE CASCADE
);

CREATE TABLE documents (
    id                          UUID PRIMARY KEY,
    tenant_id                   UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    filename                    TEXT NOT NULL,
    stored_filename             TEXT NOT NULL,
    status                      TEXT NOT NULL DEFAULT 'processing',
    profile                     TEXT,
    schema_version              TEXT,
    total_requirements          INTEGER NOT NULL DEFAULT 0,
    total_general_provisions    INTEGER NOT NULL DEFAULT 0,
    processing_seconds          DOUBLE PRECISION,
    minimum_confidence          DOUBLE PRECISION NOT NULL,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at                TIMESTAMPTZ,
    error                       TEXT,
    result_json                 JSONB,
    created_by                  BIGINT NOT NULL,
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, created_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT documents_status
        CHECK (status IN ('processing', 'completed', 'failed')),
    CONSTRAINT documents_confidence
        CHECK (minimum_confidence >= 0 AND minimum_confidence <= 1),
    CONSTRAINT documents_totals
        CHECK (total_requirements >= 0 AND total_general_provisions >= 0)
);

CREATE TABLE requirement_management (
    tenant_id       UUID NOT NULL,
    document_id     UUID NOT NULL,
    requirement_id  TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pendiente',
    note            TEXT NOT NULL DEFAULT '',
    updated_by      BIGINT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (tenant_id, document_id, requirement_id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, updated_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT requirement_management_status
        CHECK (status IN (
            'pendiente',
            'en_revision',
            'gestionado',
            'requiere_accion',
            'no_aplica'
        ))
);

CREATE TABLE audit_log (
    id           BIGSERIAL PRIMARY KEY,
    tenant_id    UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id      BIGINT,
    action       TEXT NOT NULL,
    entity_type  TEXT NOT NULL,
    entity_id    TEXT,
    detail_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (tenant_id, user_id)
        REFERENCES tenant_memberships(tenant_id, user_id)
);

CREATE INDEX sessions_expires_at_idx
    ON sessions (expires_at);
CREATE INDEX documents_tenant_created_at_idx
    ON documents (tenant_id, created_at DESC);
CREATE INDEX audit_log_tenant_created_at_idx
    ON audit_log (tenant_id, created_at DESC);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
CREATE POLICY documents_tenant_policy ON documents
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE requirement_management ENABLE ROW LEVEL SECURITY;
ALTER TABLE requirement_management FORCE ROW LEVEL SECURITY;
CREATE POLICY requirement_management_tenant_policy ON requirement_management
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE audit_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_log FORCE ROW LEVEL SECURITY;
CREATE POLICY audit_log_tenant_policy ON audit_log
    USING (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(current_setting('app.current_tenant', TRUE), '')::UUID
    );
