ALTER TABLE tenant_memberships
    DROP CONSTRAINT tenant_memberships_role;

ALTER TABLE tenant_memberships
    ADD CONSTRAINT tenant_memberships_role
        CHECK (role IN ('admin', 'auditor', 'operative', 'read_only'));

CREATE TABLE requirements (
    tenant_id             UUID NOT NULL,
    document_id           UUID NOT NULL,
    requirement_id        TEXT NOT NULL,
    sort_order            INTEGER NOT NULL,
    content_json          JSONB NOT NULL,
    original_content_json JSONB NOT NULL,
    is_active             BOOLEAN NOT NULL DEFAULT TRUE,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_by            BIGINT NOT NULL,
    PRIMARY KEY (tenant_id, document_id, requirement_id),
    FOREIGN KEY (tenant_id, document_id)
        REFERENCES documents(tenant_id, id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, updated_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT requirements_id_not_empty
        CHECK (LENGTH(BTRIM(requirement_id)) > 0),
    CONSTRAINT requirements_sort_order
        CHECK (sort_order >= 0),
    CONSTRAINT requirements_content_object
        CHECK (
            JSONB_TYPEOF(content_json) = 'object'
            AND JSONB_TYPEOF(original_content_json) = 'object'
        )
);

CREATE INDEX requirements_document_order_idx
    ON requirements (tenant_id, document_id, sort_order, requirement_id);

CREATE FUNCTION preserve_requirement_original_content()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.original_content_json IS DISTINCT FROM OLD.original_content_json THEN
        RAISE EXCEPTION 'original_content_json is immutable';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER requirements_original_content_immutable
    BEFORE UPDATE OF original_content_json ON requirements
    FOR EACH ROW
    EXECUTE FUNCTION preserve_requirement_original_content();

INSERT INTO requirements (
    tenant_id,
    document_id,
    requirement_id,
    sort_order,
    content_json,
    original_content_json,
    created_at,
    updated_at,
    updated_by
)
SELECT
    d.tenant_id,
    d.id,
    COALESCE(
        NULLIF(BTRIM(item.value ->> 'id_requisito'), ''),
        'REQ-' || LPAD(item.ordinality::TEXT, 5, '0')
    ),
    item.ordinality::INTEGER - 1,
    item.value,
    item.value,
    d.created_at,
    COALESCE(d.completed_at, d.created_at),
    d.created_by
FROM documents d
CROSS JOIN LATERAL JSONB_ARRAY_ELEMENTS(
    CASE
        WHEN JSONB_TYPEOF(d.result_json -> 'requisitos') = 'array'
            THEN d.result_json -> 'requisitos'
        ELSE '[]'::JSONB
    END
) WITH ORDINALITY AS item(value, ordinality)
WHERE d.status = 'completed'
ON CONFLICT (tenant_id, document_id, requirement_id) DO NOTHING;

CREATE TABLE requirement_assignments (
    tenant_id           UUID NOT NULL,
    document_id         UUID NOT NULL,
    requirement_id      TEXT NOT NULL,
    user_id             BIGINT NOT NULL,
    assigned_by         BIGINT NOT NULL,
    instructions        TEXT NOT NULL DEFAULT '',
    due_date            DATE,
    response            TEXT NOT NULL DEFAULT '',
    response_updated_at TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (tenant_id, document_id, requirement_id, user_id),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, user_id)
        REFERENCES tenant_memberships(tenant_id, user_id),
    FOREIGN KEY (tenant_id, assigned_by)
        REFERENCES tenant_memberships(tenant_id, user_id)
);

CREATE INDEX requirement_assignments_user_idx
    ON requirement_assignments (tenant_id, user_id, due_date);

CREATE TABLE requirement_evidence (
    id                 UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id          UUID NOT NULL,
    document_id        UUID NOT NULL,
    requirement_id     TEXT NOT NULL,
    uploaded_by        BIGINT NOT NULL,
    original_filename  TEXT NOT NULL,
    stored_filename    TEXT NOT NULL,
    content_type       TEXT NOT NULL,
    size_bytes         BIGINT NOT NULL,
    sha256             CHAR(64) NOT NULL,
    description        TEXT NOT NULL DEFAULT '',
    status             TEXT NOT NULL DEFAULT 'submitted',
    review_note        TEXT NOT NULL DEFAULT '',
    reviewed_by        BIGINT,
    reviewed_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, stored_filename),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, uploaded_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    FOREIGN KEY (tenant_id, reviewed_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT requirement_evidence_filename
        CHECK (
            LENGTH(BTRIM(original_filename)) BETWEEN 1 AND 255
            AND LENGTH(BTRIM(stored_filename)) BETWEEN 1 AND 255
        ),
    CONSTRAINT requirement_evidence_size
        CHECK (size_bytes > 0 AND size_bytes <= 26214400),
    CONSTRAINT requirement_evidence_status
        CHECK (status IN ('submitted', 'accepted', 'observed', 'rejected')),
    CONSTRAINT requirement_evidence_sha256
        CHECK (sha256 ~ '^[0-9a-f]{64}$')
);

CREATE INDEX requirement_evidence_requirement_idx
    ON requirement_evidence (
        tenant_id,
        document_id,
        requirement_id,
        created_at DESC
    );

CREATE TABLE assets (
    id                    UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID(),
    tenant_id             UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    asset_code            TEXT NOT NULL,
    name                  TEXT NOT NULL,
    asset_type            TEXT NOT NULL,
    owner_area            TEXT NOT NULL,
    environment           TEXT NOT NULL,
    description           TEXT NOT NULL DEFAULT '',
    exposure_level        SMALLINT NOT NULL,
    business_criticality  SMALLINT NOT NULL,
    data_sensitivity      SMALLINT NOT NULL,
    confidentiality       SMALLINT NOT NULL,
    integrity             SMALLINT NOT NULL,
    availability          SMALLINT NOT NULL,
    control_coverage      NUMERIC(5, 2) NOT NULL,
    implemented_controls  TEXT NOT NULL DEFAULT '',
    inherent_score        NUMERIC(5, 2) NOT NULL,
    risk_score            NUMERIC(5, 2) NOT NULL,
    risk_level            TEXT NOT NULL,
    imported_by           BIGINT NOT NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, asset_code),
    FOREIGN KEY (tenant_id, imported_by)
        REFERENCES tenant_memberships(tenant_id, user_id),
    CONSTRAINT assets_required_text
        CHECK (
            LENGTH(BTRIM(asset_code)) BETWEEN 1 AND 80
            AND LENGTH(BTRIM(name)) BETWEEN 1 AND 180
            AND LENGTH(BTRIM(asset_type)) BETWEEN 1 AND 100
            AND LENGTH(BTRIM(owner_area)) BETWEEN 1 AND 120
            AND LENGTH(BTRIM(environment)) BETWEEN 1 AND 80
        ),
    CONSTRAINT assets_scale_values
        CHECK (
            exposure_level BETWEEN 1 AND 5
            AND business_criticality BETWEEN 1 AND 5
            AND data_sensitivity BETWEEN 1 AND 5
            AND confidentiality BETWEEN 1 AND 5
            AND integrity BETWEEN 1 AND 5
            AND availability BETWEEN 1 AND 5
        ),
    CONSTRAINT assets_control_coverage
        CHECK (control_coverage BETWEEN 0 AND 100),
    CONSTRAINT assets_scores
        CHECK (
            inherent_score BETWEEN 0 AND 100
            AND risk_score BETWEEN 0 AND 100
        ),
    CONSTRAINT assets_risk_level
        CHECK (risk_level IN ('low', 'medium', 'high', 'critical'))
);

CREATE INDEX assets_tenant_risk_idx
    ON assets (tenant_id, risk_score DESC, asset_code);

CREATE TABLE requirement_assets (
    tenant_id       UUID NOT NULL,
    document_id     UUID NOT NULL,
    requirement_id  TEXT NOT NULL,
    asset_id         UUID NOT NULL,
    linked_by        BIGINT NOT NULL,
    reason           TEXT NOT NULL DEFAULT '',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (tenant_id, document_id, requirement_id, asset_id),
    FOREIGN KEY (tenant_id, document_id, requirement_id)
        REFERENCES requirements(tenant_id, document_id, requirement_id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, asset_id)
        REFERENCES assets(tenant_id, id)
        ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, linked_by)
        REFERENCES tenant_memberships(tenant_id, user_id)
);

CREATE INDEX requirement_assets_asset_idx
    ON requirement_assets (tenant_id, asset_id);

ALTER TABLE requirements ENABLE ROW LEVEL SECURITY;
ALTER TABLE requirements FORCE ROW LEVEL SECURITY;
CREATE POLICY requirements_tenant_policy ON requirements
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE requirement_assignments ENABLE ROW LEVEL SECURITY;
ALTER TABLE requirement_assignments FORCE ROW LEVEL SECURITY;
CREATE POLICY requirement_assignments_tenant_policy ON requirement_assignments
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE requirement_evidence ENABLE ROW LEVEL SECURITY;
ALTER TABLE requirement_evidence FORCE ROW LEVEL SECURITY;
CREATE POLICY requirement_evidence_tenant_policy ON requirement_evidence
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE assets ENABLE ROW LEVEL SECURITY;
ALTER TABLE assets FORCE ROW LEVEL SECURITY;
CREATE POLICY assets_tenant_policy ON assets
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

ALTER TABLE requirement_assets ENABLE ROW LEVEL SECURITY;
ALTER TABLE requirement_assets FORCE ROW LEVEL SECURITY;
CREATE POLICY requirement_assets_tenant_policy ON requirement_assets
    USING (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    )
    WITH CHECK (
        tenant_id = NULLIF(CURRENT_SETTING('app.current_tenant', TRUE), '')::UUID
    );

GRANT SELECT, INSERT, UPDATE, DELETE
    ON requirements,
       requirement_assignments,
       requirement_evidence,
       assets,
       requirement_assets
    TO siepric_app;
