CREATE TABLE platform_admins (
    id             BIGSERIAL PRIMARY KEY,
    issuer         TEXT NOT NULL,
    subject        TEXT NOT NULL,
    email          TEXT NOT NULL,
    display_name   TEXT NOT NULL,
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login_at  TIMESTAMPTZ,
    UNIQUE (issuer, subject),
    CONSTRAINT platform_admins_issuer_https
        CHECK (issuer LIKE 'https://%'),
    CONSTRAINT platform_admins_subject_not_empty
        CHECK (LENGTH(BTRIM(subject)) > 0),
    CONSTRAINT platform_admins_email_not_empty
        CHECK (LENGTH(BTRIM(email)) > 0)
);

CREATE UNIQUE INDEX platform_admins_email_lower_idx
    ON platform_admins (LOWER(email));

ALTER TABLE tenants
    ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN created_by_platform_admin_id BIGINT
        REFERENCES platform_admins(id) ON DELETE SET NULL;

CREATE TABLE platform_sessions (
    token_hash                CHAR(64) PRIMARY KEY,
    platform_admin_id         BIGINT NOT NULL
        REFERENCES platform_admins(id) ON DELETE CASCADE,
    created_at                TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at                TIMESTAMPTZ NOT NULL,
    csrf_token_hash           CHAR(64) NOT NULL,
    issuer                    TEXT NOT NULL,
    subject                   TEXT NOT NULL,
    refresh_token_ciphertext  TEXT NOT NULL,
    revoked_at                TIMESTAMPTZ
);

CREATE INDEX platform_sessions_admin_idx
    ON platform_sessions (platform_admin_id, expires_at DESC);

CREATE INDEX platform_sessions_subject_idx
    ON platform_sessions (issuer, subject);

CREATE TABLE platform_audit_log (
    id                 BIGSERIAL PRIMARY KEY,
    platform_admin_id  BIGINT REFERENCES platform_admins(id) ON DELETE SET NULL,
    action             TEXT NOT NULL,
    entity_type        TEXT NOT NULL,
    entity_id          TEXT,
    detail_json        JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX platform_audit_log_created_at_idx
    ON platform_audit_log (created_at DESC);
