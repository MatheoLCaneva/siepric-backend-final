ALTER TABLE users
    ALTER COLUMN password_hash DROP NOT NULL;

CREATE TABLE federated_identities (
    issuer         TEXT NOT NULL,
    subject        TEXT NOT NULL,
    tenant_id      UUID NOT NULL,
    user_id        BIGINT NOT NULL,
    provider       TEXT NOT NULL DEFAULT 'cognito',
    email          TEXT,
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login_at  TIMESTAMPTZ,
    PRIMARY KEY (issuer, subject),
    FOREIGN KEY (tenant_id, user_id)
        REFERENCES tenant_memberships(tenant_id, user_id)
        ON DELETE CASCADE,
    CONSTRAINT federated_identities_issuer_https
        CHECK (issuer LIKE 'https://%'),
    CONSTRAINT federated_identities_subject_not_empty
        CHECK (LENGTH(subject) > 0)
);

CREATE INDEX federated_identities_membership_idx
    ON federated_identities (tenant_id, user_id);

ALTER TABLE sessions
    ADD COLUMN auth_method TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN csrf_token_hash CHAR(64),
    ADD COLUMN issuer TEXT,
    ADD COLUMN subject TEXT,
    ADD COLUMN refresh_token_ciphertext TEXT,
    ADD COLUMN revoked_at TIMESTAMPTZ,
    ADD CONSTRAINT sessions_auth_method
        CHECK (auth_method IN ('legacy', 'cognito')),
    ADD CONSTRAINT sessions_cognito_fields
        CHECK (
            auth_method = 'legacy'
            OR (
                csrf_token_hash IS NOT NULL
                AND issuer IS NOT NULL
                AND subject IS NOT NULL
                AND refresh_token_ciphertext IS NOT NULL
            )
        );

CREATE INDEX sessions_subject_idx
    ON sessions (issuer, subject)
    WHERE auth_method = 'cognito';
