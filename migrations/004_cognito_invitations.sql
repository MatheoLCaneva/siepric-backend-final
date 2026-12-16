ALTER TABLE users
    DROP CONSTRAINT users_username_format;

ALTER TABLE users
    ADD CONSTRAINT users_username_format
        CHECK (
            LENGTH(username) BETWEEN 3 AND 254
            AND username !~ '[[:space:]]'
        );

CREATE UNIQUE INDEX users_username_lower_idx
    ON users (LOWER(username));

ALTER TABLE federated_identities
    ADD COLUMN provider_username TEXT,
    ADD CONSTRAINT federated_identities_provider_username_not_empty
        CHECK (
            provider_username IS NULL
            OR LENGTH(BTRIM(provider_username)) > 0
        );

UPDATE federated_identities
   SET provider_username = email
 WHERE provider_username IS NULL
   AND email IS NOT NULL;
