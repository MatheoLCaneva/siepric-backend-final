DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
          FROM pg_roles
         WHERE rolname = 'siepric_app'
    ) THEN
        CREATE ROLE siepric_app LOGIN;
    END IF;
END
$$;

GRANT rds_iam TO siepric_app;
GRANT CONNECT ON DATABASE siepric TO siepric_app;
GRANT USAGE ON SCHEMA public TO siepric_app;

GRANT SELECT, INSERT, UPDATE, DELETE
    ON ALL TABLES IN SCHEMA public
    TO siepric_app;

GRANT USAGE, SELECT
    ON ALL SEQUENCES IN SCHEMA public
    TO siepric_app;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE
    ON TABLES TO siepric_app;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT
    ON SEQUENCES TO siepric_app;
