-- 011 · Registros de auditoría inmutables.
--
-- audit_log y platform_audit_log pasan a ser de solo agregar: un evento, una
-- vez escrito, no puede modificarse ni eliminarse. La protección tiene dos capas
-- independientes:
--
--   1. Privilegios. El rol de la aplicación (siepric_app) conserva SELECT e
--      INSERT, pero pierde UPDATE, DELETE y TRUNCATE sobre ambas tablas.
--   2. Disparadores. Rechazan UPDATE, DELETE y TRUNCATE para cualquier rol,
--      incluido el dueño del esquema, y también cuando la operación llega por
--      propagación de una clave foránea.
--
-- Consecuencias deliberadas:
--   * Un tenant con eventos de auditoría no puede eliminarse físicamente (la
--     cascada desde tenants se rechaza); una organización se desactiva.
--   * La única modificación admitida es la disociación en platform_audit_log:
--     cuando se elimina un administrador de plataforma, la clave foránea pone
--     platform_admin_id en NULL y el evento se conserva sin atribución personal.
--     Cualquier otro cambio en esa fila se rechaza.

CREATE OR REPLACE FUNCTION reject_audit_log_change()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    old_row JSONB;
    new_row JSONB;
BEGIN
    -- Se evalúa por pasos: en una fila de audit_log no existe platform_admin_id,
    -- y en un TRUNCATE no hay filas.
    IF TG_OP = 'UPDATE' AND TG_TABLE_NAME = 'platform_audit_log' THEN
        old_row := TO_JSONB(OLD);
        new_row := TO_JSONB(NEW);
        IF old_row ->> 'platform_admin_id' IS NOT NULL
           AND new_row ->> 'platform_admin_id' IS NULL
           AND (new_row - 'platform_admin_id') = (old_row - 'platform_admin_id')
        THEN
            RETURN NEW;
        END IF;
    END IF;

    RAISE EXCEPTION 'El registro de auditoría % es inmutable: no admite %', TG_TABLE_NAME, TG_OP
        USING ERRCODE = 'integrity_constraint_violation';
END;
$$;

DROP TRIGGER IF EXISTS audit_log_immutable ON audit_log;
CREATE TRIGGER audit_log_immutable
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW
    EXECUTE FUNCTION reject_audit_log_change();

DROP TRIGGER IF EXISTS audit_log_no_truncate ON audit_log;
CREATE TRIGGER audit_log_no_truncate
    BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT
    EXECUTE FUNCTION reject_audit_log_change();

DROP TRIGGER IF EXISTS platform_audit_log_immutable ON platform_audit_log;
CREATE TRIGGER platform_audit_log_immutable
    BEFORE UPDATE OR DELETE ON platform_audit_log
    FOR EACH ROW
    EXECUTE FUNCTION reject_audit_log_change();

DROP TRIGGER IF EXISTS platform_audit_log_no_truncate ON platform_audit_log;
CREATE TRIGGER platform_audit_log_no_truncate
    BEFORE TRUNCATE ON platform_audit_log
    FOR EACH STATEMENT
    EXECUTE FUNCTION reject_audit_log_change();

REVOKE UPDATE, DELETE, TRUNCATE ON audit_log, platform_audit_log FROM siepric_app;
