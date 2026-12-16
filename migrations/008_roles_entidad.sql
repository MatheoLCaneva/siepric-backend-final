-- 008_roles_entidad.sql
--
-- Unifica los roles de entidad en dos:
--   auditor   -> administra la entidad; hace todo, incluido invitar usuarios.
--   operative -> trabaja sobre requisitos asignados y presenta evidencias.
--
-- 'admin' y 'auditor' cumplían la misma función de cara al usuario, así que se
-- fusionan en 'auditor'. 'read_only' se elimina y sus membresías pasan a
-- 'operative', que es el rol mínimo que queda.

ALTER TABLE tenant_memberships
    DROP CONSTRAINT IF EXISTS tenant_memberships_role;

-- Un mismo usuario podría tener 'admin' y 'auditor' en la misma entidad;
-- al fusionar quedarían duplicados. Primero resolvemos ese caso conservando
-- una sola membresía activa por (tenant_id, user_id).
DELETE FROM tenant_memberships tm
 USING tenant_memberships otra
 WHERE tm.tenant_id = otra.tenant_id
   AND tm.user_id = otra.user_id
   AND tm.role = 'auditor'
   AND otra.role = 'admin';

UPDATE tenant_memberships SET role = 'auditor'   WHERE role = 'admin';
UPDATE tenant_memberships SET role = 'operative' WHERE role = 'read_only';

ALTER TABLE tenant_memberships
    ADD CONSTRAINT tenant_memberships_role
        CHECK (role IN ('auditor', 'operative'));
