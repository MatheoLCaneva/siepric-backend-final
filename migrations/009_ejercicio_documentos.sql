-- 009_ejercicio_documentos.sql
--
-- Agrupa la documentación por ejercicio (año de auditoría).
--
-- El ejercicio NO se deriva de created_at a propósito: es habitual cargar en
-- los primeros meses del año documentación que corresponde al ciclo anterior.
-- Por defecto toma el año de la carga, pero queda corregible.

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS period_year INTEGER;

-- Los documentos ya cargados heredan el año en que se subieron.
UPDATE documents
   SET period_year = EXTRACT(YEAR FROM created_at)::INTEGER
 WHERE period_year IS NULL;

ALTER TABLE documents
    ALTER COLUMN period_year SET NOT NULL;

-- Rango defensivo: evita un 20226 por un dedazo, sin atarnos a una fecha fija.
ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS documents_period_year;
ALTER TABLE documents
    ADD CONSTRAINT documents_period_year
        CHECK (period_year BETWEEN 2000 AND 2100);

-- El sidebar agrupa por año y ordena por fecha dentro de cada grupo.
CREATE INDEX IF NOT EXISTS documents_period_year_idx
    ON documents (tenant_id, period_year DESC, created_at DESC);
