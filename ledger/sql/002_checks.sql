-- Журнал проверок (ADR-0007 П5, TM-11): каждый статистический тест — запись, включая отрицательные.
-- Число гипотез для поправки берётся отсюда, а не из памяти. Только добавление: функция
-- journal_append_only — из 001_journal.sql (миграции идут по номеру).

CREATE TABLE IF NOT EXISTS checks (
    id              bigserial PRIMARY KEY,
    recorded_at     timestamptz NOT NULL DEFAULT now(),
    protocol        text        NOT NULL,              -- '0005r1'; разведка — 'explore'
    hypothesis      text        NOT NULL,              -- 'K13', 'KM2', паттерн каталога
    level           text        NOT NULL CHECK (level IN ('1', '2', '3', 'gate')),
    family          text        NOT NULL,              -- цепочка 'R', 'M'; 'secondary'; 'explore'; ворота
    dataset         text        NOT NULL,              -- набор и даты: 'B+C 2021-2022'
    measure         text        NOT NULL,              -- мера: 'info_gain', 'cyclic_share'
    estimate        double precision,
    ci_low          double precision,
    ci_high         double precision,
    p_value         double precision CHECK (p_value IS NULL OR (p_value >= 0 AND p_value <= 1)),
    outcome         text        NOT NULL CHECK (outcome IN
                        ('supported', 'rejected', 'not_robust', 'inconclusive', 'described')),
    code_sha        text        NOT NULL,
    note            text        NOT NULL DEFAULT ''
);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'checks_no_change'
                   AND tgrelid = to_regclass('checks')) THEN
        CREATE TRIGGER checks_no_change BEFORE UPDATE OR DELETE ON checks
            FOR EACH ROW EXECUTE FUNCTION journal_append_only();
        CREATE TRIGGER checks_no_truncate BEFORE TRUNCATE ON checks
            FOR EACH STATEMENT EXECUTE FUNCTION journal_append_only();
    END IF;
END;
$$;
