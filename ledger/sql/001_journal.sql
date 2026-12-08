-- Живой журнал прогнозов (TM-1: запись только добавляется). Схема задаётся параметром search_path.
-- UPDATE, DELETE и TRUNCATE запрещены триггерами: исправление — новая запись, а не правка старой.

CREATE TABLE IF NOT EXISTS forecasts (
    id              bigserial PRIMARY KEY,
    recorded_at     timestamptz NOT NULL DEFAULT now(),
    protocol        text        NOT NULL,              -- '0002r2'
    model_ref       text        NOT NULL,              -- прогон, чьи коэффициенты воспроизведены: p0002r2-6bd9508-theta90
    code_sha        text        NOT NULL,              -- git-хэш кода, записавшего прогноз
    theta           text        NOT NULL,
    qid             text        NOT NULL,
    a               text        NOT NULL,
    b               text        NOT NULL,
    d               date        NOT NULL,              -- день события эпизода
    t0              date        NOT NULL,              -- момент прогноза (подтверждение)
    horizon_last    date        NOT NULL,              -- t0 + 14
    p_model         double precision NOT NULL,
    p_model_raw     double precision NOT NULL,
    p_base1         double precision NOT NULL,
    p_base2         double precision NOT NULL,
    p_base3         double precision NOT NULL,
    p_base4         double precision NOT NULL,
    p_base5         double precision NOT NULL,
    p_base6         double precision NOT NULL,
    source_max_day  date        NOT NULL,              -- последний день в индексе источника в момент записи
    ex_ante         boolean GENERATED ALWAYS AS (source_max_day <= t0) STORED,
    UNIQUE (theta, qid, d, b)
);

CREATE TABLE IF NOT EXISTS outcomes (
    forecast_id     bigint PRIMARY KEY REFERENCES forecasts (id),
    recorded_at     timestamptz NOT NULL DEFAULT now(),
    y               smallint    NOT NULL CHECK (y IN (0, 1)),
    tau             smallint,
    b_present       boolean     NOT NULL,              -- страна B присутствовала все дни окна цели (иначе в оценку не идёт)
    data_max_day    date        NOT NULL               -- последний загруженный день при проставлении исхода
);

CREATE TABLE IF NOT EXISTS processed_days (
    theta           text        NOT NULL,
    t0              date        NOT NULL,
    recorded_at     timestamptz NOT NULL DEFAULT now(),
    forecasts       integer     NOT NULL,
    source_max_day  date        NOT NULL,
    code_sha        text        NOT NULL,
    PRIMARY KEY (theta, t0)
);

CREATE OR REPLACE FUNCTION journal_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'журнал только добавляется (TM-1): % в % запрещён', TG_OP, TG_TABLE_NAME;
END;
$$;

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['forecasts', 'outcomes', 'processed_days'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = t || '_no_change'
                       AND tgrelid = to_regclass(t)) THEN
            EXECUTE format('CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON %I FOR EACH ROW '
                           'EXECUTE FUNCTION journal_append_only()', t || '_no_change', t);
            EXECUTE format('CREATE TRIGGER %I BEFORE TRUNCATE ON %I FOR EACH STATEMENT '
                           'EXECUTE FUNCTION journal_append_only()', t || '_no_truncate', t);
        END IF;
    END LOOP;
END;
$$;
