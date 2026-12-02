-- Per-arm sufficient statistics for abstats.compare_from_stats.
-- Standard SQL: runs unchanged on BigQuery, DuckDB, Snowflake and Postgres.
-- Expects a table/view `events` with one row per randomized user:
--   variant       STRING   arm label
--   metric_value  FLOAT64  the user's metric (0/1 for conversion)
SELECT
  variant,
  COUNT(*)                AS n,
  AVG(metric_value)       AS mean,
  VAR_SAMP(metric_value)  AS var
FROM events
GROUP BY variant
ORDER BY variant;
