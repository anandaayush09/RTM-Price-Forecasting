-- How long did the price stay at the cap without a break, in each month?
-- Gaps and islands: blocks at the cap that follow each other share "start minus row number".
-- A run that crosses into the next month is counted in the month it starts.
WITH blocks AS (
    SELECT evaluation, date + (block - 1) * INTERVAL 15 MINUTES AS start,
           BOOL_OR(actual_at_cap) AS at_cap
    FROM fact_forecast
    GROUP BY evaluation, date, block
),
capped AS (
    SELECT evaluation, start,
           ROW_NUMBER() OVER (PARTITION BY evaluation ORDER BY start) AS position
    FROM blocks
    WHERE at_cap
),
runs AS (
    SELECT evaluation, MIN(start) AS first_start, COUNT(*) AS blocks
    FROM capped
    GROUP BY evaluation, start - position * INTERVAL 15 MINUTES
)
SELECT evaluation, DATE_TRUNC('month', first_start) AS month,
       MAX(blocks) AS longest_run_blocks,
       MAX(blocks) / 4.0 AS hours
FROM runs
GROUP BY evaluation, DATE_TRUNC('month', first_start)
ORDER BY evaluation, month;
