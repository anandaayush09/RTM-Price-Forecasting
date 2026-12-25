-- How large is each model's error next to the error of "the same block yesterday"?
-- Yesterday's price is rebuilt from the published prices with LAG. Below 1 beats it.
WITH prices AS (
    SELECT evaluation, date, block, MAX(actual) AS actual
    FROM fact_forecast
    GROUP BY evaluation, date, block
),
lagged AS (
    SELECT evaluation, date, block, actual,
           LAG(actual) OVER (PARTITION BY evaluation, block ORDER BY date) AS yesterday,
           LAG(date) OVER (PARTITION BY evaluation, block ORDER BY date) AS previous_date
    FROM prices
),
usable AS (
    -- only blocks whose row before really is the day before
    SELECT evaluation, date, block, ABS(actual - yesterday) AS naive_error
    FROM lagged
    WHERE previous_date = date - INTERVAL 1 DAY AND actual IS NOT NULL AND yesterday IS NOT NULL
)
SELECT f.evaluation, f.period, m.display_name,
       ROUND(AVG(f.abs_error) / AVG(u.naive_error), 3) AS relative_error,
       COUNT(*) AS blocks
FROM fact_forecast AS f
JOIN usable AS u USING (evaluation, date, block)
JOIN dim_model AS m USING (model)
WHERE f.abs_error IS NOT NULL
GROUP BY f.evaluation, f.period, m.display_name
ORDER BY f.evaluation, f.period, relative_error, m.display_name;
