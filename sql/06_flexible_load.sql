-- If a buyer takes the k blocks of each day that a model forecasts as cheapest, what do they pay,
-- and how much of the saving of perfect foresight do they get? (Set the variable k, 16 by default.)
-- Only days with a published price in all 96 blocks are used.
WITH priced AS (
    SELECT evaluation, period, model, date, block, actual, prediction,
           COUNT(actual) OVER (PARTITION BY evaluation, model, date) AS published
    FROM fact_forecast
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY evaluation, model, date ORDER BY prediction NULLS LAST, block
           ) AS place_by_forecast,
           ROW_NUMBER() OVER (
               PARTITION BY evaluation, model, date ORDER BY actual, block
           ) AS place_in_hindsight
    FROM priced
    WHERE published = 96
),
days AS (
    SELECT evaluation, period, model, date,
           AVG(actual) FILTER (WHERE place_by_forecast <= GETVARIABLE('k')) AS chosen,
           AVG(actual) AS flat,
           AVG(actual) FILTER (WHERE place_in_hindsight <= GETVARIABLE('k')) AS best
    FROM ranked
    GROUP BY evaluation, period, model, date
)
SELECT d.evaluation, d.period, m.display_name,
       COUNT(*) AS days,
       ROUND(AVG(d.chosen), 1) AS price_paid,
       ROUND(AVG(d.flat), 1) AS flat_price,
       ROUND(SUM(d.flat - d.chosen) / SUM(d.flat - d.best), 3) AS share_of_saving
FROM days AS d
JOIN dim_model AS m USING (model)
GROUP BY d.evaluation, d.period, m.display_name
ORDER BY d.evaluation, d.period, share_of_saving DESC, m.display_name;
