-- Which model has the lowest error in each period?
-- One row per period and model: mean absolute error in INR/MWh over the priced blocks, and its place.
WITH errors AS (
    SELECT f.evaluation, f.period, m.display_name,
           AVG(f.abs_error) AS mae,
           COUNT(f.abs_error) AS blocks
    FROM fact_forecast AS f
    JOIN dim_model AS m USING (model)
    GROUP BY f.evaluation, f.period, m.display_name
)
SELECT evaluation, period,
       RANK() OVER (PARTITION BY evaluation, period ORDER BY mae) AS place,
       display_name, ROUND(mae, 1) AS mae, blocks
FROM errors
ORDER BY evaluation, period, place, display_name;
