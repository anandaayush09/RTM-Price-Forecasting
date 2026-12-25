-- How did the error of the final model move over time?
-- Daily mean absolute error and its mean over the last seven calendar days (a window frame on dates).
WITH daily AS (
    SELECT evaluation, date, AVG(abs_error) AS mae
    FROM fact_forecast
    WHERE model = 'cap_mixture'
    GROUP BY evaluation, date
)
SELECT evaluation, date,
       ROUND(mae, 1) AS day_mae,
       ROUND(AVG(mae) OVER (
           PARTITION BY evaluation ORDER BY date
           RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW
       ), 1) AS mae_last_7_days
FROM daily
ORDER BY evaluation, date;
