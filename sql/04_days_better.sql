-- On what share of days does the final model beat "the same block yesterday", by month and by kind of day?
WITH daily AS (
    SELECT evaluation, date, model, AVG(abs_error) AS mae
    FROM fact_forecast
    WHERE model IN ('cap_mixture', 'naive_yesterday')
    GROUP BY evaluation, date, model
),
paired AS (
    SELECT f.evaluation, f.date, CAST(f.mae < y.mae AS INTEGER) AS better
    FROM daily AS f
    JOIN daily AS y USING (evaluation, date)
    WHERE f.model = 'cap_mixture' AND y.model = 'naive_yesterday'
      AND f.mae IS NOT NULL AND y.mae IS NOT NULL
),
labelled AS (
    SELECT p.evaluation, p.better, d.month_label,
           CASE WHEN d.is_holiday THEN 'holiday'
                WHEN d.weekday >= 5 THEN 'weekend'
                ELSE 'working day' END AS kind_of_day
    FROM paired AS p
    JOIN dim_date AS d USING (evaluation, date)
)
SELECT evaluation, 'month' AS grouped_by, month_label AS label,
       COUNT(*) AS days, ROUND(AVG(better), 3) AS share_better
FROM labelled
GROUP BY evaluation, month_label
UNION ALL
SELECT evaluation, 'kind of day', kind_of_day, COUNT(*), ROUND(AVG(better), 3)
FROM labelled
GROUP BY evaluation, kind_of_day
ORDER BY evaluation, grouped_by, label;
