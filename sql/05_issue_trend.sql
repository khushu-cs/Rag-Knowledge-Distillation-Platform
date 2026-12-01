-- Which issues grew or shrank: first two months (Jul-Aug 2025) vs last two (Jan-Feb 2026).
WITH p AS (
    SELECT product, issue,
           count(*) FILTER (WHERE month <  DATE '2025-09-01') AS first_2_months,
           count(*) FILTER (WHERE month >= DATE '2026-01-01') AS last_2_months
    FROM bank_complaints GROUP BY ALL
)
SELECT *,
       last_2_months - first_2_months                                       AS change,
       round(last_2_months / nullif(first_2_months, 0) - 1, 3)              AS pct_change
FROM p
WHERE first_2_months >= 100
ORDER BY pct_change DESC, product, issue;
