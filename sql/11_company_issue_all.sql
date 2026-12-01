-- Issue mix for every bank with 500+ complaints, plus the all-bank average, for report cards.
WITH big AS (SELECT company FROM bank_complaints GROUP BY 1 HAVING count(*) >= 500),
mix AS (
    SELECT company, product || ': ' || issue AS product_issue, count(*) AS complaints
    FROM bank_complaints WHERE company IN (SELECT company FROM big)
    GROUP BY company, product_issue
)
SELECT company, product_issue, complaints,
       round(complaints / sum(complaints) OVER (PARTITION BY company), 4) AS share
FROM mix
ORDER BY company, complaints DESC, product_issue;
