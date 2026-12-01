-- Issue mix for the 8 largest banks: what share of each bank's complaints is each issue.
WITH top_banks AS (
    SELECT company FROM bank_complaints GROUP BY 1 ORDER BY count(*) DESC LIMIT 8
)
SELECT
    company,
    product || ': ' || issue                                       AS product_issue,
    count(*)                                                       AS complaints,
    round(count(*) / sum(count(*)) OVER (PARTITION BY company), 3) AS share
FROM bank_complaints
WHERE company IN (SELECT company FROM top_banks)
GROUP BY 1, 2
ORDER BY company, complaints DESC, product_issue;
