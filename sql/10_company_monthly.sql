-- Monthly complaints and money-back rate for every bank with 500+ complaints (for report cards).
WITH big AS (SELECT company FROM bank_complaints GROUP BY 1 HAVING count(*) >= 500)
SELECT
    company,
    month,
    count(*)                               AS complaints,
    round(avg(monetary_relief::INT), 3)    AS monetary_relief_rate
FROM bank_complaints
WHERE company IN (SELECT company FROM big)
GROUP BY company, month
ORDER BY company, month;
