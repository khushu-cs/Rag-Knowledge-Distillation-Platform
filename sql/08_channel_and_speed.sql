-- How complaints arrive and how fast they are forwarded to the company.
SELECT
    submitted_via,
    count(*)                                         AS complaints,
    round(avg(days_to_company), 1)                   AS avg_days_to_company,
    median(days_to_company)                          AS median_days_to_company,
    round(avg(monetary_relief::INT), 3)              AS monetary_relief_rate
FROM bank_complaints
GROUP BY 1
ORDER BY complaints DESC;
