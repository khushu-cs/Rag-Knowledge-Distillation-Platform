-- One row per large bank or card issuer (500+ complaints in the 8 months).
-- Counts are NOT adjusted for customer size: a bigger bank gets more complaints.
WITH ranked AS (
    SELECT company, issue, count(*) AS n,
           row_number() OVER (PARTITION BY company ORDER BY count(*) DESC) AS rk
    FROM bank_complaints GROUP BY company, issue
)
SELECT
    c.company,
    count(*)                                                AS complaints,
    round(count(*) FILTER (WHERE product = 'Credit card') / count(*), 3) AS credit_card_share,
    round(avg(monetary_relief::INT), 3)                     AS monetary_relief_rate,
    round(avg((company_response = 'Closed with explanation')::INT), 3) AS explanation_only_rate,
    round(avg(timely::INT), 4)                              AS timely_rate,
    round(avg(has_narrative::INT), 3)                       AS narrative_share,
    any_value(r.issue)                                      AS top_issue,
    round(any_value(r.n) / count(*), 3)                     AS top_issue_share
FROM bank_complaints c
JOIN ranked r ON r.company = c.company AND r.rk = 1
GROUP BY c.company
HAVING count(*) >= 500
ORDER BY complaints DESC, company;
