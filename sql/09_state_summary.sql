-- Complaints and outcomes by US state (counts are not adjusted for population).
SELECT
    coalesce(state, 'Unknown')                      AS state,
    count(*)                                        AS complaints,
    round(avg(monetary_relief::INT), 3)             AS monetary_relief_rate,
    count(*) FILTER (WHERE product = 'Credit card') AS credit_card,
    count(*) FILTER (WHERE product <> 'Credit card') AS bank_account
FROM bank_complaints
GROUP BY 1
ORDER BY complaints DESC, state;
