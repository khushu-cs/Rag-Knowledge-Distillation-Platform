-- Do servicemembers and older Americans get the same outcomes as everyone else?
SELECT
    product,
    CASE WHEN is_servicemember AND is_older_american THEN 'Older American servicemember'
         WHEN is_servicemember  THEN 'Servicemember'
         WHEN is_older_american THEN 'Older American'
         ELSE 'Other customers' END                 AS customer_group,
    count(*)                                        AS complaints,
    round(avg(monetary_relief::INT), 3)             AS monetary_relief_rate,
    round(avg(timely::INT), 4)                      AS timely_rate
FROM bank_complaints
GROUP BY ALL
ORDER BY product, complaints DESC;
