-- What customers complain about, and how often the bank ends up paying money back.
SELECT
    product,
    issue,
    count(*)                                                      AS complaints,
    round(count(*) / sum(count(*)) OVER (PARTITION BY product), 3) AS share_of_product,
    round(avg(monetary_relief::INT), 3)                           AS monetary_relief_rate,
    round(avg(timely::INT), 3)                                    AS timely_rate,
    round(median(max_amount_mentioned), 0)                        AS median_dollars_mentioned
FROM bank_complaints
GROUP BY 1, 2
HAVING count(*) >= 100
ORDER BY product, complaints DESC, issue;
