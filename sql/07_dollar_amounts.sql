-- How much money customers say is at stake, from dollar figures written in the narrative.
SELECT
    product,
    CASE WHEN max_amount_mentioned < 100    THEN '1. Under $100'
         WHEN max_amount_mentioned < 1000   THEN '2. $100-999'
         WHEN max_amount_mentioned < 10000  THEN '3. $1,000-9,999'
         ELSE '4. $10,000+' END                    AS amount_band,
    count(*)                                       AS complaints,
    round(avg(monetary_relief::INT), 3)            AS monetary_relief_rate
FROM bank_complaints
WHERE max_amount_mentioned > 0
GROUP BY ALL
ORDER BY product, amount_band;
