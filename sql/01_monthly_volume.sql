-- How many complaints arrive each month, by product, and how many include a written story.
SELECT
    month,
    product,
    count(*)                                        AS complaints,
    count(*) FILTER (WHERE has_narrative)           AS with_narrative,
    round(avg(has_narrative::INT), 3)               AS narrative_share,
    round(avg(monetary_relief::INT), 3)             AS monetary_relief_rate
FROM bank_complaints
GROUP BY ALL
ORDER BY month, product;
