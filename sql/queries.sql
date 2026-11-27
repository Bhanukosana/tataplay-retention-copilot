-- Part A queries. Only successful recharges are used unless a query says otherwise.
-- Each query starts with a "-- Qn" marker line so part_a_db.py can run them one by one.

-- Q1 revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr)             AS revenue,
       ROUND(AVG(r.amount_inr), 2)   AS avg_recharge,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2 subscribers who never successfully recharged
-- The 'success' filter is in the ON clause (not WHERE). In WHERE it would remove the
-- NULL rows we are trying to find and turn the LEFT JOIN back into an INNER JOIN.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3 ranking within a city
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4 running total for one subscriber
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
