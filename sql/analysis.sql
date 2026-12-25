-- name: overall
SELECT COUNT(*) AS customers,
       SUM(churned) AS churned,
       ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
       ROUND(SUM(CASE WHEN churned = 1 THEN monthly_charges END), 0) AS monthly_revenue_lost,
       ROUND(100.0 * SUM(CASE WHEN churned = 1 THEN monthly_charges END) / SUM(monthly_charges), 1) AS revenue_lost_pct
FROM customers;

-- name: churn_by_contract
SELECT contract, COUNT(*) AS customers, ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customers
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: churn_by_tenure
WITH banded AS (
    SELECT churned,
           CASE WHEN tenure <= 6  THEN '0-6 months'
                WHEN tenure <= 12 THEN '7-12 months'
                WHEN tenure <= 24 THEN '13-24 months'
                WHEN tenure <= 48 THEN '25-48 months'
                ELSE '49+ months' END AS tenure_band,
           CASE WHEN tenure <= 6 THEN 1 WHEN tenure <= 12 THEN 2
                WHEN tenure <= 24 THEN 3 WHEN tenure <= 48 THEN 4 ELSE 5 END AS sort_key
    FROM customers
)
SELECT tenure_band, COUNT(*) AS customers, ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM banded
GROUP BY tenure_band, sort_key
ORDER BY sort_key;

-- name: churn_by_payment
SELECT payment_method, COUNT(*) AS customers, ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customers
GROUP BY payment_method
ORDER BY churn_rate_pct DESC;

-- name: riskiest_segments
-- Segments with at least 100 customers, ranked by revenue already lost.
WITH segments AS (
    SELECT contract, internet_service, tech_support,
           COUNT(*) AS customers,
           ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
           ROUND(SUM(churned * monthly_charges), 0) AS monthly_revenue_lost
    FROM customers
    GROUP BY contract, internet_service, tech_support
    HAVING COUNT(*) >= 100
)
SELECT RANK() OVER (ORDER BY monthly_revenue_lost DESC) AS loss_rank, *
FROM segments
ORDER BY loss_rank
LIMIT 5;
