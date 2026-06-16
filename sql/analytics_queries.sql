-- ============================================================
-- Credit Builder Subscription Analytics — SQL Layer
-- 8 production-grade queries for product, growth, and risk analytics
-- Mirrors questions a Kikoff Data Scientist would answer
-- ============================================================

-- ------------------------------------------------------------
-- 1. APPROVAL FUNNEL BY CREDIT SEGMENT
-- Question: How does the approval funnel look across segments?
-- Used by: Growth, Underwriting
-- ------------------------------------------------------------
WITH funnel AS (
    SELECT
        c.credit_segment,
        COUNT(DISTINCT c.customer_id) AS signups,
        SUM(ab.approved) AS approved,
        SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END) AS activated
    FROM customers c
    LEFT JOIN ab_test_assignments ab ON c.customer_id = ab.customer_id
    LEFT JOIN subscriptions s ON c.customer_id = s.customer_id
    GROUP BY c.credit_segment
)
SELECT
    credit_segment,
    signups,
    approved,
    activated,
    ROUND(100.0 * approved / NULLIF(signups, 0), 2) AS approval_rate_pct,
    ROUND(100.0 * activated / NULLIF(approved, 0), 2) AS activation_rate_pct,
    ROUND(100.0 * activated / NULLIF(signups, 0), 2) AS overall_conversion_pct
FROM funnel
ORDER BY signups DESC;


-- ------------------------------------------------------------
-- 2. A/B TEST RESULTS — APPROVAL POLICY EXPERIMENT
-- Question: Did the relaxed approval policy increase approvals
--           without unacceptably raising default rate?
-- Used by: Product, Risk, Leadership
-- ------------------------------------------------------------
SELECT
    ab.ab_bucket,
    COUNT(DISTINCT ab.customer_id) AS test_population,
    SUM(ab.approved) AS approved_count,
    ROUND(100.0 * SUM(ab.approved) / COUNT(DISTINCT ab.customer_id), 2) AS approval_rate_pct,
    SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END) AS activated_count,
    SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END) AS default_count,
    ROUND(100.0 * SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END), 0), 2) AS default_rate_pct,
    ROUND(SUM(CASE WHEN s.activated = 1 THEN s.months_active * 5.0 ELSE 0 END), 2) AS gross_revenue_usd
FROM ab_test_assignments ab
LEFT JOIN subscriptions s ON ab.customer_id = s.customer_id
WHERE ab.ab_bucket IN ('control', 'treatment')
GROUP BY ab.ab_bucket;


-- ------------------------------------------------------------
-- 3. MONTHLY COHORT RETENTION
-- Question: What does retention look like by signup cohort?
-- Used by: Product, Growth (Customer Lifecycle)
-- ------------------------------------------------------------
WITH cohorts AS (
    SELECT
        customer_id,
        STRFTIME('%Y-%m', activation_date) AS cohort_month,
        months_active
    FROM subscriptions
    WHERE activated = 1
)
SELECT
    cohort_month,
    COUNT(*) AS cohort_size,
    SUM(CASE WHEN months_active >= 1 THEN 1 ELSE 0 END) AS retained_m1,
    SUM(CASE WHEN months_active >= 3 THEN 1 ELSE 0 END) AS retained_m3,
    SUM(CASE WHEN months_active >= 6 THEN 1 ELSE 0 END) AS retained_m6,
    ROUND(100.0 * SUM(CASE WHEN months_active >= 3 THEN 1 ELSE 0 END) / COUNT(*), 2) AS m3_retention_pct,
    ROUND(100.0 * SUM(CASE WHEN months_active >= 6 THEN 1 ELSE 0 END) / COUNT(*), 2) AS m6_retention_pct
FROM cohorts
GROUP BY cohort_month
ORDER BY cohort_month;


-- ------------------------------------------------------------
-- 4. ACQUISITION CHANNEL EFFICIENCY
-- Question: Which channels deliver highest activation
--           AND lowest default risk?
-- Used by: Marketing, Finance
-- ------------------------------------------------------------
SELECT
    c.acquisition_channel,
    COUNT(DISTINCT c.customer_id) AS signups,
    SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END) AS activations,
    ROUND(100.0 * SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END)
        / COUNT(DISTINCT c.customer_id), 2) AS activation_rate_pct,
    SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END) AS defaults,
    ROUND(100.0 * SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END), 0), 2) AS default_rate_pct,
    ROUND(AVG(CASE WHEN s.activated = 1 THEN s.months_active END), 2) AS avg_months_active
FROM customers c
LEFT JOIN subscriptions s ON c.customer_id = s.customer_id
GROUP BY c.acquisition_channel
ORDER BY activation_rate_pct DESC;


-- ------------------------------------------------------------
-- 5. PAYMENT BEHAVIOR — MISS RATE BY MONTH NUMBER
-- Question: When in the customer lifecycle do payments fail most?
-- Used by: Risk, Customer Success
-- ------------------------------------------------------------
SELECT
    month_number,
    COUNT(*) AS total_attempts,
    SUM(CASE WHEN status = 'missed' THEN 1 ELSE 0 END) AS missed_payments,
    ROUND(100.0 * SUM(CASE WHEN status = 'missed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS miss_rate_pct
FROM payments
GROUP BY month_number
ORDER BY month_number;


-- ------------------------------------------------------------
-- 6. DEFAULT RISK BY CREDIT SEGMENT × DTI BUCKET
-- Question: Where are the highest-risk customer pockets?
-- Used by: Risk Modeling, Underwriting
-- ------------------------------------------------------------
WITH segments AS (
    SELECT
        c.customer_id,
        c.credit_segment,
        CASE
            WHEN c.dti_ratio < 0.20 THEN '1_low'
            WHEN c.dti_ratio < 0.35 THEN '2_med'
            WHEN c.dti_ratio < 0.50 THEN '3_high'
            ELSE '4_very_high'
        END AS dti_bucket,
        s.activated,
        s.defaulted
    FROM customers c
    JOIN subscriptions s ON c.customer_id = s.customer_id
    WHERE s.activated = 1
)
SELECT
    credit_segment,
    dti_bucket,
    COUNT(*) AS active_customers,
    SUM(defaulted) AS defaults,
    ROUND(100.0 * SUM(defaulted) / COUNT(*), 2) AS default_rate_pct
FROM segments
GROUP BY credit_segment, dti_bucket
ORDER BY credit_segment, dti_bucket;


-- ------------------------------------------------------------
-- 7. REVENUE IMPACT OF A/B TEST (PROJECTED ANNUAL)
-- Question: What's the dollar impact of rolling out treatment?
-- Used by: Leadership, Finance
-- ------------------------------------------------------------
WITH bucket_metrics AS (
    SELECT
        ab.ab_bucket,
        COUNT(DISTINCT ab.customer_id) AS test_pop,
        SUM(CASE WHEN s.activated = 1 THEN s.months_active * 5.0 ELSE 0 END) AS gross_rev,
        SUM(CASE WHEN s.defaulted = 1 THEN 5.0 * 2 ELSE 0 END) AS write_off_loss
    FROM ab_test_assignments ab
    LEFT JOIN subscriptions s ON ab.customer_id = s.customer_id
    WHERE ab.ab_bucket IN ('control', 'treatment')
    GROUP BY ab.ab_bucket
)
SELECT
    ab_bucket,
    test_pop,
    ROUND(gross_rev, 2) AS gross_revenue_usd,
    ROUND(write_off_loss, 2) AS write_off_loss_usd,
    ROUND(gross_rev - write_off_loss, 2) AS net_revenue_usd,
    ROUND((gross_rev - write_off_loss) / NULLIF(test_pop, 0), 4) AS net_rev_per_signup
FROM bucket_metrics;


-- ------------------------------------------------------------
-- 8. TOP STATES BY ACTIVATION & DEFAULT
-- Question: Where do we have geographic concentration risk?
-- Used by: Risk, Geo Strategy
-- ------------------------------------------------------------
SELECT
    c.state,
    COUNT(DISTINCT c.customer_id) AS signups,
    SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END) AS active,
    SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END) AS defaults,
    ROUND(100.0 * SUM(CASE WHEN s.defaulted = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END), 0), 2) AS default_rate_pct
FROM customers c
LEFT JOIN subscriptions s ON c.customer_id = s.customer_id
GROUP BY c.state
HAVING SUM(CASE WHEN s.activated = 1 THEN 1 ELSE 0 END) > 50
ORDER BY signups DESC
LIMIT 10;
