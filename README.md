# Credit Builder Subscription Analytics

End-to-end product analytics project on a synthetic consumer fintech dataset modeled after a credit-builder subscription product (e.g., $5/month credit account with on-time payment reporting). Combines SQL analytics, statistical hypothesis testing, machine learning, and an interactive dashboard to answer one core product question:

> **Should we relax our approval policy to bring more thin-file and subprime customers into the funnel, and what's the projected revenue and risk impact?**

**Stack:** Python (pandas, scikit-learn, scipy.stats) · SQL · D3.js · Statistical Inference · A/B Testing

**Link:** https://shobithabhaskar18.github.io/credit-builder-analytics/index.html 

---

## Business Problem

Credit-builder subscription products serve customers who are typically thin-file (no credit history) or subprime (FICO < 620) — segments that traditional underwriting often denies. Loosening approval criteria expands the addressable market but introduces default risk. The product question is not just "can we approve more people" but "**does the incremental revenue from new approvals exceed the incremental write-off losses?**"

This project simulates a real product experiment: a relaxed approval policy A/B tested against the existing strict policy on 8,000+ thin-file and subprime signups.

---

## What This Project Does

| Layer | Description |
|---|---|
| **Data Generation** | Generates 10,000 customers with realistic credit profiles, subscription funnel, monthly payment behavior, and default outcomes |
| **SQL Analytics** | 8 production-grade queries covering approval funnel, A/B test summary, cohort retention, channel efficiency, payment miss rate, default risk by segment, revenue impact, and geographic concentration |
| **Statistical Analysis** | Two-proportion z-tests on approval and default rates with proper p-value calculation; LTV-based net revenue projection |
| **ML Models** | Logistic Regression (AUC 0.78) and Decision Tree default risk classifiers with interpretable feature importance and odds ratios |
| **Risk Tiering** | Quantile-based segmentation of activated customers into Low / Medium / High risk tiers with calibrated default rates |
| **Dashboard** | Interactive D3.js dashboard surfacing recommendation, KPIs, A/B charts, funnel by segment, risk tiers, and channel performance |

---

## Key Results

### A/B Test: Relaxed Approval Policy

| Metric | Control | Treatment | Lift | Significance |
|---|---|---|---|---|
| Approval rate | 5.79% | 60.95% | **+55.16 pp** | p < 0.001 ✓ |
| Default rate (activated) | 4.95% | 6.42% | +1.48 pp | p = 0.43 (NS) |
| Net revenue per signup | $1.81 | $18.32 | **+$16.51** | — |

### Recommendation: ROLL OUT TREATMENT

Approval rate increased significantly with no statistically meaningful increase in default rate. **Projected annual revenue lift at 50K eligible signups: $825,442.**

### Default Risk Model

Logistic Regression on 3,591 activated customers achieved **AUC 0.779** for predicting 90-day default.

**Top risk drivers (odds ratio, OR > 1 increases default risk):**
| Feature | Odds Ratio | Interpretation |
|---|---|---|
| has_prior_delinquency | 1.57 | Prior delinquency raises default odds 57% |
| is_subprime | 1.57 | Subprime segment raises odds 57% |
| dti_ratio | 1.03 | Each unit of DTI raises odds slightly |
| initial_credit_score | 0.17 | Higher score sharply lowers default odds |

### Risk Tier Calibration

| Tier | Customers | Predicted Default | Actual Default |
|---|---|---|---|
| Low | 1,796 | 22.7% | **1.4%** |
| Medium | 1,256 | 48.5% | **4.2%** |
| High | 539 | 77.3% | **13.4%** |

The model separates risk cleanly — High tier defaults at **9.6× the rate** of Low tier.

---

## Project Structure

```
credit-builder-analytics/
├── data/                            # Generated CSVs
│   ├── customers.csv
│   ├── subscriptions.csv
│   ├── payments.csv
│   └── ab_test_assignments.csv
├── python/
│   ├── 01_generate_data.py          # Synthetic data generator
│   └── 02_default_model_and_ab_test.py  # ML + statistical analysis
├── sql/
│   └── analytics_queries.sql        # 8 analytical queries
├── dashboard/
│   ├── index.html                   # D3.js interactive dashboard
│   └── results.json                 # Output consumed by dashboard
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scipy scikit-learn statsmodels
```

### 2. Generate synthetic data
```bash
python python/01_generate_data.py
```

### 3. Run modeling and A/B test
```bash
python python/02_default_model_and_ab_test.py
```

### 4. Open the dashboard
```bash
cd dashboard
python -m http.server 8000
# Open http://localhost:8000 in browser
```

---

## Methodology Notes

### A/B Test Statistical Approach
- **Two-proportion z-test** for approval rate and default rate comparisons
- α = 0.05 significance threshold
- Pooled variance for proportion comparison
- Approval rate analyzed on full eligible population (8,056 signups); default rate on activated subset (2,050 customers) since defaults can only occur after activation

### Default Risk Model
- Logistic Regression with `class_weight="balanced"` to handle 4.4% positive class imbalance
- Decision Tree (max_depth=4, min_samples_leaf=80) for interpretable rules
- Stratified 75/25 train/test split
- Features include credit segment, DTI, income, channel, demographic, and credit history signals

### LTV / Net Revenue Calculation
```
net_revenue_per_activated = (months_active × $5) − (defaulted × $5 × 2_month_writeoff)
net_revenue_per_signup = net_revenue_per_activated × activation_rate
projected_annual_lift = (treatment_rev − control_rev) × 50,000_signups
```

---

## What Each Stakeholder Would Do With This

| Stakeholder | Action |
|---|---|
| **Product** | Roll out relaxed policy; build approval-rate dashboard for ongoing monitoring |
| **Risk** | Use Logistic Regression scores to set credit limits for High tier; review prior-delinquency customers for additional verification |
| **Marketing** | Reallocate spend toward referral channel (highest activation, lowest default) |
| **Finance** | Reflect $825K/yr lift in next quarterly forecast; budget for $13K incremental write-offs |
| **Customer Success** | Watch payment miss rate spike at month 3 — design proactive outreach for high-risk customers between months 2 and 4 |

---

## Limitations & Honest Caveats

- Data is synthetic and calibrated to mirror published consumer credit benchmarks (default rates, DTI distributions, FICO segments); not real customer data
- Default outcome simulation uses a probabilistic model with realistic but not ground-truth correlations
- A/B test power was sufficient for approval rate but underpowered for detecting small default rate differences — in production we'd run for 3–6 months to gain power
- LTV calculation assumes 2-month write-off horizon; production model would extend to recovery curves
