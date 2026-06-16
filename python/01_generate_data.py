"""
Synthetic Data Generator for Credit Builder Subscription Analytics
Mirrors a consumer fintech credit-builder product (e.g., Kikoff's $5/mo credit account):
  - Customer signups with demographic + financial profile
  - Subscription activation funnel
  - Monthly payment behavior
  - Default outcomes
  - A/B test assignment for approval policy experiment

Outputs four CSVs into /data:
  customers.csv
  subscriptions.csv
  payments.csv
  ab_test_assignments.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# Output dir
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_CUSTOMERS = 10_000
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 6, 30)
SUBSCRIPTION_PRICE = 5.00  # $5/month, mirrors Kikoff's credit account

# === 1. CUSTOMERS ===
print("Generating customers...")

states = ['CA', 'TX', 'FL', 'NY', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI', 'AZ', 'WA']
state_weights = [0.18, 0.12, 0.10, 0.09, 0.06, 0.06, 0.05, 0.05, 0.05, 0.04, 0.05, 0.04]
state_weights = np.array(state_weights) / sum(state_weights)

acquisition_channels = ['organic_search', 'paid_social', 'referral', 'paid_search', 'email', 'affiliate']
channel_weights = [0.30, 0.25, 0.15, 0.15, 0.08, 0.07]

customer_ids = [f"CUST{str(i).zfill(6)}" for i in range(1, N_CUSTOMERS + 1)]
signup_dates = [START_DATE + timedelta(days=int(np.random.uniform(0, 545))) for _ in range(N_CUSTOMERS)]

ages = np.clip(np.random.normal(32, 9, N_CUSTOMERS).astype(int), 18, 70)

# Initial credit score: skewed lower (credit-builder customers typically subprime)
# Mix of: thin file (no score), subprime (300-619), near-prime (620-680)
score_segment = np.random.choice(['thin_file', 'subprime', 'near_prime'], N_CUSTOMERS, p=[0.35, 0.45, 0.20])
initial_credit_scores = []
for seg in score_segment:
    if seg == 'thin_file':
        initial_credit_scores.append(0)  # No score
    elif seg == 'subprime':
        initial_credit_scores.append(int(np.clip(np.random.normal(550, 35), 300, 619)))
    else:
        initial_credit_scores.append(int(np.clip(np.random.normal(650, 18), 620, 680)))

# Annual income: log-normal, lower end
annual_income = np.clip(np.random.lognormal(10.6, 0.45, N_CUSTOMERS), 15000, 150000).astype(int)

# Existing debt-to-income ratio
dti_ratio = np.clip(np.random.beta(2.5, 5, N_CUSTOMERS), 0.05, 0.85)

# Months of credit history
months_credit_history = np.where(
    np.array(score_segment) == 'thin_file',
    np.random.randint(0, 6, N_CUSTOMERS),
    np.random.randint(6, 84, N_CUSTOMERS)
)

states_arr = np.random.choice(states, N_CUSTOMERS, p=state_weights)
channels = np.random.choice(acquisition_channels, N_CUSTOMERS, p=channel_weights)

# Has prior delinquency (correlates with subprime)
has_prior_delinquency = []
for seg in score_segment:
    if seg == 'subprime':
        has_prior_delinquency.append(np.random.choice([0, 1], p=[0.55, 0.45]))
    elif seg == 'thin_file':
        has_prior_delinquency.append(np.random.choice([0, 1], p=[0.85, 0.15]))
    else:
        has_prior_delinquency.append(np.random.choice([0, 1], p=[0.92, 0.08]))

customers = pd.DataFrame({
    'customer_id': customer_ids,
    'signup_date': signup_dates,
    'age': ages,
    'state': states_arr,
    'annual_income': annual_income,
    'initial_credit_score': initial_credit_scores,
    'credit_segment': score_segment,
    'dti_ratio': np.round(dti_ratio, 3),
    'months_credit_history': months_credit_history,
    'has_prior_delinquency': has_prior_delinquency,
    'acquisition_channel': channels,
})

# === 2. A/B TEST ASSIGNMENT ===
# Experiment: relaxed approval policy for subprime + thin_file customers
# Half got CONTROL (existing strict policy: only score >= 580 + low DTI)
# Half got TREATMENT (relaxed: score >= 520 OR thin_file with income > $25K + DTI < 0.45)
print("Assigning A/B test buckets...")

eligible_for_test = customers[customers['credit_segment'].isin(['subprime', 'thin_file'])].copy()
eligible_for_test['ab_bucket'] = np.random.choice(['control', 'treatment'], size=len(eligible_for_test), p=[0.5, 0.5])

# Approval logic
def is_approved(row):
    if row['ab_bucket'] == 'control':
        # Strict: score >= 580 AND dti < 0.40 AND income > 30000
        if row['initial_credit_score'] == 0:  # thin file: deny in control
            return 0
        return int(row['initial_credit_score'] >= 580 and row['dti_ratio'] < 0.40 and row['annual_income'] > 30000)
    else:
        # Relaxed: score >= 520 OR (thin_file with income > 25000 AND DTI < 0.45)
        if row['initial_credit_score'] == 0:
            return int(row['annual_income'] > 25000 and row['dti_ratio'] < 0.45)
        return int(row['initial_credit_score'] >= 520 and row['dti_ratio'] < 0.50 and row['annual_income'] > 22000)

eligible_for_test['approved'] = eligible_for_test.apply(is_approved, axis=1)

# Near-prime customers all auto-approved (not in test)
near_prime = customers[customers['credit_segment'] == 'near_prime'].copy()
near_prime['ab_bucket'] = 'not_in_test'
near_prime['approved'] = 1

ab_test = pd.concat([
    eligible_for_test[['customer_id', 'ab_bucket', 'approved']],
    near_prime[['customer_id', 'ab_bucket', 'approved']]
])

# === 3. SUBSCRIPTIONS ===
# Of approved customers, ~78% activate (complete signup, link bank, first payment)
print("Generating subscriptions...")

approved_customers = customers.merge(ab_test, on='customer_id')
approved_customers = approved_customers[approved_customers['approved'] == 1].copy()

# Activation rate varies slightly by segment (treatment thin_file activates a bit lower due to friction)
def activation_prob(row):
    base = 0.78
    if row['ab_bucket'] == 'treatment' and row['credit_segment'] == 'thin_file':
        base = 0.72
    if row['acquisition_channel'] == 'referral':
        base += 0.08
    if row['acquisition_channel'] == 'paid_social':
        base -= 0.04
    return min(0.95, max(0.40, base))

approved_customers['activated'] = approved_customers.apply(
    lambda r: int(np.random.random() < activation_prob(r)), axis=1
)

active_subs = approved_customers[approved_customers['activated'] == 1].copy()
active_subs['activation_date'] = active_subs['signup_date'].apply(
    lambda d: d + timedelta(days=int(np.random.uniform(0, 4)))
)

subscriptions = active_subs[['customer_id', 'signup_date', 'activation_date', 'ab_bucket', 'approved', 'activated']].copy()
subscriptions['monthly_price'] = SUBSCRIPTION_PRICE

# === 4. PAYMENTS & DEFAULT ===
# For each active sub, generate 1-15 monthly payment attempts
# Default = missing 2 consecutive payments
print("Generating payments and default outcomes...")

payments = []
defaults_log = []

for _, sub in subscriptions.iterrows():
    cust = customers[customers['customer_id'] == sub['customer_id']].iloc[0]
    activation = sub['activation_date']
    months_since = (END_DATE - activation).days // 30
    n_attempts = min(months_since, 15)
    if n_attempts < 1:
        continue

    # Base default probability per month (correlates with credit profile)
    if cust['credit_segment'] == 'thin_file':
        base_pd = 0.05
    elif cust['credit_segment'] == 'subprime':
        base_pd = 0.07 if cust['initial_credit_score'] >= 560 else 0.11
    else:
        base_pd = 0.025

    if cust['has_prior_delinquency']:
        base_pd += 0.04
    if cust['dti_ratio'] > 0.45:
        base_pd += 0.025
    if cust['annual_income'] < 25000:
        base_pd += 0.02

    # Treatment bucket has slightly higher default rate (because relaxed policy)
    if sub['ab_bucket'] == 'treatment':
        base_pd += 0.012

    consecutive_misses = 0
    defaulted = False
    default_month = None

    for month in range(1, n_attempts + 1):
        payment_date = activation + timedelta(days=30 * month)
        if payment_date > END_DATE:
            break

        if defaulted:
            break

        missed = np.random.random() < base_pd
        status = 'missed' if missed else 'paid'
        amount = 0.0 if missed else SUBSCRIPTION_PRICE

        payments.append({
            'customer_id': sub['customer_id'],
            'payment_date': payment_date,
            'month_number': month,
            'amount': amount,
            'status': status,
            'ab_bucket': sub['ab_bucket']
        })

        if missed:
            consecutive_misses += 1
            if consecutive_misses >= 2:
                defaulted = True
                default_month = month
        else:
            consecutive_misses = 0

    defaults_log.append({
        'customer_id': sub['customer_id'],
        'defaulted': int(defaulted),
        'default_month': default_month,
        'months_active': n_attempts if not defaulted else default_month,
    })

payments_df = pd.DataFrame(payments)
defaults_df = pd.DataFrame(defaults_log)

# Merge default flag into subscriptions
subscriptions = subscriptions.merge(defaults_df, on='customer_id', how='left')

# === SAVE ===
print("Saving CSVs...")
customers.to_csv(os.path.join(DATA_DIR, "customers.csv"), index=False)
subscriptions.to_csv(os.path.join(DATA_DIR, "subscriptions.csv"), index=False)
payments_df.to_csv(os.path.join(DATA_DIR, "payments.csv"), index=False)
ab_test.to_csv(os.path.join(DATA_DIR, "ab_test_assignments.csv"), index=False)

print(f"\n=== Generation Complete ===")
print(f"Customers: {len(customers):,}")
print(f"  Approved: {ab_test['approved'].sum():,}")
print(f"  Activated subscriptions: {len(subscriptions):,}")
print(f"  Total payments: {len(payments_df):,}")
print(f"  Defaults: {defaults_df['defaulted'].sum():,} ({defaults_df['defaulted'].mean()*100:.1f}%)")
print(f"\nA/B Test Summary (subprime + thin_file only):")
test_subs = subscriptions[subscriptions['ab_bucket'].isin(['control', 'treatment'])]
print(test_subs.groupby('ab_bucket').agg(
    n_active=('customer_id', 'count'),
    default_rate=('defaulted', 'mean'),
).round(3))
