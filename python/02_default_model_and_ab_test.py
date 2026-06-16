"""
Default Risk Model & A/B Test Statistical Analysis
- Logistic Regression and Decision Tree to predict 90-day default probability
- Two-proportion z-test on A/B experiment
- Customer LTV calculation
- Outputs JSON results consumed by the dashboard
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), "..", "dashboard")

print("Loading data...")
customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))
subscriptions = pd.read_csv(os.path.join(DATA_DIR, "subscriptions.csv"))
payments = pd.read_csv(os.path.join(DATA_DIR, "payments.csv"))
ab_test = pd.read_csv(os.path.join(DATA_DIR, "ab_test_assignments.csv"))

# === Build modeling dataset ===
print("\nBuilding feature set...")
df = customers.merge(subscriptions, on="customer_id", how="inner")
df = df[df["activated"] == 1].copy()
df["defaulted"] = df["defaulted"].fillna(0).astype(int)

# Encode categoricals
df["channel_paid"] = df["acquisition_channel"].isin(["paid_social", "paid_search"]).astype(int)
df["channel_referral"] = (df["acquisition_channel"] == "referral").astype(int)
df["is_thin_file"] = (df["credit_segment"] == "thin_file").astype(int)
df["is_subprime"] = (df["credit_segment"] == "subprime").astype(int)

features = [
    "age", "annual_income", "initial_credit_score", "dti_ratio",
    "months_credit_history", "has_prior_delinquency",
    "is_thin_file", "is_subprime", "channel_paid", "channel_referral"
]
target = "defaulted"

X = df[features].copy()
y = df[target].copy()

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# === Model 1: Logistic Regression ===
print("\n=== Training Logistic Regression ===")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logit = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
logit.fit(X_train_s, y_train)
logit_pred_proba = logit.predict_proba(X_test_s)[:, 1]
logit_auc = roc_auc_score(y_test, logit_pred_proba)
logit_ap = average_precision_score(y_test, logit_pred_proba)
print(f"Logistic Regression AUC: {logit_auc:.3f}")
print(f"Logistic Regression Avg Precision: {logit_ap:.3f}")

# Coefficients (odds ratios)
coef_df = pd.DataFrame({
    "feature": features,
    "coefficient": logit.coef_[0],
    "odds_ratio": np.exp(logit.coef_[0])
}).sort_values("odds_ratio", ascending=False)
print("\nLogistic Regression — Risk Drivers (odds ratio > 1 increases default risk):")
print(coef_df.to_string(index=False))

# === Model 2: Decision Tree ===
print("\n=== Training Decision Tree ===")
tree = DecisionTreeClassifier(
    max_depth=4, min_samples_leaf=80,
    class_weight="balanced", random_state=42
)
tree.fit(X_train, y_train)
tree_pred_proba = tree.predict_proba(X_test)[:, 1]
tree_auc = roc_auc_score(y_test, tree_pred_proba)
print(f"Decision Tree AUC: {tree_auc:.3f}")

# Feature importance
importance_df = pd.DataFrame({
    "feature": features,
    "importance": tree.feature_importances_
}).sort_values("importance", ascending=False)
print("\nDecision Tree — Feature Importance:")
print(importance_df.to_string(index=False))
print("\nDecision Tree Rules:\n", export_text(tree, feature_names=features, max_depth=3))

# === Risk segmentation ===
print("\n=== Risk Tier Segmentation ===")
df["pred_default_prob"] = logit.predict_proba(scaler.transform(df[features]))[:, 1]
# Use quantile-based tiers for balanced segmentation
df["risk_tier"] = pd.qcut(
    df["pred_default_prob"],
    q=[0, 0.5, 0.85, 1.0],
    labels=["Low", "Medium", "High"]
)
risk_summary = df.groupby("risk_tier", observed=True).agg(
    customers=("customer_id", "count"),
    actual_default_rate=("defaulted", "mean"),
    avg_predicted_prob=("pred_default_prob", "mean"),
    avg_score=("initial_credit_score", "mean"),
).round(3)
print(risk_summary)

# ============================================================
# A/B TEST STATISTICAL ANALYSIS
# ============================================================
print("\n=== A/B Test: Approval Policy Experiment ===")

# Approval rate test (full eligible population)
ab_full = ab_test[ab_test["ab_bucket"].isin(["control", "treatment"])].copy()
ctrl_total = (ab_full["ab_bucket"] == "control").sum()
trt_total = (ab_full["ab_bucket"] == "treatment").sum()
ctrl_approved = ab_full.loc[ab_full["ab_bucket"] == "control", "approved"].sum()
trt_approved = ab_full.loc[ab_full["ab_bucket"] == "treatment", "approved"].sum()

ctrl_approval_rate = ctrl_approved / ctrl_total
trt_approval_rate = trt_approved / trt_total
approval_lift_pp = (trt_approval_rate - ctrl_approval_rate) * 100
approval_lift_pct = ((trt_approval_rate - ctrl_approval_rate) / ctrl_approval_rate) * 100

# Two-proportion z-test
p_pool = (ctrl_approved + trt_approved) / (ctrl_total + trt_total)
se_approval = np.sqrt(p_pool * (1 - p_pool) * (1/ctrl_total + 1/trt_total))
z_approval = (trt_approval_rate - ctrl_approval_rate) / se_approval
p_approval = 2 * (1 - stats.norm.cdf(abs(z_approval)))

print(f"\n[ Approval Rate ]")
print(f"  Control:    {ctrl_approval_rate:.3%}  ({ctrl_approved:,}/{ctrl_total:,})")
print(f"  Treatment:  {trt_approval_rate:.3%}  ({trt_approved:,}/{trt_total:,})")
print(f"  Lift:       +{approval_lift_pp:.2f} pp  ({approval_lift_pct:+.1f}%)")
print(f"  z = {z_approval:.2f},  p = {p_approval:.6f}  ({'SIGNIFICANT' if p_approval < 0.05 else 'NOT SIGNIFICANT'} at α=0.05)")

# Default rate test (activated customers only)
active = subscriptions[(subscriptions["activated"] == 1) & subscriptions["ab_bucket"].isin(["control", "treatment"])].copy()
active["defaulted"] = active["defaulted"].fillna(0).astype(int)

ctrl_active = active[active["ab_bucket"] == "control"]
trt_active = active[active["ab_bucket"] == "treatment"]

ctrl_default_rate = ctrl_active["defaulted"].mean()
trt_default_rate = trt_active["defaulted"].mean()
default_lift_pp = (trt_default_rate - ctrl_default_rate) * 100

# z-test on default
p_def_pool = (ctrl_active["defaulted"].sum() + trt_active["defaulted"].sum()) / (len(ctrl_active) + len(trt_active))
se_def = np.sqrt(p_def_pool * (1 - p_def_pool) * (1/len(ctrl_active) + 1/len(trt_active)))
z_def = (trt_default_rate - ctrl_default_rate) / se_def if se_def > 0 else 0
p_def = 2 * (1 - stats.norm.cdf(abs(z_def))) if se_def > 0 else 1.0

print(f"\n[ Default Rate (activated customers) ]")
print(f"  Control:    {ctrl_default_rate:.3%}  ({ctrl_active['defaulted'].sum():,}/{len(ctrl_active):,})")
print(f"  Treatment:  {trt_default_rate:.3%}  ({trt_active['defaulted'].sum():,}/{len(trt_active):,})")
print(f"  Lift:       +{default_lift_pp:.2f} pp")
print(f"  z = {z_def:.2f},  p = {p_def:.4f}  ({'SIGNIFICANT' if p_def < 0.05 else 'NOT SIGNIFICANT'} at α=0.05)")

# Net revenue impact (per signup, projected annual)
def lifetime_value(df_subset, monthly_price=5.0, write_off_months=2):
    rev = (df_subset["months_active"] * monthly_price).sum()
    loss = (df_subset["defaulted"] * monthly_price * write_off_months).sum()
    return (rev - loss) / len(df_subset) if len(df_subset) > 0 else 0

ctrl_ltv = lifetime_value(ctrl_active)
trt_ltv = lifetime_value(trt_active)

# Using the bigger eligible population for revenue projection
ctrl_rev_per_signup = ctrl_ltv * (ctrl_active.shape[0] / ctrl_total) if ctrl_total > 0 else 0
trt_rev_per_signup = trt_ltv * (trt_active.shape[0] / trt_total) if trt_total > 0 else 0

# Project annual impact assuming 50K signups/yr in eligible segments
ANNUAL_ELIGIBLE_SIGNUPS = 50_000
projected_annual_lift = (trt_rev_per_signup - ctrl_rev_per_signup) * ANNUAL_ELIGIBLE_SIGNUPS

print(f"\n[ Revenue Impact ]")
print(f"  Control net rev / activated:   ${ctrl_ltv:.2f}")
print(f"  Treatment net rev / activated: ${trt_ltv:.2f}")
print(f"  Net rev / signup (control):    ${ctrl_rev_per_signup:.2f}")
print(f"  Net rev / signup (treatment):  ${trt_rev_per_signup:.2f}")
print(f"  Projected annual lift @ {ANNUAL_ELIGIBLE_SIGNUPS:,} signups: ${projected_annual_lift:,.0f}")

# === RECOMMENDATION ===
print(f"\n=== RECOMMENDATION ===")
if p_approval < 0.05 and projected_annual_lift > 0:
    print("ROLL OUT TREATMENT to all eligible signups.")
    print(f"  Approval lift: +{approval_lift_pp:.2f} pp (statistically significant)")
    print(f"  Default lift:  +{default_lift_pp:.2f} pp ({'sig' if p_def < 0.05 else 'not sig'})")
    print(f"  Projected annual revenue lift: ${projected_annual_lift:,.0f}")
elif p_approval < 0.05 and projected_annual_lift <= 0:
    print("DO NOT ROLL OUT — approvals up but net revenue down due to higher defaults.")
else:
    print("CONTINUE TESTING — results not yet conclusive.")

# === Save results JSON for dashboard ===
results = {
    "models": {
        "logistic_regression": {
            "auc": round(float(logit_auc), 3),
            "avg_precision": round(float(logit_ap), 3),
            "top_risk_drivers": coef_df.head(5).to_dict(orient="records"),
        },
        "decision_tree": {
            "auc": round(float(tree_auc), 3),
            "feature_importance": importance_df.to_dict(orient="records"),
        }
    },
    "risk_segmentation": risk_summary.reset_index().to_dict(orient="records"),
    "ab_test": {
        "approval": {
            "control_rate": round(float(ctrl_approval_rate), 4),
            "treatment_rate": round(float(trt_approval_rate), 4),
            "lift_pp": round(float(approval_lift_pp), 2),
            "lift_pct": round(float(approval_lift_pct), 1),
            "z_score": round(float(z_approval), 2),
            "p_value": round(float(p_approval), 6),
            "significant": bool(p_approval < 0.05),
        },
        "default": {
            "control_rate": round(float(ctrl_default_rate), 4),
            "treatment_rate": round(float(trt_default_rate), 4),
            "lift_pp": round(float(default_lift_pp), 2),
            "z_score": round(float(z_def), 2),
            "p_value": round(float(p_def), 4),
            "significant": bool(p_def < 0.05),
        },
        "revenue": {
            "control_net_rev_per_signup": round(float(ctrl_rev_per_signup), 2),
            "treatment_net_rev_per_signup": round(float(trt_rev_per_signup), 2),
            "projected_annual_lift_usd": round(float(projected_annual_lift), 0),
            "annual_signup_assumption": ANNUAL_ELIGIBLE_SIGNUPS,
        }
    }
}

# For dashboard — also export funnel/cohort/channel summaries
funnel_summary = customers.merge(ab_test, on="customer_id").merge(
    subscriptions[["customer_id", "activated", "defaulted", "months_active"]],
    on="customer_id", how="left"
)
funnel_summary["activated"] = funnel_summary["activated"].fillna(0).astype(int)
funnel_summary["defaulted"] = funnel_summary["defaulted"].fillna(0).astype(int)

funnel_by_segment = funnel_summary.groupby("credit_segment").agg(
    signups=("customer_id", "count"),
    approved=("approved", "sum"),
    activated=("activated", "sum"),
    defaulted=("defaulted", "sum"),
).reset_index().to_dict(orient="records")

results["funnel_by_segment"] = funnel_by_segment

# Channel performance
channel_perf = funnel_summary.groupby("acquisition_channel").agg(
    signups=("customer_id", "count"),
    activated=("activated", "sum"),
    defaulted=("defaulted", "sum"),
).reset_index()
channel_perf["activation_rate"] = (channel_perf["activated"] / channel_perf["signups"]).round(3)
channel_perf["default_rate"] = (channel_perf["defaulted"] / channel_perf["activated"].replace(0, np.nan)).round(3)
results["channel_performance"] = channel_perf.to_dict(orient="records")

# Payment miss rate by month
miss_by_month = payments.groupby("month_number").agg(
    total=("status", "count"),
    missed=("status", lambda x: (x == "missed").sum())
).reset_index()
miss_by_month["miss_rate"] = (miss_by_month["missed"] / miss_by_month["total"]).round(3)
results["payment_miss_by_month"] = miss_by_month.to_dict(orient="records")

with open(os.path.join(DASHBOARD_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)

print(f"\nResults saved to dashboard/results.json")
