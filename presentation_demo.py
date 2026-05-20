#!/usr/bin/env python
"""PRESENTATION WALKTHROUGH: Mobile Money Transaction Prediction Project"""

import pandas as pd
import json
import sys

print("=" * 90)
print(" " * 20 + "PRESENTATION DEMO: Mobile Money Prediction")
print("=" * 90)

# ============================================================================
# STEP 1: SHOW DATA QUALITY
# ============================================================================
print("\n" + "=" * 90)
print("STEP 1: DATA COLLECTION & QUALITY CHECK")
print("=" * 90)

quality_issues = {
    "Dataset Overview": {
        "Total Records": "12,624 transactions",
        "Unique Users": "42 users",
        "Date Range": "Dec 2021 - Mar 2026",
        "Operators": "MTN MoMo (57.9%), Orange Money (42.1%)"
    },
    "Data Quality Issues Found": {
        "Missing New_Balance": "6,111 (48.4%) - IMPUTED",
        "Impossible Amounts": "545 (4.3%) - DELETED",
        "Outliers (IQR x 1.5)": "1,923 (15.9%) - WINSORIZED",
        "Duplicates": "0 (0.0%) - None",
        "Remaining PII": "0 (0.0%) - Fully anonymized"
    }
}

for section, data in quality_issues.items():
    print(f"\n{section}:")
    for key, value in data.items():
        print(f"  • {key}: {value}")

# ============================================================================
# STEP 2: SHOW CLEANING & FEATURES
# ============================================================================
print("\n\n" + "=" * 90)
print("STEP 2: DATA CLEANING & FEATURE ENGINEERING")
print("=" * 90)

print("\nInput: raw_data_structured.csv -> 12,624 transactions")
print("Output: monthly_features.csv -> 43 engineered features")

features = {
    "Lagged Features": ["lag_1_amount", "lag_2_amount", "lag_3_amount"],
    "Rolling Averages": ["rolling_3_amount", "rolling_6_amount", "rolling_12_amount"],
    "User Behavior": ["user_segment", "unique_txn_types", "avg_transaction_amount"],
    "Temporal": ["seasonal_month", "is_weekend", "day_of_month"],
    "Transaction Stats": ["tx_count", "transfer_pct", "payment_pct", "fee_ratio"],
    "Volatility": ["std_daily_amount", "coefficient_variation"]
}

print("\nFeature Categories Created:")
for category, items in features.items():
    print(f"\n  {category}:")
    for item in items:
        print(f"    * {item}")

# ============================================================================
# STEP 3: SHOW EDA INSIGHTS
# ============================================================================
print("\n\n" + "=" * 90)
print("STEP 3: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 90)

with open('3_EDA/key_insights.json', 'r', encoding='utf-8') as f:
    insights = json.load(f)

print("\n7 KEY INSIGHTS FROM THE DATA:")
for num, (key, insight) in enumerate(insights.items(), 1):
    print(f"\n  {num}. {insight}")

# ============================================================================
# STEP 4: SHOW MODEL COMPARISON
# ============================================================================
print("\n\n" + "=" * 90)
print("STEP 4: MACHINE LEARNING MODELING")
print("=" * 90)

models_df = pd.read_csv('4_Modeling/results/model_comparison.csv')
print("\nModel Performance Comparison (on Test Set):")
print("-" * 90)
print(models_df.to_string(index=False))

print("\n\nWINNER: XGBoost (Gradient Boosting)")
print("  Reason: Best balance across MAE, RMSE, and R-squared")
print("  Test R-squared: 0.22 (explains 22% of variance)")
print("  Test MAE: 89,748 XAF (average prediction error)")

# ============================================================================
# SHOW FEATURE IMPORTANCE
# ============================================================================
print("\n\n" + "=" * 90)
print("TOP PREDICTIVE FEATURES (XGBoost)")
print("=" * 90)

feat_imp = pd.read_csv('4_Modeling/results/feature_importances.csv')
print("\nTop 10 Features by Importance:")
print("-" * 90)
print(feat_imp.head(10).to_string(index=False))

print("\n\n" + "=" * 90)
print("FILES GENERATED & READY FOR DEPLOYMENT")
print("=" * 90)

outputs = {
    "Trained Model": "best_model.pkl (668 MB) - Ready to predict new data",
    "Model Metrics": "model_results.json - Detailed performance stats",
    "Feature Importances": "feature_importances.csv - What drives predictions",
    "Visualizations": "15 PNG charts - Results to present/publish",
    "Report Data": "descriptive_stats.csv, key_insights.json - Analysis results"
}

for name, desc in outputs.items():
    print(f"  * {name:25} -> {desc}")

print("\n" + "=" * 90)
print("PRESENTATION COMPLETE - READY TO DEFEND YOUR PROJECT!")
print("=" * 90)
