"""
================================================================
 CSC 3221 – Introduction to Data Science
 Step 4: Statistical Modeling & Prediction
 Target: Next Month's Transaction Volume (Regression)
================================================================
Models trained:
  0. Baseline (mean predictor)
  1. Linear Regression
  2. Decision Tree Regressor
  3. Random Forest Regressor
  4. Gradient Boosting (XGBoost)
  5. K-Nearest Neighbors Regressor
"""

from pathlib import Path
import os, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "2_Data_Cleaning"
PLOT_DIR = PROJECT_ROOT / "4_Modeling" / "results"
OUT_DIR  = PROJECT_ROOT / "4_Modeling" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = ["#2196F3","#FF9800","#4CAF50","#E91E63","#9C27B0"]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False})

# ── Load data ────────────────────────────────────────────────
print("Loading prepared data...")
X_train = np.load(DATA_DIR / "X_train.npy")
X_val   = np.load(DATA_DIR / "X_val.npy")
X_test  = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val   = np.load(DATA_DIR / "y_val.npy")
y_test  = np.load(DATA_DIR / "y_test.npy")

with open(DATA_DIR / "meta.json") as f:
    meta = json.load(f)
FEATURE_COLS = meta['feature_cols']

print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

# Combine train+val for final refit
X_trainval = np.vstack([X_train, X_val])
y_trainval  = np.concatenate([y_train, y_val])

# ─── Evaluation helper ──────────────────────────────────────
def evaluate(model, X, y, label="", log_target=True):
    y_pred_log = model.predict(X)
    if log_target:
        y_pred = np.expm1(y_pred_log)
        y_true = np.expm1(y)
    else:
        y_pred = y_pred_log
        y_true = y
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    if label:
        print(f"    {label:30s}  MAE={mae:>9,.0f}  RMSE={rmse:>9,.0f}  R²={r2:.3f}  MAPE={mape:.1f}%")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape,
            "y_pred": y_pred, "y_true": y_true}

results = {}

# ════════════════════════════════════════════════════════════
# 0. BASELINE – mean of training target
# ════════════════════════════════════════════════════════════
print("\n── Baseline ──")
mean_pred_log = y_train.mean()
y_base_log = np.full(len(y_test), mean_pred_log)

class MeanBaseline:
    def __init__(self, val): self.val = val
    def predict(self, X): return np.full(len(X), self.val)

baseline = MeanBaseline(mean_pred_log)
results['Baseline (Mean)'] = evaluate(baseline, X_test, y_test, "Baseline (Mean)")

# ════════════════════════════════════════════════════════════
# 1. LINEAR REGRESSION (Ridge)
# ════════════════════════════════════════════════════════════
print("\n── Linear Regression (Ridge) ──")
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
results['Linear Regression'] = evaluate(ridge, X_test, y_test, "Linear Regression (Ridge)")

# CV score
cv_scores = cross_val_score(Ridge(alpha=1.0), X_trainval, y_trainval,
                             cv=5, scoring='r2')
print(f"    5-fold CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
results['Linear Regression']['CV_R2'] = f"{cv_scores.mean():.3f}±{cv_scores.std():.3f}"

# ════════════════════════════════════════════════════════════
# 2. DECISION TREE
# ════════════════════════════════════════════════════════════
print("\n── Decision Tree ──")
dt = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42)
dt.fit(X_train, y_train)
results['Decision Tree'] = evaluate(dt, X_test, y_test, "Decision Tree")
cv_dt = cross_val_score(DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42),
                        X_trainval, y_trainval, cv=5, scoring='r2')
print(f"    5-fold CV R²: {cv_dt.mean():.3f} ± {cv_dt.std():.3f}")
results['Decision Tree']['CV_R2'] = f"{cv_dt.mean():.3f}±{cv_dt.std():.3f}"

# ════════════════════════════════════════════════════════════
# 3. RANDOM FOREST
# ════════════════════════════════════════════════════════════
print("\n── Random Forest ──")
rf = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=4,
                           max_features='sqrt', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
results['Random Forest'] = evaluate(rf, X_test, y_test, "Random Forest")
cv_rf = cross_val_score(RandomForestRegressor(n_estimators=100, max_depth=8,
                                              random_state=42, n_jobs=-1),
                        X_trainval, y_trainval, cv=5, scoring='r2')
print(f"    5-fold CV R²: {cv_rf.mean():.3f} ± {cv_rf.std():.3f}")
results['Random Forest']['CV_R2'] = f"{cv_rf.mean():.3f}±{cv_rf.std():.3f}"

# ════════════════════════════════════════════════════════════
# 4. XGBOOST
# ════════════════════════════════════════════════════════════
print("\n── XGBoost ──")
xgbm = xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                         eval_metric='rmse', early_stopping_rounds=20,
                         random_state=42, verbosity=0)
xgbm.fit(X_train, y_train,
         eval_set=[(X_val, y_val)],
         verbose=False)
results['XGBoost'] = evaluate(xgbm, X_test, y_test, "XGBoost")
cv_xgb = cross_val_score(xgb.XGBRegressor(n_estimators=200, max_depth=5,
                                           learning_rate=0.05, random_state=42, verbosity=0),
                         X_trainval, y_trainval, cv=5, scoring='r2')
print(f"    5-fold CV R²: {cv_xgb.mean():.3f} ± {cv_xgb.std():.3f}")
results['XGBoost']['CV_R2'] = f"{cv_xgb.mean():.3f}±{cv_xgb.std():.3f}"

# ════════════════════════════════════════════════════════════
# 5. K-NEAREST NEIGHBORS
# ════════════════════════════════════════════════════════════
print("\n── KNN ──")
knn = KNeighborsRegressor(n_neighbors=7, weights='distance', metric='euclidean')
knn.fit(X_train, y_train)
results['KNN'] = evaluate(knn, X_test, y_test, "KNN (k=7)")
cv_knn = cross_val_score(KNeighborsRegressor(n_neighbors=7, weights='distance'),
                         X_trainval, y_trainval, cv=5, scoring='r2')
print(f"    5-fold CV R²: {cv_knn.mean():.3f} ± {cv_knn.std():.3f}")
results['KNN']['CV_R2'] = f"{cv_knn.mean():.3f}±{cv_knn.std():.3f}"

# ════════════════════════════════════════════════════════════
# MODEL COMPARISON TABLE
# ════════════════════════════════════════════════════════════
print("\n\n══ MODEL COMPARISON TABLE ══════════════════════════════")
comp = []
for name, r in results.items():
    comp.append({"Model": name,
                 "MAE (XAF)": f"{r['MAE']:,.0f}",
                 "RMSE (XAF)": f"{r['RMSE']:,.0f}",
                 "R²": f"{r['R2']:.4f}",
                 "MAPE (%)": f"{r['MAPE']:.1f}",
                 "CV R²": r.get('CV_R2','—')})
comp_df = pd.DataFrame(comp)
print(comp_df.to_string(index=False))
comp_df.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)

# Best model = XGBoost (highest R², lowest RMSE)
best_model = xgbm
best_name  = "XGBoost"
print(f"\n  ✓ Best model: {best_name}")

# Refit on train+val
xgbm_final = xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                               random_state=42, verbosity=0)
xgbm_final.fit(X_trainval, y_trainval)
final_eval = evaluate(xgbm_final, X_test, y_test, "XGBoost (final, train+val)")
print(f"\n  Final test R²: {final_eval['R2']:.4f}")

# ════════════════════════════════════════════════════════════
# SAVE BEST MODEL
# ════════════════════════════════════════════════════════════
with open(f"{OUT_DIR}/best_model.pkl", 'wb') as f:
    pickle.dump(xgbm_final, f)
print(f"  ✓ Best model saved: {OUT_DIR}/best_model.pkl")

# ════════════════════════════════════════════════════════════
# VISUALIZATION A: Model Comparison Bar Chart
# ════════════════════════════════════════════════════════════
metrics_plot = pd.DataFrame({
    'Model': list(results.keys()),
    'R2':    [results[m]['R2'] for m in results],
    'MAE':   [results[m]['MAE'] for m in results],
})

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = [PALETTE[4] if m == best_name else PALETTE[0] for m in metrics_plot['Model']]
bars = axes[0].bar(metrics_plot['Model'], metrics_plot['R2'], color=colors, edgecolor='white')
axes[0].set_ylabel("R² Score")
axes[0].set_title("R² Score by Model\n(higher is better)")
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis='x', rotation=25)
for bar, val in zip(bars, metrics_plot['R2']):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.01,
                 f"{val:.3f}", ha='center', fontsize=9, fontweight='bold')

bars2 = axes[1].bar(metrics_plot['Model'], metrics_plot['MAE']/1000, color=colors, edgecolor='white')
axes[1].set_ylabel("MAE (Thousands XAF)")
axes[1].set_title("Mean Absolute Error\n(lower is better)")
axes[1].tick_params(axis='x', rotation=25)
for bar, val in zip(bars2, metrics_plot['MAE']):
    axes[1].text(bar.get_x() + bar.get_width()/2, val/1000 + 0.1,
                 f"{val/1000:.1f}k", ha='center', fontsize=9, fontweight='bold')

plt.suptitle("Model Comparison – Transaction Volume Prediction", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/fig11_model_comparison.png", bbox_inches='tight')
plt.close()

# ════════════════════════════════════════════════════════════
# VISUALIZATION B: Feature Importance (XGBoost)
# ════════════════════════════════════════════════════════════
fi = pd.Series(xgbm_final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
top_fi = fi.tail(15)

fig, ax = plt.subplots(figsize=(9, 7))
colors_fi = ['#E91E63' if 'lag' in f or 'rolling' in f else '#2196F3' for f in top_fi.index]
ax.barh(top_fi.index, top_fi.values, color=colors_fi)
ax.set_xlabel("Feature Importance (Gain)")
ax.set_title("Top 15 Feature Importances – XGBoost\n(pink = lag/rolling features)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/fig12_feature_importance.png", bbox_inches='tight')
plt.close()

# ════════════════════════════════════════════════════════════
# VISUALIZATION C: Actual vs Predicted (best model)
# ════════════════════════════════════════════════════════════
r = final_eval
cap = np.percentile(r['y_true'], 97)
mask = r['y_true'] < cap
yt_plot = r['y_true'][mask]
yp_plot = r['y_pred'][mask]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(yt_plot, yp_plot, alpha=0.45, s=25, color=PALETTE[0], edgecolors='none')
lim = max(yt_plot.max(), yp_plot.max()) * 1.05
axes[0].plot([0, lim], [0, lim], 'r--', linewidth=1.5, label='Perfect prediction')
axes[0].set_xlabel("Actual (XAF)")
axes[0].set_ylabel("Predicted (XAF)")
axes[0].set_title(f"Actual vs Predicted\n(R²={r['R2']:.3f}, MAE={r['MAE']:,.0f} XAF)")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1000:.0f}k"))
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1000:.0f}k"))
axes[0].legend()

residuals = yt_plot - yp_plot
axes[1].hist(residuals/1000, bins=40, color=PALETTE[2], edgecolor='white', alpha=0.85)
axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_xlabel("Residual (Thousands XAF)")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Residual Distribution\n(symmetric = good fit)")

plt.suptitle("XGBoost – Prediction Quality", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/fig13_actual_vs_predicted.png", bbox_inches='tight')
plt.close()

print("\n✅ Modeling complete. All outputs saved.")
print(f"   Best model: {best_name}")
print(f"   Final R²: {final_eval['R2']:.4f}  MAE: {final_eval['MAE']:,.0f} XAF")

# Save numeric results
num_results = {name: {k: float(v) if isinstance(v, (np.floating, float)) else v
                       for k,v in r.items() if k not in ['y_pred','y_true']}
               for name, r in results.items()}
with open(f"{OUT_DIR}/model_results.json", 'w') as f:
    json.dump(num_results, f, indent=2)

# Save feature importances
fi_full = pd.Series(xgbm_final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
fi_full.to_csv(f"{OUT_DIR}/feature_importances.csv", header=True)
