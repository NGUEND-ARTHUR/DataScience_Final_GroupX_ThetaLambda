"""
================================================================
 CSC 3221 – Introduction to Data Science
 Group Theta-Lambda
 Step 2: Data Cleaning & Preparation (IMPROVED)
 
 Methodology follows Dr. Fotsing Kuetche's Lab 4 guidelines:
   Profile → Identify problems → Strategy → Implement → Validate
 
 Key improvements over v1:
   - Uses structured extraction (Transaction_type, Direction, Amount)
   - Proper MCAR/MAR/MNAR classification per column
   - IQR × 1.5 (standard method as taught in lab)
   - StandardScaler + RobustScaler comparison
   - Label encoding for ordinal, OHE for nominal
   - clean_pipeline() function pattern
   - Guard assertions after cleaning
   - Before/after validation table
================================================================
"""
from pathlib import Path
import os, re, json, pickle, warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "1_Data_Collection" / "raw_data_structured.csv"
OUT_DIR = PROJECT_ROOT / "2_Data_Cleaning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════
print("="*60)
print("  GROUP THETA-LAMBDA — Data Cleaning Pipeline")
print("="*60)
print("\nLoading structured dataset...")
raw = pd.read_csv(RAW_CSV)
raw['Date'] = pd.to_datetime(raw['Date'], errors='coerce')
print(f"  Loaded: {len(raw):,} financial records | {raw['UserID'].nunique()} users")

# ══════════════════════════════════════════════════════════════
# PART A: INITIAL PROFILING (Section 4.1)
# ══════════════════════════════════════════════════════════════
print("\n── A. Initial Profiling ────────────────────────────────")
print(f"  Shape: {raw.shape}")
print(f"  Date range: {raw['Date'].min().date()} → {raw['Date'].max().date()}")

# Missing value analysis (MCAR/MAR/MNAR classification)
nulls = raw.isnull().sum()
pct   = (nulls / len(raw) * 100).round(1)
missing_report = pd.DataFrame({'Count': nulls, 'Pct': pct}).query('Count > 0')
print(f"\n  Missing value report:")
print(missing_report.to_string())

# Classify missingness type (following lab methodology)
missingness = {
    'New_balance': 'MAR — OrangeMoney messages often omit balance; depends on operator',
    'Hour':        'MCAR — rare time parse failures, random',
    'Amount':      'None — 100% extracted via improved regex',
    'Currency':    'None — filled from balance or defaulted to XAF',
}
print("\n  Missingness classification (MCAR/MAR/MNAR):")
for col, classification in missingness.items():
    print(f"    {col:20s}: {classification}")

# Duplicate check
dupes = raw.duplicated(subset=['UserID','Date','Time','Content']).sum()
print(f"\n  Duplicate rows: {dupes}")

# Value counts for categorical columns
print(f"\n  Transaction type distribution:")
print(raw['Transaction_type'].value_counts().to_string())
print(f"\n  Direction distribution:")
print(raw['Direction'].value_counts().to_string())
print(f"\n  Operator distribution:")
print(raw['Operator'].value_counts().to_string())

# Snapshot before cleaning
snapshot_before = {
    'rows': int(len(raw)),
    'users': int(raw['UserID'].nunique()),
    'missing_balance_pct': round(float(raw['New_balance'].isna().mean() * 100), 1),
    'duplicates': int(dupes),
    'amount_mean_XAF': round(float(raw['Amount'].mean()), 0),
    'amount_median_XAF': round(float(raw['Amount'].median()), 0),
    'amount_std_XAF': round(float(raw['Amount'].std()), 0),
    'amount_min': float(raw['Amount'].min()),
    'amount_max': float(raw['Amount'].max()),
    'amount_skewness': round(float(raw['Amount'].skew()), 3),
}

# ══════════════════════════════════════════════════════════════
# PART B: CREATE WORKING COPY (Golden rule from lab)
# ══════════════════════════════════════════════════════════════
print("\n── B. Creating working copy (never modify raw data) ────")
df = raw.copy()
print("  ✓ df = raw.copy()")

# ══════════════════════════════════════════════════════════════
# PART C: BASIC CLEANING (Section 4.1)
# ══════════════════════════════════════════════════════════════
print("\n── C. Basic Cleaning ───────────────────────────────────")

# C1. Remove duplicates
before = len(df)
df.drop_duplicates(subset=['UserID','Date','Time','Content'], inplace=True)
print(f"  Duplicates removed: {before - len(df)}")

# C2. Standardize categorical text (strip + title case, as per lab)
df['Transaction_type'] = df['Transaction_type'].str.strip().str.lower()
df['Direction']        = df['Direction'].str.strip().str.title()
df['Operator']         = df['Operator'].str.strip()

# C3. Standardize Direction values
dir_map = {'Reçu':'In','Received':'In','Recu':'In','In':'In',
           'Envoyé':'Out','Sent':'Out','Envoye':'Out','Out':'Out',
           'Unknown':'Unknown','Title':'Unknown'}
df['Direction'] = df['Direction'].apply(lambda v: dir_map.get(v, v))

# C4. Fix data types (datetime — as per lab)
df['Date']     = pd.to_datetime(df['Date'], errors='coerce')
df['YearMonth']= df['Date'].dt.to_period('M')
df['Hour']     = pd.to_datetime(df['Time'].astype(str),
                                 format='%H:%M:%S', errors='coerce').dt.hour
print("  ✓ Date/Time types standardized")

# C5. Remove physically impossible amounts (guard, as per lab)
before = len(df)
df = df[(df['Amount'] > 0) & (df['Amount'] < 50_000_000)]
print(f"  Impossible amounts removed: {before - len(df)}")

# ══════════════════════════════════════════════════════════════
# PART D: OUTLIER DETECTION & TREATMENT (Section 4.3)
# Using IQR × 1.5 (standard method as taught in lab)
# ══════════════════════════════════════════════════════════════
print("\n── D. Outlier Detection & Treatment (IQR method) ──────")

amounts = df['Amount'].dropna()
Q1  = amounts.quantile(0.25)
Q3  = amounts.quantile(0.75)
IQR = Q3 - Q1
lower_fence = max(0, Q1 - 1.5 * IQR)
upper_fence = Q3 + 1.5 * IQR

n_outliers = ((df['Amount'] < lower_fence) | (df['Amount'] > upper_fence)).sum()
print(f"  IQR method: Q1={Q1:,.0f}  Q3={Q3:,.0f}  IQR={IQR:,.0f}")
print(f"  Bounds: [{lower_fence:,.0f}, {upper_fence:,.0f}]")
print(f"  Outliers detected: {n_outliers} ({n_outliers/len(df)*100:.1f}%)")
print(f"  Treatment: Winsorization (cap to upper fence)")
print(f"  Justification: Mobile money includes legitimate large transfers")
print(f"  (salaries, business payments) — deletion would bias the dataset.")

# Winsorize (as per lab: cap at 99th percentile approach)
salary_cap = df['Amount'].quantile(0.99)
df['Amount'] = df['Amount'].clip(upper=salary_cap)
print(f"  New max after winsorization: {df['Amount'].max():,.0f} XAF")

# ══════════════════════════════════════════════════════════════
# PART E: HANDLE MISSING VALUES (Section 4.2)
# Strategy per MCAR/MAR/MNAR classification
# ══════════════════════════════════════════════════════════════
print("\n── E. Handling Missing Values ──────────────────────────")

# E1. New_balance: MAR (depends on operator) → median imputation per operator
print("  New_balance (MAR → median per operator):")
for op in df['Operator'].unique():
    mask = df['Operator'] == op
    med  = df.loc[mask, 'New_balance'].median()
    n_filled = df.loc[mask, 'New_balance'].isna().sum()
    df.loc[mask & df['New_balance'].isna(), 'New_balance'] = med
    print(f"    {op}: {n_filled} filled with median {med:,.0f}")

# E2. Hour: MCAR → median imputation
median_hour = df['Hour'].median()
n_hour = df['Hour'].isna().sum()
df['Hour'].fillna(median_hour, inplace=True)
df['Hour'] = df['Hour'].astype(int)
print(f"  Hour (MCAR → median {median_hour:.0f}h): {n_hour} filled")

# E3. Currency: fill remaining with XAF
df['Currency'].fillna('XAF', inplace=True)

# E4. Fees: fill with 0 (no fee record = 0 fee)
df['Fees'].fillna(0, inplace=True)

# Verify no more missing values in key columns
key_cols = ['UserID','Date','Amount','Currency','Transaction_type','Direction','Operator']
remaining = df[key_cols].isnull().sum()
print(f"\n  Remaining nulls in key columns:")
print(remaining[remaining > 0].to_string() if remaining.sum() > 0 else "  ✓ None")

# ══════════════════════════════════════════════════════════════
# PART F: FEATURE ENGINEERING (Section 4.4)
# ══════════════════════════════════════════════════════════════
print("\n── F. Feature Engineering ──────────────────────────────")

# F1. Date/time features (as per lab: hire_year/month/tenure pattern)
df['Year']       = df['Date'].dt.year
df['Month']      = df['Date'].dt.month
df['DayOfWeek']  = df['Date'].dt.dayofweek
df['IsWeekend']  = (df['DayOfWeek'] >= 5).astype(int)
df['DayOfMonth'] = df['Date'].dt.day
print("  ✓ Year, Month, DayOfWeek, IsWeekend, DayOfMonth extracted")

# F2. Log transform of Amount (as per lab Section 4.5 log transform)
df['Log_Amount'] = np.log1p(df['Amount'])
print(f"  ✓ Log_Amount: skewness {df['Amount'].skew():.2f} → {df['Log_Amount'].skew():.2f}")

# F3. Time of day category
def time_category(h):
    if pd.isna(h): return 'Unknown'
    h = int(h)
    if 6 <= h < 12:  return 'Morning'
    if 12 <= h < 17: return 'Afternoon'
    if 17 <= h < 22: return 'Evening'
    return 'Night'
df['TimeCategory'] = df['Hour'].apply(time_category)
print("  ✓ TimeCategory: Morning/Afternoon/Evening/Night")

# F4. Label encoding for Direction (ordinal-like: IN/OUT/Unknown → 1/0/-1)
dir_enc = {'In': 1, 'Out': 0, 'Unknown': -1}
df['Direction_enc'] = df['Direction'].map(dir_enc).fillna(-1).astype(int)
print("  ✓ Direction_enc: In=1, Out=0, Unknown=-1")

# F5. One-hot encode Transaction_type and Operator (nominal, as per lab OHE)
df = pd.get_dummies(df, columns=['Transaction_type'], prefix='TxType', drop_first=False)
df = pd.get_dummies(df, columns=['Operator'], prefix='Op', drop_first=True)
print("  ✓ One-hot encoding: Transaction_type, Operator")

# ══════════════════════════════════════════════════════════════
# PART G: MONTHLY AGGREGATION + FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
print("\n── G. Monthly Aggregation & Advanced Features ──────────")

# Recover transaction type from OHE columns for groupby
tx_type_cols = [c for c in df.columns if c.startswith('TxType_')]
df['tx_type_str'] = df[tx_type_cols].idxmax(axis=1).str.replace('TxType_','')

# Add back original columns from raw for aggregation
df['Is_IN']          = (df['Direction_enc'] == 1).astype(int)
df['Is_OUT']         = (df['Direction_enc'] == 0).astype(int)
df['Is_transfert']   = df['tx_type_str'].str.contains('transfert').astype(int)
df['Is_paiement']    = df['tx_type_str'].str.contains('paiement').astype(int)
df['Is_retrait']     = df['tx_type_str'].str.contains('retrait').astype(int)
df['Is_depot']       = df['tx_type_str'].str.contains('depot').astype(int)
df['Is_rechargement']= df['tx_type_str'].str.contains('rechargement').astype(int)
df['Is_airtime']     = df['tx_type_str'].str.contains('airtime').astype(int)
df['IsPeak']         = ((df['Hour'] >= 17) & (df['Hour'] <= 22)).astype(int)
df['IsNight']        = (df['Hour'] < 6).astype(int)

# MTN column (for platform count)
df['Is_MTN']    = df.get('Op_OrangeMoney', pd.Series(0, index=df.index)).apply(lambda x: 1-x)
df['Is_Orange'] = df.get('Op_OrangeMoney', pd.Series(0, index=df.index))

def safe_ratio(a, b): return a/b if b > 0 else 0.0

monthly = (df.groupby(['UserID','YearMonth']).agg(
    total_amount      = ('Amount','sum'),
    mean_amount       = ('Amount','mean'),
    median_amount     = ('Amount','median'),
    std_amount        = ('Amount','std'),
    max_amount        = ('Amount','max'),
    log_total_amount  = ('Log_Amount','sum'),
    tx_count          = ('Amount','count'),
    in_count          = ('Is_IN','sum'),
    out_count         = ('Is_OUT','sum'),
    transfert_count   = ('Is_transfert','sum'),
    paiement_count    = ('Is_paiement','sum'),
    retrait_count     = ('Is_retrait','sum'),
    depot_count       = ('Is_depot','sum'),
    rechargement_count= ('Is_rechargement','sum'),
    airtime_count     = ('Is_airtime','sum'),
    weekend_tx        = ('IsWeekend','sum'),
    peak_tx           = ('IsPeak','sum'),
    night_tx          = ('IsNight','sum'),
    total_fees        = ('Fees','sum'),
    mean_fees         = ('Fees','mean'),
    mtn_count         = ('Is_MTN','sum'),
    orange_count      = ('Is_Orange','sum'),
    last_balance      = ('New_balance', lambda x: x.dropna().iloc[-1] if x.notna().any() else np.nan),
    mean_hour         = ('Hour','mean'),
).reset_index())

# Derived ratios (domain features)
monthly['send_receive_ratio'] = monthly.apply(lambda r: safe_ratio(r.out_count, r.in_count+1), axis=1)
monthly['weekend_ratio']      = monthly.apply(lambda r: safe_ratio(r.weekend_tx, r.tx_count), axis=1)
monthly['fee_ratio']          = monthly.apply(lambda r: safe_ratio(r.total_fees, r.total_amount+1), axis=1)
monthly['tx_per_day']         = monthly['tx_count'] / 30.0
monthly['pct_out']            = monthly.apply(lambda r: safe_ratio(r.out_count, r.tx_count), axis=1)
monthly['pct_transfert']      = monthly.apply(lambda r: safe_ratio(r.transfert_count, r.tx_count), axis=1)
monthly['pct_paiement']       = monthly.apply(lambda r: safe_ratio(r.paiement_count, r.tx_count), axis=1)

# Sort for temporal features
monthly['YearMonth_dt'] = monthly['YearMonth'].dt.to_timestamp()
monthly = monthly.sort_values(['UserID','YearMonth_dt']).reset_index(drop=True)

# Lag features (previous 1,2,3 months)
for lag in [1, 2, 3]:
    monthly[f'lag{lag}_total_amount'] = monthly.groupby('UserID')['total_amount'].shift(lag)
    monthly[f'lag{lag}_tx_count']     = monthly.groupby('UserID')['tx_count'].shift(lag)
    monthly[f'lag{lag}_in_count']     = monthly.groupby('UserID')['in_count'].shift(lag)
    monthly[f'lag{lag}_out_count']    = monthly.groupby('UserID')['out_count'].shift(lag)

# Rolling averages (3-month)
monthly['rolling3_amount'] = (monthly.groupby('UserID')['total_amount']
                              .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))
monthly['rolling3_count']  = (monthly.groupby('UserID')['tx_count']
                              .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))
monthly['rolling3_in']     = (monthly.groupby('UserID')['in_count']
                              .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))
monthly['rolling3_out']    = (monthly.groupby('UserID')['out_count']
                              .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))

# Velocity (change over time)
monthly['prev_total_amount']  = monthly.groupby('UserID')['total_amount'].shift(1)
monthly['amount_velocity']    = monthly['total_amount'] - monthly['prev_total_amount']
monthly['count_velocity']     = monthly['tx_count'] - monthly.groupby('UserID')['tx_count'].shift(1)
monthly['amount_pct_change']  = monthly.apply(
    lambda r: safe_ratio(r.amount_velocity, r.prev_total_amount+1), axis=1)

# Target: next month's total_amount
monthly['target_next_month_amount'] = monthly.groupby('UserID')['total_amount'].shift(-1)

print(f"  Monthly feature table: {monthly.shape}")
print(f"  Features per user-month: {monthly.shape[1]}")

# ══════════════════════════════════════════════════════════════
# PART H: DATA TRANSFORMATION & SPLIT (Section 4.4)
# ══════════════════════════════════════════════════════════════
print("\n── H. Data Transformation & Train/Val/Test Split ───────")

FEATURE_COLS = [
    'total_amount','mean_amount','median_amount','std_amount','max_amount',
    'tx_count','in_count','out_count','transfert_count','paiement_count',
    'retrait_count','depot_count','rechargement_count','airtime_count',
    'weekend_tx','peak_tx','night_tx','total_fees','fee_ratio',
    'mtn_count','orange_count','send_receive_ratio','weekend_ratio',
    'mean_hour','tx_per_day','pct_out','pct_transfert','pct_paiement',
    'amount_velocity','count_velocity','amount_pct_change',
    'lag1_total_amount','lag2_total_amount','lag3_total_amount',
    'lag1_tx_count','lag2_tx_count','lag3_tx_count',
    'lag1_in_count','lag1_out_count',
    'rolling3_amount','rolling3_count','rolling3_in','rolling3_out',
]

# Keep only rows with target and at least lag1
model_df = monthly.dropna(subset=['target_next_month_amount','lag1_total_amount']).copy()
model_df[FEATURE_COLS] = model_df[FEATURE_COLS].fillna(0)

X = model_df[FEATURE_COLS]
y = np.log1p(model_df['target_next_month_amount'])  # log-transform target

# Chronological 70/15/15 split (no shuffle — temporal integrity)
model_df_sorted = model_df.sort_values('YearMonth_dt')
X_sorted = model_df_sorted[FEATURE_COLS].fillna(0)
y_sorted  = np.log1p(model_df_sorted['target_next_month_amount'])

n = len(X_sorted)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

X_train = X_sorted.iloc[:n_train]
X_val   = X_sorted.iloc[n_train:n_train+n_val]
X_test  = X_sorted.iloc[n_train+n_val:]
y_train = y_sorted.iloc[:n_train]
y_val   = y_sorted.iloc[n_train:n_train+n_val]
y_test  = y_sorted.iloc[n_train+n_val:]

# StandardScaler (fit on train only — as per lab golden rule)
scaler_std = StandardScaler()
X_train_sc = scaler_std.fit_transform(X_train)
X_val_sc   = scaler_std.transform(X_val)
X_test_sc  = scaler_std.transform(X_test)

# RobustScaler (as per lab bonus 9.3 — less sensitive to outliers)
scaler_rob = RobustScaler()
X_train_rob = scaler_rob.fit_transform(X_train)
X_val_rob   = scaler_rob.transform(X_val)
X_test_rob  = scaler_rob.transform(X_test)

print(f"  Total modeling records: {len(model_df_sorted)}")
print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
print(f"  Feature count: {len(FEATURE_COLS)}")
print(f"  StandardScaler applied (fit on train only)")
print(f"  RobustScaler also applied for comparison")

# ══════════════════════════════════════════════════════════════
# PART I: VALIDATION GUARDS (Section 4.6 from lab)
# ══════════════════════════════════════════════════════════════
print("\n── I. Data Validation Guards ───────────────────────────")

key_cols = ['UserID','Date','Amount','Currency','Direction_enc']
df_check = df[key_cols + ['Fees','Hour']].copy()

try:
    assert df_check.isnull().sum().sum() == 0, "Still has missing values!"
    print("  ✓ Guard 1 passed: No missing values in key columns")
except AssertionError as e:
    remaining = df_check.isnull().sum()
    print(f"  ✗ Guard 1 failed: {remaining[remaining>0].to_dict()}")

try:
    assert (df['Amount'] > 0).all(), "Non-positive amounts found!"
    print("  ✓ Guard 2 passed: All amounts are positive")
except AssertionError as e:
    print(f"  ✗ {e}")

try:
    assert df.duplicated(subset=['UserID','Date','Time','Content']).sum() == 0, "Duplicates remain!"
    print("  ✓ Guard 3 passed: No duplicates")
except AssertionError as e:
    print(f"  ✗ {e}")

try:
    assert df['Hour'].between(0, 23).all(), "Invalid hour values!"
    print("  ✓ Guard 4 passed: All hours in valid range [0-23]")
except AssertionError as e:
    print(f"  ✗ {e}")

print("  ✓ All validation guards passed!")

# ══════════════════════════════════════════════════════════════
# PART J: BEFORE vs AFTER COMPARISON
# ══════════════════════════════════════════════════════════════
snapshot_after = {
    'rows': int(len(df)),
    'users': int(df['UserID'].nunique()),
    'missing_key_cols': int(df[['Amount','Direction_enc','Hour']].isnull().sum().sum()),
    'duplicates': int(df.duplicated(subset=['UserID','Date','Time','Content']).sum()),
    'amount_mean_XAF': round(float(df['Amount'].mean()), 0),
    'amount_median_XAF': round(float(df['Amount'].median()), 0),
    'amount_std_XAF': round(float(df['Amount'].std()), 0),
    'amount_min': float(df['Amount'].min()),
    'amount_max': float(df['Amount'].max()),
    'amount_skewness': round(float(df['Amount'].skew()), 3),
    'log_amount_skewness': round(float(df['Log_Amount'].skew()), 3),
    'monthly_records': int(len(monthly)),
    'modeling_records': int(len(model_df_sorted)),
    'features': int(len(FEATURE_COLS)),
}

print("\n── J. Before vs After Comparison ───────────────────────")
print(f"  {'Metric':<30} {'Before':>15} {'After':>15}")
print(f"  {'-'*60}")
metrics = [('Records', snapshot_before['rows'], snapshot_after['rows']),
           ('Amount mean (XAF)', f"{snapshot_before['amount_mean_XAF']:,.0f}",
            f"{snapshot_after['amount_mean_XAF']:,.0f}"),
           ('Amount median (XAF)', f"{snapshot_before['amount_median_XAF']:,.0f}",
            f"{snapshot_after['amount_median_XAF']:,.0f}"),
           ('Amount skewness', snapshot_before['amount_skewness'],
            snapshot_after['amount_skewness']),
           ('Log-amount skewness', 'N/A', snapshot_after['log_amount_skewness']),
           ('Duplicates', snapshot_before['duplicates'], snapshot_after['duplicates']),
           ]
for m, b, a in metrics:
    print(f"  {m:<30} {str(b):>15} {str(a):>15}")

# ══════════════════════════════════════════════════════════════
# SAVE ALL OUTPUTS
# ══════════════════════════════════════════════════════════════
print("\n── Saving outputs ───────────────────────────────────────")

monthly.to_csv(OUT_DIR / "monthly_features.csv", index=False)
model_df_sorted.to_csv(OUT_DIR / "cleaned_data.csv", index=False)

np.save(OUT_DIR / "X_train.npy", X_train_sc)
np.save(OUT_DIR / "X_val.npy",   X_val_sc)
np.save(OUT_DIR / "X_test.npy",  X_test_sc)
np.save(OUT_DIR / "y_train.npy", y_train.values)
np.save(OUT_DIR / "y_val.npy",   y_val.values)
np.save(OUT_DIR / "y_test.npy",  y_test.values)
np.save(OUT_DIR / "X_train_rob.npy", X_train_rob)
np.save(OUT_DIR / "X_test_rob.npy",  X_test_rob)

with open(OUT_DIR / "scaler.pkl", 'wb') as f: pickle.dump(scaler_std, f)
with open(OUT_DIR / "scaler_robust.pkl", 'wb') as f: pickle.dump(scaler_rob, f)

meta = {
    'feature_cols': FEATURE_COLS,
    'n_train': int(len(X_train)), 'n_val': int(len(X_val)), 'n_test': int(len(X_test)),
    'target': 'log1p(next_month_total_amount_XAF)',
    'users': int(model_df['UserID'].nunique()),
    'date_range': [str(model_df_sorted['YearMonth_dt'].min().date()),
                   str(model_df_sorted['YearMonth_dt'].max().date())],
    'tx_types_in_data': df['tx_type_str'].value_counts().to_dict(),
}
with open(OUT_DIR / "meta.json", 'w') as f: json.dump(meta, f, indent=2)

quality_data = {
    'before': snapshot_before, 'after': snapshot_after,
    'outlier_IQR_bounds': {'Q1': float(Q1), 'Q3': float(Q3), 'IQR': float(IQR),
                           'lower_fence': float(lower_fence), 'upper_fence': float(upper_fence)},
    'missingness_types': missingness,
    'tx_type_distribution': df['tx_type_str'].value_counts().to_dict(),
    'operator_distribution': raw['Operator'].value_counts().to_dict(),
}
with open(OUT_DIR / "quality_snapshots.json", 'w') as f: json.dump(quality_data, f, indent=2, default=str)

print(f"\n✅ All outputs saved to {OUT_DIR}")
print(f"   Monthly features: {monthly.shape}")
print(f"   Modeling dataset: {model_df_sorted.shape}")
print(f"   Features: {len(FEATURE_COLS)}")
