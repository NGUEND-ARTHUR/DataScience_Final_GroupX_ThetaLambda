"""
Improved data extraction pipeline using Mobile_Money_Data_Extractor_V2 logic
Applied to all 52 anonymized Excel files
Produces a structured dataset with: Transaction_type, Direction, Amount, Currency,
New_balance, Operator — matching Dr. Fotsing's extractor design
"""
import os, re, hashlib
import pandas as pd
import numpy as np

INPUT_DIR  = "/home/claude/work/Anonymized excel files"
OUTPUT_DIR = "/home/claude/project_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Column aliases (FR / EN) ──────────────────────────────────
COL_ALIASES = {
    'date':      ['date'],
    'heure':     ['heure', 'time'],
    'direction': ['direction'],
    'contact':   ['contact'],
    'telephone': ['téléphone', 'telephone', 'phone'],
    'contenu':   ['contenu', 'content'],
    'type':      ['type'],
}

def normalize_columns(df):
    rename = {}
    for canonical, aliases in COL_ALIASES.items():
        for col in df.columns:
            if str(col).strip().lower() in aliases:
                rename[col] = canonical
                break
    return df.rename(columns=rename)

def load_file(path):
    for skip in range(6):
        try:
            df = pd.read_excel(path, skiprows=skip)
            cols_lower = [str(c).strip().lower() for c in df.columns]
            if any(c in cols_lower for c in ['date', 'contenu', 'content']):
                df = normalize_columns(df)
                if 'contenu' in df.columns:
                    df = df.dropna(subset=['contenu'], how='all')
                    df['contenu'] = df['contenu'].astype(str).str.replace('_x000d_', ' ').str.strip()
                return df
        except Exception:
            continue
    return None

# ── Operator detection ────────────────────────────────────────
def detect_operator(df):
    for col in ['contact', 'telephone']:
        if col in df.columns:
            sample = df[col].dropna().astype(str).str.lower()
            if sample.str.contains('orangemoney').any():
                return 'OrangeMoney'
            if sample.str.contains('mobilemoney').any():
                return 'MobileMoney'
    return 'Unknown'

# ── Balance filter (keep only financial SMS) ──────────────────
BALANCE_KEYWORDS = ['nouveau solde', 'nouveau solde est', 'new balance', 'your new balance']
BALANCE_RE = re.compile(r'(?:' + '|'.join(re.escape(k) for k in BALANCE_KEYWORDS) + r')', re.IGNORECASE)

# ── Amount extraction ─────────────────────────────────────────
AMOUNT_RE = re.compile(
    r'(?:montant[^:]*:\s*|(?<!solde\sest\s)de\s+|amount\s+|of\s+|recu\s+|received\s+)'
    r'(\d[\d\s,\.]*?)\s*(FCFA|XAF)', re.IGNORECASE)
AMOUNT_FALLBACK_RE = re.compile(r'(\d[\d\s]*?)\s*(FCFA|XAF)\b', re.IGNORECASE)

BALANCE_VAL_RE = re.compile(
    r'(?:votre\s+nouveau\s+solde\s+est\s+de\s+|your\s+new\s+balance\s+is\s+'
    r'|nouveau\s+solde\s+est\s+de\s*:?|new\s+balance\s+is\s*:?'
    r'|nouveau\s+solde\s*:?|new\s+balance\s*:?|solde\s*:?)\s*'
    r'(\d[\d\s,\.]*?)\s*(FCFA|XAF)', re.IGNORECASE)

def clean_amount(raw):
    if raw is None: return None
    cleaned = re.sub(r'[\s,]', '', str(raw))
    try: return float(cleaned)
    except: return None

def extract_amount(text):
    m = AMOUNT_RE.search(text)
    if m: return clean_amount(m.group(1)), m.group(2).upper()
    m = AMOUNT_FALLBACK_RE.search(text)
    if m: return clean_amount(m.group(1)), m.group(2).upper()
    return None, None

def extract_new_balance(text):
    m = BALANCE_VAL_RE.search(text)
    if m: return clean_amount(m.group(1)), m.group(2).upper()
    return None, None

def extract_fees(text):
    m = re.search(r'(?:frais|fees?)\s*[:\s]\s*(\d[\d\s,\.]*?)\s*(FCFA|XAF)', text, re.I)
    if m:
        v = clean_amount(m.group(1))
        return v if v is not None else 0.0
    return 0.0

# ── Transaction classification (from extractor V2) ────────────
TX_RULES = [
    ('retrait', 'OUT', [
        r"retrait\s+d'argent", r'retrait\s+de\s+\d',
        r'vous\s+avez\s+effectue\s+avec\s+succes\s+le\s+retrait',
        r'withdrawal\s+successful', r'cash\s+out',
    ]),
    ('depot', 'IN', [
        r'depot\s+effectue\s+par', r'deposit\s+made\s+by', r'deposit\s+to\s+your',
    ]),
    ('transfert', 'IN', [
        r'(transfert|transfer).*?(frais|fees?)\s*(:|(de)|was|is)?\s*0\s*(xaf|fcfa)',
        r'vous\s+avez\s+re[cç]u\s+\d', r'you\s+have\s+received\s+\d',
        r'has\s+been\s+added\s+to\s+your', r'adjustment\s+has\s+been\s+made',
    ]),
    ('transfert', 'OUT', [
        r'transfert\s+de\s+\d+\s*(fcfa|xaf)', r'transfert\s+de\s+\d+fcfa',
        r'transfer\s+of\s+\d', r'transfert.*effectue.*succes.*\d',
        r'transfert.*vers\s+\d',
    ]),
    ('paiement', 'OUT', [
        r'paiement\s+de\s+votre\s+facture', r'votre\s+paiement\s+de\s+\d',
        r'your\s+payment\s+of\s+\d', r'paiement.*reussi',
        r'payment.*successful', r'vous\s+venez\s+d.effectuer\s+un\s+paiement',
    ]),
    ('rechargement', 'OUT', [
        r'rechargement\s+reussi', r'top.?up\s+successful', r'recharge\s+successful',
    ]),
    ('airtime', 'OUT', [
        r'achete\s+avec\s+succes.*airtime', r'airtime.*transaction',
        r'paiement.*airtime', r'payment.*airtime',
        r'you\s+have\s+received.*airtime\s+from',
        r'vous\s+avez\s+re[cç]u.*airtime\s+de', r'recu.*xaf\s+airtime',
    ]),
    ('transaction', 'OUT', [
        r'une\s+transaction\s+de\s+\d', r'a\s+transaction\s+of\s+\d',
        r'transaction.*effectuee\s+par', r'transaction.*made\s+by',
    ]),
]

TX_RULES_COMPILED = [
    (t, d, [re.compile(p, re.IGNORECASE) for p in pats])
    for t, d, pats in TX_RULES
]

def classify_transaction(text):
    for tx_type, direction, patterns in TX_RULES_COMPILED:
        for pat in patterns:
            if pat.search(text):
                return tx_type, direction
    return 'autre', 'unknown'

# ── Process all files ─────────────────────────────────────────
print("Processing all 52 files with improved extractor...")
all_records = []
stats = []

all_xlsx = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.xlsx')])

for fname in all_xlsx:
    fpath = os.path.join(INPUT_DIR, fname)

    # Determine UserID
    if fname.startswith('User'):
        uid = fname.split('_')[0]
    elif 'anonymize_log' in fname:
        continue
    else:
        # Raw files — assign new IDs (User033–User042)
        idx = [f for f in all_xlsx if not f.startswith('User') and
               not 'anonymize_log' in f].index(fname)
        uid = f"User{33+idx:03d}"

    df = load_file(fpath)
    if df is None or 'contenu' not in df.columns:
        print(f"  SKIP {fname}")
        continue

    operator = detect_operator(df)
    total_msg = len(df)

    # Filter to balance-changing messages only
    mask = df['contenu'].apply(lambda x: bool(BALANCE_RE.search(str(x))))
    df_fin = df[mask].copy().reset_index(drop=True)

    for _, row in df_fin.iterrows():
        text = str(row['contenu'])
        tx_type, direction   = classify_transaction(text)
        amount, currency     = extract_amount(text)
        new_balance, bal_cur = extract_new_balance(text)
        fees                 = extract_fees(text)
        if currency is None and bal_cur: currency = bal_cur

        date_val = row.get('date', '')
        heure_val = row.get('heure', '')

        all_records.append({
            'UserID':           uid,
            'Date':             date_val,
            'Time':             heure_val,
            'Operator':         operator,
            'Transaction_type': tx_type,
            'Direction':        direction,
            'Amount':           amount,
            'Currency':         currency,
            'New_balance':      new_balance,
            'Fees':             fees,
            'Content':          text,
        })

    stats.append({'File': fname, 'UserID': uid, 'Total_MSG': total_msg,
                  'Financial': len(df_fin), 'Operator': operator})

df_all = pd.DataFrame(all_records)
df_all['Date'] = pd.to_datetime(df_all['Date'], errors='coerce')
df_all['Hour'] = pd.to_datetime(df_all['Time'].astype(str),
                                 format='%H:%M:%S', errors='coerce').dt.hour
df_all['DayOfWeek'] = df_all['Date'].dt.dayofweek
df_all['IsWeekend']  = (df_all['DayOfWeek'] >= 5).astype(int)
df_all['Month']      = df_all['Date'].dt.month
df_all['Year']       = df_all['Date'].dt.year
df_all['YearMonth']  = df_all['Date'].dt.to_period('M')

# Save
df_all.to_csv(f"{OUTPUT_DIR}/raw_data_structured.csv", index=False, encoding='utf-8-sig')
pd.DataFrame(stats).to_csv(f"{OUTPUT_DIR}/extraction_stats.csv", index=False)

print(f"\n✅ Extracted {len(df_all):,} financial records from {df_all['UserID'].nunique()} users")
print(f"\nTransaction type breakdown:")
print(df_all.groupby(['Transaction_type','Direction']).size().sort_values(ascending=False))
print(f"\nOperator breakdown:")
print(df_all['Operator'].value_counts())
print(f"\nUnclassified (autre): {(df_all['Transaction_type']=='autre').sum()}")
print(f"Amount extraction coverage: {df_all['Amount'].notna().mean()*100:.1f}%")
