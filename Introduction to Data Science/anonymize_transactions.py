# Define participant and third-party names for demo (expand as needed)
PARTICIPANT_NAMES = ["TOM THE CAT", "JERRY THE MOUSE"]
THIRD_PARTY_NAMES = ["BLANCHE NEIGE", "BAO2"]

import os
import re
import pandas as pd
from collections import defaultdict
import traceback

# Folder paths
INPUT_DIR = r"c:\Users\Nguend Arthur Johann\Desktop\Introduction to Data Science"
OUTPUT_DIR = os.path.join(INPUT_DIR, "anonymized result")
LOG_FILE = os.path.join(OUTPUT_DIR, "anonymize_log.txt")

# Regex patterns (customize as needed)
# Phone number: exactly 9 digits
PHONE_PATTERN = r"(\d{9})"
NAME_PATTERN = r"([A-Z][a-z]+(?: [A-Z][a-z]+)*)"  # Simple name pattern
AMOUNT_PATTERN = r"([0-9]+(?:[.,][0-9]{2,})?)"
TRANSACTION_ID_PATTERN = r"([A-Z0-9]{6,})"

# Anonymization maps
user_counter = {'count': 0}
user_id_map = {}

# Global file counter for UserXXX assignment
global_file_counter = {'count': 0}
def get_next_user_id():
    global_file_counter['count'] += 1
    return f"User{global_file_counter['count']:03d}"



# extract_info will use the file-specific user_id for all anonymization in that file

# Helper to find all names in a text using a robust pattern (all uppercase, or Title Case, or common patterns)

# Helper to find all names in a text using a robust pattern (all uppercase, or Title Case, or common patterns)
def find_names(text):
    # Match words with at least 2 parts, each starting with uppercase or all uppercase
    pattern = r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+|[A-Z]{2,}(?: [A-Z]{2,})*)\b"
    return re.findall(pattern, text)

# Helper to find likely owner names by context (par, de, à, pour, etc.)
def find_owner_candidates(series):
    import collections
    context_words = ["par", "de", "à", "pour", "from", "by", "to", "for"]
    name_counter = collections.Counter()
    for val in series.dropna():
        text = str(val)
        # Cherche les contextes
        for ctx in context_words:
            # Ex: par NOM, de NOM, à NOM, pour NOM
            matches = re.findall(rf"{ctx} ([A-Z][a-z]+(?: [A-Z][a-z]+)+|[A-Z]{{2,}}(?: [A-Z]{{2,}})*)", text)
            for m in matches:
                name_counter[m] += 1
    # Si rien trouvé, fallback sur la fréquence brute
    if not name_counter:
        for val in series.dropna():
            for name in find_names(str(val)):
                name_counter[name] += 1
    # Exclure Mr X, UserXXX
    filtered = {k: v for k, v in name_counter.items() if not k.lower().startswith('user') and k.lower() != 'mr x'}
    if filtered:
        return max(filtered, key=filtered.get)
    return None

def make_extract_info(file_user_id, owner_name):
    def extract_info(contenu):
        s = contenu
        # 1. Remplacement infaillible des numéros de téléphone (avec ou sans indicatif, séparateurs, etc.)
        def phone_replacer(match):
            return "X"*9
        # +237 6xxxxxxxx, +2376xxxxxxxx, 2376xxxxxxxx, 237 6xxxxxxxx
        s = re.sub(r"(\+237|237)[\s\-()]*(\d{3})[\s\-()]*(\d{3})[\s\-()]*(\d{3})", phone_replacer, s)
        # Standalone 9-digit numbers (not part of a longer number)
        s = re.sub(r"(?<!\d)(\d{9})(?!\d)", phone_replacer, s)

        # 2. Remplacement contextuel du propriétaire après 'Transfert de', 'par', 'effectué par', etc.
        # Patterns : Transfert de NOM, par NOM, effectué par NOM, etc.
        context_patterns = [
            r"(Transfert de|par|effectu[ée] par|retrait de|versement de|dépôt de|paiement de) ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)+|[A-Z]{2,}(?: [A-Z]{2,})*)"
        ]
        for pat in context_patterns:
            s = re.sub(pat, lambda m: f"{m.group(1)} {file_user_id}", s, flags=re.IGNORECASE)

        # 3. Remplacement des autres noms par Mr X (hors UserXXX déjà anonymisé)
        def name_replacer(match):
            val = match.group(0)
            if val.lower().startswith("user"):
                return val
            return "Mr X"
        s = re.sub(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+|[A-Z]{2,}(?: [A-Z]{2,})*)\b", name_replacer, s)
        return s
    return extract_info

def log_message(msg):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def process_file(filepath):
    # Assign a unique UserXXX for this file
    file_user_id = get_next_user_id()
    try:
        # Read the first 10 rows to search for the header
        preview = pd.read_excel(filepath, engine="openpyxl", nrows=10, header=None)
        header_row_idx = None
        for idx, row in preview.iterrows():
            normalized = [str(col).strip().lower() for col in row]
            if any(col in ["contenu", "content"] for col in normalized):
                header_row_idx = idx
                break
        if header_row_idx is None:
            log_message(f"No header row containing 'Contenu' or 'content' found in {filepath}. File skipped.")
            return
        # Read the file again, using the detected header row
        df = pd.read_excel(filepath, engine="openpyxl", header=header_row_idx)
    except Exception as e:
        log_message(f"Failed to read {filepath}: {e}")
        return

    normalized_columns = [col.strip().lower() for col in df.columns]
    log_message(f"Columns in {filepath}: {list(df.columns)}")

    # Helper to remove accents for robust matching
    import unicodedata
    def normalize(s):
        if not isinstance(s, str):
            return ''
        return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn').lower().replace(' ', '')

    # Chercher toute colonne contenant 'contenu' ou 'content' (insensible à la casse et aux accents)
    colname = None
    for col in df.columns:
        norm_col = normalize(col)
        if 'contenu' in norm_col or 'content' in norm_col:
            colname = col
            break
    if not colname:
        log_message(f"No column containing 'contenu' or 'content' found in {filepath}. Columns: {list(df.columns)}")
        return


    # Detect owner name by context (par, de, à, pour, etc.) or fallback to frequency
    owner_name = find_owner_candidates(df[colname])
    extract_info = make_extract_info(file_user_id, owner_name)

    try:
        # Anonymize in-place in the original column
        df[colname] = df[colname].apply(extract_info)
        # Remove 'Type' and 'telephone' columns if present
        for drop_col in ['Type', 'type', 'Telephone', 'telephone', 'Téléphone', 'téléphone']:
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])
        # Use the file's user_id for naming
        user_id_str = file_user_id
        base = os.path.basename(filepath)
        name, ext = os.path.splitext(base)
        outname = f"{user_id_str}_{name}_anonymized.xlsx"
        outpath = os.path.join(OUTPUT_DIR, outname)
        df.to_excel(outpath, index=False)
        log_message(f"Processed and saved: {outpath}")
    except Exception as e:
        log_message(f"Error processing {filepath}: {e}\n{traceback.format_exc()}")

def main():
    # Clear previous log
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("")
    for fname in os.listdir(INPUT_DIR):
        if fname.endswith('.xlsx') and 'anonymized' not in fname:
            fpath = os.path.join(INPUT_DIR, fname)
            process_file(fpath)

if __name__ == "__main__":
    main()
