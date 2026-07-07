import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────
# OUTPUT DIRECTORY (defined early so the Tee can use it)
# ─────────────────────────────────────────────
output_dir = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
os.makedirs(output_dir, exist_ok=True)

# ── Tee: write all print() output to console AND a .txt report ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
    def flush(self):
        for s in self.streams:
            s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(output_dir, f"merge_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Script           : merge_alir2024_with_trepar_steroidsonly.py\n")

# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
TREPAR_PATH = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/TreparSampleID_5.9.25.csv"
ALIR_PATH   = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/alirSampleID_5.6.24.xlsx"

trepar = pd.read_csv(TREPAR_PATH)
alir   = pd.read_excel(ALIR_PATH)

# ── Quick column audit ──
print("=" * 60)
print("COLUMN NAMES — verify before proceeding")
print("=" * 60)
print(f"\nTrepar columns:\n  {trepar.columns.tolist()}")
print(f"\nalir columns:\n  {alir.columns.tolist()}")
print("\n⚠️  Check above — update TREPAR_DATE_COL / ALIR_DATE_COL below if needed")
print("=" * 60 + "\n")

# ── Set your date column names here after checking the output above ──
TREPAR_DATE_COL = "StudyDate"   # <-- update if different
ALIR_DATE_COL   = "StudyDate"   # <-- update if different

# ─────────────────────────────────────────────
# 1. PREPROCESSING REPORT
# ─────────────────────────────────────────────
print("=" * 60)
print("PREPROCESSING REPORT")
print("=" * 60)

print("\n--- Trepar ---")
print(f"  Rows       : {trepar.shape[0]}")
print(f"  Columns    : {trepar.shape[1]}")
print(f"  Column list: {trepar.columns.tolist()}")
print(f"  Unique SubjectIDs: {trepar['SubjectID'].nunique()}")

print("\n--- alirSampleID ---")
print(f"  Rows       : {alir.shape[0]}")
print(f"  Columns    : {alir.shape[1]}")
print(f"  Column list: {alir.columns.tolist()}")
print(f"  Unique SubjectIDs: {alir['SubjectID'].nunique()}")

# ─────────────────────────────────────────────
# 2. OVERLAP / MISSINGNESS CHECK
# ─────────────────────────────────────────────
trepar[TREPAR_DATE_COL] = pd.to_datetime(trepar[TREPAR_DATE_COL], errors='coerce')
alir[ALIR_DATE_COL]     = pd.to_datetime(alir[ALIR_DATE_COL],     errors='coerce')

trepar_ids  = set(trepar['SubjectID'].dropna().unique())
alir_ids    = set(alir['SubjectID'].dropna().unique())

in_common   = trepar_ids & alir_ids
only_trepar = trepar_ids - alir_ids
only_alir   = alir_ids   - trepar_ids

print("\n--- SubjectID overlap ---")
print(f"  In both datasets : {len(in_common)}")
print(f"  Only in Trepar   : {len(only_trepar)}")
print(f"  Only in alir     : {len(only_alir)}")

if only_trepar:
    print(f"\n  SubjectIDs in Trepar but NOT alir (first 20):")
    print(f"  {sorted(only_trepar)[:20]}")

if only_alir:
    print(f"\n  SubjectIDs in alir but NOT Trepar (first 20):")
    print(f"  {sorted(only_alir)[:20]}")

# ─────────────────────────────────────────────
# 3. EXTRACT COVID PATIENTS + STEROID COLUMNS FROM ALIR
# ─────────────────────────────────────────────
alir['COVID'] = alir['COVID'].astype(str).str.strip().str.upper()

covid_alir = alir[alir['COVID'] == 'YES'].copy()

print("\n--- COVID patients in alir ---")
print(f"  COVID == YES   : {len(covid_alir)}")
print(f"  COVID == NO    : {(alir['COVID'] == 'NO').sum()}")
print(f"  COVID other/NaN: {(~alir['COVID'].isin(['YES','NO'])).sum()}")

alir_cols_to_keep = ['SubjectID', ALIR_DATE_COL, 'COVID', 'glucocorticoids', 'hydrocortisone']

missing_cols = [c for c in alir_cols_to_keep if c not in alir.columns]
if missing_cols:
    print(f"\n  ⚠️  These expected columns are MISSING from alir: {missing_cols}")
    alir_cols_to_keep = [c for c in alir_cols_to_keep if c in alir.columns]

alir_subset = alir[alir_cols_to_keep].copy()
alir_subset = alir_subset.rename(columns={
    'COVID'           : 'covid_alir_yn',
    'glucocorticoids' : 'alir_glucocorticoids',
    'hydrocortisone'  : 'alir_hydrocortisone',
})

alir_subset.loc[alir_subset['covid_alir_yn'] != 'YES', 'alir_glucocorticoids'] = np.nan
alir_subset.loc[alir_subset['covid_alir_yn'] != 'YES', 'alir_hydrocortisone']  = np.nan

print("\n--- Steroid value distribution in alir (COVID patients only) ---")
for col in ['alir_glucocorticoids', 'alir_hydrocortisone']:
    if col in alir_subset.columns:
        print(f"\n  {col}:")
        print(alir_subset[alir_subset['covid_alir_yn'] == 'YES'][col]
              .value_counts(dropna=False)
              .rename_axis('value')
              .reset_index(name='count')
              .to_string(index=False))

# ─────────────────────────────────────────────
# 4. MERGE INTO TREPAR
# ─────────────────────────────────────────────
trepar_merged = trepar.merge(
    alir_subset,
    left_on=['SubjectID', TREPAR_DATE_COL],
    right_on=['SubjectID', ALIR_DATE_COL],
    how='left'
)

print("\n" + "=" * 60)
print("POST-MERGE CHECK")
print("=" * 60)
print(f"\n  Trepar rows (before merge) : {trepar.shape[0]}")
print(f"  Trepar rows (after merge)  : {trepar_merged.shape[0]}")
print(f"  New columns added          : {[c for c in trepar_merged.columns if c not in trepar.columns]}")

matched = trepar_merged['covid_alir_yn'].notna().sum()
print(f"\n  Trepar rows matched to alir: {matched}")
print(f"  Trepar rows unmatched      : {trepar.shape[0] - matched}")

print("\n  covid_alir_yn breakdown in merged dataset:")
print(trepar_merged['covid_alir_yn']
      .value_counts(dropna=False)
      .rename_axis('value')
      .reset_index(name='count')
      .to_string(index=False))

for col in ['alir_glucocorticoids', 'alir_hydrocortisone']:
    if col in trepar_merged.columns:
        print(f"\n  {col} (COVID == YES rows only):")
        print(trepar_merged[trepar_merged['covid_alir_yn'] == 'YES'][col]
              .value_counts(dropna=False)
              .rename_axis('value')
              .reset_index(name='count')
              .to_string(index=False))

# ─────────────────────────────────────────────
# 5. BUILD covid_alir_steroid_or_no COLUMN
# ─────────────────────────────────────────────
def classify_covid_steroid(row):
    if row.get('covid_alir_yn') != 'YES':
        return np.nan
    gc = pd.to_numeric(row.get('alir_glucocorticoids'), errors='coerce')
    hc = pd.to_numeric(row.get('alir_hydrocortisone'),  errors='coerce')
    if gc == 1 or hc == 1:
        return 1
    if gc == 0 or hc == 0:
        return 0
    return np.nan

trepar_merged['covid_alir_steroid_or_no'] = trepar_merged.apply(classify_covid_steroid, axis=1)

print("\n--- covid_alir_steroid_or_no breakdown ---")
print(trepar_merged['covid_alir_steroid_or_no']
      .value_counts(dropna=False)
      .rename_axis('value')
      .reset_index(name='count')
      .to_string(index=False))

# ─────────────────────────────────────────────
# 6. SAVE OUTPUTS
# ─────────────────────────────────────────────

# 6a. Merged dataset
output_path = os.path.join(output_dir, "trepar_with_alir_steroids.csv")
trepar_merged.to_csv(output_path, index=False)
print(f"\nSaved merged dataset  : {output_path}")
print(f"    Final shape           : {trepar_merged.shape[0]} rows × {trepar_merged.shape[1]} columns")

# 6b. Unmatched rows audit
unmatched = trepar_merged[trepar_merged['covid_alir_yn'].isna()][['SubjectID', TREPAR_DATE_COL]].copy()
unmatched_path = os.path.join(output_dir, "unmatched_trepar_rows.csv")
unmatched.to_csv(unmatched_path, index=False)
print(f"\nSaved unmatched rows  : {unmatched_path}")
print(f"    Unmatched count       : {len(unmatched)}")

# 6c. Close report file and confirm
print(f"\n Saved report          : {report_path}")
report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\n All outputs saved to  : {output_dir}")