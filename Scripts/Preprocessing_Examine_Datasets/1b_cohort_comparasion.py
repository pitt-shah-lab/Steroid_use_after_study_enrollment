import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MERGED_PATH = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/trepar_with_alir_steroids.csv"
OUTPUT_DIR  = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Tee: print to console AND save .txt report ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"cohort_steroid_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Script           : cohort_steroid_exploration.py\n")

# ─────────────────────────────────────────────
# 0. LOAD MERGED DATASET
# ─────────────────────────────────────────────
df = pd.read_csv(MERGED_PATH, low_memory=False)
TOTAL_ROWS     = len(df)
TOTAL_SUBJECTS = df['SubjectID'].nunique()

print(f"Loaded merged dataset: {TOTAL_ROWS} rows x {df.shape[1]} columns")
print(f"Total unique SubjectIDs: {TOTAL_SUBJECTS}")

# ── FIX: VasopressorsOnSampleDay1 is 'yes'/'no' string -> convert to 1/0 ──
df['VasopressorsOnSampleDay1'] = (
    df['VasopressorsOnSampleDay1']
    .astype(str).str.strip().str.lower()
    .map({'yes': 1, 'no': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
)

# ── helper: unique-patient level counts ──
def subject_counts(df, col, label=None):
    s = df.groupby('SubjectID')[col].apply(
        lambda x: pd.to_numeric(x, errors='coerce').max()
    )
    yes     = (s == 1).sum()
    no      = (s == 0).sum()
    missing = s.isna().sum()
    total   = yes + no + missing
    tag     = label or col
    chk     = 'OK' if total == TOTAL_SUBJECTS else 'MISMATCH'
    print(f"\n  {tag}")
    print(f"    Yes (1)   : {yes:>5}")
    print(f"    No  (0)   : {no:>5}")
    print(f"    Missing   : {missing:>5}")
    print(f"    ─────────────────────────")
    print(f"    Total pts : {total:>5}  (expected {TOTAL_SUBJECTS}) {chk}")
    return yes, no, missing

# ─────────────────────────────────────────────
# 1. SCAN FOR STEROID-RELATED COLUMNS
#    Use specific keywords to avoid false positives like Glucose
# ─────────────────────────────────────────────
steroid_keywords      = ['glucocorticoid', 'hydrocortisone', 'cortisone',
                         'corticosteroid', 'predni', 'dexameth', 'methylpred']
steroid_cols          = [c for c in df.columns
                         if any(kw in c.lower() for kw in steroid_keywords)]

print("\n" + "=" * 60)
print("STEROID-RELATED COLUMNS FOUND IN DATASET")
print("=" * 60)
print(f"  Found {len(steroid_cols)} column(s): {steroid_cols}\n")
for col in steroid_cols:
    print(f"  {col}:")
    print(f"    dtype  : {df[col].dtype}")
    vc = pd.to_numeric(df[col], errors='coerce').value_counts(dropna=False)
    print(f"    values : {vc.to_dict()}")
    print()

# ─────────────────────────────────────────────
# 2. BUILD any_steroid_ever & steroid_before_study_start
# ─────────────────────────────────────────────
print("=" * 60)
print("BUILDING STEROID SUMMARY COLUMNS")
print("=" * 60)

steroid_numeric = pd.DataFrame({
    col: pd.to_numeric(df[col], errors='coerce') for col in steroid_cols
})

def row_any_steroid(row):
    vals = row.dropna()
    if len(vals) == 0: return np.nan
    return 1 if (vals == 1).any() else 0

df['any_steroid_ever'] = steroid_numeric.apply(row_any_steroid, axis=1)

# steroid_before_study_start: StudyDay < 1
df['StudyDay'] = pd.to_numeric(df['StudyDay'], errors='coerce')
pre_day1 = df[df['StudyDay'] < 1].copy()
pre_num  = pd.DataFrame({
    col: pd.to_numeric(pre_day1[col], errors='coerce') for col in steroid_cols
})
pre_day1['_pre_steroid'] = pre_num.apply(row_any_steroid, axis=1)

pre_summary = (
    pre_day1.groupby('SubjectID')['_pre_steroid']
    .apply(lambda x: 1 if (x == 1).any() else (np.nan if x.isna().all() else 0))
    .reset_index()
    .rename(columns={'_pre_steroid': 'steroid_before_study_start'})
)
df = df.merge(pre_summary, on='SubjectID', how='left')
subjects_with_preday1 = set(pre_day1['SubjectID'].unique())
df.loc[~df['SubjectID'].isin(subjects_with_preday1), 'steroid_before_study_start'] = np.nan

print(f"\n  Note: pre-study-day-1 rows in Trepar    : {len(pre_day1)}")
print(f"  Subjects with any pre-day-1 data        : {len(subjects_with_preday1)}")
print(f"  -> steroid_before_study_start will come from charge/manual data sources\n")

subject_counts(df, 'any_steroid_ever',           'any_steroid_ever')
subject_counts(df, 'steroid_before_study_start', 'steroid_before_study_start')

# ─────────────────────────────────────────────
# 3. RAW VALUE DISTRIBUTIONS — cohort columns
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("RAW VALUE DISTRIBUTIONS (all rows, then unique patients)")
print("=" * 60)

# ── Pneumonia ──
print("\n--- PNEUMONIA ---")
print("  All rows:")
print(df['Pneumonia'].value_counts(dropna=False)
      .rename_axis('value').reset_index(name='count').to_string(index=False))
pneu_pts  = df.groupby('SubjectID')['Pneumonia'].apply(
    lambda x: pd.to_numeric(x, errors='coerce').max())
pneu_yes  = (pneu_pts == 1).sum()
pneu_no   = (pneu_pts == 0).sum()
pneu_miss = pneu_pts.isna().sum()
print(f"\n  Unique patients:")
print(f"    Pneumonia == 1 : {pneu_yes}")
print(f"    Pneumonia == 0 : {pneu_no}")
print(f"    Missing        : {pneu_miss}")
print(f"    Total          : {pneu_yes+pneu_no+pneu_miss}  (expected {TOTAL_SUBJECTS}) {'OK' if pneu_yes+pneu_no+pneu_miss==TOTAL_SUBJECTS else 'MISMATCH'}")

# ── SepsisType ──
print("\n--- SEPSISTYPE ---")
print("  All rows:")
print(df['SepsisType'].value_counts(dropna=False)
      .rename_axis('value').reset_index(name='count').to_string(index=False))

sepsis_str = df['SepsisType'].astype(str).str.strip()
has_sepsis = (~df['SepsisType'].isna()) & (sepsis_str != 'NoSepsis')
no_sepsis  = (~df['SepsisType'].isna()) & (sepsis_str == 'NoSepsis')

df['_sepsis_flag'] = np.where(df['SepsisType'].isna(), np.nan,
                    np.where(has_sepsis, 1.0, 0.0))
sep_pts  = df.groupby('SubjectID')['_sepsis_flag'].apply(
    lambda x: pd.to_numeric(x, errors='coerce').max())
sep_yes  = (sep_pts == 1).sum()
sep_no   = (sep_pts == 0).sum()
sep_miss = sep_pts.isna().sum()

print(f"\n  Unique patients:")
print(f"    Has sepsis (any type) : {sep_yes}")
print(f"    NoSepsis              : {sep_no}")
print(f"    Missing SepsisType    : {sep_miss}")
print(f"    Total                 : {sep_yes+sep_no+sep_miss}  (expected {TOTAL_SUBJECTS}) {'OK' if sep_yes+sep_no+sep_miss==TOTAL_SUBJECTS else 'MISMATCH'}")
print(f"\n  Sepsis subtypes (rows with actual sepsis):")
print(df.loc[has_sepsis, 'SepsisType'].value_counts(dropna=False)
      .rename_axis('value').reset_index(name='count').to_string(index=False))
print(f"\n  Note: 583 patients HAVE sepsis but only those with vasopressors")
print(f"        on SampleDay1 are included in the eligible cohort")

# ── VasopressorsOnSampleDay1 ──
print("\n--- VASOPRESSORSONSAMPLEDAY1 ---")
print("  All rows (after yes/no -> 1/0 conversion):")
print(df['VasopressorsOnSampleDay1'].value_counts(dropna=False)
      .rename_axis('value').reset_index(name='count').to_string(index=False))

sepsis_subjects = set(df.loc[has_sepsis, 'SubjectID'].unique())
df_sep          = df[df['SubjectID'].isin(sepsis_subjects)].copy()

vaso_num = pd.to_numeric(df_sep['VasopressorsOnSampleDay1'], errors='coerce')
print(f"\n  Row-level breakdown (sepsis patients, {len(df_sep)} total rows):")
print(f"    Rows with vasopressor == 1   : {(vaso_num == 1).sum()}")
print(f"    Rows with vasopressor == 0   : {(vaso_num == 0).sum()}")
print(f"    Rows with vasopressor NaN    : {vaso_num.isna().sum()}")
print(f"    (NaN rows are non-SampleDay1 study days -- expected)")

vaso_sep_pts = df_sep.groupby('SubjectID')['VasopressorsOnSampleDay1'].apply(
    lambda x: pd.to_numeric(x, errors='coerce').max())
vaso_yes  = (vaso_sep_pts == 1).sum()
vaso_no   = (vaso_sep_pts == 0).sum()
vaso_miss = vaso_sep_pts.isna().sum()
all_nan_vaso = df_sep.groupby('SubjectID')['VasopressorsOnSampleDay1'].apply(
    lambda x: pd.to_numeric(x, errors='coerce').isna().all()).sum()

print(f"\n  Patient-level among {len(sepsis_subjects)} sepsis patients:")
print(f"    VasopressorsOnSampleDay1 == 1           : {vaso_yes}")
print(f"    VasopressorsOnSampleDay1 == 0           : {vaso_no}")
print(f"    Missing (all rows NaN for this patient) : {vaso_miss}")
print(f"    Total                                   : {vaso_yes+vaso_no+vaso_miss}  (expected {len(sepsis_subjects)}) {'OK' if vaso_yes+vaso_no+vaso_miss==len(sepsis_subjects) else 'MISMATCH'}")
print(f"    Patients with ALL NaN vasopressor rows  : {all_nan_vaso}")

# ── ARDS ──
print("\n--- GROUPCLASS_SUBJECTBASED (ARDS) ---")
print("  All rows:")
print(df['GroupClass_SubjectBased'].value_counts(dropna=False)
      .rename_axis('value').reset_index(name='count').to_string(index=False))

df['_ards_flag'] = (
    df['GroupClass_SubjectBased'].astype(str).str.strip().str.upper() == 'ARDS'
).astype(float)
df.loc[df['GroupClass_SubjectBased'].isna(), '_ards_flag'] = np.nan

ards_pts  = df.groupby('SubjectID')['_ards_flag'].apply(
    lambda x: pd.to_numeric(x, errors='coerce').max())
ards_yes  = (ards_pts == 1).sum()
ards_no   = (ards_pts == 0).sum()
ards_miss = ards_pts.isna().sum()

print(f"\n  Unique patients:")
print(f"    ARDS      : {ards_yes}")
print(f"    Not ARDS  : {ards_no}")
print(f"    Missing   : {ards_miss}")
print(f"    Total     : {ards_yes+ards_no+ards_miss}  (expected {TOTAL_SUBJECTS}) {'OK' if ards_yes+ards_no+ards_miss==TOTAL_SUBJECTS else 'MISMATCH'}")

# ─────────────────────────────────────────────
# 4. DEFINE COHORT FLAGS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("COHORT FLAGS & ELIGIBLE COHORT")
print("=" * 60)

df['cohort_pneumonia'] = pd.to_numeric(df['Pneumonia'], errors='coerce').apply(
    lambda x: 1.0 if x == 1 else (0.0 if x == 0 else np.nan))

df['cohort_sepsis_vaso'] = np.where(
    df['SepsisType'].isna(),  np.nan,
    np.where(no_sepsis,       0.0,
    np.where(df['VasopressorsOnSampleDay1'] == 1, 1.0, 0.0))
)

df['cohort_ards'] = df['_ards_flag'].copy()

df['in_cohort'] = (
    (df['cohort_pneumonia']   == 1) |
    (df['cohort_ards']        == 1) |
    (df['cohort_sepsis_vaso'] == 1)
).astype(float)

print("\n--- Cohort flag breakdowns (unique patients) ---")
for col, label in [
    ('cohort_pneumonia',   'Pneumonia cohort'),
    ('cohort_sepsis_vaso', 'Sepsis + vasopressor cohort'),
    ('cohort_ards',        'ARDS cohort'),
    ('in_cohort',          'ANY cohort (eligible)'),
]:
    subject_counts(df, col, label)

# ── Venn breakdown ──
cohort_df = df[df['in_cohort'] == 1].copy()
sub = cohort_df.groupby('SubjectID').agg(
    pneu=('cohort_pneumonia',   lambda x: pd.to_numeric(x, errors='coerce').max()),
    ards=('cohort_ards',        lambda x: pd.to_numeric(x, errors='coerce').max()),
    sep =('cohort_sepsis_vaso', lambda x: pd.to_numeric(x, errors='coerce').max()),
).reset_index()

p1   = ((sub['pneu']==1) & (sub['ards']!=1) & (sub['sep']!=1)).sum()
a1   = ((sub['ards']==1) & (sub['pneu']!=1) & (sub['sep']!=1)).sum()
s1   = ((sub['sep'] ==1) & (sub['pneu']!=1) & (sub['ards']!=1)).sum()
pa   = ((sub['pneu']==1) & (sub['ards']==1) & (sub['sep']!=1)).sum()
ps   = ((sub['pneu']==1) & (sub['sep'] ==1) & (sub['ards']!=1)).sum()
as_  = ((sub['ards']==1) & (sub['sep'] ==1) & (sub['pneu']!=1)).sum()
all3 = ((sub['pneu']==1) & (sub['ards']==1) & (sub['sep'] ==1)).sum()
venn_total = p1+a1+s1+pa+ps+as_+all3

print(f"\n--- Eligible cohort: {sub.shape[0]} unique patients ---")
print(f"\n  How we get to {sub.shape[0]} from {TOTAL_SUBJECTS} total patients:")
print(f"    Total patients in dataset              : {TOTAL_SUBJECTS}")
print(f"    Patients NOT in any cohort             : {TOTAL_SUBJECTS - sub.shape[0]}")
print(f"    -> Eligible (at least one criteria)    : {sub.shape[0]}")
print(f"\n  Criteria counts (patients can be in multiple):")
print(f"    Pneumonia == 1                         : {int((sub['pneu']==1).sum())}")
print(f"    ARDS                                   : {int((sub['ards']==1).sum())}")
print(f"    Sepsis + vasopressor                   : {int((sub['sep'] ==1).sum())}")
print(f"\n  Venn breakdown (mutually exclusive, no double-counting):")
print(f"    Pneumonia only                         : {p1:>5}")
print(f"    ARDS only                              : {a1:>5}")
print(f"    Sepsis+Vaso only                       : {s1:>5}")
print(f"    Pneumonia + ARDS                       : {pa:>5}")
print(f"    Pneumonia + Sepsis+Vaso                : {ps:>5}")
print(f"    ARDS + Sepsis+Vaso                     : {as_:>5}")
print(f"    All three                              : {all3:>5}")
print(f"    ─────────────────────────────────────────")
print(f"    Venn total                             : {venn_total:>5}  (expected {sub.shape[0]}) {'OK' if venn_total==sub.shape[0] else 'MISMATCH'}")
print(f"\n  Patients NOT in any cohort             : {TOTAL_SUBJECTS - sub.shape[0]}")
print(f"  In cohort + not in cohort              : {sub.shape[0] + (TOTAL_SUBJECTS-sub.shape[0])}  (expected {TOTAL_SUBJECTS}) {'OK' if sub.shape[0]+(TOTAL_SUBJECTS-sub.shape[0])==TOTAL_SUBJECTS else 'MISMATCH'}")

# ─────────────────────────────────────────────
# 5. STEROID MISSINGNESS WITHIN COHORT
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEROID USE EXPLORATION WITHIN ELIGIBLE COHORT")
print("=" * 60)

cohort_n = cohort_df['SubjectID'].nunique()

# Deduplicated steroid cols — remove covid_alir_steroid_or_no duplicate
steroid_summary_cols = steroid_cols + ['any_steroid_ever', 'steroid_before_study_start', 'covid_alir_steroid_or_no']
steroid_summary_cols = list(dict.fromkeys([c for c in steroid_summary_cols if c in cohort_df.columns]))

print(f"\n  Eligible cohort : {cohort_n} unique patients")
print(f"  Total           : {TOTAL_SUBJECTS} patients in full dataset")
print(f"  Excluded        : {TOTAL_SUBJECTS - cohort_n} (do not meet any criteria)\n")

print(f"  {'Column':<35} {'Yes(1)':>8} {'No(0)':>8} {'Missing':>8} {'Total':>8} {'Check':>6}")
print(f"  {'─'*35} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")
for col in steroid_summary_cols:
    s    = cohort_df.groupby('SubjectID')[col].apply(
        lambda x: pd.to_numeric(x, errors='coerce').max())
    yes  = int((s == 1).sum())
    no   = int((s == 0).sum())
    miss = int(s.isna().sum())
    tot  = yes + no + miss
    chk  = 'OK' if tot == cohort_n else 'MISMATCH'
    print(f"  {col:<35} {yes:>8} {no:>8} {miss:>8} {tot:>8} {chk:>8}")

# ── COVID steroid summary ──
print(f"\n--- COVID steroid data summary (within eligible cohort) ---")
covid_yes  = int((cohort_df.groupby('SubjectID')['covid_alir_steroid_or_no']
                  .apply(lambda x: pd.to_numeric(x, errors='coerce').max()) == 1).sum())
covid_no   = int((cohort_df.groupby('SubjectID')['covid_alir_steroid_or_no']
                  .apply(lambda x: pd.to_numeric(x, errors='coerce').max()) == 0).sum())
covid_miss = cohort_n - covid_yes - covid_no
print(f"  Patients WITH covid steroid data (yes or no) : {covid_yes + covid_no}")
print(f"    Received steroids (1)                      : {covid_yes}")
print(f"    Did not receive steroids (0)               : {covid_no}")
print(f"  Patients MISSING covid steroid data          : {covid_miss}")
print(f"  -> These {covid_miss} still need steroid info from charge/manual sources")

# ─────────────────────────────────────────────
# 6. SAVE OUTPUTS
# ─────────────────────────────────────────────
df.drop(columns=['_sepsis_flag', '_ards_flag'], errors='ignore', inplace=True)

full_out   = os.path.join(OUTPUT_DIR, "trepar_with_steroids_and_cohorts.csv")
cohort_out = os.path.join(OUTPUT_DIR, "eligible_cohort_only.csv")
df.to_csv(full_out, index=False)
cohort_df.to_csv(cohort_out, index=False)

print(f"\n{'='*60}")
print(f"OUTPUTS SAVED")
print(f"{'='*60}")
print(f"  Full dataset      : {full_out}")
print(f"  Shape             : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Eligible cohort   : {cohort_out}")
print(f"  Shape             : {cohort_df.shape[0]} rows x {cohort_df.shape[1]} columns")
print(f"  Report            : {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nAll outputs saved to: {OUTPUT_DIR}")