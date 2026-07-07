import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from scipy import stats

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
COHORT_PATH      = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/eligible_cohort_only.csv"
STEROID_CLASS_PATH = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/steroid_source_classification.csv"
OUTPUT_DIR       = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Tee ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"analysis_prep_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Script           : analysis_prep_and_distributions.py\n")

def divider(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

# ─────────────────────────────────────────────
# 0. LOAD AND MERGE
# ─────────────────────────────────────────────
divider("0. LOAD & MERGE COHORT + STEROID CLASSIFICATION")

cohort  = pd.read_csv(COHORT_PATH, low_memory=False)
steroid = pd.read_csv(STEROID_CLASS_PATH, low_memory=False)

cohort['SubjectID']  = pd.to_numeric(cohort['SubjectID'],  errors='coerce')
steroid['SubjectID'] = pd.to_numeric(steroid['SubjectID'], errors='coerce')

# Keep one row per subject for subject-level analysis (use sample day 1)
cohort['StudyDay'] = pd.to_numeric(cohort['StudyDay'], errors='coerce')
cohort_s1 = cohort[cohort['StudyDay'] == 1].copy()

# If some subjects have no StudyDay==1 row, fall back to their first row
missing_s1 = set(cohort['SubjectID'].unique()) - set(cohort_s1['SubjectID'].unique())
if missing_s1:
    fallback = cohort[cohort['SubjectID'].isin(missing_s1)].sort_values('StudyDay').groupby('SubjectID').first().reset_index()
    cohort_s1 = pd.concat([cohort_s1, fallback], ignore_index=True)

cohort_s1 = cohort_s1.drop_duplicates('SubjectID')

# Merge steroid classification — pull steroid_group and all supporting columns
# steroid_group is assigned by compare_steroid_sources.py (revised) and must
# NOT be rebuilt here. Reading it from the CSV is the source of truth.
merge_cols = [c for c in [
    'SubjectID', 'steroid_group',
    'confirmed_yes_pre_s1', 'confirmed_no_pre_s1',
    'pre_s1_missing', 'source_conflict',
    'steroid_both_pre_and_post', 'alir_use_confirmed',
    'chg_before_s1', 'chg_after_s1', 'chg_has_steroid', 'chg_confirmed_no',
    'alir_steroid', 'pre_gc1', 'man_before_s1', 'man_after_s1', 'man_has_steroid',
] if c in steroid.columns]

missing_critical = {'steroid_group'} - set(steroid.columns)
if missing_critical:
    print(f"\n  ERROR: {missing_critical} not in classification CSV.")
    print(f"  Re-run compare_steroid_sources.py (revised) first — it must produce steroid_group.")
    raise SystemExit(1)

df = cohort_s1.merge(steroid[merge_cols], on='SubjectID', how='left')

print(f"\n  Cohort rows (sample day 1) : {len(df)}")
print(f"  Unique SubjectIDs          : {df['SubjectID'].nunique()}")

# ─────────────────────────────────────────────
# 1. DEFINE STEROID EXPOSURE GROUPS
#    Group A: Steroid BEFORE sample 1 (confirmed_yes_pre_s1 == 1)
#    Group B: Steroid AFTER sample 1 only (has steroid data but NOT before)
#    Group C: No steroids / confirmed NO
#    Excluded: missing (no steroid data)
# ─────────────────────────────────────────────
divider("1. STEROID EXPOSURE GROUPS")

# ── Group definitions ──────────────────────────────────────────────────────────
# steroid_group is read directly from the classification CSV — NOT rebuilt here.
# Values produced by compare_steroid_sources.py (revised):
#
#   Before_Only       — steroid confirmed BEFORE enrollment only
#                       (charge dated < S1, presample gc_pre1==1, manual dated < S1)
#                       → PRIMARY EXPOSURE GROUP
#
#   Both_Pre_And_Post — steroid confirmed BEFORE enrollment AND evidence AFTER
#                       (charge/presample/manual before; charge/manual/ALIR after)
#                       → clinically distinct: continuous or re-initiated steroid use
#
#   After_Only        — steroid evidence ONLY after enrollment; nothing before
#                       (charge/manual dated >= S1, or ALIR YES post-enrollment)
#
#   No_Steroid        — in ≥1 source, no steroid found at any time
#                       → COMPARATOR GROUP
#
#   Missing           — no data from any source. Excluded from analysis.

ALL_GROUPS      = ['Before_Only', 'Both_Pre_And_Post', 'After_Only', 'No_Steroid', 'Missing']

# PRIMARY: any steroid before enrollment vs no steroid
# Before_Only + Both_Pre_And_Post = Any_Pre_Enrollment vs No_Steroid
# Both groups had steroid exposure before enrollment — this is the correct primary comparison.
PRIMARY_GROUPS  = ['Before_Only', 'Both_Pre_And_Post', 'No_Steroid']

EXTENDED_GROUPS = ['Before_Only', 'Both_Pre_And_Post', 'After_Only', 'No_Steroid']

descs = {
    'Before_Only'       : 'Steroid before enrollment only (charge/presample/manual)',
    'Both_Pre_And_Post' : 'Steroid both before AND after enrollment',
    'After_Only'        : 'Steroid after enrollment only (charge/manual/ALIR)',
    'No_Steroid'        : 'No steroid in any source (confirmed absent)',
    'Missing'           : 'No data from any source — excluded',
}

print(f"\n  Steroid exposure groups (all patients, n={len(df)}):")
print(f"  {'Group':<22} {'N':>6}  {'%':>6}  Description")
print(f"  {'─'*22} {'─'*6}  {'─'*6}  {'─'*55}")
for g in ALL_GROUPS:
    n = int((df['steroid_group'] == g).sum())
    print(f"  {g:<22} {n:>6}  {n/len(df)*100:>5.1f}%  {descs[g]}")
print(f"  {'─'*22} {'─'*6}")
print(f"  {'Total':<22} {len(df):>6}")

# ALIR contribution breakdown (transparency)
if 'alir_use_confirmed' in df.columns:
    n_alir_after = int(((df['steroid_group']=='After_Only') & (df['alir_use_confirmed']==1)).sum())
    n_alir_both  = int(((df['steroid_group']=='Both_Pre_And_Post') & (df['alir_use_confirmed']==1)).sum())
    n_alir_sole  = int(((df['steroid_group']=='After_Only') &
                        (df['alir_use_confirmed']==1) &
                        (df['chg_after_s1'].fillna(0)==0) &
                        (df['man_after_s1'].fillna(0)==0)).sum())
    print(f"\n  ALIR contribution (post-enrollment by clinical design):")
    print(f"    In After_Only        : {n_alir_after}  (of whom ALIR is sole evidence: {n_alir_sole})")
    print(f"    In Both_Pre_And_Post : {n_alir_both}")

# Analysis datasets
df_primary  = df[df['steroid_group'].isin(PRIMARY_GROUPS)].copy()
df_extended = df[df['steroid_group'].isin(EXTENDED_GROUPS)].copy()
df_analysis = df_extended  # all sections below use df_analysis = extended

n_any_pre = int(df['steroid_group'].isin(['Before_Only','Both_Pre_And_Post']).sum())
print(f"\n  PRIMARY analysis   (Any Pre-Enrollment vs No_Steroid)  : {len(df_primary)}")
print(f"    Before_Only          : {int((df['steroid_group']=='Before_Only').sum())}")
print(f"    Both_Pre_And_Post    : {int((df['steroid_group']=='Both_Pre_And_Post').sum())}")
print(f"    → Any Pre-Enrollment : {n_any_pre}")
print(f"    No_Steroid           : {int((df['steroid_group']=='No_Steroid').sum())}")
print(f"  EXTENDED analysis  (all 4 groups)              : {len(df_extended)}")
print(f"  Excluded (Missing)                             : {int((df['steroid_group']=='Missing').sum())}")

n_sens = n_any_pre   # alias kept for any remaining references
print(f"\n  Sensitivity — 'any pre-enrollment steroid'")
print(f"    Before_Only + Both_Pre_And_Post = {n_sens} vs No_Steroid = {int((df['steroid_group']=='No_Steroid').sum())}")

# Groups actually present (guard for downstream loops)
report_groups = [g for g in EXTENDED_GROUPS if g in df_analysis['steroid_group'].unique()]

# ─────────────────────────────────────────────
# 2. DEFINE DISEASE COHORTS
# ─────────────────────────────────────────────
divider("2. DISEASE COHORTS")

# Fix VasopressorsOnSampleDay1
df_analysis['VasopressorsOnSampleDay1'] = (
    df_analysis['VasopressorsOnSampleDay1']
    .astype(str).str.strip().str.lower()
    .map({'yes': 1, 'no': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
)

sepsis_str = df_analysis['SepsisType'].astype(str).str.strip()
df_analysis['cohort_pneumonia']   = (pd.to_numeric(df_analysis['Pneumonia'], errors='coerce') == 1).astype(float)
df_analysis['cohort_ards']        = (df_analysis['GroupClass_SubjectBased'].astype(str).str.strip().str.upper() == 'ARDS').astype(float)
df_analysis['cohort_sepsis_vaso'] = np.where(
    df_analysis['SepsisType'].isna(), np.nan,
    np.where(sepsis_str == 'NoSepsis', 0,
    np.where(df_analysis['VasopressorsOnSampleDay1'] == 1, 1, 0))
)

print(f"\n  Disease cohort sizes (patients can overlap):")
print(f"    Pneumonia              : {int(df_analysis['cohort_pneumonia'].sum())}")
print(f"    ARDS                   : {int(df_analysis['cohort_ards'].sum())}")
print(f"    Sepsis + Vasopressor   : {int((df_analysis['cohort_sepsis_vaso']==1).sum())}")

# Cross-tab: disease cohort x steroid group
print(f"\n  Steroid group x Disease cohort cross-tab:")
for cohort_col, label in [('cohort_pneumonia','Pneumonia'),
                           ('cohort_ards','ARDS'),
                           ('cohort_sepsis_vaso','Sepsis+Vaso')]:
    sub = df_analysis[df_analysis[cohort_col] == 1]
    print(f"\n  {label} (n={len(sub)}):")
    print(f"    {'Group':<22} {'N':>6}  {'%':>6}")
    print(f"    {'─'*22} {'─'*6}  {'─'*6}")
    for grp in report_groups:
        n = (sub['steroid_group'] == grp).sum()
        print(f"    {grp:<22} {n:>6}  {n/len(sub)*100:>5.1f}%")

# Scraper-compatible per-cohort lines for presentation_for_lab_preprocessing.py
# Format: "  Cohort  GroupName N" — parsed by find_int regex
for cohort_col, label in [('cohort_pneumonia','Pneumonia'),
                           ('cohort_ards','ARDS'),
                           ('cohort_sepsis_vaso','Sepsis+Vaso')]:
    sub_p = df_primary[df_primary[cohort_col]==1]
    sub_e = df_analysis[df_analysis[cohort_col]==1]
    for grp in ['Before_Only', 'Both_Pre_And_Post', 'After_Only', 'No_Steroid']:
        n_p = (sub_p['steroid_group']==grp).sum() if grp in PRIMARY_GROUPS else 0
        n_e = (sub_e['steroid_group']==grp).sum()
        print(f"  {label}  {grp} {n_e}")

# ─────────────────────────────────────────────
# 3. OUTCOME VARIABLE DEFINITIONS
# ─────────────────────────────────────────────
divider("3. OUTCOME VARIABLES")

MORTALITY_COLS = {
    '30-day mortality'  : 'Mortality30DayClean',
    '60-day mortality'  : 'Mortality60DayClean',
    '90-day mortality'  : 'Mortality90DayClean',
    '180-day mortality' : 'Mortality180Day',
    'ICU mortality'     : 'ICUMortality',
}
SURVIVAL_COLS = {
    '90-day survival time' : 'survival_time90_fromICUAdmission',
    'Overall survival time': 'survival_time_fromICUAdmission',
}
SECONDARY_COLS = {
    'VFD'                        : 'VFD',
    'ICU LOS'                    : 'durationICUstay',
    'Duration mech ventilation'  : 'durationMechVentilation',
}

ALL_OUTCOMES = {**MORTALITY_COLS, **SURVIVAL_COLS, **SECONDARY_COLS}

# Check which columns exist
print(f"\n  Outcome column availability:")
print(f"  {'Outcome':<30} {'Column':<35} {'Exists':>6} {'Non-null':>9} {'%avail':>7}")
print(f"  {'─'*30} {'─'*35} {'─'*6} {'─'*9} {'─'*7}")
for label, col in ALL_OUTCOMES.items():
    exists  = col in df_analysis.columns
    n_valid = df_analysis[col].notna().sum() if exists else 0
    pct     = n_valid / len(df_analysis) * 100 if exists else 0
    print(f"  {label:<30} {col:<35} {'YES' if exists else 'NO':>6} {n_valid:>9} {pct:>6.1f}%")

# ─────────────────────────────────────────────
# 4. MISSINGNESS BY STEROID GROUP
# ─────────────────────────────────────────────
divider("4. MISSINGNESS BY STEROID GROUP")

groups    = report_groups   # ['Before_Only','Both_Pre_And_Post','After_Only','No_Steroid']
grp_sizes = {g: (df_analysis['steroid_group']==g).sum() for g in groups}

print(f"\n  Group sizes: " + " | ".join([f"{g}: {n}" for g,n in grp_sizes.items()]))
print(f"\n  {'Outcome':<30} " + " ".join([f"{g:>15}" for g in groups]))
print(f"  {'─'*30} " + " ".join(['─'*15]*3))

for label, col in ALL_OUTCOMES.items():
    if col not in df_analysis.columns:
        continue
    row = f"  {label:<30}"
    for grp in groups:
        sub   = df_analysis[df_analysis['steroid_group'] == grp]
        n_mis = sub[col].isna().sum()
        n_tot = len(sub)
        row  += f" {n_mis:>6}/{n_tot:<4} ({n_mis/n_tot*100:.0f}%)"
    print(row)

# ─────────────────────────────────────────────
# 5. DISTRIBUTION CHECK — normality & descriptives
# ─────────────────────────────────────────────
divider("5. DISTRIBUTION CHECK (continuous outcomes)")

continuous_outcomes = {**SURVIVAL_COLS, **SECONDARY_COLS}

print(f"\n  For each continuous outcome, per steroid group:")
print(f"  Shapiro-Wilk p<0.05 suggests non-normal → use Kruskal-Wallis")
print(f"  (Shapiro-Wilk only run on n<=5000; skipped if too few observations)\n")

normality_results = {}

for label, col in continuous_outcomes.items():
    if col not in df_analysis.columns:
        continue
    print(f"\n  ── {label} ({col}) ──")
    print(f"  {'Group':<20} {'N':>5} {'Missing':>8} {'Median':>8} {'IQR':>18} {'Mean':>8} {'SD':>8} {'Normal?':>8}")
    print(f"  {'─'*20} {'─'*5} {'─'*8} {'─'*8} {'─'*18} {'─'*8} {'─'*8} {'─'*8}")

    col_normal = {}
    for grp in groups:
        sub   = df_analysis[df_analysis['steroid_group'] == grp][col].dropna()
        n     = len(sub)
        n_mis = (df_analysis[df_analysis['steroid_group']==grp][col].isna()).sum()
        if n < 3:
            print(f"  {grp:<20} {n:>5} {n_mis:>8} {'<3 obs':>8} {'—':>18} {'—':>8} {'—':>8} {'—':>8}")
            col_normal[grp] = None
            continue
        med   = np.median(sub)
        q1,q3 = np.percentile(sub,[25,75])
        mean  = np.mean(sub)
        sd    = np.std(sub)
        # Shapiro-Wilk (only reliable for n<=5000)
        if 3 <= n <= 5000:
            _, p_sw = stats.shapiro(sub)
            normal  = 'YES' if p_sw >= 0.05 else 'NO'
            col_normal[grp] = p_sw >= 0.05
        else:
            normal = 'N/A'
            col_normal[grp] = None
        iqr_str = f"[{q1:.1f}–{q3:.1f}]"
        print(f"  {grp:<20} {n:>5} {n_mis:>8} {med:>8.1f} {iqr_str:>18} {mean:>8.1f} {sd:>8.1f} {normal:>8}")

    normality_results[label] = col_normal

# ─────────────────────────────────────────────
# 6. MORTALITY DESCRIPTIVES BY GROUP
# ─────────────────────────────────────────────
divider("6. MORTALITY DESCRIPTIVES BY STEROID GROUP")

header = f"  {'Outcome':<22} " + " ".join([f"{g:>24}" for g in groups])
print(header)
print(f"  {'─'*22} " + " ".join(['─'*24]*len(groups)))

for label, col in MORTALITY_COLS.items():
    if col not in df_analysis.columns:
        continue
    # Convert to numeric
    df_analysis[col] = pd.to_numeric(df_analysis[col], errors='coerce')
    row = f"  {label:<22}"
    for grp in groups:
        sub = df_analysis[df_analysis['steroid_group']==grp][col].dropna()
        n   = len(sub)
        pct = sub.mean()*100 if n > 0 else np.nan
        row += f" {sub.sum():.0f}/{n} ({pct:.1f}%)"
    print(row)

# ─────────────────────────────────────────────
# 7. TEST RECOMMENDATIONS
# ─────────────────────────────────────────────
divider("7. RECOMMENDED STATISTICAL TESTS")

print(f"""
  PRIMARY ANALYSIS — Any Pre-Enrollment Steroid vs No_Steroid (n={len(df_primary)}):
    Exposure group: Before_Only (n={int((df['steroid_group']=='Before_Only').sum())})
                  + Both_Pre_And_Post (n={int((df['steroid_group']=='Both_Pre_And_Post').sum())})
                  = Any_Pre_Enrollment (n={n_any_pre}) vs No_Steroid (n={int((df['steroid_group']=='No_Steroid').sum())})
    Mortality   : Chi-square / Fisher's exact per disease cohort
    Continuous  : Kruskal-Wallis + Mann-Whitney U pairwise
    Survival    : Kaplan-Meier + log-rank
    Report      : Median [IQR] or N (%) with p-value

  SENSITIVITY — Strict Before_Only only vs No_Steroid (n={int((df['steroid_group']=='Before_Only').sum()) + int((df['steroid_group']=='No_Steroid').sum())}):
    Only patients with steroid evidence purely before enrollment (no continuation).
    Before_Only n={int((df['steroid_group']=='Before_Only').sum())} — interpret cautiously given small n.

  EXTENDED ANALYSIS — all 4 groups (n={len(df_extended)}):
    Descriptive/exploratory. After_Only and Both_Pre_And_Post shown for context.

  SURVIVAL CURVES:
    Time variable  : survival_time90_fromICUAdmission
    Event variable : Mortality90DayClean
    Separate KM per disease cohort, colored by steroid group
""")

# ─────────────────────────────────────────────
# 8. SAVE ANALYSIS-READY DATASET
# ─────────────────────────────────────────────
divider("8. SAVE ANALYSIS-READY DATASET")

out_path = os.path.join(OUTPUT_DIR, "analysis_ready_dataset.csv")
df_extended.to_csv(out_path, index=False)
print(f"\n  Saved extended dataset (all 4 groups) : {out_path}")
print(f"  Shape                                  : {df_extended.shape[0]} rows x {df_extended.shape[1]} columns")
print(f"  Groups saved:")
for g in report_groups:
    n = (df_extended['steroid_group']==g).sum()
    print(f"    {g:<22} : {n}")
print(f"\n  Primary analysis dataset (Any_Pre_Enrollment + No_Steroid) : {len(df_primary)}")
print(f"  Report: {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. All outputs saved to: {OUTPUT_DIR}")