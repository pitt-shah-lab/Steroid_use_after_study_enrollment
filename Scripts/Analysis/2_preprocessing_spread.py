"""
script_2_preprocessing_distribution_check.py
═══════════════════════════════════════════════════════════════════════════════
Reads analysis_ready_dataset.csv (produced by script_0_build_master_dataset.py)
and performs pre-analysis checks:

  1. Steroid exposure group sizes
  2. Disease cohort sizes (Pneumonia / ARDS / Sepsis+Vasopressor)
  3. Outcome column availability and missingness by steroid group
  4. Distribution checks (Shapiro-Wilk normality) for continuous outcomes
  5. Mortality descriptives by steroid group
  6. Statistical test recommendations
  7. Saves analysis_ready_dataset.csv with group definitions confirmed

This script is QC only — it does not change the dataset.

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install pandas numpy scipy

═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DATA_PATH, OUTPUT_DIR,
    MORT_ICU, MORT_30D, MORT_60D, MORT_90D, MORT_180D,
    SURV_TIME_90D,
)

OUTPUT_DIR = str(OUTPUT_DIR)
DATA_PATH  = str(DATA_PATH)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Tee ──────────────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"preprocessing_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script  : script_2_preprocessing_distribution_check.py")
print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


def divider(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


# ── Outcome column definitions (using canonical names from config.py) ─────────
MORTALITY_COLS = {
    "ICU mortality"    : MORT_ICU,
    "30-day mortality" : MORT_30D,
    "60-day mortality" : MORT_60D,
    "90-day mortality" : MORT_90D,
    "180-day mortality": MORT_180D,
}
SURVIVAL_COLS = {
    "90-day survival time": SURV_TIME_90D,
}
SECONDARY_COLS = {
    "VFD (days)"               : "VFD",
    "ICU LOS (days)"           : "durationICUstay",
    "Duration mech ventilation": "durationMechVentilation",
}
ALL_OUTCOMES = {**MORTALITY_COLS, **SURVIVAL_COLS, **SECONDARY_COLS}

EXTENDED_GROUPS = ["Before_Only", "Both_Pre_And_Post", "After_Only", "No_Steroid"]
PRIMARY_GROUPS  = ["Before_Only", "Both_Pre_And_Post", "No_Steroid"]


# ═══════════════════════════════════════════════════════════════════════════════
# 0. LOAD
# ═══════════════════════════════════════════════════════════════════════════════
divider("0. Load analysis-ready dataset")

df = pd.read_csv(DATA_PATH, low_memory=False)
df["SubjectID"] = pd.to_numeric(df["SubjectID"], errors="coerce")

print(f"\n  Dataset: {DATA_PATH}")
print(f"  Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Steroid groups present: {df['steroid_group'].value_counts().to_dict()}")

# Restrict to the 4 analysis groups (Missing already excluded by script 0)
df_analysis = df[df["steroid_group"].isin(EXTENDED_GROUPS)].copy()
df_primary  = df[df["steroid_group"].isin(PRIMARY_GROUPS)].copy()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. STEROID EXPOSURE GROUPS
# ═══════════════════════════════════════════════════════════════════════════════
divider("1. Steroid exposure groups")

descs = {
    "Before_Only"       : "Steroid confirmed BEFORE enrollment only",
    "Both_Pre_And_Post" : "Steroid confirmed BEFORE AND after enrollment",
    "After_Only"        : "Steroid confirmed AFTER enrollment only",
    "No_Steroid"        : "No steroid in any source (comparator)",
}

print(f"\n  {'Group':<22} {'N':>6}  {'%':>6}  Description")
print(f"  {'─'*22} {'─'*6}  {'─'*6}  {'─'*50}")
for g in EXTENDED_GROUPS:
    n = int((df_analysis["steroid_group"] == g).sum())
    print(f"  {g:<22} {n:>6}  {n/len(df_analysis)*100:>5.1f}%  {descs[g]}")
print(f"  {'─'*22} {'─'*6}")
print(f"  {'Total':<22} {len(df_analysis):>6}")

n_any_pre = int(df["steroid_group"].isin(["Before_Only", "Both_Pre_And_Post"]).sum())
print(f"\n  PRIMARY analysis (Any Pre-Enrollment vs No_Steroid): {len(df_primary)}")
print(f"    Any pre-enrollment: {n_any_pre}")
print(f"    No_Steroid        : {int((df['steroid_group']=='No_Steroid').sum())}")
print(f"\n  SECONDARY analysis (After_Only vs No_Steroid):")
n_after = int((df["steroid_group"] == "After_Only").sum())
n_no    = int((df["steroid_group"] == "No_Steroid").sum())
print(f"    After_Only        : {n_after}")
print(f"    No_Steroid        : {n_no}")

report_groups = [g for g in EXTENDED_GROUPS if g in df_analysis["steroid_group"].unique()]


# ═══════════════════════════════════════════════════════════════════════════════
# 2. DISEASE COHORT SIZES
# ═══════════════════════════════════════════════════════════════════════════════
divider("2. Disease cohort sizes")

cohort_cols = {
    "Pneumonia"           : "cohort_pneumonia",
    "ARDS"                : "cohort_ards",
    "Sepsis + Vasopressor": "cohort_sepsis_vaso",
}

print(f"\n  {'Cohort':<25} {'Total':>7}  By steroid group")
print(f"  {'─'*25} {'─'*7}  {'─'*50}")
for cohort_name, col in cohort_cols.items():
    if col not in df_analysis.columns:
        print(f"  {cohort_name:<25} COLUMN NOT FOUND")
        continue
    mask = pd.to_numeric(df_analysis[col], errors="coerce") == 1
    n_total = mask.sum()
    group_ns = " | ".join(
        f"{g}: {int((mask & (df_analysis['steroid_group']==g)).sum())}"
        for g in EXTENDED_GROUPS
    )
    print(f"  {cohort_name:<25} {n_total:>7}  {group_ns}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. OUTCOME COLUMN AVAILABILITY
# ═══════════════════════════════════════════════════════════════════════════════
divider("3. Outcome column availability")

print(f"\n  {'Outcome':<30} {'Column':<30} {'Exists':>6} {'Non-null':>9} {'% avail':>8}")
print(f"  {'─'*30} {'─'*30} {'─'*6} {'─'*9} {'─'*8}")
for label, col in ALL_OUTCOMES.items():
    exists  = col in df_analysis.columns
    n_valid = int(df_analysis[col].notna().sum()) if exists else 0
    pct     = n_valid / len(df_analysis) * 100    if exists else 0.0
    print(f"  {label:<30} {col:<30} {'YES' if exists else '⚠️ NO':>6} "
          f"{n_valid:>9} {pct:>7.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MISSINGNESS BY STEROID GROUP
# ═══════════════════════════════════════════════════════════════════════════════
divider("4. Missingness by steroid group")

grp_sizes = {g: int((df_analysis["steroid_group"] == g).sum()) for g in report_groups}

print(f"\n  Group sizes: " + " | ".join(f"{g}: {n}" for g, n in grp_sizes.items()))
header = f"  {'Outcome':<30} " + " ".join(f"{g:>22}" for g in report_groups)
print(f"\n{header}")
print(f"  {'─'*30} " + " ".join(["─"*22] * len(report_groups)))

for label, col in ALL_OUTCOMES.items():
    if col not in df_analysis.columns:
        continue
    row = f"  {label:<30}"
    for g in report_groups:
        sub   = df_analysis[df_analysis["steroid_group"] == g]
        n_mis = int(sub[col].isna().sum())
        n_tot = len(sub)
        row  += f"  {n_mis:>5}/{n_tot:<4} ({n_mis/n_tot*100:.0f}%)"
    print(row)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. DISTRIBUTION CHECK — Shapiro-Wilk normality
# ═══════════════════════════════════════════════════════════════════════════════
divider("5. Distribution check (Shapiro-Wilk) — continuous outcomes")

continuous = {**SURVIVAL_COLS, **SECONDARY_COLS}

print(f"\n  Shapiro-Wilk p < 0.05 → non-normal → use Mann-Whitney U / Kruskal-Wallis\n")

normality_results = {}
for label, col in continuous.items():
    if col not in df_analysis.columns:
        continue
    print(f"  ── {label} ({col}) ──")
    print(f"  {'Group':<22} {'N':>5} {'Missing':>8} {'Median':>8} "
          f"{'IQR':>18} {'Mean':>8} {'SD':>8} {'Normal?':>8}")
    print(f"  {'─'*22} {'─'*5} {'─'*8} {'─'*8} {'─'*18} {'─'*8} {'─'*8} {'─'*8}")
    col_normal = {}
    for g in report_groups:
        sub   = df_analysis[df_analysis["steroid_group"] == g][col]
        vals  = pd.to_numeric(sub, errors="coerce").dropna()
        n     = len(vals)
        n_mis = int(sub.isna().sum())
        if n < 3:
            print(f"  {g:<22} {n:>5} {n_mis:>8} {'<3 obs':>8}")
            col_normal[g] = None
            continue
        med = np.median(vals)
        q1, q3 = np.percentile(vals, [25, 75])
        mean_v = np.mean(vals)
        sd_v   = np.std(vals)
        if 3 <= n <= 5000:
            _, p_sw = stats.shapiro(vals)
            normal  = "YES" if p_sw >= 0.05 else "NO"
            col_normal[g] = p_sw >= 0.05
        else:
            normal = "N/A (n>5000)"
            col_normal[g] = None
        iqr_str = f"[{q1:.1f}–{q3:.1f}]"
        print(f"  {g:<22} {n:>5} {n_mis:>8} {med:>8.1f} "
              f"{iqr_str:>18} {mean_v:>8.1f} {sd_v:>8.1f} {normal:>8}")
    normality_results[label] = col_normal
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MORTALITY DESCRIPTIVES BY GROUP
# ═══════════════════════════════════════════════════════════════════════════════
divider("6. Mortality descriptives by steroid group")

header = f"  {'Outcome':<22} " + " ".join(f"{g:>22}" for g in report_groups)
print(header)
print(f"  {'─'*22} " + " ".join(["─"*22] * len(report_groups)))

for label, col in MORTALITY_COLS.items():
    if col not in df_analysis.columns:
        continue
    df_analysis[col] = pd.to_numeric(df_analysis[col], errors="coerce")
    row = f"  {label:<22}"
    for g in report_groups:
        sub = df_analysis[df_analysis["steroid_group"] == g][col].dropna()
        n   = len(sub)
        pct = sub.mean() * 100 if n > 0 else np.nan
        row += f"  {int(sub.sum()):>4}/{n:<4} ({pct:.1f}%)"
    print(row)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. TEST RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
divider("7. Recommended statistical tests")

print(f"""
  PRIMARY ANALYSIS — Any Pre-Enrollment Steroid vs No_Steroid:
    Groups    : Before_Only (n={int((df['steroid_group']=='Before_Only').sum())}) +
                Both_Pre_And_Post (n={int((df['steroid_group']=='Both_Pre_And_Post').sum())})
                = Any_Pre_Enrollment (n={n_any_pre}) vs No_Steroid (n={int((df['steroid_group']=='No_Steroid').sum())})
    Mortality : Chi-squared or Fisher's exact per disease cohort
    Continuous: Mann-Whitney U (non-normal distributions expected)
    Survival  : Kaplan-Meier + log-rank; Cox PH (unadjusted + adjusted)
    Adjusted  : Logistic / Cox — covariates: Age, sex_female, BMI,
                                HistDiabetes, HistCOPD

  SECONDARY ANALYSIS — After_Only vs No_Steroid:
    Groups    : After_Only (n={n_after}) vs No_Steroid (n={n_no})
    Same tests as primary analysis

  SURVIVAL MODELS:
    Time var  : {SURV_TIME_90D}
    Event var : {MORT_90D}
    Separate KM per disease cohort

  KEY COLUMN NAMES (from config.py):
    {MORT_ICU:<20} — ICU mortality
    {MORT_30D:<20} — 30-day mortality
    {MORT_60D:<20} — 60-day mortality
    {MORT_90D:<20} — 90-day mortality (PRIMARY OUTCOME)
    {MORT_180D:<20} — 180-day mortality
    {SURV_TIME_90D:<20} — 90-day survival time (days, capped at 90)
""")

print(f"  Report: {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Report saved to: {report_path}")