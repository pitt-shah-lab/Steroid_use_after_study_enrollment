"""
script_0_build_master_dataset.py
═══════════════════════════════════════════════════════════════════════════════
Builds the single analysis-ready master dataset used by all downstream scripts.

Run this script FIRST before any analysis. Re-run it whenever:
  - A new corrected DOD file is provided
  - The steroid classification is updated (re-run compare_steroids_refined.py first)
  - New patients are added to the eligible cohort

WHAT THIS SCRIPT DOES
─────────────────────────────────────────────────────────────────────────────
  Step 1  Load TREPAR (eligible cohort only, one row per patient)
  Step 2  Apply corrected DOD from the manual review file
            - Patients in the correction file → use corrected_DOD
            - Patients not in the file → keep original TREPAR DOD unchanged
  Step 3  Recompute all mortality flags and survival times from corrected DOD
            - mort_icu / mort_30d / mort_60d / mort_90d / mort_180d
            - surv_time_90d (days from ICU admission, capped at 90)
  Step 4  Merge steroid group classification from steroid_source_classification.csv
  Step 5  Apply patient 5382 override (No_Steroid per chart review)
  Step 6  Derive helper columns (sex_female, cohort flags, exposure flag)
  Step 7  Save analysis_ready_dataset.csv and a build audit report

OUTPUT COLUMNS (mortality — canonical names used by all downstream scripts)
─────────────────────────────────────────────────────────────────────────────
  mort_icu       ICU mortality (died on or before ICU discharge date)
  mort_30d       30-day mortality from ICU admission
  mort_60d       60-day mortality from ICU admission
  mort_90d       90-day mortality from ICU admission  ← primary outcome
  mort_180d      180-day mortality from ICU admission
  surv_time_90d  days from ICU admission to death, right-censored at 90

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install pandas numpy

OUTPUTS
─────────────────────────────────────────────────────────────────────────────
  analysis_ready_dataset.csv           — master analysis dataset
  build_audit_report_<timestamp>.txt   — full audit trail
  dod_discrepancy_report.csv           — patients where old/new DOD differ

═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

# ── Import shared config ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    TREPAR_PATH, COHORT_PATH, STEROID_CLASS_PATH, NEW_DOD_PATH,
    OUTPUT_DIR, DATA_PATH,
    MORT_ICU, MORT_30D, MORT_60D, MORT_90D, MORT_180D, SURV_TIME_90D,
    OVERRIDE_SUBJECT_ID, OVERRIDE_STEROID_GROUP,
)

OUTPUT_DIR = str(OUTPUT_DIR)
DATA_PATH  = str(DATA_PATH)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Tee: write to stdout and log simultaneously ───────────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"build_audit_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script           : script_0_build_master_dataset.py")
print(f"Run time         : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Output           : {DATA_PATH}\n")


def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD TREPAR (eligible cohort, one row per patient)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 1 — Load TREPAR (eligible cohort only)")

trepar_raw = pd.read_csv(str(TREPAR_PATH), low_memory=False)
cohort     = pd.read_csv(str(COHORT_PATH), low_memory=False)

trepar_raw["SubjectID"] = pd.to_numeric(trepar_raw["SubjectID"], errors="coerce")
cohort["SubjectID"]     = pd.to_numeric(cohort["SubjectID"],     errors="coerce")
cohort_ids              = set(cohort["SubjectID"].dropna().unique())

# Restrict to eligible patients only
trepar = trepar_raw[trepar_raw["SubjectID"].isin(cohort_ids)].copy()
print(f"\n  TREPAR rows (eligible patients): {len(trepar):,}")
print(f"  Unique SubjectIDs              : {trepar['SubjectID'].nunique():,}")

# One row per patient — use StudyDay 1 (enrollment row); fall back to first row
trepar["StudyDay"] = pd.to_numeric(trepar["StudyDay"], errors="coerce")
pt = trepar[trepar["StudyDay"] == 1].drop_duplicates("SubjectID").copy()
missing_s1 = set(trepar["SubjectID"].unique()) - set(pt["SubjectID"].unique())
if missing_s1:
    fallback = (
        trepar[trepar["SubjectID"].isin(missing_s1)]
        .sort_values("StudyDay")
        .groupby("SubjectID")
        .first()
        .reset_index()
    )
    pt = pd.concat([pt, fallback], ignore_index=True)
    print(f"  Patients without StudyDay==1 (used first row): {len(missing_s1)}")

pt = pt.drop_duplicates("SubjectID").copy()
N  = len(pt)
print(f"\n  One-row-per-patient dataset    : {N} patients")

# Parse date columns
for col in ["ICUAdmissionDate", "ICUDischargeDate", "DOD"]:
    if col in pt.columns:
        pt[col] = pd.to_datetime(pt[col], errors="coerce")

print(f"  Patients with original DOD     : {pt['DOD'].notna().sum()}")
print(f"  Patients without original DOD  : {pt['DOD'].isna().sum()}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — APPLY CORRECTED DOD FROM MANUAL REVIEW FILE
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2 — Apply corrected DOD from manual review file")

new_dod_raw = pd.read_csv(str(NEW_DOD_PATH), low_memory=False)

print(f"\n  Correction file shape: {new_dod_raw.shape[0]} rows × {new_dod_raw.shape[1]} cols")
print(f"  Columns: {new_dod_raw.columns.tolist()}")

# Auto-detect SubjectID column
id_col = next(
    (c for c in new_dod_raw.columns
     if "subject" in c.lower() or c.lower() in ["id", "subjectid"]),
    new_dod_raw.columns[0]
)

# Auto-detect DOD column — check last two columns first, then scan all
dod_col = next(
    (c for c in new_dod_raw.columns[-2:]
     if any(kw in c.lower()
            for kw in ["dod", "death", "died", "date_of_death", "deathdate",
                       "death date", "death_date"])),
    None
)
if dod_col is None:
    dod_col = next(
        (c for c in new_dod_raw.columns
         if any(kw in c.lower()
                for kw in ["dod", "death", "died", "date_of_death",
                           "death date", "death_date"])),
        new_dod_raw.columns[-1]  # final fallback
    )

print(f"\n  Detected SubjectID column : '{id_col}'")
print(f"  Detected DOD column       : '{dod_col}'")

# Parse SubjectID and DOD in the correction file
new_dod_raw[id_col] = pd.to_numeric(new_dod_raw[id_col], errors="coerce")
new_dod_raw[dod_col] = (
    new_dod_raw[dod_col]
    .astype(str).str.strip().str.lower()
    .replace({"no dod": np.nan, "no dod ": np.nan, "nan": np.nan, "": np.nan})
)
new_dod_raw[dod_col] = pd.to_datetime(new_dod_raw[dod_col], errors="coerce")

# One row per patient in correction file
dod_corrections = (
    new_dod_raw[[id_col, dod_col]]
    .dropna(subset=[id_col])
    .rename(columns={id_col: "SubjectID", dod_col: "corrected_DOD"})
    .copy()
)
dod_corrections["SubjectID"] = dod_corrections["SubjectID"].astype(int)
dod_per_pt = (
    dod_corrections.groupby("SubjectID")["corrected_DOD"]
    .first()
    .reset_index()
)

print(f"\n  Unique patients in correction file : {dod_per_pt['SubjectID'].nunique()}")
print(f"  With corrected DOD date            : {dod_per_pt['corrected_DOD'].notna().sum()}")
print(f"  Confirmed alive (NaT = no death)   : {dod_per_pt['corrected_DOD'].isna().sum()}")

# Merge corrections into patient-level dataset
pt = pt.merge(dod_per_pt, on="SubjectID", how="left")

# Audit: categorise each patient in the correction file
in_file = pt["SubjectID"].isin(dod_per_pt["SubjectID"])
pt_in   = pt[in_file].copy()
both    = pt_in["DOD"].notna() & pt_in["corrected_DOD"].notna()
same    = both & (pt_in["DOD"].dt.date == pt_in["corrected_DOD"].dt.date)
changed = both & (pt_in["DOD"].dt.date != pt_in["corrected_DOD"].dt.date)
added   = pt_in["DOD"].isna()  & pt_in["corrected_DOD"].notna()
alive   = pt_in["DOD"].notna() & pt_in["corrected_DOD"].isna()

print(f"\n  Patients in correction file : {in_file.sum()}")
print(f"    DOD unchanged (same)      : {same.sum()}")
print(f"    DOD corrected to new date : {changed.sum()}")
print(f"    DOD added (was missing)   : {added.sum()}")
print(f"    Patient alive (DOD removed): {alive.sum()}")
print(f"  Patients not in file (DOD kept from TREPAR): {(~in_file).sum()}")

# Build DOD_updated: use correction where available, keep original otherwise
pt["DOD_updated"] = pt["DOD"].copy()
pt.loc[in_file, "DOD_updated"] = pt.loc[in_file, "corrected_DOD"]

print(f"\n  DOD_updated: {pt['DOD_updated'].notna().sum()} with death date, "
      f"{pt['DOD_updated'].isna().sum()} alive/unknown")

# Save discrepancy report for data owner
disc_rows = []
for _, row in pt[in_file].iterrows():
    old_dod = row["DOD"]
    new_dod = row["corrected_DOD"]
    if pd.isna(old_dod) and pd.isna(new_dod):
        continue
    if pd.notna(old_dod) and pd.notna(new_dod) and old_dod.date() == new_dod.date():
        continue
    disc_rows.append({
        "SubjectID"       : int(row["SubjectID"]),
        "old_DOD"         : str(old_dod.date()) if pd.notna(old_dod) else "NaT",
        "corrected_DOD"   : str(new_dod.date()) if pd.notna(new_dod) else "NaT (alive)",
        "ICUAdmissionDate": str(row["ICUAdmissionDate"].date())
                            if pd.notna(row["ICUAdmissionDate"]) else "—",
        "change_type"     : (
            "date_changed" if (pd.notna(old_dod) and pd.notna(new_dod)) else
            "dod_added"    if pd.isna(old_dod) else
            "patient_alive"
        ),
    })

disc_df = pd.DataFrame(disc_rows)
disc_path = os.path.join(OUTPUT_DIR, "dod_discrepancy_report.csv")
disc_df.to_csv(disc_path, index=False)
print(f"\n  DOD discrepancy report: {len(disc_df)} changed patients → {disc_path}")
if len(disc_df) > 0:
    print(disc_df.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — RECOMPUTE MORTALITY AND SURVIVAL FROM CORRECTED DOD
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 3 — Recompute mortality and survival from corrected DOD")

pt["days_to_death"] = (pt["DOD_updated"] - pt["ICUAdmissionDate"]).dt.days

# ICU mortality: died on or before ICU discharge date
# If ICU discharge date is missing, we use the ICU admission date as a proxy
# floor (i.e. only count deaths that occurred on admission day or sooner) —
# this is conservative. Missing ICUAdmissionDate → NaN.
days_to_icu_dc = (pt["ICUDischargeDate"] - pt["ICUAdmissionDate"]).dt.days

def compute_flag(days_to_death, cutoff, has_admission):
    """Return 1 if died within cutoff days, 0 if survived or no death recorded.
       NaN if ICU admission date is missing (can't compute)."""
    result = np.where(
        ~has_admission,       np.nan,
        np.where(
            pt["DOD_updated"].isna(), 0,
            np.where(days_to_death <= cutoff, 1, 0)
        )
    ).astype(float)
    return result

has_adm = pt["ICUAdmissionDate"].notna()

# ICU mortality
pt[MORT_ICU] = np.where(
    ~has_adm, np.nan,
    np.where(
        pt["DOD_updated"].isna(), 0,
        np.where(
            pt["days_to_death"] <= days_to_icu_dc.fillna(0), 1, 0
        )
    )
).astype(float)
# Patients with no ICU discharge date: died in ICU if DOD <= some reasonable window
# Use 365 days as outer bound for "still in ICU" — avoids false 0s
no_dc = pt["ICUDischargeDate"].isna() & pt["DOD_updated"].notna() & has_adm
pt.loc[no_dc, MORT_ICU] = np.where(
    pt.loc[no_dc, "days_to_death"] >= 0, 1, 0
)

pt[MORT_30D]  = compute_flag(pt["days_to_death"],  30, has_adm)
pt[MORT_60D]  = compute_flag(pt["days_to_death"],  60, has_adm)
pt[MORT_90D]  = compute_flag(pt["days_to_death"],  90, has_adm)
pt[MORT_180D] = compute_flag(pt["days_to_death"], 180, has_adm)

# 90-day survival time: days from ICU admission to death, capped at 90
# Alive at day 90 → surv_time_90d = 90
# Missing ICU admission → NaN
pt[SURV_TIME_90D] = np.where(
    ~has_adm, np.nan,
    np.where(
        pt["DOD_updated"].isna(), 90.0,
        pt["days_to_death"].clip(upper=90)
    )
)
# Ensure no negative survival times (DOD before ICU admission = data error → NaN)
pt.loc[pt[SURV_TIME_90D] < 0, SURV_TIME_90D] = np.nan
pt.loc[pt[MORT_90D].isna(),  SURV_TIME_90D] = np.nan

# Summary
print(f"\n  Recomputed mortality (from corrected DOD):")
print(f"  {'Outcome':<20} {'N events':>10} {'% of total':>12} {'Missing':>10}")
print(f"  {'─'*20} {'─'*10} {'─'*12} {'─'*10}")
for label, col in [
    ("ICU",     MORT_ICU),
    ("30-day",  MORT_30D),
    ("60-day",  MORT_60D),
    ("90-day",  MORT_90D),
    ("180-day", MORT_180D),
]:
    n_ev  = int(pt[col].sum()) if pt[col].notna().any() else 0
    n_tot = int(pt[col].notna().sum())
    n_mis = int(pt[col].isna().sum())
    pct   = n_ev / n_tot * 100 if n_tot > 0 else np.nan
    print(f"  {label:<20} {n_ev:>10} {pct:>11.1f}% {n_mis:>10}")

print(f"\n  90-day survival time (surv_time_90d):")
s = pt[SURV_TIME_90D].dropna()
print(f"    N with value      : {len(s)}")
print(f"    Median [IQR]      : {np.median(s):.1f} "
      f"[{np.percentile(s,25):.1f}–{np.percentile(s,75):.1f}]")
print(f"    Censored at 90d   : {int((s==90).sum())}")
print(f"    Missing           : {int(pt[SURV_TIME_90D].isna().sum())}")

# Comparison vs original stored columns (audit)
print(f"\n  Comparison: recomputed vs original stored columns")
print(f"  {'Outcome':<20} {'Recomputed':>12} {'Stored':>10} {'Agree':>10} {'Differ':>8}")
print(f"  {'─'*20} {'─'*12} {'─'*10} {'─'*10} {'─'*8}")
stored_map = {
    MORT_ICU  : "ICUMortality",
    MORT_30D  : "Mortality30DayClean",
    MORT_60D  : "Mortality60DayClean",
    MORT_90D  : "Mortality90DayClean",
    MORT_180D : "Mortality180Day",
}
for new_col, old_col in stored_map.items():
    if old_col not in pt.columns:
        print(f"  {new_col:<20} {'':>12} {'NOT IN DATA':>10}")
        continue
    stored   = pd.to_numeric(pt[old_col], errors="coerce")
    recomp   = pt[new_col]
    both     = stored.notna() & recomp.notna()
    agree    = int((stored[both].round() == recomp[both].round()).sum())
    differ   = int(both.sum()) - agree
    n_stored = int(stored.sum()) if stored.notna().any() else 0
    n_new    = int(recomp.sum()) if recomp.notna().any() else 0
    print(f"  {new_col:<20} {n_new:>12} {n_stored:>10} "
          f"{agree:>6}/{both.sum():<4} {differ:>8}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — MERGE STEROID GROUP CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 4 — Merge steroid group classification")

steroid = pd.read_csv(str(STEROID_CLASS_PATH), low_memory=False)
steroid["SubjectID"] = pd.to_numeric(steroid["SubjectID"], errors="coerce")

if "steroid_group" not in steroid.columns:
    print("\n  ERROR: 'steroid_group' not found in steroid_source_classification.csv")
    print("  Re-run compare_steroids_refined.py first.")
    sys.stdout = sys.__stdout__
    report_file.close()
    raise SystemExit(1)

# All columns to bring across from steroid classification
steroid_cols = [c for c in [
    "SubjectID", "steroid_group",
    "confirmed_yes_pre_s1", "confirmed_no_pre_s1",
    "pre_s1_missing", "source_conflict",
    "steroid_both_pre_and_post", "alir_use_confirmed",
    "chg_before_s1", "chg_after_s1", "chg_has_steroid", "chg_confirmed_no",
    "alir_steroid", "pre_gc1", "man_before_s1", "man_after_s1", "man_has_steroid",
] if c in steroid.columns]

pt = pt.merge(steroid[steroid_cols], on="SubjectID", how="left")

print(f"\n  Steroid group distribution (before override):")
print(f"  {'Group':<25} {'N':>8}")
print(f"  {'─'*25} {'─'*8}")
for g, n in pt["steroid_group"].value_counts(dropna=False).items():
    print(f"  {str(g):<25} {n:>8}")

n_missing_group = pt["steroid_group"].isna().sum()
if n_missing_group > 0:
    print(f"\n  ⚠️  {n_missing_group} patients have no steroid group — "
          f"they will be excluded from analysis.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — APPLY PATIENT OVERRIDE AND EXCLUSIONS
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 5 — Apply patient override and exclude Missing group")

# Patient 5382 override (confirmed No_Steroid by chart review)
mask_override = pt["SubjectID"] == OVERRIDE_SUBJECT_ID
if mask_override.any():
    old_grp = pt.loc[mask_override, "steroid_group"].values[0]
    pt.loc[mask_override, "steroid_group"] = OVERRIDE_STEROID_GROUP
    print(f"\n  OVERRIDE: SubjectID {OVERRIDE_SUBJECT_ID} — "
          f"'{old_grp}' → '{OVERRIDE_STEROID_GROUP}'")
else:
    print(f"\n  SubjectID {OVERRIDE_SUBJECT_ID} not found in dataset — no override applied.")

# Exclude Missing group (no steroid data from any source)
n_before = len(pt)
pt = pt[pt["steroid_group"] != "Missing"].copy()
pt = pt[pt["steroid_group"].notna()].copy()
n_excluded = n_before - len(pt)
print(f"\n  Excluded (Missing / no steroid data): {n_excluded} patients")
print(f"  Remaining for analysis: {len(pt)} patients")

print(f"\n  Final steroid group distribution:")
print(f"  {'Group':<25} {'N':>8} {'%':>7}")
for g, n in pt["steroid_group"].value_counts().items():
    print(f"  {g:<25} {n:>8} {n/len(pt)*100:>6.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — DERIVE HELPER COLUMNS
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 6 — Derive helper columns")

# sex_female (0/1)
if "Gender" in pt.columns:
    pt["sex_female"] = (
        pt["Gender"].astype(str).str.strip().str.lower()
        .isin(["f", "female", "2"])
    ).astype(float)
    pt.loc[pt["Gender"].isna(), "sex_female"] = np.nan
    print(f"\n  sex_female: {int(pt['sex_female'].sum())} female, "
          f"{int((pt['sex_female']==0).sum())} male, "
          f"{int(pt['sex_female'].isna().sum())} missing")

# VasopressorsOnSampleDay1 — standardise to 0/1
if "VasopressorsOnSampleDay1" in pt.columns:
    pt["VasopressorsOnSampleDay1"] = (
        pt["VasopressorsOnSampleDay1"].astype(str).str.strip().str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    )

# Cohort flags
pt["cohort_pneumonia"] = (
    pd.to_numeric(pt.get("Pneumonia", pd.Series(dtype=float)), errors="coerce") == 1
).astype(float)

if "GroupClass_SubjectBased" in pt.columns:
    pt["cohort_ards"] = (
        pt["GroupClass_SubjectBased"].astype(str).str.strip().str.upper() == "ARDS"
    ).astype(float)
else:
    pt["cohort_ards"] = np.nan

if "SepsisType" in pt.columns:
    sepsis_str = pt["SepsisType"].astype(str).str.strip()
    pt["cohort_sepsis_vaso"] = np.where(
        pt["SepsisType"].isna(),       np.nan,
        np.where(sepsis_str == "NoSepsis", 0,
        np.where(pt["VasopressorsOnSampleDay1"] == 1, 1, 0))
    )
else:
    pt["cohort_sepsis_vaso"] = np.nan

# Binary exposure flag for Cox models
# 1 = Any pre-enrollment steroid (Before_Only or Both_Pre_And_Post)
# 0 = No_Steroid
# NaN = After_Only (excluded from primary Cox analysis)
pt["exposure_pre_enrollment"] = np.where(
    pt["steroid_group"].isin(["Before_Only", "Both_Pre_And_Post"]), 1,
    np.where(pt["steroid_group"] == "No_Steroid", 0, np.nan)
)

print(f"\n  Cohort sizes (non-exclusive):")
for cohort_name, col in [
    ("Pneumonia",           "cohort_pneumonia"),
    ("ARDS",                "cohort_ards"),
    ("Sepsis + Vasopressor","cohort_sepsis_vaso"),
]:
    n = int(pd.to_numeric(pt[col], errors="coerce").sum())
    print(f"    {cohort_name:<25}: {n}")

print(f"\n  Exposure flag (pre-enrollment Cox analysis):")
exp_counts = pt["exposure_pre_enrollment"].value_counts(dropna=False)
print(f"    Any pre-enrollment (1): {int(exp_counts.get(1.0, 0))}")
print(f"    No steroid (0)        : {int(exp_counts.get(0.0, 0))}")
print(f"    After only (NaN)      : {int(pt['exposure_pre_enrollment'].isna().sum())}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — SAVE MASTER DATASET
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 7 — Save master dataset")

pt.to_csv(DATA_PATH, index=False)

print(f"\n  ✅ Saved: {DATA_PATH}")
print(f"     Shape: {pt.shape[0]} rows × {pt.shape[1]} columns")

# Column manifest
print(f"\n  New columns added by this script:")
new_cols = [
    MORT_ICU, MORT_30D, MORT_60D, MORT_90D, MORT_180D,
    SURV_TIME_90D, "DOD_updated", "days_to_death",
    "sex_female", "cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso",
    "exposure_pre_enrollment",
]
for col in new_cols:
    if col in pt.columns:
        n_valid = int(pt[col].notna().sum())
        print(f"    {col:<30}: {n_valid}/{len(pt)} non-null")

print(f"\n  Audit report: {report_path}")
print(f"  DOD discrepancy report: {disc_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
divider("FINAL SUMMARY — ready for downstream analysis")

print(f"""
  Dataset            : {DATA_PATH}
  Total patients     : {len(pt)}
  Steroid groups     :
    Before_Only         = {int((pt['steroid_group']=='Before_Only').sum())}
    Both_Pre_And_Post   = {int((pt['steroid_group']=='Both_Pre_And_Post').sum())}
    After_Only          = {int((pt['steroid_group']=='After_Only').sum())}
    No_Steroid          = {int((pt['steroid_group']=='No_Steroid').sum())}
  Any pre-enrollment  : {int(pt['steroid_group'].isin(['Before_Only','Both_Pre_And_Post']).sum())}
  Primary outcome     : {MORT_90D}  → {int(pt[MORT_90D].sum())} events ({pt[MORT_90D].mean()*100:.1f}%)
  Survival time col   : {SURV_TIME_90D}
  Cohorts:
    Pneumonia           = {int(pt['cohort_pneumonia'].sum())}
    ARDS                = {int(pt['cohort_ards'].sum())}
    Sepsis+Vasopressor  = {int(pt['cohort_sepsis_vaso'].sum())}

  Run downstream scripts in order:
    1_compare_steroids_refined.py          (produces steroid_source_classification.csv)
    2_preprocessing_distribution_check.py  (distribution/missingness QC)
    3_study_overview_figures.py            (consort + coverage figures)
    4_full_analysis_with_cox.py            (main analysis — all 5 groups, Cox PH)
    5_primary_analysis_logistic.py         (primary logistic regression)
    6_build_publication_tables.py          (Word eTables from CSVs)
""")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Master dataset saved to: {DATA_PATH}")