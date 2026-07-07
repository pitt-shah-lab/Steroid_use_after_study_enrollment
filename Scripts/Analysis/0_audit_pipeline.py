"""
full_pipeline_audit.py
═══════════════════════════════════════════════════════════════════════════════
Complete data audit for the Steroid Use After Study Start project.
Traces every patient from raw TREPAR all the way to the final analysis
populations, with exact counts at every step and math that adds up.

WHAT THIS SCRIPT AUDITS
─────────────────────────────────────────────────────────────────────────────
  BLOCK 1 — Raw TREPAR file
             Total rows, unique patients, StudyDay distribution

  BLOCK 2 — Drug-level source files
             Master Steroids File: rows, unique patients
             Hamam HA file: rows, unique patients

  BLOCK 3 — Disease cohort eligibility
             How many patients qualify for Pneumonia / ARDS / Sepsis+Vaso
             Mutually exclusive overlap breakdown (adds to 578)

  BLOCK 4 — Steroid group classification
             Before_Only / Both_Pre_And_Post / After_Only / No_Steroid
             Math check: all groups must sum to 578

  BLOCK 5 — Drug-level data coverage
             Of the 578 eligible patients, how many have granular data
             (medication name, dosage, duration) from Master + Hamam
             Broken down by steroid group and by disease cohort

  BLOCK 6 — Any_after analysis population
             Exposed (After_Only + Both_Pre_And_Post) vs No_Steroid
             Excluded (Before_Only)
             Final cohort sizes with exposed/comparator split

  BLOCK 7 — Any_before analysis population
             Same structure as Block 6

  BLOCK 8 — Math verification
             Every count cross-checked and any discrepancy flagged

USAGE
─────────────────────────────────────────────────────────────────────────────
    cd /path/to/Scripts/Analysis
    python full_pipeline_audit.py

OUTPUT
─────────────────────────────────────────────────────────────────────────────
    full_pipeline_audit_TIMESTAMP.txt  — complete audit log

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy openpyxl
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — edit these if your folder structure changes
# ─────────────────────────────────────────────────────────────────────────────

BASE = Path(
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis"
)

TREPAR_PATH        = BASE / "Steroid_Use_After_Study_Start/Data/TreparSampleID_5.9.25.csv"
MASTER_PATH        = BASE / "Steroid_Use_After_Study_Start/Data/Master Steroids File_040319.xlsx"
HAMAM_PATH         = BASE / "Steroid_Use_After_Study_Start/Data/ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
ANALYSIS_READY     = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/analysis_ready_dataset.csv"
STEROID_EVENTS     = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/steroid_events_merged_long.csv"
STEROID_ROLLUP     = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/steroid_patient_rollup.csv"

OUTPUT_DIR = BASE / "Steroid_Use_After_Study_Start/Outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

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
report_path = OUTPUT_DIR / f"full_pipeline_audit_{timestamp}.txt"
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"full_pipeline_audit.py")
print(f"Run time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Report   : {report_path}")


def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def check(label, got, expected):
    """Print a math check line. Flags mismatches with FAIL."""
    status = "OK" if got == expected else f"FAIL — expected {expected}"
    print(f"  CHECK  {label}: {got}  [{status}]")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 1 — RAW TREPAR
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 1 — Raw TREPAR file")

trepar = pd.read_csv(TREPAR_PATH, low_memory=False)
trepar["SubjectID"] = pd.to_numeric(trepar["SubjectID"], errors="coerce")
trepar["StudyDay"]  = pd.to_numeric(trepar["StudyDay"],  errors="coerce")

n_trepar_rows     = len(trepar)
n_trepar_patients = trepar["SubjectID"].nunique()
n_studyday1       = trepar[trepar["StudyDay"] == 1]["SubjectID"].nunique()

print(f"\n  File             : {TREPAR_PATH.name}")
print(f"  Total rows       : {n_trepar_rows:,}")
print(f"  Unique patients  : {n_trepar_patients:,}")
print(f"  Columns          : {trepar.shape[1]}")
print(f"\n  StudyDay distribution (top 10):")
print(trepar["StudyDay"].value_counts(dropna=False).head(10).to_string())
print(f"\n  Unique patients with StudyDay == 1 : {n_studyday1:,}")
print(f"  NOTE: Script 0 takes one row per patient using StudyDay==1,")
print(f"        then falls back to first available row if StudyDay==1 is missing.")
print(f"        This is why TREPAR rows ({n_trepar_rows:,}) >> unique patients ({n_trepar_patients:,}).")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 2 — DRUG-LEVEL SOURCE FILES
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 2 — Drug-level source files (Master Steroids + Hamam)")

print(f"\n  --- Master Steroids File ---")
master = pd.read_excel(MASTER_PATH)
master_id_col = "StudyID" if "StudyID" in master.columns else master.columns[0]
master[master_id_col] = pd.to_numeric(master[master_id_col], errors="coerce")
master_valid = master.dropna(subset=[master_id_col])
n_master_rows     = len(master_valid)
n_master_patients = master_valid[master_id_col].nunique()
print(f"  File             : {MASTER_PATH.name}")
print(f"  Total rows       : {len(master):,}")
print(f"  Usable rows      : {n_master_rows:,}")
print(f"  Unique patients  : {n_master_patients:,}")
print(f"  Columns          : {master.columns.tolist()}")

print(f"\n  --- Hamam HA File ---")
hamam = pd.read_excel(HAMAM_PATH)
hamam_id_col = "SubjectID" if "SubjectID" in hamam.columns else hamam.columns[0]
# Apply forward-fill for merged Excel cells
hamam[hamam_id_col] = hamam[hamam_id_col].ffill()
hamam[hamam_id_col] = pd.to_numeric(hamam[hamam_id_col], errors="coerce")
hamam_valid = hamam.dropna(subset=[hamam_id_col])
n_hamam_rows     = len(hamam_valid)
n_hamam_patients = hamam_valid[hamam_id_col].nunique()
print(f"  File             : {HAMAM_PATH.name}")
print(f"  Total rows       : {len(hamam):,}")
print(f"  Usable rows (after forward-fill): {n_hamam_rows:,}")
print(f"  Unique patients  : {n_hamam_patients:,}")

print(f"\n  COMBINED drug-level sources:")
print(f"  Master patients  : {n_master_patients:,}")
print(f"  Hamam patients   : {n_hamam_patients:,}")
master_ids = set(master_valid[master_id_col].dropna().astype(int))
hamam_ids  = set(hamam_valid[hamam_id_col].dropna().astype(int))
overlap    = master_ids & hamam_ids
union      = master_ids | hamam_ids
print(f"  Patients in both : {len(overlap):,}")
print(f"  Unique patients in either source: {len(union):,}")
print(f"  NOTE: Hamam overrides Master for shared patients (HA manually verified).")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 3 — DISEASE COHORT ELIGIBILITY
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 3 — Disease cohort eligibility (from analysis_ready_dataset.csv)")

df = pd.read_csv(ANALYSIS_READY, low_memory=False)
df["SubjectID"] = pd.to_numeric(df["SubjectID"], errors="coerce")
for col in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

n_total = len(df)
print(f"\n  File             : analysis_ready_dataset.csv")
print(f"  Total patients   : {n_total:,}")

n_pneu = int(df["cohort_pneumonia"].eq(1).sum())
n_ards = int(df["cohort_ards"].eq(1).sum())
n_seps = int(df["cohort_sepsis_vaso"].eq(1).sum())

print(f"\n  Disease cohort sizes (NON-EXCLUSIVE — patients can be in multiple):")
print(f"  Pneumonia            : {n_pneu:,}")
print(f"  ARDS                 : {n_ards:,}")
print(f"  Sepsis+Vasopressor   : {n_seps:,}")
print(f"  NOTE: These do NOT sum to {n_total} because patients can belong to multiple cohorts.")

# Mutually exclusive overlap groups
def overlap_label(row):
    p = row["cohort_pneumonia"] == 1
    a = row["cohort_ards"] == 1
    s = row["cohort_sepsis_vaso"] == 1
    if p and a and s:  return "All three"
    if p and a:        return "Pneumonia + ARDS"
    if p and s:        return "Pneumonia + Sepsis"
    if a and s:        return "ARDS + Sepsis"
    if p:              return "Pneumonia only"
    if a:              return "ARDS only"
    if s:              return "Sepsis only"
    return "None"

df["overlap"] = df.apply(overlap_label, axis=1)

print(f"\n  Mutually exclusive overlap groups (MUST sum to {n_total}):")
overlap_counts = df["overlap"].value_counts()
for label, n in overlap_counts.items():
    print(f"    {label:<35} : {n:,}")
check("Overlap groups sum", overlap_counts.sum(), n_total)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 4 — STEROID GROUP CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 4 — Steroid group classification")

group_counts = df["steroid_group"].value_counts(dropna=False)
print(f"\n  steroid_group distribution:")
for g, n in group_counts.items():
    pct = n / n_total * 100
    print(f"    {str(g):<25} : {n:>5,}  ({pct:.1f}%)")

n_before   = int((df["steroid_group"] == "Before_Only").sum())
n_both     = int((df["steroid_group"] == "Both_Pre_And_Post").sum())
n_after    = int((df["steroid_group"] == "After_Only").sum())
n_none     = int((df["steroid_group"] == "No_Steroid").sum())
n_sum      = n_before + n_both + n_after + n_none

print(f"\n  Math check:")
print(f"    Before_Only ({n_before}) + Both_Pre_And_Post ({n_both}) + "
      f"After_Only ({n_after}) + No_Steroid ({n_none}) = {n_sum}")
check("Four groups sum to total", n_sum, n_total)

n_any_steroid = n_before + n_both + n_after
print(f"\n  Any steroid (all 3 exposed groups) : {n_any_steroid:,}")
print(f"  No steroid                         : {n_none:,}")
check("Exposed + No_Steroid sum", n_any_steroid + n_none, n_total)

print(f"\n  Manual override applied:")
print(f"    SubjectID 5382 confirmed No_Steroid via manual chart review.")
print(f"    Automated 5-source classification was corrected.")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 5 — DRUG-LEVEL DATA COVERAGE
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 5 — Drug-level data coverage (name / dose / duration)")

print(f"\n  Source files for drug-level detail:")
print(f"    Master Steroids File : {n_master_patients:,} unique patients, {n_master_rows:,} dose events")
print(f"    Hamam HA file        : {n_hamam_patients:,} unique patients (manually reviewed, overrides Master)")
print(f"    Combined unique      : {len(union):,} patients with ANY drug-level record")

if STEROID_ROLLUP.exists():
    rollup = pd.read_csv(STEROID_ROLLUP, low_memory=False)
    rollup["SubjectID"] = pd.to_numeric(rollup["SubjectID"], errors="coerce")

    n_has_data     = int(rollup["Has_Any_Steroid_Event"].eq(True).sum())
    n_has_name     = int(rollup["Drug_Class_Groups_Used"].notna().sum())
    n_has_duration = int(rollup["Duration_TotalSpanDays"].notna().sum())

    print(f"\n  From steroid_patient_rollup.csv ({len(rollup):,} rows):")
    print(f"    Has any steroid event    : {n_has_data:,}")
    print(f"    Has medication name      : {n_has_name:,}")
    print(f"    Has duration             : {n_has_duration:,}")
    print(f"    NOTE: Name/dose/duration are perfectly correlated — a record")
    print(f"    only exists when all three are present in the source file.")

if STEROID_EVENTS.exists():
    events = pd.read_csv(STEROID_EVENTS, low_memory=False)
    events["SubjectID"] = pd.to_numeric(events["SubjectID"], errors="coerce")
    n_event_rows      = len(events)
    n_event_patients  = events["SubjectID"].nunique()
    n_has_dose        = int(events["Dosage_Raw"].notna().sum())
    n_patients_dose   = int(events[events["Dosage_Raw"].notna()]["SubjectID"].nunique())
    print(f"\n  From steroid_events_merged_long.csv ({n_event_rows:,} event rows):")
    print(f"    Unique patients          : {n_event_patients:,}")
    print(f"    Event rows with dosage   : {n_has_dose:,}")
    print(f"    Patients with any dosage : {n_patients_dose:,}")

# Coverage by steroid group
print(f"\n  Drug-level coverage BY STEROID GROUP:")
print(f"  {'Group':<25} {'N in group':>12} {'N with drug data':>17} {'% covered':>11}")
print(f"  {'─'*25} {'─'*12} {'─'*17} {'─'*11}")

if STEROID_ROLLUP.exists():
    coverage = df.merge(
        rollup[["SubjectID", "Has_Any_Steroid_Event"]],
        on="SubjectID", how="left"
    )
    coverage["Has_Any_Steroid_Event"] = coverage["Has_Any_Steroid_Event"].fillna(False)

    for g in ["Before_Only", "Both_Pre_And_Post", "After_Only", "No_Steroid"]:
        sub    = coverage[coverage["steroid_group"] == g]
        n_grp  = len(sub)
        n_data = int(sub["Has_Any_Steroid_Event"].sum())
        pct    = n_data / n_grp * 100 if n_grp > 0 else 0
        print(f"  {g:<25} {n_grp:>12,} {n_data:>17,} {pct:>10.1f}%")

    n_with_data  = int(coverage["Has_Any_Steroid_Event"].sum())
    n_no_data    = n_total - n_with_data
    print(f"\n  TOTAL with drug-level data   : {n_with_data:,}  ({n_with_data/n_total*100:.1f}%)")
    print(f"  TOTAL without drug-level data: {n_no_data:,}  ({n_no_data/n_total*100:.1f}%)")
    print(f"  NOTE: 'Without data' does NOT mean no steroid — it means the steroid")
    print(f"  classification came from charge/presample/manual/ALIR sources which")
    print(f"  confirm YES/NO steroid use but do not capture drug name, dose, or duration.")

# Coverage by disease cohort
print(f"\n  Drug-level coverage BY DISEASE COHORT:")
print(f"  {'Cohort':<35} {'N total':>8} {'N with data':>12} {'% covered':>11}")
print(f"  {'─'*35} {'─'*8} {'─'*12} {'─'*11}")

if STEROID_ROLLUP.exists():
    for label, col in [("Pneumonia", "cohort_pneumonia"),
                        ("ARDS", "cohort_ards"),
                        ("Sepsis+Vasopressor", "cohort_sepsis_vaso")]:
        sub   = coverage[coverage[col] == 1]
        n_c   = len(sub)
        n_d   = int(sub["Has_Any_Steroid_Event"].sum())
        pct   = n_d / n_c * 100 if n_c > 0 else 0
        print(f"  {label:<35} {n_c:>8,} {n_d:>12,} {pct:>10.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 6 — ANY_AFTER ANALYSIS POPULATION
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 6 — any_after analysis population")

n_aa_exposed    = n_after + n_both      # After_Only + Both_Pre_And_Post
n_aa_comparator = n_none                # No_Steroid
n_aa_excluded   = n_before              # Before_Only
n_aa_total      = n_aa_exposed + n_aa_comparator

print(f"\n  Exposed   : After_Only ({n_after}) + Both_Pre_And_Post ({n_both}) = {n_aa_exposed}")
print(f"  Comparator: No_Steroid = {n_aa_comparator}")
print(f"  Excluded  : Before_Only = {n_aa_excluded}")
print(f"             (steroid before enrollment only — not valid for any_after)")
print(f"  Analysis population: {n_aa_total}")
check("Exposed + Comparator + Excluded = Total", n_aa_exposed + n_aa_comparator + n_aa_excluded, n_total)

df_aa = df[df["steroid_group"].isin(["After_Only", "Both_Pre_And_Post", "No_Steroid"])].copy()
df_aa["exposure"] = np.where(df_aa["steroid_group"].isin(["After_Only", "Both_Pre_And_Post"]), 1, 0)

print(f"\n  any_after cohort sizes:")
print(f"  {'Cohort':<25} {'Total':>7} {'Exposed':>9} {'Comparator':>12}")
print(f"  {'─'*25} {'─'*7} {'─'*9} {'─'*12}")
for label, col in [("Pneumonia", "cohort_pneumonia"),
                    ("ARDS", "cohort_ards"),
                    ("Sepsis+Vasopressor", "cohort_sepsis_vaso")]:
    sub  = df_aa[df_aa[col] == 1]
    n_t  = len(sub)
    n_e  = int((sub["exposure"] == 1).sum())
    n_c  = int((sub["exposure"] == 0).sum())
    print(f"  {label:<25} {n_t:>7,} {n_e:>9,} {n_c:>12,}")
    check(f"{label} exposed+comparator", n_e + n_c, n_t)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 7 — ANY_BEFORE ANALYSIS POPULATION
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 7 — any_before analysis population")

n_ab_exposed    = n_before + n_both     # Before_Only + Both_Pre_And_Post
n_ab_comparator = n_none                # No_Steroid
n_ab_excluded   = n_after               # After_Only
n_ab_total      = n_ab_exposed + n_ab_comparator

print(f"\n  Exposed   : Before_Only ({n_before}) + Both_Pre_And_Post ({n_both}) = {n_ab_exposed}")
print(f"  Comparator: No_Steroid = {n_ab_comparator}")
print(f"  Excluded  : After_Only = {n_ab_excluded}")
print(f"             (steroid after enrollment only — not valid for any_before)")
print(f"  Analysis population: {n_ab_total}")
check("Exposed + Comparator + Excluded = Total", n_ab_exposed + n_ab_comparator + n_ab_excluded, n_total)

df_ab = df[df["steroid_group"].isin(["Before_Only", "Both_Pre_And_Post", "No_Steroid"])].copy()
df_ab["exposure"] = np.where(df_ab["steroid_group"].isin(["Before_Only", "Both_Pre_And_Post"]), 1, 0)

print(f"\n  any_before cohort sizes:")
print(f"  {'Cohort':<25} {'Total':>7} {'Exposed':>9} {'Comparator':>12}")
print(f"  {'─'*25} {'─'*7} {'─'*9} {'─'*12}")
for label, col in [("Pneumonia", "cohort_pneumonia"),
                    ("ARDS", "cohort_ards"),
                    ("Sepsis+Vasopressor", "cohort_sepsis_vaso")]:
    sub  = df_ab[df_ab[col] == 1]
    n_t  = len(sub)
    n_e  = int((sub["exposure"] == 1).sum())
    n_c  = int((sub["exposure"] == 0).sum())
    print(f"  {label:<25} {n_t:>7,} {n_e:>9,} {n_c:>12,}")
    check(f"{label} exposed+comparator", n_e + n_c, n_t)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK 8 — FULL MATH VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────
divider("BLOCK 8 — Full math verification")

print(f"\n  Starting population:")
print(f"    TREPAR unique patients           : {n_trepar_patients:,}")
print(f"    After StudyDay==1 filter         : {n_studyday1:,}")
print(f"    After disease cohort filter      : {n_total:,}")
print(f"    (patients not in any of the 3 cohorts are excluded)")

print(f"\n  Steroid group math ({n_total} total):")
print(f"    Before_Only                      : {n_before:,}")
print(f"    Both_Pre_And_Post                : {n_both:,}")
print(f"    After_Only                       : {n_after:,}")
print(f"    No_Steroid                       : {n_none:,}")
print(f"    Sum                              : {n_before+n_both+n_after+n_none:,}")
check("Steroid groups sum to total", n_before+n_both+n_after+n_none, n_total)

print(f"\n  any_after analysis ({n_aa_total} analyzable):")
print(f"    Exposed (After+Both)             : {n_aa_exposed:,}")
print(f"    Comparator (No_Steroid)          : {n_aa_comparator:,}")
print(f"    Excluded (Before_Only)           : {n_aa_excluded:,}")
check("any_after sums to total", n_aa_exposed+n_aa_comparator+n_aa_excluded, n_total)

print(f"\n  any_before analysis ({n_ab_total} analyzable):")
print(f"    Exposed (Before+Both)            : {n_ab_exposed:,}")
print(f"    Comparator (No_Steroid)          : {n_ab_comparator:,}")
print(f"    Excluded (After_Only)            : {n_ab_excluded:,}")
check("any_before sums to total", n_ab_exposed+n_ab_comparator+n_ab_excluded, n_total)

print(f"\n  Drug-level data coverage:")
print(f"    Master Steroids File patients    : {n_master_patients:,}")
print(f"    Hamam HA file patients           : {n_hamam_patients:,}")
print(f"    Union (any drug-level record)    : {len(union):,}")
if STEROID_ROLLUP.exists():
    print(f"    Patients in rollup with data     : {n_has_data:,}")
    print(f"    Patients with no drug-level data : {n_total - n_has_data:,}")
    print(f"    NOTE: No drug-level data does NOT mean no steroid.")
    print(f"    Those patients were classified via charge/presample/manual/ALIR")
    print(f"    which confirm steroid use but carry no name/dose/duration detail.")


# ─────────────────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────────────────
divider("DONE")
print(f"\n  Audit report saved to: {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Audit report saved to: {report_path}")