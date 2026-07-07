"""
4_steroid_data_coverage_check.py
═══════════════════════════════════════════════════════════════════════════════
Takes the full eligible disease cohort (Pneumonia / ARDS / Sepsis+Vasopressor,
from analysis_ready_dataset.csv) and joins it against the steroid drug-level
rollup produced by 3_steroid_drug_extraction.py (steroid_patient_rollup.csv),
so you can see — for EVERY eligible patient — whether real steroid name/dose/
duration data exists, not just the patients who happen to have it.

Patients with NO match in either Master Steroids File or Hamam are KEPT in
the output (not dropped), with Has_Steroid_Data = False and the rest of the
steroid columns blank, so the coverage gap is visible rather than hidden.

OUTPUT
─────────────────────────────────────────────────────────────────────────────
  steroid_data_coverage.csv
    One row per eligible patient (Pneumonia/ARDS/Sepsis+Vaso), columns:
      SubjectID, Disease_Cohort, Has_Steroid_Data, Has_Usable_Timing_Group,
      Timing_Group, Duration_TotalSpanDays, Duration_LongestConsecutiveDays,
      N_Steroid_Events, Drug_Class_Groups_Used

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install pandas

USAGE
─────────────────────────────────────────────────────────────────────────────
  Edit the file paths in the CONFIG block below, then:
      python 4_steroid_data_coverage_check.py
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — EDIT THESE PATHS
# ═══════════════════════════════════════════════════════════════════════════════

ANALYSIS_READY_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "analysis_ready_dataset.csv"
)

STEROID_ROLLUP_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "steroid_patient_rollup.csv"
)

OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════════════════════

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
report_path = os.path.join(OUTPUT_DIR, f"steroid_coverage_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script  : 4_steroid_data_coverage_check.py")
print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD ELIGIBLE DISEASE COHORT
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 1 — Load eligible disease cohort (Pneumonia / ARDS / Sepsis+Vaso)")

analysis_ready = pd.read_csv(ANALYSIS_READY_PATH, low_memory=False)
print(f"\n  Loaded: {ANALYSIS_READY_PATH}")
print(f"  Shape : {analysis_ready.shape[0]} rows x {analysis_ready.shape[1]} cols")

analysis_ready["SubjectID"] = pd.to_numeric(analysis_ready["SubjectID"], errors="coerce")
analysis_ready = analysis_ready.dropna(subset=["SubjectID"]).copy()
analysis_ready["SubjectID"] = analysis_ready["SubjectID"].astype(int)

cohort_cols = [c for c in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]
               if c in analysis_ready.columns]
missing_cohort_cols = [c for c in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]
                        if c not in analysis_ready.columns]
if missing_cohort_cols:
    print(f"\n  ⚠️  WARNING: expected cohort columns not found and will be "
          f"skipped: {missing_cohort_cols}")

for c in cohort_cols:
    analysis_ready[c] = pd.to_numeric(analysis_ready[c], errors="coerce")

# Eligible = in at least one of the 3 disease cohorts
eligible_mask = (analysis_ready[cohort_cols] == 1).any(axis=1)
eligible = analysis_ready.loc[eligible_mask, ["SubjectID"] + cohort_cols].drop_duplicates("SubjectID").copy()

def cohort_label(row):
    labels = []
    if row.get("cohort_pneumonia") == 1:
        labels.append("Pneumonia")
    if row.get("cohort_ards") == 1:
        labels.append("ARDS")
    if row.get("cohort_sepsis_vaso") == 1:
        labels.append("Sepsis+Vasopressor")
    return "; ".join(labels) if labels else np.nan

eligible["Disease_Cohort"] = eligible.apply(cohort_label, axis=1)
eligible = eligible[["SubjectID", "Disease_Cohort"]]

print(f"\n  Eligible patients (any of {cohort_cols}): {len(eligible)}")
print(f"\n  Breakdown by cohort membership:")
print(eligible["Disease_Cohort"].value_counts(dropna=False).to_string())


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LOAD STEROID ROLLUP (from 3_steroid_drug_extraction.py output)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2 — Load steroid patient rollup")

rollup = pd.read_csv(STEROID_ROLLUP_PATH, low_memory=False)
print(f"\n  Loaded: {STEROID_ROLLUP_PATH}")
print(f"  Shape : {rollup.shape[0]} rows x {rollup.shape[1]} cols")
print(f"  Columns: {rollup.columns.tolist()}")

rollup["SubjectID"] = pd.to_numeric(rollup["SubjectID"], errors="coerce")
rollup = rollup.dropna(subset=["SubjectID"]).copy()
rollup["SubjectID"] = rollup["SubjectID"].astype(int)
rollup = rollup.drop_duplicates("SubjectID")

# Drop the rollup's own Disease_Cohort — we already have a (more complete)
# version from analysis_ready_dataset.csv for the FULL eligible population.
# The rollup's version was only ever populated for patients who happened to
# have a steroid event, which is exactly the limitation we're correcting.
rollup_cols_to_use = [c for c in rollup.columns if c != "Disease_Cohort"]
rollup = rollup[rollup_cols_to_use]


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — LEFT JOIN — EVERY ELIGIBLE PATIENT, FLAGGED FOR STEROID DATA
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 3 — Build full coverage table")

coverage = eligible.merge(rollup, on="SubjectID", how="left")

# Patients with NO row at all in the rollup (i.e. never appeared in Master
# or Hamam) will have NaN in every rollup column after the left join.
# Make that explicit instead of leaving ambiguous NaNs:
coverage["Has_Steroid_Data"] = coverage["Has_Any_Steroid_Event"].apply(
    lambda x: bool(x) if pd.notna(x) else False
)

# A patient can have Has_Steroid_Data = True but still have an unusable
# (NaN) Timing_Group, e.g. if they have a steroid event row but no
# matching enrollment date in TREPAR (see 3_steroid_drug_extraction.py
# warnings). Surface that distinction explicitly:
coverage["Has_Usable_Timing_Group"] = coverage["Timing_Group"].notna()

# Reorder columns for readability
front_cols = ["SubjectID", "Disease_Cohort", "Has_Steroid_Data",
              "Has_Usable_Timing_Group", "Timing_Group"]
other_cols = [c for c in coverage.columns
              if c not in front_cols and c != "Has_Any_Steroid_Event"]
coverage = coverage[front_cols + other_cols]

print(f"\n  Total eligible patients          : {len(coverage)}")
print(f"  Patients WITH steroid data found : {coverage['Has_Steroid_Data'].sum()}")
print(f"  Patients with NO steroid data     : {(~coverage['Has_Steroid_Data']).sum()}")
print(f"\n  Of those WITH data, usable Timing_Group: "
      f"{(coverage['Has_Steroid_Data'] & coverage['Has_Usable_Timing_Group']).sum()}")
print(f"  Of those WITH data, UNusable Timing_Group (event found but no "
      f"enrollment-date match): "
      f"{(coverage['Has_Steroid_Data'] & ~coverage['Has_Usable_Timing_Group']).sum()}")

print(f"\n  Timing_Group distribution among eligible patients (NaN = no "
      f"usable timing, whether due to no data or no enrollment-date match):")
print(coverage["Timing_Group"].value_counts(dropna=False).to_string())

print(f"\n  Coverage by disease cohort:")
cov_by_cohort = (
    coverage.groupby("Disease_Cohort")["Has_Steroid_Data"]
    .agg(["sum", "count"])
    .rename(columns={"sum": "n_with_data", "count": "n_total"})
)
cov_by_cohort["pct_with_data"] = (cov_by_cohort["n_with_data"] / cov_by_cohort["n_total"] * 100).round(1)
print(cov_by_cohort.to_string())

out_path = os.path.join(OUTPUT_DIR, "steroid_data_coverage.csv")
coverage_sorted = coverage.sort_values(["Has_Steroid_Data", "SubjectID"], ascending=[False, True])
coverage_sorted.to_csv(out_path, index=False)
print(f"\n  Saved: {out_path}")
print(f"  Columns: {coverage_sorted.columns.tolist()}")


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
divider("FINAL SUMMARY")

print(f"""
  Output: {out_path}
    One row per eligible patient (Pneumonia/ARDS/Sepsis+Vasopressor),
    with Has_Steroid_Data = True/False so the coverage GAP is visible,
    not just the patients who happen to have steroid drug-level data.

  Report: {report_path}
""")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Report saved to: {report_path}")