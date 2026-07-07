"""
compare_redcap_vs_analysis.py
─────────────────────────────────────────────────────────────────────────────
Loads the REDCap reshaped CSV and compares it against analysis_ready_dataset.csv.

Reports:
  1. Structure of both files (columns, row counts, identifier columns)
  2. Patient overlap — in both, REDCap only, analysis only
  3. Date ranges and visit counts in REDCap
  4. Date ranges in analysis dataset
  5. Per-patient visit count comparison
  6. Steroid group breakdown for matched vs unmatched patients
─────────────────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

BASE         = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start"
)
REDCAP_PATH  = os.path.join(BASE, "Data", "redcap_reshaped.csv")
ANALYSIS_PATH= os.path.join(BASE, "Outputs", "analysis_outputs",
                             "analysis_ready_dataset.csv")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ─────────────────────────────────────────────
# 0. LOAD BOTH FILES
# ─────────────────────────────────────────────
divider("0. LOAD FILES")

rc = pd.read_csv(REDCAP_PATH,   low_memory=False)
an = pd.read_csv(ANALYSIS_PATH, low_memory=False)

print(f"\n  REDCap    : {rc.shape[0]:,} rows × {rc.shape[1]} columns")
print(f"  Analysis  : {an.shape[0]:,} rows × {an.shape[1]} columns")

print(f"\n  REDCap columns ({len(rc.columns)}):")
for c in rc.columns: print(f"    {c}")

print(f"\n  Analysis columns (first 40):")
for c in an.columns[:40]: print(f"    {c}")


# ─────────────────────────────────────────────
# 1. DETECT ID COLUMN IN REDCAP
# ─────────────────────────────────────────────
divider("1. IDENTIFIER COLUMN DETECTION")

# Try common ID column names
id_candidates = ["SubjectID", "subject_id", "record_id", "RecordID",
                 "PatientID", "patient_id", "ID", "id", "subjectid"]
rc_id_col = None
for c in id_candidates:
    if c in rc.columns:
        rc_id_col = c
        print(f"  REDCap ID column found: '{c}'")
        break

if rc_id_col is None:
    print("  No standard ID column found. Showing all columns with unique-looking values:")
    for c in rc.columns:
        n_unique = rc[c].nunique()
        if n_unique > rc.shape[0] * 0.5:
            print(f"    {c}: {n_unique} unique values (possible ID)")
    rc_id_col = rc.columns[0]
    print(f"  Defaulting to first column: '{rc_id_col}'")

# Normalize ID to numeric in both
rc["_id"] = pd.to_numeric(rc[rc_id_col], errors="coerce")
an["_id"] = pd.to_numeric(an["SubjectID"], errors="coerce")

rc_ids = set(rc["_id"].dropna().unique())
an_ids = set(an["_id"].dropna().unique())

print(f"\n  Unique patients in REDCap    : {len(rc_ids):,}")
print(f"  Unique patients in Analysis  : {len(an_ids):,}")


# ─────────────────────────────────────────────
# 2. PATIENT OVERLAP
# ─────────────────────────────────────────────
divider("2. PATIENT OVERLAP")

in_both     = rc_ids & an_ids
rc_only     = rc_ids - an_ids
an_only     = an_ids - rc_ids

print(f"\n  In BOTH datasets             : {len(in_both):,}")
print(f"  In REDCap ONLY               : {len(rc_only):,}")
print(f"  In Analysis ONLY             : {len(an_only):,}")

if rc_only:
    print(f"\n  REDCap-only IDs (first 30)   : {sorted(rc_only)[:30]}")
if an_only:
    print(f"\n  Analysis-only IDs (first 30) : {sorted(an_only)[:30]}")


# ─────────────────────────────────────────────
# 3. DATE RANGES IN REDCAP
# ─────────────────────────────────────────────
divider("3. DATE RANGES IN REDCAP")

# Find date columns
date_candidates = [c for c in rc.columns
                   if any(kw in c.lower() for kw in
                          ["date","dt","time","visit","enroll","sample"])]
print(f"\n  Date-like columns in REDCap: {date_candidates}")

for col in date_candidates[:8]:   # inspect up to 8
    try:
        parsed = pd.to_datetime(rc[col], errors="coerce")
        nn = parsed.notna().sum()
        if nn > 0:
            print(f"\n  {col} ({nn:,} non-null):")
            print(f"    Min  : {parsed.min().date()}")
            print(f"    Max  : {parsed.max().date()}")
            print(f"    Range: {(parsed.max()-parsed.min()).days} days")
    except:
        pass

# Visit counts per patient
print(f"\n  Rows per patient in REDCap:")
visit_counts = rc.groupby("_id").size()
print(f"    Min visits : {visit_counts.min()}")
print(f"    Max visits : {visit_counts.max()}")
print(f"    Median     : {visit_counts.median():.1f}")
print(f"    Mean       : {visit_counts.mean():.1f}")
print(f"\n  Visit count distribution:")
print(visit_counts.value_counts().sort_index().to_string())


# ─────────────────────────────────────────────
# 4. DATE RANGES IN ANALYSIS DATASET
# ─────────────────────────────────────────────
divider("4. DATE RANGES IN ANALYSIS DATASET")

for col in ["sample1_date", "ICUAdmissionDate", "ICUDischargeDate", "DOD"]:
    if col in an.columns:
        parsed = pd.to_datetime(an[col], errors="coerce")
        nn = parsed.notna().sum()
        if nn > 0:
            print(f"\n  {col} ({nn:,} non-null):")
            print(f"    Min  : {parsed.min().date()}")
            print(f"    Max  : {parsed.max().date()}")
            print(f"    Range: {(parsed.max()-parsed.min()).days} days")

# Enrollment year distribution
if "sample1_date" in an.columns:
    an["enroll_year"] = pd.to_datetime(
        an["sample1_date"], errors="coerce").dt.year
    print(f"\n  Enrollment year distribution (analysis dataset):")
    print(an["enroll_year"].value_counts().sort_index().to_string())


# ─────────────────────────────────────────────
# 5. STEROID GROUP BREAKDOWN — MATCHED VS UNMATCHED
# ─────────────────────────────────────────────
divider("5. STEROID GROUP BREAKDOWN")

if "steroid_group" in an.columns:
    an_matched   = an[an["_id"].isin(in_both)]
    an_unmatched = an[an["_id"].isin(an_only)]

    print(f"\n  Matched patients (in both) — steroid group:")
    print(an_matched["steroid_group"].value_counts().to_string())

    if len(an_unmatched) > 0:
        print(f"\n  Analysis-only patients — steroid group:")
        print(an_unmatched["steroid_group"].value_counts().to_string())


# ─────────────────────────────────────────────
# 6. COLUMN OVERLAP
# ─────────────────────────────────────────────
divider("6. SHARED COLUMN NAMES")

rc_cols = set(rc.columns)
an_cols = set(an.columns)
shared  = rc_cols & an_cols
rc_unique = rc_cols - an_cols
an_unique = an_cols - rc_cols

print(f"\n  Shared columns ({len(shared)}):")
for c in sorted(shared): print(f"    {c}")

print(f"\n  REDCap-only columns ({len(rc_unique)}) — first 30:")
for c in sorted(rc_unique)[:30]: print(f"    {c}")


# ─────────────────────────────────────────────
# 7. SAVE COMPARISON SUMMARY
# ─────────────────────────────────────────────
divider("7. SAVE OVERLAP SUMMARY")

OUTPUT_DIR = os.path.join(BASE, "Outputs", "analysis_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Patient-level comparison table
rows = []
all_patient_ids = rc_ids | an_ids
for pid in sorted(all_patient_ids):
    in_rc = pid in rc_ids
    in_an = pid in an_ids
    rc_visits = int(visit_counts.get(pid, 0)) if in_rc else 0

    # Get steroid group and enrollment date from analysis
    grp  = "—"
    date = "—"
    if in_an:
        row = an[an["_id"]==pid]
        if not row.empty:
            grp  = str(row["steroid_group"].values[0]) \
                   if "steroid_group" in an.columns else "—"
            date = str(row["sample1_date"].values[0]) \
                   if "sample1_date" in an.columns else "—"

    rows.append({
        "SubjectID"      : int(pid),
        "in_redcap"      : int(in_rc),
        "in_analysis"    : int(in_an),
        "status"         : ("Both" if (in_rc and in_an)
                            else "REDCap only" if in_rc
                            else "Analysis only"),
        "rc_visit_count" : rc_visits,
        "steroid_group"  : grp,
        "sample1_date"   : date,
    })

comparison_df = pd.DataFrame(rows)
out_path = os.path.join(OUTPUT_DIR, "redcap_vs_analysis_comparison.csv")
comparison_df.to_csv(out_path, index=False)
print(f"\n  Saved: {out_path}")
print(f"  Rows : {len(comparison_df):,}")

print(f"\n  Status summary:")
print(comparison_df["status"].value_counts().to_string())

print(f"\nDone.")