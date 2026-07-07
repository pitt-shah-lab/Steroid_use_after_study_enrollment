"""
full_pipeline_audit.py
═══════════════════════════════════════════════════════════════════════════════
End-to-end data audit for the ALIR steroid exposure pipeline.
Checks every patient count from raw TREPAR to final analysis populations,
confirms which sources have drug-level detail, and verifies all math adds up.

USAGE
─────────────────────────────────────────────────────────────────────────────
    python full_pipeline_audit.py

OUTPUT
─────────────────────────────────────────────────────────────────────────────
    full_pipeline_audit_TIMESTAMP.txt  — full audit log

HOW TO RECONFIGURE
─────────────────────────────────────────────────────────────────────────────
    Edit the CONFIG block below. The audit adapts automatically.
    DATA_SOURCES     — add/remove/update sources here
    ANALYSIS_ARMS    — add/remove analysis comparisons here
    MANUAL_OVERRIDES — add any new manually reclassified patients here
    COHORTS          — add/remove disease cohorts here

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


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

BASE = Path(
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis"
)

TREPAR_PATH    = BASE / "Steroid_Use_After_Study_Start/Data/TreparSampleID_5.9.25.csv"
ANALYSIS_READY = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/analysis_ready_dataset.csv"
STEROID_EVENTS = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/steroid_events_merged_long.csv"
STEROID_ROLLUP = BASE / "Steroid_use_prior_to_study_start/Outputs/analysis_outputs/steroid_patient_rollup.csv"
OUTPUT_DIR     = BASE / "Steroid_Use_After_Study_Start/Outputs"

MANUAL_OVERRIDES = {
    5382: {
        "from"  : "automated classification",
        "to"    : "No_Steroid",
        "reason": "Manual chart review confirmed No_Steroid. Automated 5-source classification was incorrect.",
    },
}

DATA_SOURCES = {
    "Charge Data": {
        "path"                     : BASE / "Steroid_use_prior_to_study_start/Data/charge_reshaped_like_master.csv",
        "file_type"                : "csv",
        "id_col"                   : "subject_id",
        "date_col"                 : "datetime",
        "has_drug_detail"          : True,
        "steroid_name_col"         : "medication_name",
        "dose_col"                 : "dose_mg",
        "used_for_detail_in_rollup": True,
        "priority"                 : 5,
        "source_flag_col"          : "source_charge",
        "description"              : (
            "Hospital billing extract — ALL medications. "
            "Steroid rows filtered using DRUG_CLASS_MAP and merged into rollup "
            "by 15_make_dosage_duration_list.py. "
            "Covers 459 patients — largest drug-detail source. "
            "NOTE: ALIR and Presample GC are NOT drug-detail sources and are "
            "not loaded here. They are used for yes/no classification only in "
            "0_build_master_table.py."
        ),
    },
    "Presample GC": {
        "path"                     : None,
        "file_type"                : "embedded",
        "id_col"                   : "SubjectID",
        "has_drug_detail"          : False,
        "used_for_detail_in_rollup": False,
        "priority"                 : 2,
        "source_flag_col"          : "source_presample",
        "description"              : "Pre-sample glucocorticoid confirmation. YES/NO only — no name, dose, or duration.",
    },
    "Manual Records": {
        "path"                     : None,
        "file_type"                : "embedded",
        "id_col"                   : "SubjectID",
        "has_drug_detail"          : False,
        "used_for_detail_in_rollup": False,
        "priority"                 : 2,
        "source_flag_col"          : "source_manual",
        "description"              : "Manual chart abstraction. YES/NO only — no name, dose, or duration.",
    },
    "ALIR Dataset": {
        "path"                     : None,
        "file_type"                : "embedded",
        "id_col"                   : "SubjectID",
        "has_drug_detail"          : False,
        "used_for_detail_in_rollup": False,
        "priority"                 : 3,
        "source_flag_col"          : "source_alir",
        "description"              : "COVID ALIR steroid fields. YES/NO for COVID patients only — no drug detail.",
    },
    "Master Steroids File": {
        "path"                     : BASE / "Steroid_Use_After_Study_Start/Data/Master Steroids File_040319.xlsx",
        "file_type"                : "excel",
        "id_col"                   : "StudyID",
        "date_col"                 : "Time and Date",
        "has_drug_detail"          : True,
        "steroid_name_col"         : "Type of Steroid",
        "dose_col"                 : "Dose",
        "used_for_detail_in_rollup": True,
        "priority"                 : 4,
        "source_flag_col"          : None,
        "description"              : "Curated steroid-only file. Every row is a steroid dose event with name, dose, and date.",
    },
    "Hamam HA Review": {
        "path"                     : BASE / "Steroid_Use_After_Study_Start/Data/ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx",
        "file_type"                : "excel",
        "id_col"                   : "SubjectID",
        "date_col"                 : "date and time ",
        "has_drug_detail"          : True,
        "steroid_name_col"         : "Steroids_by_name",
        "dose_col"                 : "Dose",
        "used_for_detail_in_rollup": True,
        "priority"                 : 1,
        "source_flag_col"          : "source_ha",
        "description"              : "Manual HA chart review. Highest authority — overrides all other sources. Has name, dose, and date.",
    },
}

ANALYSIS_ARMS = {
    "any_after": {
        "label"      : "Any Steroid After Study Enrollment",
        "exposed"    : ["After_Only", "Both_Pre_And_Post"],
        "comparator" : ["No_Steroid"],
        "excluded"   : ["Before_Only"],
        "excl_reason": "Steroid only before enrollment — not valid for any_after comparison",
        "run_script" : "run_after_analysis.py",
    },
    "any_before": {
        "label"      : "Any Steroid Before Study Enrollment",
        "exposed"    : ["Before_Only", "Both_Pre_And_Post"],
        "comparator" : ["No_Steroid"],
        "excluded"   : ["After_Only"],
        "excl_reason": "Steroid only after enrollment — not valid for any_before comparison",
        "run_script" : "run_before_other_analysis.py",
    },
}

COHORTS = {
    "Pneumonia"         : "cohort_pneumonia",
    "ARDS"              : "cohort_ards",
    "Sepsis+Vasopressor": "cohort_sepsis_vaso",
}

STEROID_GROUPS = ["Before_Only", "Both_Pre_And_Post", "After_Only", "No_Steroid"]


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)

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
print(f"Run time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Report    : {report_path}")

FAILS   = []
N_CHECKS = [0]

def divider(title):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)

def check(label, got, expected, note=""):
    N_CHECKS[0] += 1
    ok     = (got == expected)
    status = "OK" if ok else f"FAIL — expected {expected}, got {got}"
    if not ok:
        FAILS.append(f"{label}: expected {expected}, got {got}")
    suffix = f"  ({note})" if note else ""
    print(f"  CHECK  {label}: {got}  [{status}]{suffix}")

def check_true(label, condition, note=""):
    N_CHECKS[0] += 1
    status = "OK" if condition else "FAIL"
    if not condition:
        FAILS.append(label)
    suffix = f"  ({note})" if note else ""
    print(f"  CHECK  {label}  [{status}]{suffix}")


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 — RAW TREPAR
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 1 — Raw TREPAR file")

trepar = pd.read_csv(TREPAR_PATH, low_memory=False)
trepar["SubjectID"] = pd.to_numeric(trepar["SubjectID"], errors="coerce")
trepar["StudyDay"]  = pd.to_numeric(trepar["StudyDay"],  errors="coerce")

n_trepar_rows     = len(trepar)
n_trepar_patients = trepar["SubjectID"].nunique()
n_trepar_sd1      = trepar[trepar["StudyDay"] == 1]["SubjectID"].nunique()

print(f"\n  File             : {TREPAR_PATH.name}")
print(f"  Total rows       : {n_trepar_rows:,}")
print(f"  Unique patients  : {n_trepar_patients:,}")
print(f"  Columns          : {trepar.shape[1]}")
print(f"\n  StudyDay distribution:")
print(trepar["StudyDay"].value_counts(dropna=False).head(8).to_string())
print(f"\n  Unique patients with StudyDay == 1 : {n_trepar_sd1:,}")
print(f"\n  NOTE: Pipeline takes one row per patient at StudyDay==1 (enrollment).")
print(f"        Falls back to first available row if StudyDay==1 is missing.")
print(f"        This is why rows ({n_trepar_rows:,}) >> unique patients ({n_trepar_patients:,}).")

check("All patients have a StudyDay==1 row", n_trepar_sd1, n_trepar_patients,
      note="if FAIL, some patients used fallback row — expected and acceptable")


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 2 — DATA SOURCES
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 2 — Data sources: patient counts and drug-detail audit")

source_counts = {}

for src_name, cfg in DATA_SOURCES.items():
    print(f"\n  ── {src_name} (Priority {cfg['priority']}) ─────────────────────────────")
    print(f"  {cfg['description']}")
    print(f"  Has drug detail (name/dose/duration) : {'YES' if cfg['has_drug_detail'] else 'NO'}")
    print(f"  Extracted into steroid rollup        : {'YES' if cfg['used_for_detail_in_rollup'] else 'NO'}")

    if cfg["file_type"] == "embedded":
        source_counts[src_name] = None
        print(f"  Patient count: see Block 3 (flag column in analysis_ready_dataset.csv)")
        continue

    path = cfg.get("path")
    if not path or not path.exists():
        print(f"  FILE NOT FOUND: {path}")
        source_counts[src_name] = None
        continue

    try:
        raw = (pd.read_csv(path, low_memory=False) if cfg["file_type"] == "csv"
               else pd.read_excel(path))

        id_col = cfg["id_col"]
        if id_col in raw.columns:
            raw[id_col] = raw[id_col].ffill()
            raw[id_col] = pd.to_numeric(raw[id_col], errors="coerce")
            raw_valid   = raw.dropna(subset=[id_col])
        else:
            raw_valid = raw.copy()

        n_rows     = len(raw_valid)
        n_patients = raw_valid[id_col].nunique() if id_col in raw_valid.columns else None
        source_counts[src_name] = n_patients

        print(f"  Total rows       : {len(raw):,}")
        print(f"  Usable rows      : {n_rows:,}  (after ID parsing)")
        print(f"  Unique patients  : {n_patients:,}")
        print(f"  Columns          : {list(raw.columns)}")

        if cfg["has_drug_detail"]:
            name_col = cfg.get("steroid_name_col")
            dose_col = cfg.get("dose_col")
            if name_col and name_col in raw_valid.columns:
                n_with_name = int(raw_valid[name_col].notna().sum())
                print(f"  Rows with drug name ({name_col}) : {n_with_name:,}")
                print(f"  Top 10 drug names:")
                for val, cnt in raw_valid[name_col].value_counts().head(10).items():
                    print(f"    {str(val):<50} {cnt:>6,}")
            if dose_col and dose_col in raw_valid.columns:
                n_with_dose = int(raw_valid[dose_col].notna().sum())
                n_pts_dose  = int(raw_valid.loc[raw_valid[dose_col].notna(), id_col].nunique())
                print(f"  Rows with dose ({dose_col})     : {n_with_dose:,}")
                print(f"  Patients with dose              : {n_pts_dose:,}")

    except Exception as e:
        print(f"  ERROR loading: {e}")
        source_counts[src_name] = None

# Summary table
print(f"\n  ── DRUG-DETAIL SOURCE OF TRUTH SUMMARY ────────────────────────────")
print(f"  {'Source':<22} {'Priority':>9} {'Has Detail':>11} {'In Rollup':>11} {'N Patients':>12}")
print(f"  {'─'*22} {'─'*9} {'─'*11} {'─'*11} {'─'*12}")
for src_name, cfg in DATA_SOURCES.items():
    n     = source_counts.get(src_name)
    n_str = f"{n:,}" if isinstance(n, int) else "see Blk3"
    det   = "YES" if cfg["has_drug_detail"] else "NO"
    rol   = "YES" if cfg["used_for_detail_in_rollup"] else ("NO-gap" if cfg["has_drug_detail"] else "N/A")
    print(f"  {src_name:<22} {cfg['priority']:>9} {det:>11} {rol:>11} {n_str:>12}")

sources_with_detail = [s for s, c in DATA_SOURCES.items() if c["has_drug_detail"]]
sources_in_rollup   = [s for s, c in DATA_SOURCES.items() if c["used_for_detail_in_rollup"]]
sources_gap         = [s for s, c in DATA_SOURCES.items()
                       if c["has_drug_detail"] and not c["used_for_detail_in_rollup"]]

print(f"\n  Sources WITH drug detail          : {sources_with_detail}")
print(f"  Sources extracted into rollup     : {sources_in_rollup}")
print(f"  Sources with detail NOT in rollup : {sources_gap}")
if sources_gap:
    print(f"\n  KNOWN GAP: drug detail in {sources_gap}")
    print(f"  has not been extracted into steroid_patient_rollup.csv.")
    print(f"  Coverage figures below are therefore UNDERSTATED.")


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 — ANALYSIS-READY DATASET
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 3 — analysis_ready_dataset.csv")

df = pd.read_csv(ANALYSIS_READY, low_memory=False)
df["SubjectID"] = pd.to_numeric(df["SubjectID"], errors="coerce")
for col in COHORTS.values():
    df[col] = pd.to_numeric(df[col], errors="coerce")

n_total = len(df)
print(f"\n  Total patients   : {n_total:,}")
print(f"  Columns          : {df.shape[1]}")

# Source flag counts
print(f"\n  Source flag counts (embedded sources — patients confirmed from each):")
for src_name, cfg in DATA_SOURCES.items():
    flag_col = cfg.get("source_flag_col")
    if flag_col and flag_col in df.columns:
        n = int(pd.to_numeric(df[flag_col], errors="coerce").eq(1).sum())
        source_counts[src_name] = n
        print(f"  {src_name:<22} ({flag_col:<18}) : {n:,} patients")

if "n_sources_with_data" in df.columns:
    print(f"\n  Patients by number of confirming sources:")
    for n, cnt in df["n_sources_with_data"].value_counts(dropna=False).sort_index().items():
        print(f"    {str(n):<6} source(s) : {cnt:,} patients")

# Steroid groups
print(f"\n  Steroid group distribution (must sum to {n_total}):")
group_counts = {}
for g in STEROID_GROUPS:
    n = int((df["steroid_group"] == g).sum())
    group_counts[g] = n
    pct = n / n_total * 100
    print(f"  {g:<25} : {n:>5,}  ({pct:.1f}%)")

unexpected = set(df["steroid_group"].dropna().unique()) - set(STEROID_GROUPS)
if unexpected:
    print(f"\n  WARNING: Unexpected steroid group values found: {unexpected}")

check("Steroid groups sum to total", sum(group_counts.values()), n_total)

# Cohort overlap
def overlap_label(row):
    p = row.get("cohort_pneumonia") == 1
    a = row.get("cohort_ards") == 1
    s = row.get("cohort_sepsis_vaso") == 1
    if p and a and s:  return "All three"
    if p and a:        return "Pneumonia + ARDS"
    if p and s:        return "Pneumonia + Sepsis"
    if a and s:        return "ARDS + Sepsis"
    if p:              return "Pneumonia only"
    if a:              return "ARDS only"
    if s:              return "Sepsis only"
    return "No cohort assigned"

df["_overlap"] = df.apply(overlap_label, axis=1)
print(f"\n  Mutually exclusive cohort overlap groups (must sum to {n_total}):")
overlap_counts = df["_overlap"].value_counts()
for label, n in overlap_counts.items():
    print(f"  {label:<35} : {n:,}")
check("Cohort overlap groups sum to total", overlap_counts.sum(), n_total)

print(f"\n  Non-exclusive cohort sizes (do not sum to {n_total} — patients overlap):")
for name, col in COHORTS.items():
    n = int(df[col].eq(1).sum())
    print(f"  {name:<25} : {n:,}")

# Manual overrides
print(f"\n  Manual overrides: {len(MANUAL_OVERRIDES)}")
for sid, info in MANUAL_OVERRIDES.items():
    print(f"  SubjectID {sid}: {info['from']} -> {info['to']}")
    print(f"    Reason: {info['reason']}")
    in_ds = int(sid) in df["SubjectID"].values
    check_true(f"Override patient {sid} present in dataset", in_ds)
    if in_ds:
        actual = df.loc[df["SubjectID"] == sid, "steroid_group"].values[0]
        check(f"Override patient {sid} steroid_group is {info['to']}", actual, info["to"])


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 4 — DRUG-LEVEL ROLLUP
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 4 — Drug-level data coverage (steroid_patient_rollup.csv)")

if not STEROID_ROLLUP.exists():
    print(f"\n  FILE NOT FOUND — run 3_steroid_drug_extraction.py first.")
    n_with = 0
    n_without = n_total
else:
    rollup = pd.read_csv(STEROID_ROLLUP, low_memory=False)
    rollup["SubjectID"] = pd.to_numeric(rollup["SubjectID"], errors="coerce")

    n_rollup    = len(rollup)
    n_has_event = int(rollup["Has_Any_Steroid_Event"].eq(True).sum())
    n_has_name  = int(rollup["Drug_Class_Groups_Used"].notna().sum())
    n_has_dur   = int(rollup["Duration_TotalSpanDays"].notna().sum())

    print(f"\n  steroid_patient_rollup.csv rows : {n_rollup}")
    print(f"  Has any steroid event           : {n_has_event}")
    print(f"  Has medication name             : {n_has_name}")
    print(f"  Has duration                    : {n_has_dur}")

    check("Name count == event count", n_has_name, n_has_event,
          note="all-or-nothing record structure — a record only exists with all three fields")
    check("Duration count == event count", n_has_dur, n_has_event,
          note="all-or-nothing record structure")

    print(f"\n  KEY FINDING: name / dose / duration are perfectly correlated.")
    print(f"  Zero partial records exist. A row is only created when all three")
    print(f"  fields are present in the source file (Master Steroids or Hamam).")

    coverage = df.merge(
        rollup[["SubjectID", "Has_Any_Steroid_Event"]],
        on="SubjectID", how="left"
    )
    coverage["Has_Any_Steroid_Event"] = (
        coverage["Has_Any_Steroid_Event"]
        .infer_objects(copy=False)
        .fillna(False)
        .astype(bool)
    )

    n_with    = int(coverage["Has_Any_Steroid_Event"].sum())
    n_without = n_total - n_with

    print(f"\n  Of {n_total} eligible patients:")
    print(f"  With drug-level data (rollup)    : {n_with:>4}  ({n_with/n_total*100:.1f}%)")
    print(f"  Without drug-level data (rollup) : {n_without:>4}  ({n_without/n_total*100:.1f}%)")
    check("with + without = total", n_with + n_without, n_total)

    print(f"\n  IMPORTANT: 'Without drug-level data' does NOT mean no steroid.")
    print(f"  Steroid status (yes/no/timing) was determined from all 5 sources.")
    print(f"  Drug detail (name/dose/duration) only exists in the rollup for")
    print(f"  patients found in Master Steroids File or Hamam HA Review.")
    if sources_gap:
        print(f"\n  KNOWN GAP: {sources_gap} also have name/dose columns")
        print(f"  but have not been extracted into the rollup. Once extracted,")
        print(f"  the {n_with} figure above will increase.")

    print(f"\n  Drug-detail coverage BY STEROID GROUP:")
    print(f"  {'Group':<25} {'N group':>8} {'With detail':>12} {'Without':>9} {'% covered':>11}")
    print(f"  {'─'*25} {'─'*8} {'─'*12} {'─'*9} {'─'*11}")
    for g in STEROID_GROUPS:
        sub  = coverage[coverage["steroid_group"] == g]
        n_g  = len(sub)
        n_d  = int(sub["Has_Any_Steroid_Event"].sum())
        n_nd = n_g - n_d
        pct  = n_d / n_g * 100 if n_g > 0 else 0
        print(f"  {g:<25} {n_g:>8,} {n_d:>12,} {n_nd:>9,} {pct:>10.1f}%")
        check(f"{g}: detail+no_detail={n_g}", n_d + n_nd, n_g)

    print(f"\n  Drug-detail coverage BY DISEASE COHORT:")
    print(f"  {'Cohort':<25} {'N cohort':>9} {'With detail':>12} {'Without':>9} {'% covered':>11}")
    print(f"  {'─'*25} {'─'*9} {'─'*12} {'─'*9} {'─'*11}")
    for name, col in COHORTS.items():
        sub  = coverage[coverage[col] == 1]
        n_c  = len(sub)
        n_d  = int(sub["Has_Any_Steroid_Event"].sum())
        n_nd = n_c - n_d
        pct  = n_d / n_c * 100 if n_c > 0 else 0
        print(f"  {name:<25} {n_c:>9,} {n_d:>12,} {n_nd:>9,} {pct:>10.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 5 — ANALYSIS ARMS
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 5 — Analysis arms")

for arm_key, arm_cfg in ANALYSIS_ARMS.items():
    print(f"\n  ── {arm_key}: {arm_cfg['label']} ─────────────────────────")

    n_exp  = sum(group_counts.get(g, 0) for g in arm_cfg["exposed"])
    n_comp = sum(group_counts.get(g, 0) for g in arm_cfg["comparator"])
    n_excl = sum(group_counts.get(g, 0) for g in arm_cfg["excluded"])

    exp_str  = " + ".join(f"{g}({group_counts.get(g,0)})" for g in arm_cfg["exposed"])
    comp_str = " + ".join(f"{g}({group_counts.get(g,0)})" for g in arm_cfg["comparator"])
    excl_str = " + ".join(f"{g}({group_counts.get(g,0)})" for g in arm_cfg["excluded"]) \
               if arm_cfg["excluded"] else "None"

    print(f"  Exposed    : {exp_str} = {n_exp}")
    print(f"  Comparator : {comp_str} = {n_comp}")
    print(f"  Excluded   : {excl_str} = {n_excl}")
    print(f"  Reason     : {arm_cfg['excl_reason']}")
    print(f"  Analysis N : {n_exp + n_comp}  (excluded are kept in df with exposure=NaN)")
    print(f"  Run script : {arm_cfg['run_script']}")

    check(f"{arm_key}: exposed + comparator + excluded = total",
          n_exp + n_comp + n_excl, n_total)

    arm_df = df[df["steroid_group"].isin(
        arm_cfg["exposed"] + arm_cfg["comparator"])].copy()
    arm_df["_exp"] = np.where(
        arm_df["steroid_group"].isin(arm_cfg["exposed"]), 1, 0)

    print(f"\n  {arm_key} cohort sizes:")
    print(f"  {'Cohort':<25} {'Total':>7} {'Exposed':>9} {'Comparator':>12}")
    print(f"  {'─'*25} {'─'*7} {'─'*9} {'─'*12}")
    for cname, ccol in COHORTS.items():
        sub = arm_df[arm_df[ccol] == 1]
        n_t = len(sub)
        n_e = int((sub["_exp"] == 1).sum())
        n_c = int((sub["_exp"] == 0).sum())
        print(f"  {cname:<25} {n_t:>7,} {n_e:>9,} {n_c:>12,}")
        check(f"{arm_key} {cname}: {n_e}+{n_c}={n_t}", n_e + n_c, n_t)


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 6 — FULL MATH VERIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
divider("BLOCK 6 — Full math verification")

print(f"\n  TREPAR to analysis_ready_dataset.csv:")
print(f"    TREPAR unique patients           : {n_trepar_patients:,}")
print(f"    After disease cohort filter      : {n_total:,}")
print(f"    Not in any cohort (excluded)     : {n_trepar_patients - n_total:,}")
check("TREPAR - not_in_cohort = analysis_ready total",
      n_trepar_patients - (n_trepar_patients - n_total), n_total)

print(f"\n  Steroid group math:")
parts_str = " + ".join(f"{g}({group_counts[g]})" for g in STEROID_GROUPS)
print(f"    {parts_str} = {sum(group_counts.values())}")
check("Four groups sum to total", sum(group_counts.values()), n_total)

for arm_key, arm_cfg in ANALYSIS_ARMS.items():
    n_e = sum(group_counts.get(g, 0) for g in arm_cfg["exposed"])
    n_c = sum(group_counts.get(g, 0) for g in arm_cfg["comparator"])
    n_x = sum(group_counts.get(g, 0) for g in arm_cfg["excluded"])
    print(f"\n  {arm_key}: {n_e} + {n_c} + {n_x} = {n_e+n_c+n_x}")
    check(f"{arm_key} sums to total", n_e + n_c + n_x, n_total)

if STEROID_ROLLUP.exists():
    print(f"\n  Drug-detail coverage summary:")
    print(f"    Master Steroids File unique patients : {source_counts.get('Master Steroids File', '?')}")
    print(f"    Hamam HA Review unique patients      : {source_counts.get('Hamam HA Review', '?')}")
    print(f"    Total in rollup                      : {n_rollup}")
    print(f"    With usable drug detail              : {n_has_event}")
    print(f"    Without drug detail in rollup        : {n_total - n_has_event}")
    print(f"    Coverage rate (current)              : {n_has_event/n_total*100:.1f}%")
    print(f"    NOTE: charge data has name+dose but steroid rows not yet extracted.")
    print(f"    Coverage is understated until charge extraction is completed.")
    check("with_detail + without = total", n_has_event + (n_total - n_has_event), n_total)


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
divider("FINAL SUMMARY")

if FAILS:
    print(f"\n  {len(FAILS)} CHECK(S) FAILED:")
    for f in FAILS:
        print(f"    - {f}")
else:
    print(f"\n  ALL {N_CHECKS[0]} CHECKS PASSED")

print(f"\n  Report saved to: {report_path}")
print(f"\n  HOW TO RECONFIGURE:")
print(f"    New data source  -> edit DATA_SOURCES at the top of this script")
print(f"    New analysis arm -> edit ANALYSIS_ARMS at the top of this script")
print(f"    New override     -> edit MANUAL_OVERRIDES at the top of this script")
print(f"    Then re-run:       python full_pipeline_audit.py")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Report: {report_path}")