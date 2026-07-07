"""
0_cohort_steroid_coverage.py
─────────────────────────────────────────────────────────────────────────────
PURPOSE
-------
Starting from the full raw Trepar dataset (~800 patients), this script:

  1. Counts patients in each disease cohort using the exact same definitions
     as cohort_steroid_exploration.py:
       Pneumonia       : Pneumonia == 1
       ARDS            : GroupClass_SubjectBased == 'ARDS'
       Sepsis+Vaso     : SepsisType is not NaN
                         AND SepsisType != 'NoSepsis'
                         AND VasopressorsOnSampleDay1 == 1

  2. For every patient, determines steroid data status across all sources:
       YES  — at least one source confirms steroid use
       NO   — at least one source has data, none confirm use
       IDK  — no source has any information about this patient

SOURCES
-------
  Charge     — billing records (GK_group == 'steroid')
  Presample  — pre-classified binary (gc_pre1: 1=YES, 0=NO)
  Manual     — manually abstracted steroid records
  ALIR       — COVID-era flag (covid_alir_steroid_or_no)
  HA         — Hamam manually reviewed file (Steroids_YN: YES/NO)

OUTPUTS
-------
  cohort_steroid_coverage_summary.csv
  cohort_steroid_coverage_per_patient.csv
  cohort_steroid_coverage_log_<timestamp>.txt
─────────────────────────────────────────────────────────────────────────────
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
TREPAR_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "TreparSampleID_5.9.25.csv"
)
CHARGE_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv"
)
PRESAMPLE_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "PreSample Glucocorticoids.xls"
)
MANUAL_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "Master Steroids File_040319.xlsx"
)
HA_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
)
OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "0_cohort_steroid_coverage"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Tee ──────────────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path   = os.path.join(OUTPUT_DIR, f"cohort_steroid_coverage_log_{timestamp}.txt")
log_file   = open(log_path, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ─────────────────────────────────────────────
# 0. LOAD RAW TREPAR — one row per patient
# ─────────────────────────────────────────────
divider("0. LOAD RAW TREPAR")

trepar = pd.read_csv(TREPAR_PATH, low_memory=False)
trepar["SubjectID"] = pd.to_numeric(trepar["SubjectID"], errors="coerce")
trepar["StudyDay"]  = pd.to_numeric(trepar["StudyDay"],  errors="coerce")
trepar["StudyDate"] = pd.to_datetime(trepar["StudyDate"], errors="coerce")

print(f"\n  Raw Trepar rows     : {len(trepar)}")
print(f"  Unique patients     : {trepar['SubjectID'].nunique()}")

# Fix VasopressorsOnSampleDay1 — stored as 'yes'/'no' strings
trepar["VasopressorsOnSampleDay1"] = (
    trepar["VasopressorsOnSampleDay1"]
    .astype(str).str.strip().str.lower()
    .map({"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
)

# One row per patient — prefer StudyDay==1, fallback to earliest day
d1 = trepar[trepar["StudyDay"] == 1].drop_duplicates("SubjectID").copy()
missing_d1 = set(trepar["SubjectID"].unique()) - set(d1["SubjectID"].unique())
if missing_d1:
    fallback = (trepar[trepar["SubjectID"].isin(missing_d1)]
                .sort_values("StudyDay")
                .groupby("SubjectID").first()
                .reset_index())
    d1 = pd.concat([d1, fallback], ignore_index=True)

d1 = d1.rename(columns={"StudyDate": "sample1_date"})
d1["sample1_date"] = pd.to_datetime(d1["sample1_date"], errors="coerce")

ALL_N = len(d1)
print(f"\n  Patients with Day 1 : {len(d1) - len(missing_d1)}")
print(f"  Fallback (no Day 1) : {len(missing_d1)}")
print(f"\n  TOTAL UNIQUE PATIENTS IN TREPAR : {ALL_N}")


# ─────────────────────────────────────────────
# 1. DISEASE COHORT FLAGS
#    Using exact same logic as cohort_steroid_exploration.py
# ─────────────────────────────────────────────
divider("1. DISEASE COHORT FLAGS")

# ── Pneumonia: Pneumonia == 1 ──
d1["cohort_pneumonia"] = pd.to_numeric(
    d1.get("Pneumonia", np.nan), errors="coerce"
).apply(lambda x: 1.0 if x == 1 else (0.0 if x == 0 else np.nan))

# ── ARDS: GroupClass_SubjectBased == 'ARDS' ──
d1["cohort_ards"] = (
    d1.get("GroupClass_SubjectBased", pd.Series(dtype=str))
    .astype(str).str.strip().str.upper() == "ARDS"
).astype(float)
d1.loc[d1.get("GroupClass_SubjectBased", pd.Series(dtype=str)).isna(),
       "cohort_ards"] = np.nan

# ── Sepsis + Vasopressor:
#    SepsisType is not NaN
#    AND SepsisType != 'NoSepsis'
#    AND VasopressorsOnSampleDay1 == 1
# ──
sepsis_str = d1.get("SepsisType", pd.Series(dtype=str)).astype(str).str.strip()
no_sepsis  = (~d1["SepsisType"].isna()) & (sepsis_str == "NoSepsis")
has_sepsis = (~d1["SepsisType"].isna()) & (sepsis_str != "NoSepsis")
vaso       = pd.to_numeric(
    d1.get("VasopressorsOnSampleDay1", pd.Series(dtype=float)), errors="coerce"
)

d1["cohort_sepsis_vaso"] = np.where(
    d1["SepsisType"].isna(),   np.nan,   # SepsisType missing → unknown
    np.where(no_sepsis,        0.0,      # NoSepsis → not in cohort
    np.where(vaso == 1,        1.0,      # has sepsis + vasopressor → IN
                               0.0))     # has sepsis but no vasopressor → not in
)

# ── In any cohort ──
in_any_cohort = (
    (d1["cohort_pneumonia"]   == 1) |
    (d1["cohort_ards"]        == 1) |
    (d1["cohort_sepsis_vaso"] == 1)
)

# Counts
n_pneu         = int((d1["cohort_pneumonia"]  == 1).sum())
n_ards         = int((d1["cohort_ards"]       == 1).sum())
n_svaso        = int((d1["cohort_sepsis_vaso"]== 1).sum())
n_svaso_no     = int((d1["cohort_sepsis_vaso"]== 0).sum())
n_svaso_miss   = int(d1["cohort_sepsis_vaso"].isna().sum())
n_any          = int(in_any_cohort.sum())
n_none         = ALL_N - n_any

print(f"\n  {'Cohort':<35} {'N':>6}  {'% of total':>10}")
print(f"  {'─'*35} {'─'*6}  {'─'*10}")
print(f"  {'Pneumonia (Pneumonia==1)':<35} {n_pneu:>6}  {n_pneu/ALL_N*100:>9.1f}%")
print(f"  {'ARDS (GroupClass==ARDS)':<35} {n_ards:>6}  {n_ards/ALL_N*100:>9.1f}%")
print(f"  {'Sepsis + Vasopressor':<35} {n_svaso:>6}  {n_svaso/ALL_N*100:>9.1f}%")
print(f"  {'  (sepsis, no vasopressor)':<35} {n_svaso_no:>6}  (not included)")
print(f"  {'  (SepsisType missing)':<35} {n_svaso_miss:>6}  (not included)")
print(f"  {'─'*35} {'─'*6}")
print(f"  {'In at least one cohort':<35} {n_any:>6}  {n_any/ALL_N*100:>9.1f}%")
print(f"  {'Not in any cohort':<35} {n_none:>6}  {n_none/ALL_N*100:>9.1f}%")
print(f"  {'TOTAL':<35} {ALL_N:>6}")

# Sepsis subtype breakdown
print(f"\n  Sepsis subtype breakdown (all Trepar patients):")
if "SepsisType" in d1.columns:
    print(d1["SepsisType"].value_counts(dropna=False)
          .rename_axis("SepsisType").reset_index(name="N").to_string(index=False))

# Cohort overlaps (Venn)
pneu_ids  = set(d1.loc[d1["cohort_pneumonia"]  ==1, "SubjectID"])
ards_ids  = set(d1.loc[d1["cohort_ards"]       ==1, "SubjectID"])
svaso_ids = set(d1.loc[d1["cohort_sepsis_vaso"]==1, "SubjectID"])

p_only  = len(pneu_ids - ards_ids - svaso_ids)
a_only  = len(ards_ids - pneu_ids - svaso_ids)
s_only  = len(svaso_ids - pneu_ids - ards_ids)
pa      = len(pneu_ids & ards_ids - svaso_ids)
ps      = len(pneu_ids & svaso_ids - ards_ids)
as_     = len(ards_ids & svaso_ids - pneu_ids)
all3    = len(pneu_ids & ards_ids & svaso_ids)
venn_total = p_only + a_only + s_only + pa + ps + as_ + all3

print(f"\n  Venn breakdown (mutually exclusive):")
print(f"    Pneumonia only                    : {p_only:>5}")
print(f"    ARDS only                         : {a_only:>5}")
print(f"    Sepsis+Vaso only                  : {s_only:>5}")
print(f"    Pneumonia + ARDS                  : {pa:>5}")
print(f"    Pneumonia + Sepsis+Vaso           : {ps:>5}")
print(f"    ARDS + Sepsis+Vaso                : {as_:>5}")
print(f"    All three                         : {all3:>5}")
print(f"    ─────────────────────────────────────")
print(f"    Venn total                        : {venn_total:>5}  "
      f"{'OK' if venn_total==n_any else 'MISMATCH — check logic'}")


# ─────────────────────────────────────────────
# 2. LOAD ALL STEROID SOURCES
# ─────────────────────────────────────────────
divider("2. LOAD ALL STEROID SOURCES")

all_ids = set(d1["SubjectID"].dropna().unique())

# ── Charge ──
charge = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
steroid_chg         = charge[charge["GK_group"].astype(str).str.lower() == "steroid"]
chg_steroid_ids     = set(steroid_chg["SubjectID"].unique()) & all_ids
chg_in_data_ids     = set(charge["SubjectID"].unique()) & all_ids
chg_confirmed_no_ids = chg_in_data_ids - chg_steroid_ids
print(f"\n  Charge — in data              : {len(chg_in_data_ids)}")
print(f"  Charge — steroid YES          : {len(chg_steroid_ids)}")
print(f"  Charge — confirmed NO         : {len(chg_confirmed_no_ids)}")
print(f"  Charge — not in data at all   : {len(all_ids - chg_in_data_ids)}")

# ── Presample ──
presample = pd.read_excel(PRESAMPLE_PATH, sheet_name="Sheet1")
presample["SubjectID"] = pd.to_numeric(presample["SubjectID"], errors="coerce")
pre_yes_ids = set(presample.loc[presample["gc_pre1"]==1, "SubjectID"]) & all_ids
pre_no_ids  = set(presample.loc[presample["gc_pre1"]==0, "SubjectID"]) & all_ids
pre_in_ids  = pre_yes_ids | pre_no_ids
print(f"\n  Presample — in data           : {len(pre_in_ids)}")
print(f"  Presample — gc_pre1=1 (YES)   : {len(pre_yes_ids)}")
print(f"  Presample — gc_pre1=0 (NO)    : {len(pre_no_ids)}")
print(f"  Presample — not in data       : {len(all_ids - pre_in_ids)}")

# ── Manual ──
manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"] = pd.to_numeric(manual["SubjectID"], errors="coerce")
man_steroid_ids = set(manual["SubjectID"].dropna().unique()) & all_ids
print(f"\n  Manual — patients with records: {len(man_steroid_ids)}")
print(f"  Manual — not in data          : {len(all_ids - man_steroid_ids)}")

# ── ALIR (from Trepar covid_alir_steroid_or_no) ──
alir_col = "covid_alir_steroid_or_no"
if alir_col in trepar.columns:
    alir_agg = (trepar.groupby("SubjectID")[alir_col]
                .apply(lambda x: pd.to_numeric(x, errors="coerce").max())
                .reset_index()
                .rename(columns={alir_col: "alir_steroid"}))
    alir_yes_ids = set(alir_agg.loc[alir_agg["alir_steroid"]==1, "SubjectID"]) & all_ids
    alir_no_ids  = set(alir_agg.loc[alir_agg["alir_steroid"]==0, "SubjectID"]) & all_ids
    alir_in_ids  = alir_yes_ids | alir_no_ids
    print(f"\n  ALIR — patients with data     : {len(alir_in_ids)}")
    print(f"  ALIR — steroid YES (1)        : {len(alir_yes_ids)}")
    print(f"  ALIR — steroid NO (0)         : {len(alir_no_ids)}")
    print(f"  ALIR — not in data            : {len(all_ids - alir_in_ids)}")
else:
    alir_yes_ids = set(); alir_no_ids = set(); alir_in_ids = set()
    print(f"\n  ALIR — column '{alir_col}' not found in Trepar")

# ── HA ──
ha_raw = pd.read_excel(HA_PATH)
ha_raw.columns     = ha_raw.columns.str.strip()
ha_raw["SubjectID"]   = ha_raw["SubjectID"].ffill()
ha_raw["Steroids_YN"] = ha_raw["Steroids_YN"].ffill()
ha_raw["SubjectID"]   = pd.to_numeric(ha_raw["SubjectID"], errors="coerce")
ha_status = (ha_raw.groupby("SubjectID")["Steroids_YN"]
             .first().astype(str).str.upper().str.strip().reset_index())
ha_yes_ids = set(ha_status.loc[ha_status["Steroids_YN"]=="YES", "SubjectID"]) & all_ids
ha_no_ids  = set(ha_status.loc[ha_status["Steroids_YN"]=="NO",  "SubjectID"]) & all_ids
ha_in_ids  = ha_yes_ids | ha_no_ids
print(f"\n  HA — patients in data         : {len(ha_in_ids)}")
print(f"  HA — Steroids_YN=YES          : {len(ha_yes_ids)}")
print(f"  HA — Steroids_YN=NO           : {len(ha_no_ids)}")


# ─────────────────────────────────────────────
# 3. ASSIGN STEROID STATUS PER PATIENT
#
# YES — any source confirms steroid use
# NO  — at least one source has data, none say yes
# IDK — no source has any information
# ─────────────────────────────────────────────
divider("3. ASSIGN STEROID STATUS PER PATIENT")

def get_steroid_status(sid):
    yes = (sid in chg_steroid_ids or sid in pre_yes_ids or
           sid in man_steroid_ids or sid in alir_yes_ids or sid in ha_yes_ids)
    if yes:
        return "YES"
    no = (sid in chg_confirmed_no_ids or sid in pre_no_ids or
          sid in alir_no_ids          or sid in ha_no_ids)
    if no:
        return "NO"
    return "IDK"

d1["steroid_status"] = d1["SubjectID"].apply(get_steroid_status)

# Per-source flags for transparency
d1["src_charge_yes"]    = d1["SubjectID"].isin(chg_steroid_ids).astype(int)
d1["src_charge_no"]     = d1["SubjectID"].isin(chg_confirmed_no_ids).astype(int)
d1["src_presample_yes"] = d1["SubjectID"].isin(pre_yes_ids).astype(int)
d1["src_presample_no"]  = d1["SubjectID"].isin(pre_no_ids).astype(int)
d1["src_manual_yes"]    = d1["SubjectID"].isin(man_steroid_ids).astype(int)
d1["src_alir_yes"]      = d1["SubjectID"].isin(alir_yes_ids).astype(int)
d1["src_alir_no"]       = d1["SubjectID"].isin(alir_no_ids).astype(int)
d1["src_ha_yes"]        = d1["SubjectID"].isin(ha_yes_ids).astype(int)
d1["src_ha_no"]         = d1["SubjectID"].isin(ha_no_ids).astype(int)

# Full cohort summary
print(f"\n  Full Trepar steroid status (all {ALL_N} patients):")
print(f"  {'Status':<8} {'N':>6}  {'%':>6}")
print(f"  {'─'*8} {'─'*6}  {'─'*6}")
for status in ["YES","NO","IDK"]:
    n = int((d1["steroid_status"]==status).sum())
    print(f"  {status:<8} {n:>6}  {n/ALL_N*100:>5.1f}%")


# ─────────────────────────────────────────────
# 4. COHORT × STEROID STATUS TABLE
# ─────────────────────────────────────────────
divider("4. COHORT × STEROID STATUS TABLE")

cohort_defs = [
    ("Full Trepar",          d1),
    ("Pneumonia",            d1[d1["cohort_pneumonia"]   == 1]),
    ("ARDS",                 d1[d1["cohort_ards"]        == 1]),
    ("Sepsis + Vasopressor", d1[d1["cohort_sepsis_vaso"] == 1]),
    ("In any cohort",        d1[in_any_cohort]),
    ("Not in any cohort",    d1[~in_any_cohort]),
]

print(f"\n  {'Cohort':<25} {'Total':>7} "
      f"{'YES':>6} {'YES%':>6} "
      f"{'NO':>6} {'NO%':>6} "
      f"{'IDK':>6} {'IDK%':>6}")
print(f"  {'─'*25} {'─'*7} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6}")

summary_rows = []
for cohort_name, sub in cohort_defs:
    n  = len(sub)
    ny = int((sub["steroid_status"]=="YES").sum())
    nn = int((sub["steroid_status"]=="NO").sum())
    ni = int((sub["steroid_status"]=="IDK").sum())
    py = ny/n*100 if n > 0 else 0
    pn = nn/n*100 if n > 0 else 0
    pi = ni/n*100 if n > 0 else 0
    print(f"  {cohort_name:<25} {n:>7} "
          f"{ny:>6} {py:>5.1f}% "
          f"{nn:>6} {pn:>5.1f}% "
          f"{ni:>6} {pi:>5.1f}%")
    summary_rows.append({
        "Cohort"  : cohort_name, "Total": n,
        "YES_n"   : ny, "YES_pct": round(py, 1),
        "NO_n"    : nn, "NO_pct" : round(pn, 1),
        "IDK_n"   : ni, "IDK_pct": round(pi, 1),
    })

summary_df = pd.DataFrame(summary_rows)


# ─────────────────────────────────────────────
# 5. PER-SOURCE BREAKDOWN WITHIN EACH COHORT
# ─────────────────────────────────────────────
divider("5. PER-SOURCE BREAKDOWN WITHIN EACH COHORT")

src_cols = {
    "Charge YES"    : "src_charge_yes",
    "Charge NO"     : "src_charge_no",
    "Presample YES" : "src_presample_yes",
    "Presample NO"  : "src_presample_no",
    "Manual YES"    : "src_manual_yes",
    "ALIR YES"      : "src_alir_yes",
    "ALIR NO"       : "src_alir_no",
    "HA YES"        : "src_ha_yes",
    "HA NO"         : "src_ha_no",
}

for cohort_name, sub in cohort_defs:
    n = len(sub)
    print(f"\n  {cohort_name} (n={n}):")
    for label, col in src_cols.items():
        if col in sub.columns:
            cnt = int(sub[col].sum())
            print(f"    {label:<18} : {cnt:>5}  ({cnt/n*100:.1f}%)")


# ─────────────────────────────────────────────
# 6. IDK PATIENTS — who has no data at all
# ─────────────────────────────────────────────
divider("6. IDK PATIENTS — NO STEROID DATA FROM ANY SOURCE")

idk_all = d1[d1["steroid_status"] == "IDK"].copy()
print(f"\n  Total IDK patients : {len(idk_all)}")

for cohort_name, cohort_col in [
    ("Pneumonia",          "cohort_pneumonia"),
    ("ARDS",               "cohort_ards"),
    ("Sepsis+Vasopressor", "cohort_sepsis_vaso"),
    ("In any cohort",      None),
    ("Not in any cohort",  None),
]:
    if cohort_col:
        idk_sub = idk_all[idk_all[cohort_col] == 1]
    elif cohort_name == "In any cohort":
        idk_sub = idk_all[
            (idk_all["cohort_pneumonia"]  == 1) |
            (idk_all["cohort_ards"]       == 1) |
            (idk_all["cohort_sepsis_vaso"]== 1)
        ]
    else:
        idk_sub = idk_all[
            (idk_all["cohort_pneumonia"]  != 1) &
            (idk_all["cohort_ards"]       != 1) &
            (idk_all["cohort_sepsis_vaso"]!= 1)
        ]
    ids = sorted(idk_sub["SubjectID"].dropna().astype(int).tolist())
    print(f"\n  IDK — {cohort_name} (n={len(idk_sub)}):")
    if ids:
        print(f"    SubjectIDs: {ids}")


# ─────────────────────────────────────────────
# 7. SAVE OUTPUTS
# ─────────────────────────────────────────────
divider("7. SAVE OUTPUTS")

summary_csv = os.path.join(OUTPUT_DIR, "cohort_steroid_coverage_summary.csv")
summary_df.to_csv(summary_csv, index=False)
print(f"\n  Summary CSV     : {summary_csv}")

per_patient_cols = [
    "SubjectID", "sample1_date", "steroid_status",
    "cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso",
    "src_charge_yes", "src_charge_no",
    "src_presample_yes", "src_presample_no",
    "src_manual_yes",
    "src_alir_yes", "src_alir_no",
    "src_ha_yes", "src_ha_no",
]
per_patient_cols = [c for c in per_patient_cols if c in d1.columns]
per_patient_csv  = os.path.join(OUTPUT_DIR, "cohort_steroid_coverage_per_patient.csv")
d1[per_patient_cols].sort_values("SubjectID").to_csv(per_patient_csv, index=False)
print(f"  Per-patient CSV : {per_patient_csv}")
print(f"  Log             : {log_path}")

log_file.flush()
log_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Outputs saved to: {OUTPUT_DIR}")