"""
4_build_analysis_ready_dataset.py
─────────────────────────────────────────────────────────────────────────────
Builds the analysis-ready dataset by:

  1. Loading trepar_with_alir_full.csv and reducing to one row per patient
  2. Rebuilding cohort flags (Pneumonia, ARDS, Sepsis+Vasopressor)
  3. Appending five binary source flags (1 = patient has data from source):
       source_charge / source_presample / source_manual / source_alir / source_ha
  4. Merging steroid_group from the validated steroid_source_classification.csv
  5. Recomputing survival times from raw DOD and ICUAdmissionDate
  6. Saving analysis_ready_dataset.csv

Outputs:
    analysis_ready_dataset.csv
    analysis_ready_dataset_report_<timestamp>.txt
─────────────────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)
DATA_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data"
)

MERGED_PATH         = os.path.join(BASE, "trepar_with_alir_full.csv")
CLASSIFICATION_PATH = os.path.join(BASE, "steroid_source_classification.csv")
CHARGE_PATH         = os.path.join(DATA_DIR, "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv")
PRESAMPLE_PATH      = os.path.join(DATA_DIR, "PreSample Glucocorticoids.xls")
MANUAL_PATH         = os.path.join(DATA_DIR, "Master Steroids File_040319.xlsx")
HA_PATH             = os.path.join(DATA_DIR, "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx")
OUTPUT_PATH         = os.path.join(BASE, "analysis_ready_dataset.csv")

THRESHOLD_DAYS = 7

# ── Tee ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(BASE, f"analysis_ready_dataset_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Threshold        : ±{THRESHOLD_DAYS} days from StudyDay1\n")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ─────────────────────────────────────────────
# 0. LOAD MERGED TREPAR+ALIR
# ─────────────────────────────────────────────
divider("0. LOAD MERGED DATASET")

merged = pd.read_csv(MERGED_PATH, low_memory=False)
merged["SubjectID"] = pd.to_numeric(merged["SubjectID"], errors="coerce")
merged["StudyDay"]  = pd.to_numeric(merged["StudyDay"],  errors="coerce")
merged["StudyDate"] = pd.to_datetime(merged["StudyDate"], errors="coerce")

print(f"  Merged rows     : {len(merged):,}")
print(f"  Unique patients : {merged['SubjectID'].nunique():,}")

# ── Reduce to StudyDay 1 (one row per patient) ──
d1 = merged[merged["StudyDay"] == 1].drop_duplicates("SubjectID").copy()
missing_d1 = set(merged["SubjectID"].unique()) - set(d1["SubjectID"].unique())
if missing_d1:
    fallback = (merged[merged["SubjectID"].isin(missing_d1)]
                .sort_values("StudyDay")
                .groupby("SubjectID").first()
                .reset_index())
    d1 = pd.concat([d1, fallback], ignore_index=True)
    print(f"  Patients without StudyDay1 (fallback used): {len(missing_d1)}")

d1 = d1.rename(columns={"StudyDate": "sample1_date"})
d1["sample1_date"] = pd.to_datetime(d1["sample1_date"], errors="coerce")
print(f"  Patients after Day-1 reduction: {len(d1):,}")

# ── Fix VasopressorsOnSampleDay1 ──
d1["VasopressorsOnSampleDay1"] = (
    d1["VasopressorsOnSampleDay1"]
    .astype(str).str.strip().str.lower()
    .map({"yes":1,"no":0,"1":1,"0":0,"1.0":1,"0.0":0})
)


# ─────────────────────────────────────────────
# 1. REBUILD COHORT FLAGS
# ─────────────────────────────────────────────
divider("1. COHORT FLAGS")

d1["cohort_pneumonia"] = (
    pd.to_numeric(d1.get("Pneumonia", np.nan), errors="coerce") == 1
).astype(float)

d1["cohort_ards"] = (
    d1.get("GroupClass_SubjectBased", pd.Series(dtype=str))
    .astype(str).str.strip().str.upper() == "ARDS"
).astype(float)

sepsis_str = d1.get("SepsisType", pd.Series(dtype=str)).astype(str).str.strip()
d1["cohort_sepsis_vaso"] = np.where(
    d1["SepsisType"].isna(), np.nan,
    np.where(sepsis_str == "NoSepsis", 0,
    np.where(d1["VasopressorsOnSampleDay1"] == 1, 1, 0))
)

in_any = (
    (d1["cohort_pneumonia"]   == 1) |
    (d1["cohort_ards"]        == 1) |
    (d1["cohort_sepsis_vaso"] == 1)
)

n_pneu  = int((d1["cohort_pneumonia"]   == 1).sum())
n_ards  = int((d1["cohort_ards"]        == 1).sum())
n_svaso = int((d1["cohort_sepsis_vaso"] == 1).sum())
n_any   = int(in_any.sum())

print(f"  Pneumonia           : {n_pneu}")
print(f"  ARDS                : {n_ards}")
print(f"  Sepsis+Vasopressor  : {n_svaso}")
print(f"  In any cohort       : {n_any}")
print(f"  Not in any cohort   : {len(d1) - n_any}")


# ─────────────────────────────────────────────
# 2. LOAD ALL STEROID SOURCES
# ─────────────────────────────────────────────
divider("2. LOAD STEROID SOURCES")

all_ids = set(d1["SubjectID"].dropna().unique())

# ── Charge ──
charge      = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
charge["date"]      = pd.to_datetime(charge["date"], errors="coerce", dayfirst=False)
steroid_chg         = charge[charge["GK_group"].astype(str).str.lower() == "steroid"].copy()
steroid_chg         = steroid_chg.merge(d1[["SubjectID","sample1_date"]],
                                        on="SubjectID", how="left")
chg_steroid_ids      = set(steroid_chg["SubjectID"].unique()) & all_ids
chg_in_data_ids      = set(charge["SubjectID"].unique()) & all_ids
chg_confirmed_no_ids = chg_in_data_ids - chg_steroid_ids
print(f"  Charge YES: {len(chg_steroid_ids)}  Charge NO: {len(chg_confirmed_no_ids)}")

# ── Presample ──
presample = pd.read_excel(PRESAMPLE_PATH, sheet_name="Sheet1")
presample["SubjectID"] = pd.to_numeric(presample["SubjectID"], errors="coerce")
pre_yes_ids = set(presample.loc[presample["gc_pre1"]==1, "SubjectID"]) & all_ids
pre_no_ids  = set(presample.loc[presample["gc_pre1"]==0, "SubjectID"]) & all_ids
print(f"  Presample YES: {len(pre_yes_ids)}  Presample NO: {len(pre_no_ids)}")

# ── Manual ──
manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"]     = pd.to_numeric(manual["SubjectID"], errors="coerce")
manual["Time and Date"] = pd.to_datetime(manual["Time and Date"], errors="coerce")
manual = manual.merge(d1[["SubjectID","sample1_date"]], on="SubjectID", how="left")
man_steroid_ids = set(manual["SubjectID"].dropna().unique()) & all_ids
print(f"  Manual records: {len(man_steroid_ids)} patients")

# ── ALIR (from merged dataset — covid_alir_steroid_or_no) ──
if "covid_alir_steroid_or_no" in d1.columns:
    alir_vals    = pd.to_numeric(d1["covid_alir_steroid_or_no"], errors="coerce")
    alir_yes_ids = set(d1.loc[alir_vals == 1, "SubjectID"]) & all_ids
    alir_no_ids  = set(d1.loc[alir_vals == 0, "SubjectID"]) & all_ids
else:
    alir_yes_ids = set(); alir_no_ids = set()
print(f"  ALIR YES: {len(alir_yes_ids)}  ALIR NO: {len(alir_no_ids)}")

# ── HA ──
ha_raw = pd.read_excel(HA_PATH)
ha_raw.columns     = ha_raw.columns.str.strip()
ha_raw["SubjectID"]   = ha_raw["SubjectID"].ffill()
ha_raw["Steroids_YN"] = ha_raw["Steroids_YN"].ffill()
ha_raw["SubjectID"]   = pd.to_numeric(ha_raw["SubjectID"], errors="coerce")
ha_raw["date and time"] = (
    ha_raw["date and time"].astype(str).str.strip()
    .str.replace(r"\s+(EDT|EST|CDT|CST|MDT|MST|PDT|PST|UTC)$", "", regex=True)
)
ha_raw["date and time"] = pd.to_datetime(ha_raw["date and time"], errors="coerce")
ha_raw.rename(columns={"date and time": "ha_steroid_date"}, inplace=True)
ha_raw = ha_raw.merge(d1[["SubjectID","sample1_date"]], on="SubjectID", how="left")

ha_status = (ha_raw.groupby("SubjectID")["Steroids_YN"]
             .first().astype(str).str.upper().str.strip().reset_index())
ha_yes_ids = set(ha_status.loc[ha_status["Steroids_YN"]=="YES", "SubjectID"]) & all_ids
ha_no_ids  = set(ha_status.loc[ha_status["Steroids_YN"]=="NO",  "SubjectID"]) & all_ids
ha_no_lookup = dict(zip(ha_status["SubjectID"],
                        ha_status["Steroids_YN"].eq("YES").astype(int)))
# build yes/no lookup dicts for classifier
ha_is_no  = dict(zip(ha_status["SubjectID"],
                     ha_status["Steroids_YN"].eq("NO").astype(int)))
ha_indexed = ha_raw.dropna(subset=["ha_steroid_date"]).set_index("SubjectID")
print(f"  HA YES: {len(ha_yes_ids)}  HA NO: {len(ha_no_ids)}")


# ─────────────────────────────────────────────
# 3. APPEND SOURCE FLAGS (one column per source per patient)
# ─────────────────────────────────────────────
divider("3. APPEND SOURCE FLAGS")

# ── Five consolidated source columns ──
# 1 = patient has steroid data from this source (YES or NO)
# 0 = patient not in this source at all

d1["source_charge"]    = d1["SubjectID"].isin(
    chg_steroid_ids | chg_confirmed_no_ids).astype(int)

d1["source_presample"] = d1["SubjectID"].isin(
    pre_yes_ids | pre_no_ids).astype(int)

d1["source_manual"]    = d1["SubjectID"].isin(
    man_steroid_ids).astype(int)

d1["source_alir"]      = d1["SubjectID"].isin(
    alir_yes_ids | alir_no_ids).astype(int)

d1["source_ha"]        = d1["SubjectID"].isin(
    ha_yes_ids | ha_no_ids).astype(int)

d1["n_sources_with_data"] = (
    d1["source_charge"] + d1["source_presample"] +
    d1["source_manual"] + d1["source_alir"] + d1["source_ha"]
)

print(f"  Source flag columns appended (1 = patient has data from this source).")
print(f"\n  {'Source':<20} {'N with data':>12} {'Coverage':>10}")
print(f"  {'─'*20} {'─'*12} {'─'*10}")
for label, col in [
    ("Charge",    "source_charge"),
    ("Presample", "source_presample"),
    ("Manual",    "source_manual"),
    ("ALIR",      "source_alir"),
    ("HA",        "source_ha"),
]:
    n = int(d1[col].sum())
    print(f"  {label:<20} {n:>12,} {n/len(d1)*100:>9.1f}%")

print(f"\n  Patients with ≥1 source : {int((d1['n_sources_with_data']>0).sum()):,}")
print(f"  Patients with 0 sources : {int((d1['n_sources_with_data']==0).sum()):,}")


# ─────────────────────────────────────────────
# 4. STEROID GROUP — USE VALIDATED CLASSIFICATION CSV
#    Do NOT reclassify from scratch — the steroid_source_classification.csv
#    is the validated output of the full classification pipeline including
#    all 5 sources and the HA integration. Trust it directly.
# ─────────────────────────────────────────────
divider("4. STEROID GROUP CLASSIFICATION")

clf = pd.read_csv(CLASSIFICATION_PATH, low_memory=False)
clf["SubjectID"] = pd.to_numeric(clf["SubjectID"], errors="coerce")

# Merge the validated group onto d1
d1 = d1.merge(
    clf[["SubjectID","steroid_group"]],
    on="SubjectID", how="left"
)

print(f"  Using validated steroid_group from steroid_source_classification.csv")
print(f"\n  steroid_group counts:")
print(d1["steroid_group"].value_counts().to_string())

n_missing_group = d1["steroid_group"].isna().sum()
print(f"\n  Patients with no group assigned: {n_missing_group}")
if n_missing_group > 0:
    print(f"  (These are patients in Trepar but not in the classification CSV)")
    print(f"  SubjectIDs: {sorted(d1.loc[d1['steroid_group'].isna(), 'SubjectID'].tolist())}")


# ─────────────────────────────────────────────
# 5. RECOMPUTE SURVIVAL TIMES FROM RAW DATES
#    Fixes known issues with stored survival columns
# ─────────────────────────────────────────────
divider("5. RECOMPUTE SURVIVAL TIMES")

d1["ICUAdmissionDate"] = pd.to_datetime(d1["ICUAdmissionDate"], errors="coerce")
d1["DOD"]              = pd.to_datetime(d1["DOD"],              errors="coerce")
d1["ICUDischargeDate"] = pd.to_datetime(d1["ICUDischargeDate"], errors="coerce")

# Days from ICU admission to death
d1["days_icu_to_death"] = (d1["DOD"] - d1["ICUAdmissionDate"]).dt.days

# Recomputed 90-day survival time:
#   If died within 90 days → days_icu_to_death
#   If alive at 90 days    → 90 (censored)
#   If no DOD and no discharge → 90 (assume censored)
d1["survival_time_90d_recomputed"] = np.where(
    d1["DOD"].notna() & (d1["days_icu_to_death"] <= 90),
    d1["days_icu_to_death"],
    90
)
d1["survival_time_90d_recomputed"] = d1["survival_time_90d_recomputed"].clip(lower=0, upper=90)

# Recomputed 90-day event indicator:
#   1 = died within 90 days, 0 = alive / censored
d1["event_90d_recomputed"] = (
    d1["DOD"].notna() & (d1["days_icu_to_death"] <= 90)
).astype(int)

# ICU mortality recomputed: died before or on ICU discharge date
d1["icu_mortality_recomputed"] = (
    d1["DOD"].notna() &
    d1["ICUDischargeDate"].notna() &
    (d1["DOD"] <= d1["ICUDischargeDate"])
).astype(int)

# Compare recomputed vs stored
print(f"\n  Recomputed 90-day mortality    : {d1['event_90d_recomputed'].sum()} / {len(d1)}")
print(f"  Stored Mortality90DayClean     : "
      f"{pd.to_numeric(d1['Mortality90DayClean'], errors='coerce').sum():.0f} / "
      f"{d1['Mortality90DayClean'].notna().sum()}")
print(f"\n  Recomputed ICU mortality       : {d1['icu_mortality_recomputed'].sum()} / {len(d1)}")
print(f"  Stored ICUMortality            : "
      f"{pd.to_numeric(d1['ICUMortality'], errors='coerce').sum():.0f} / "
      f"{d1['ICUMortality'].notna().sum()}")

# Flag patients where stored and recomputed disagree
d1["Mortality90DayClean_num"] = pd.to_numeric(d1["Mortality90DayClean"], errors="coerce")
d1["ICUMortality_num"]        = pd.to_numeric(d1["ICUMortality"],        errors="coerce")

disc_90  = d1[d1["event_90d_recomputed"] != d1["Mortality90DayClean_num"]].copy()
disc_icu = d1[d1["icu_mortality_recomputed"] != d1["ICUMortality_num"]].copy()
print(f"\n  Discordant 90-day mortality (stored vs recomputed): {len(disc_90)}")
print(f"  Discordant ICU mortality (stored vs recomputed)   : {len(disc_icu)}")


# ─────────────────────────────────────────────
# 6. FINAL VARIABLE AUDIT
# ─────────────────────────────────────────────
divider("6. FINAL VARIABLE AUDIT — ELIGIBLE COHORT")

eligible = d1[d1["steroid_group"].isin(
    ["Before_Only","Both_Pre_And_Post","After_Only","No_Steroid"]
)].copy()

print(f"\n  Eligible patients (4 groups): {len(eligible)}")
print(f"\n  Steroid group counts:")
print(eligible["steroid_group"].value_counts().to_string())

print(f"\n  {'Variable':<35} {'N non-null':>12} {'Coverage':>10}")
print(f"  {'─'*35} {'─'*12} {'─'*10}")
check_cols = [
    "Age","Gender","BMI","Ethnicity",
    "HistDiabetes","HistCOPD","HistCCF","HistImmunosuppression","IsActiveNeoplasm","obesity",
    "VasopressorsOnSampleDay1","crrtOnSampleDay1","IntubatedOnBaselineSample",
    "WorstPaO2FiO2Ratio_sampledate","Platelets","Creatinine","lactate_avg_day1",
    "alir_SOFAScRSD",
    "ICUMortality","Mortality30DayClean","Mortality60DayClean",
    "Mortality90DayClean","Mortality180Day",
    "VFD","durationICUstay","durationMechVentilation",
    "survival_time90_fromICUAdmission","survival_status90",
    "survival_time_90d_recomputed","event_90d_recomputed",
    "icu_mortality_recomputed",
    "source_charge","source_presample","source_manual","source_alir","source_ha",
    "n_sources_with_data",
]
for col in check_cols:
    if col in eligible.columns:
        nn  = pd.to_numeric(eligible[col], errors="coerce").notna().sum() \
              if col not in ["Gender","Ethnicity","SepsisType"] \
              else eligible[col].notna().sum()
        pct = nn / len(eligible) * 100
        print(f"  {col:<35} {nn:>12,} {pct:>9.1f}%")
    else:
        print(f"  {col:<35} {'MISSING':>12}")


# ─────────────────────────────────────────────
# 7. MANUAL OVERRIDE + DERIVE sex_female + FILTER TO ELIGIBLE + SAVE
# ─────────────────────────────────────────────
divider("7. SAVE")

# ── Manual overrides ──
overrides = {5382: "No_Steroid"}
for sid, new_group in overrides.items():
    mask = d1["SubjectID"] == sid
    if mask.any():
        old = d1.loc[mask, "steroid_group"].values[0]
        d1.loc[mask, "steroid_group"] = new_group
        print(f"  OVERRIDE: SubjectID {sid}  {old} → {new_group}")
    else:
        print(f"  WARNING: SubjectID {sid} not found in dataset")

# ── Derive sex_female so it exists in the saved CSV ──
d1["sex_female"] = (
    d1["Gender"].astype(str).str.strip().str.lower()
    .isin(["f", "female", "2"])
).astype(float)
d1.loc[d1["Gender"].isna(), "sex_female"] = np.nan
print(f"\n  sex_female derived: {d1['sex_female'].notna().sum()} non-null")

# ── Filter to eligible cohort only (578 patients) ──
# Only patients in at least one of the three disease cohorts
in_any_cohort = (
    (d1["cohort_pneumonia"]   == 1) |
    (d1["cohort_ards"]        == 1) |
    (d1["cohort_sepsis_vaso"] == 1)
)
d1_save = d1[in_any_cohort].copy()

print(f"\n  All Trepar patients        : {len(d1):,}")
print(f"  Eligible (any cohort)      : {len(d1_save):,}")
print(f"  Excluded (not in cohort)   : {len(d1) - len(d1_save):,}")
print(f"\n  Steroid group counts in saved dataset:")
print(d1_save["steroid_group"].value_counts().to_string())

# ── Save eligible cohort only ──
d1_save.to_csv(OUTPUT_PATH, index=False)
print(f"\n  Analysis-ready dataset : {OUTPUT_PATH}")
print(f"  Shape                  : {d1_save.shape[0]:,} rows × {d1_save.shape[1]} columns")
print(f"  Report                 : {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. analysis_ready_dataset.csv saved.")