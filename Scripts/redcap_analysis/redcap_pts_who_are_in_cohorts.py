"""
redcap_109_cohort_steroid_investigation.py
─────────────────────────────────────────────────────────────────────────────
Extends the eligibility analysis for the 109 REDCap-only patients by:

  1. Applying eligibility criteria (Pneumonia / ARDS / Sepsis+Vaso)
  2. Looking up steroid status from all 5 sources for each patient
  3. Producing a focused investigation table for the 29 eligible patients
  4. Flagging the eligible patients who are MISSING steroid data
  5. Saving a publication-ready summary CSV and a detailed patient CSV

Key finding context from prior run:
  - 29/109 meet at least one eligibility criterion
  - 21/109 have charge data steroid YES
  - 84/109 have no steroid data from any source (mostly 2025-2026 enrollees)
─────────────────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

BASE = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start"
)
DATA_DIR      = os.path.join(BASE, "Data")
REDCAP_PATH   = os.path.join(DATA_DIR, "redcap_reshaped.csv")
ANALYSIS_PATH = os.path.join(BASE, "Outputs", "analysis_outputs",
                              "analysis_ready_dataset.csv")
CHARGE_PATH   = os.path.join(DATA_DIR,
                "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv")
PRESAMPLE_PATH= os.path.join(DATA_DIR, "PreSample Glucocorticoids.xls")
MANUAL_PATH   = os.path.join(DATA_DIR, "Master Steroids File_040319.xlsx")
ALIR_PATH     = os.path.join(DATA_DIR, "alirSampleID_5.6.24.xlsx")
HA_PATH       = os.path.join(DATA_DIR,
                "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx")
OUTPUT_DIR    = os.path.join(BASE, "Outputs", "analysis_outputs")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ─────────────────────────────────────────────
# 0. IDENTIFY 109 REDCAP-ONLY PATIENTS
# ─────────────────────────────────────────────
divider("0. LOAD AND IDENTIFY 109 REDCAP-ONLY PATIENTS")

rc = pd.read_csv(REDCAP_PATH,   low_memory=False)
an = pd.read_csv(ANALYSIS_PATH, low_memory=False)

rc["_id"] = pd.to_numeric(rc["subject_id"], errors="coerce")
an["_id"] = pd.to_numeric(an["SubjectID"],  errors="coerce")

rc_ids  = set(rc["_id"].dropna().unique())
an_ids  = set(an["_id"].dropna().unique())
rc_only = rc_ids - an_ids

rc_pt  = (rc.sort_values("studyday_lvv")
            .groupby("_id").first().reset_index())
sub109 = rc_pt[rc_pt["_id"].isin(rc_only)].copy()
n      = len(sub109)

sub109["enroll_year"] = pd.to_datetime(
    sub109["studydate_lvv"], errors="coerce").dt.year

print(f"  REDCap only patients: {n}")


# ─────────────────────────────────────────────
# 1. ELIGIBILITY FLAGS
# ─────────────────────────────────────────────
divider("1. ELIGIBILITY FLAGS")

sub109["elig_pneumonia"] = (
    pd.to_numeric(sub109["rf_pna_base"], errors="coerce") == 1
).astype(int)

ards_primary   = pd.to_numeric(sub109["ards_admit_base"],     errors="coerce") == 1
ards_secondary = pd.to_numeric(sub109["has_ards_lvv_redcap"], errors="coerce") == 1
sub109["elig_ards"] = (ards_primary | ards_secondary).astype(int)

sepsis_auto   = pd.to_numeric(sub109["has_sepsis_base"], errors="coerce") == 1
sepsis_manual = sub109["has_sepsis_manualentry_base"].astype(str).str.strip() == "1"
has_sepsis    = sepsis_auto | sepsis_manual
has_vaso      = sub109["vp_1stwk_base"].astype(str).str.strip() == "1"
sub109["elig_sepsis_vaso"] = (has_sepsis & has_vaso).astype(int)

sub109["meets_any"] = (
    (sub109["elig_pneumonia"]   == 1) |
    (sub109["elig_ards"]        == 1) |
    (sub109["elig_sepsis_vaso"] == 1)
).astype(int)

key_fields = ["rf_pna_base","ards_admit_base","has_sepsis_base",
              "has_sepsis_manualentry_base","vp_1stwk_base"]
sub109["has_abstracted_data"] = sub109[key_fields].apply(
    lambda row: any(str(v) not in ("None","nan","NaN","")
                    for v in row), axis=1
).astype(int)

n_eligible = int(sub109["meets_any"].sum())
print(f"  Eligible (meet any criterion): {n_eligible}")
print(f"  Not eligible / unknown       : {n - n_eligible}")


# ─────────────────────────────────────────────
# 2. LOAD ALL STEROID SOURCES
# ─────────────────────────────────────────────
divider("2. LOAD STEROID SOURCES")

# ── Charge ──
charge = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
charge["date"]      = pd.to_datetime(charge["date"], errors="coerce",
                                     dayfirst=False)
steroid_chg = charge[charge["GK_group"].astype(str).str.lower()=="steroid"]
chg_yes_ids = set(steroid_chg["SubjectID"].unique()) & rc_only
chg_no_ids  = (set(charge["SubjectID"].unique()) & rc_only) - chg_yes_ids

# Date summary per patient for charge
chg_dates = (steroid_chg[steroid_chg["SubjectID"].isin(rc_only)]
             .groupby("SubjectID")["date"]
             .agg(chg_earliest="min", chg_latest="max", chg_n="count")
             .reset_index())

# ── Presample ──
pre = pd.read_excel(PRESAMPLE_PATH, sheet_name="Sheet1")
pre["SubjectID"] = pd.to_numeric(pre["SubjectID"], errors="coerce")
pre_yes_ids = set(pre.loc[pre["gc_pre1"]==1, "SubjectID"]) & rc_only
pre_no_ids  = set(pre.loc[pre["gc_pre1"]==0, "SubjectID"]) & rc_only

# ── Manual ──
manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"]     = pd.to_numeric(manual["SubjectID"], errors="coerce")
manual["Time and Date"] = pd.to_datetime(manual["Time and Date"], errors="coerce")
man_yes_ids = set(manual["SubjectID"].dropna().unique()) & rc_only

# ── ALIR ──
alir = pd.read_excel(ALIR_PATH)
alir["SubjectID"] = pd.to_numeric(alir["SubjectID"], errors="coerce")
alir["COVID"]     = alir["COVID"].astype(str).str.strip().str.upper()
alir_covid = alir[alir["COVID"]=="YES"].copy()

def get_alir_steroid(row):
    gc = pd.to_numeric(row.get("glucocorticoids"), errors="coerce")
    hc = pd.to_numeric(row.get("hydrocortisone"),  errors="coerce")
    if gc == 1 or hc == 1: return 1
    if gc == 0 or hc == 0: return 0
    return np.nan

alir_covid["alir_steroid"] = alir_covid.apply(get_alir_steroid, axis=1)
alir_pt = alir_covid.groupby("SubjectID")["alir_steroid"].max().reset_index()
alir_yes_ids = set(alir_pt.loc[alir_pt["alir_steroid"]==1, "SubjectID"]) & rc_only
alir_no_ids  = set(alir_pt.loc[alir_pt["alir_steroid"]==0, "SubjectID"]) & rc_only

# ── HA ──
ha_raw = pd.read_excel(HA_PATH)
ha_raw.columns     = ha_raw.columns.str.strip()
ha_raw["SubjectID"]   = ha_raw["SubjectID"].ffill()
ha_raw["Steroids_YN"] = ha_raw["Steroids_YN"].ffill()
ha_raw["SubjectID"]   = pd.to_numeric(ha_raw["SubjectID"], errors="coerce")
ha_status = (ha_raw.groupby("SubjectID")["Steroids_YN"]
             .first().astype(str).str.upper().str.strip().reset_index())
ha_yes_ids = set(ha_status.loc[ha_status["Steroids_YN"]=="YES","SubjectID"]) & rc_only
ha_no_ids  = set(ha_status.loc[ha_status["Steroids_YN"]=="NO", "SubjectID"]) & rc_only

print(f"  Charge YES: {len(chg_yes_ids)}  NO: {len(chg_no_ids)}")
print(f"  Presample YES: {len(pre_yes_ids)}  NO: {len(pre_no_ids)}")
print(f"  Manual YES: {len(man_yes_ids)}")
print(f"  ALIR YES: {len(alir_yes_ids)}  NO: {len(alir_no_ids)}")
print(f"  HA YES: {len(ha_yes_ids)}  NO: {len(ha_no_ids)}")


# ─────────────────────────────────────────────
# 3. ATTACH STEROID FLAGS TO EACH PATIENT
# ─────────────────────────────────────────────
divider("3. ATTACH STEROID FLAGS")

def steroid_status(pid, yes_set, no_set):
    if pid in yes_set: return "YES"
    if pid in no_set:  return "NO"
    return "not in source"

sub109["charge_steroid"]    = sub109["_id"].apply(
    lambda x: steroid_status(x, chg_yes_ids, chg_no_ids))
sub109["presample_steroid"] = sub109["_id"].apply(
    lambda x: steroid_status(x, pre_yes_ids, pre_no_ids))
sub109["manual_steroid"]    = sub109["_id"].apply(
    lambda x: "YES" if x in man_yes_ids else "not in source")
sub109["alir_steroid"]      = sub109["_id"].apply(
    lambda x: steroid_status(x, alir_yes_ids, alir_no_ids))
sub109["ha_steroid"]        = sub109["_id"].apply(
    lambda x: steroid_status(x, ha_yes_ids, ha_no_ids))

# Consolidated steroid status
sub109["any_steroid_yes"] = sub109["_id"].apply(
    lambda x: x in (chg_yes_ids | pre_yes_ids | man_yes_ids |
                    alir_yes_ids | ha_yes_ids)).astype(int)
sub109["any_steroid_no"]  = sub109["_id"].apply(
    lambda x: (not (x in chg_yes_ids | pre_yes_ids | man_yes_ids |
                    alir_yes_ids | ha_yes_ids)) and
              (x in chg_no_ids | pre_no_ids | alir_no_ids | ha_no_ids)
).astype(int)

sub109["steroid_status"] = sub109.apply(
    lambda r: "Steroid YES" if r["any_steroid_yes"]
              else "Steroid NO" if r["any_steroid_no"]
              else "Unknown", axis=1)

# Merge charge dates
sub109 = sub109.merge(chg_dates, left_on="_id",
                      right_on="SubjectID", how="left")


# ─────────────────────────────────────────────
# 4. ELIGIBLE PATIENT INVESTIGATION TABLE
# ─────────────────────────────────────────────
divider("4. ELIGIBLE PATIENTS — FULL INVESTIGATION TABLE")

eligible = sub109[sub109["meets_any"]==1].copy().sort_values("_id")
n_elig   = len(eligible)

print(f"\n  {n_elig} patients meet at least one eligibility criterion\n")
print(f"  {'ID':>6} {'Year':>6} {'Pneu':>6} {'ARDS':>6} {'Sep+V':>6} "
      f"{'Charge':>10} {'ALIR':>8} {'Pre':>5} {'Man':>5} {'HA':>4} "
      f"{'Status':>14} {'Chg dates':>22}")
print(f"  {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6} "
      f"{'─'*10} {'─'*8} {'─'*5} {'─'*5} {'─'*4} "
      f"{'─'*14} {'─'*22}")

for _, r in eligible.iterrows():
    chg_date_str = "—"
    if pd.notna(r.get("chg_earliest")):
        chg_date_str = (f"{r['chg_earliest'].strftime('%Y-%m-%d')} "
                        f"to {r['chg_latest'].strftime('%Y-%m-%d')} "
                        f"(n={int(r['chg_n'])})")
    print(
        f"  {int(r['_id']):>6} {str(int(r['enroll_year'])):>6} "
        f"{'Y' if r['elig_pneumonia'] else 'n':>6} "
        f"{'Y' if r['elig_ards'] else 'n':>6} "
        f"{'Y' if r['elig_sepsis_vaso'] else 'n':>6} "
        f"{r['charge_steroid']:>10} "
        f"{r['alir_steroid']:>8} "
        f"{r['presample_steroid'][:3]:>5} "
        f"{r['manual_steroid'][:3]:>5} "
        f"{r['ha_steroid'][:3]:>4} "
        f"{r['steroid_status']:>14} "
        f"{chg_date_str:>22}"
    )

# ─────────────────────────────────────────────
# 5. ELIGIBLE PATIENTS MISSING STEROID DATA
# ─────────────────────────────────────────────
divider("5. ELIGIBLE PATIENTS WITH MISSING STEROID DATA")

elig_missing = eligible[eligible["steroid_status"]=="Unknown"].copy()
n_miss = len(elig_missing)

print(f"\n  {n_miss} eligible patients have NO steroid data from any source")
print(f"  These are the priority patients for follow-up data collection\n")

if n_miss > 0:
    print(f"  {'SubjectID':>10} {'Year':>6} {'Pneumonia':>10} "
          f"{'ARDS':>6} {'Sepsis+V':>9} {'Enroll date':>15}")
    print(f"  {'─'*10} {'─'*6} {'─'*10} {'─'*6} {'─'*9} {'─'*15}")
    for _, r in elig_missing.sort_values("_id").iterrows():
        enroll_date = str(pd.to_datetime(
            r.get("studydate_lvv",""), errors="coerce").date()) \
            if pd.notna(r.get("studydate_lvv")) else "—"
        print(f"  {int(r['_id']):>10} "
              f"{str(int(r['enroll_year'])):>6} "
              f"{'YES' if r['elig_pneumonia'] else 'no':>10} "
              f"{'YES' if r['elig_ards'] else 'no':>6} "
              f"{'YES' if r['elig_sepsis_vaso'] else 'no':>9} "
              f"{enroll_date:>15}")


# ─────────────────────────────────────────────
# 6. SUMMARY STATISTICS
# ─────────────────────────────────────────────
divider("6. SUMMARY STATISTICS")

print(f"""
  ── All 109 REDCap-only patients ──────────────────────────
  Total                              : {n}
  Meet eligibility (any cohort)      : {n_eligible} ({n_eligible/n*100:.1f}%)
  Do NOT meet eligibility            : {n - n_eligible} ({(n-n_eligible)/n*100:.1f}%)

  ── Steroid data for ALL 109 ──────────────────────────────
  Steroid YES (any source)           : {int(sub109['any_steroid_yes'].sum())} ({sub109['any_steroid_yes'].mean()*100:.1f}%)
  Steroid NO (confirmed)             : {int(sub109['any_steroid_no'].sum())} ({sub109['any_steroid_no'].mean()*100:.1f}%)
  Unknown (no data in any source)    : {int((sub109['steroid_status']=='Unknown').sum())} ({(sub109['steroid_status']=='Unknown').mean()*100:.1f}%)

  ── Steroid data for ELIGIBLE 29 ──────────────────────────
  Steroid YES                        : {int(eligible['any_steroid_yes'].sum())} ({eligible['any_steroid_yes'].mean()*100:.1f}%)
  Steroid NO                         : {int(eligible['any_steroid_no'].sum())} ({eligible['any_steroid_no'].mean()*100:.1f}%)
  Unknown — MISSING STEROID DATA     : {int((eligible['steroid_status']=='Unknown').sum())} ({(eligible['steroid_status']=='Unknown').mean()*100:.1f}%)

  ── Implication ───────────────────────────────────────────
  Of the 29 eligible patients not in Trepar:
    {int(eligible['any_steroid_yes'].sum())} have confirmed steroid exposure data
    {int((eligible['steroid_status']=='Unknown').sum())} are missing steroid data entirely — these need
    chart review or data entry before they can be included
    in the analysis if Trepar is updated.
""")


# ─────────────────────────────────────────────
# 7. SAVE OUTPUTS
# ─────────────────────────────────────────────
divider("7. SAVE OUTPUTS")

# Full 109 patient table
save_cols = ["_id","enroll_year","studydate_lvv",
             "elig_pneumonia","elig_ards","elig_sepsis_vaso",
             "meets_any","has_abstracted_data",
             "charge_steroid","presample_steroid","manual_steroid",
             "alir_steroid","ha_steroid","steroid_status",
             "chg_earliest","chg_latest","chg_n"]
save_cols = [c for c in save_cols if c in sub109.columns]
out_all = sub109[save_cols].copy()
out_all.columns = [c.replace("_id","SubjectID") for c in out_all.columns]

all_path = os.path.join(OUTPUT_DIR, "redcap_109_eligibility_and_steroids.csv")
out_all.to_csv(all_path, index=False)
print(f"\n  All 109 patients : {all_path}")

# Eligible-only table — priority investigation list
elig_path = os.path.join(OUTPUT_DIR,
                         "redcap_eligible29_steroid_investigation.csv")
eligible[save_cols].rename(
    columns={"_id":"SubjectID"}).to_csv(elig_path, index=False)
print(f"  Eligible 29 only : {elig_path}")

# Missing steroid data — highest priority
if n_miss > 0:
    miss_path = os.path.join(OUTPUT_DIR,
                             "redcap_eligible_missing_steroid_data.csv")
    elig_missing[save_cols].rename(
        columns={"_id":"SubjectID"}).to_csv(miss_path, index=False)
    print(f"  Missing data ({n_miss} pts): {miss_path}")

print(f"\nDone.")