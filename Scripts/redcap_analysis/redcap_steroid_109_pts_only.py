"""
compare_109_vs_steroid_sources.py
─────────────────────────────────────────────────────────────────────────────
Takes the 109 REDCap-only patients (not in Trepar) and looks them up
across all 5 steroid sources:

  1. Charge data    — billing records
  2. Presample      — pre-classified binary
  3. Manual records — manually abstracted with dates
  4. ALIR           — COVID-era steroid flag
  5. HA             — Hamam manual review file

Reports how many of the 109 appear in each source and what their
steroid status is, plus a per-patient breakdown.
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
DATA_DIR     = os.path.join(BASE, "Data")
REDCAP_PATH  = os.path.join(DATA_DIR, "redcap_reshaped.csv")
ANALYSIS_PATH= os.path.join(BASE, "Outputs", "analysis_outputs",
                             "analysis_ready_dataset.csv")
CHARGE_PATH  = os.path.join(DATA_DIR, "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv")
PRESAMPLE_PATH = os.path.join(DATA_DIR, "PreSample Glucocorticoids.xls")
MANUAL_PATH  = os.path.join(DATA_DIR, "Master Steroids File_040319.xlsx")
ALIR_PATH    = os.path.join(DATA_DIR, "alirSampleID_5.6.24.xlsx")
HA_PATH      = os.path.join(DATA_DIR,
               "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx")
OUTPUT_DIR   = os.path.join(BASE, "Outputs", "analysis_outputs")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ─────────────────────────────────────────────
# 0. IDENTIFY THE 109 REDCAP-ONLY PATIENTS
# ─────────────────────────────────────────────
divider("0. IDENTIFY 109 REDCAP-ONLY PATIENTS")

rc = pd.read_csv(REDCAP_PATH, low_memory=False)
an = pd.read_csv(ANALYSIS_PATH, low_memory=False)

rc["_id"] = pd.to_numeric(rc["subject_id"], errors="coerce")
an["_id"] = pd.to_numeric(an["SubjectID"],  errors="coerce")

rc_ids   = set(rc["_id"].dropna().unique())
an_ids   = set(an["_id"].dropna().unique())
rc_only  = rc_ids - an_ids
in_both  = rc_ids & an_ids

print(f"  Total REDCap patients  : {len(rc_ids):,}")
print(f"  In Trepar (analysis)   : {len(an_ids):,}")
print(f"  REDCap-only            : {len(rc_only):,}")
print(f"  IDs: {sorted(rc_only)}")

# One row per patient from REDCap for the 109
rc_pt    = (rc.sort_values("studyday_lvv")
              .groupby("_id").first().reset_index())
rc_109   = rc_pt[rc_pt["_id"].isin(rc_only)].copy()
rc_109["enroll_year"] = pd.to_datetime(
    rc_109["studydate_lvv"], errors="coerce").dt.year

print(f"\n  Enrollment years of the 109:")
print(rc_109["enroll_year"].value_counts().sort_index().to_string())


# ─────────────────────────────────────────────
# 1. CHARGE DATA
# ─────────────────────────────────────────────
divider("1. CHARGE DATA")

charge = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
charge["date"]      = pd.to_datetime(charge["date"], errors="coerce",
                                     dayfirst=False)

chg_109 = charge[charge["SubjectID"].isin(rc_only)].copy()
chg_steroid = chg_109[chg_109["GK_group"].astype(str).str.lower()=="steroid"]
chg_any     = set(chg_109["SubjectID"].unique())
chg_yes     = set(chg_steroid["SubjectID"].unique())
chg_no      = chg_any - chg_yes

print(f"  109 patients found in charge data  : {len(chg_any)}")
print(f"  With steroid charge (YES)           : {len(chg_yes)}")
print(f"  In charge data, no steroid (NO)     : {len(chg_no)}")
print(f"  Not in charge data at all           : {len(rc_only) - len(chg_any)}")

if chg_yes:
    sub = chg_steroid.groupby("SubjectID").agg(
        n_records=("date","count"),
        earliest=("date","min"),
        latest=("date","max")
    ).reset_index()
    print(f"\n  Charge YES patients detail:")
    print(sub.to_string(index=False))


# ─────────────────────────────────────────────
# 2. PRESAMPLE
# ─────────────────────────────────────────────
divider("2. PRESAMPLE DATA")

pre = pd.read_excel(PRESAMPLE_PATH, sheet_name="Sheet1")
pre["SubjectID"] = pd.to_numeric(pre["SubjectID"], errors="coerce")

pre_109 = pre[pre["SubjectID"].isin(rc_only)].copy()
pre_yes = set(pre_109.loc[pre_109["gc_pre1"]==1, "SubjectID"])
pre_no  = set(pre_109.loc[pre_109["gc_pre1"]==0, "SubjectID"])

print(f"  109 patients in presample          : {len(pre_109)}")
print(f"  gc_pre1 = 1 (YES)                  : {len(pre_yes)}")
print(f"  gc_pre1 = 0 (NO)                   : {len(pre_no)}")
print(f"  Not in presample at all            : {len(rc_only)-len(pre_109)}")

if pre_yes:
    print(f"  Presample YES IDs: {sorted(pre_yes)}")


# ─────────────────────────────────────────────
# 3. MANUAL RECORDS
# ─────────────────────────────────────────────
divider("3. MANUAL RECORDS")

manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"] = pd.to_numeric(manual["SubjectID"], errors="coerce")
manual["Time and Date"] = pd.to_datetime(manual["Time and Date"], errors="coerce")

man_109 = manual[manual["SubjectID"].isin(rc_only)].copy()
man_yes = set(man_109["SubjectID"].dropna().unique())

print(f"  109 patients in manual records     : {len(man_yes)}")
print(f"  Not in manual records              : {len(rc_only)-len(man_yes)}")

if man_yes:
    sub = man_109.groupby("SubjectID").agg(
        n_records=("Time and Date","count"),
        earliest=("Time and Date","min"),
        latest=("Time and Date","max")
    ).reset_index()
    print(f"\n  Manual YES patients detail:")
    print(sub.to_string(index=False))


# ─────────────────────────────────────────────
# 4. ALIR
# ─────────────────────────────────────────────
divider("4. ALIR DATA")

alir = pd.read_excel(ALIR_PATH)
alir["SubjectID"] = pd.to_numeric(alir["SubjectID"], errors="coerce")
alir["COVID"]     = alir["COVID"].astype(str).str.strip().str.upper()

alir_109 = alir[alir["SubjectID"].isin(rc_only)].copy()
alir_covid = alir_109[alir_109["COVID"]=="YES"]

def get_alir_steroid(row):
    gc = pd.to_numeric(row.get("glucocorticoids"), errors="coerce")
    hc = pd.to_numeric(row.get("hydrocortisone"),  errors="coerce")
    if gc == 1 or hc == 1: return 1
    if gc == 0 or hc == 0: return 0
    return np.nan

if len(alir_109) > 0:
    alir_109["alir_steroid"] = alir_109.apply(get_alir_steroid, axis=1)
    alir_pt = alir_109.groupby("SubjectID")["alir_steroid"].max().reset_index()
    alir_yes = set(alir_pt.loc[alir_pt["alir_steroid"]==1, "SubjectID"])
    alir_no  = set(alir_pt.loc[alir_pt["alir_steroid"]==0, "SubjectID"])
    alir_any = set(alir_109["SubjectID"].unique())
else:
    alir_yes = set(); alir_no = set(); alir_any = set()

print(f"  109 patients found in ALIR         : {len(alir_any)}")
print(f"  COVID == YES rows                  : {len(alir_covid)}")
print(f"  ALIR steroid YES                   : {len(alir_yes)}")
print(f"  ALIR steroid NO                    : {len(alir_no)}")
print(f"  Not in ALIR                        : {len(rc_only)-len(alir_any)}")

if alir_yes:
    print(f"  ALIR YES IDs: {sorted(alir_yes)}")


# ─────────────────────────────────────────────
# 5. HA FILE
# ─────────────────────────────────────────────
divider("5. HA MANUAL REVIEW FILE")

ha_raw = pd.read_excel(HA_PATH)
ha_raw.columns = ha_raw.columns.str.strip()
ha_raw["SubjectID"]   = ha_raw["SubjectID"].ffill()
ha_raw["Steroids_YN"] = ha_raw["Steroids_YN"].ffill()
ha_raw["SubjectID"]   = pd.to_numeric(ha_raw["SubjectID"], errors="coerce")

ha_109 = ha_raw[ha_raw["SubjectID"].isin(rc_only)].copy()
ha_any = set(ha_109["SubjectID"].dropna().unique())

print(f"  109 patients found in HA file      : {len(ha_any)}")
if ha_any:
    ha_status = (ha_109.groupby("SubjectID")["Steroids_YN"]
                 .first().astype(str).str.upper().str.strip().reset_index())
    print(ha_status.to_string(index=False))


# ─────────────────────────────────────────────
# 6. CONSOLIDATED PER-PATIENT SUMMARY
# ─────────────────────────────────────────────
divider("6. CONSOLIDATED PER-PATIENT SUMMARY")

rows = []
for pid in sorted(rc_only):
    row = {
        "SubjectID"       : int(pid),
        "enroll_year"     : int(rc_109.loc[rc_109["_id"]==pid,
                                "enroll_year"].values[0])
                            if pid in rc_109["_id"].values else "—",
        "charge_yn"       : ("YES" if pid in chg_yes
                              else "NO" if pid in chg_no
                              else "not in source"),
        "presample_yn"    : ("YES" if pid in pre_yes
                              else "NO" if pid in pre_no
                              else "not in source"),
        "manual_yn"       : ("YES" if pid in man_yes
                              else "not in source"),
        "alir_yn"         : ("YES" if pid in alir_yes
                              else "NO" if pid in alir_no
                              else "not in source"),
        "ha_yn"           : ("YES" if pid in ha_any
                              else "not in source"),
    }
    # Any source says YES
    row["any_steroid_yes"] = int(
        pid in chg_yes or pid in pre_yes or
        pid in man_yes or pid in alir_yes
    )
    # Any source confirms NO
    row["any_steroid_no"] = int(
        not row["any_steroid_yes"] and
        (pid in chg_no or pid in pre_no or pid in alir_no)
    )
    row["status"] = (
        "Steroid YES" if row["any_steroid_yes"] else
        "Steroid NO"  if row["any_steroid_no"]  else
        "Unknown"
    )
    rows.append(row)

summary = pd.DataFrame(rows)
print(f"\n  {'SubjectID':>10} {'Year':>6} {'Charge':>16} "
      f"{'Presample':>12} {'Manual':>14} {'ALIR':>16} {'HA':>14} {'Status':>14}")
print(f"  {'─'*10} {'─'*6} {'─'*16} {'─'*12} {'─'*14} {'─'*16} {'─'*14} {'─'*14}")
for _, r in summary.iterrows():
    print(f"  {int(r['SubjectID']):>10} {str(r['enroll_year']):>6} "
          f"{r['charge_yn']:>16} {r['presample_yn']:>12} "
          f"{r['manual_yn']:>14} {r['alir_yn']:>16} "
          f"{r['ha_yn']:>14} {r['status']:>14}")

print(f"\n  Overall status for 109 REDCap-only patients:")
print(summary["status"].value_counts().to_string())

# ─────────────────────────────────────────────
# 7. SAVE
# ─────────────────────────────────────────────
divider("7. SAVE")

out_path = os.path.join(OUTPUT_DIR, "redcap_only_steroid_source_check.csv")
summary.to_csv(out_path, index=False)
print(f"\n  Saved: {out_path}")
print(f"\nDone.")