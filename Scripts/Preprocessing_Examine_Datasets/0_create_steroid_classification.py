"""
0_create_steroid_classification.py
─────────────────────────────────────────────────────────────────────────────
Creates steroid_source_classification.csv from scratch using all 5 sources.
This is the FIRST script to run — it has no dependencies on prior outputs.

Sources:
  1. Charge data    — billing records (GK_group == 'steroid')
  2. Presample      — pre-classified binary (gc_pre1: 1=YES, 0=NO)
  3. Manual records — manually abstracted steroid records with dates
  4. ALIR           — COVID-era flag from alirSampleID
  5. HA             — Hamam manually reviewed file (30 previously missing)

Classification (Method 1 — all sources, no threshold):
  Before_Only       — steroid evidence only before enrollment
  Both_Pre_And_Post — steroids before AND after enrollment
  After_Only        — steroids only after enrollment
  No_Steroid        — confirmed no steroid from any source
  Missing           — no data from any source

Output:
  steroid_source_classification.csv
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
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start"
)
DATA_DIR   = os.path.join(BASE, "Data")
OUTPUT_DIR = os.path.join(BASE, "Outputs", "analysis_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TREPAR_PATH    = os.path.join(DATA_DIR, "TreparSampleID_5.9.25.csv")
CHARGE_PATH    = os.path.join(DATA_DIR, "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv")
PRESAMPLE_PATH = os.path.join(DATA_DIR, "PreSample Glucocorticoids.xls")
MANUAL_PATH    = os.path.join(DATA_DIR, "Master Steroids File_040319.xlsx")
ALIR_PATH      = os.path.join(DATA_DIR, "alirSampleID_5.6.24.xlsx")
HA_PATH        = os.path.join(DATA_DIR, "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx")
OUTPUT_PATH    = os.path.join(OUTPUT_DIR, "steroid_source_classification.csv")

# ── Tee ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path    = os.path.join(OUTPUT_DIR, f"steroid_classification_report_{timestamp}.txt")
log_file    = open(log_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, log_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ─────────────────────────────────────────────
# 0. LOAD TREPAR — one row per patient (StudyDay 1)
# ─────────────────────────────────────────────
divider("0. LOAD TREPAR")

trepar = pd.read_csv(TREPAR_PATH, low_memory=False)
trepar["SubjectID"] = pd.to_numeric(trepar["SubjectID"], errors="coerce")
trepar["StudyDay"]  = pd.to_numeric(trepar["StudyDay"],  errors="coerce")
trepar["StudyDate"] = pd.to_datetime(trepar["StudyDate"], errors="coerce")

print(f"  Raw rows        : {len(trepar):,}")
print(f"  Unique patients : {trepar['SubjectID'].nunique():,}")

# One row per patient — StudyDay 1 preferred
d1 = trepar[trepar["StudyDay"] == 1].drop_duplicates("SubjectID").copy()
missing_d1 = set(trepar["SubjectID"].unique()) - set(d1["SubjectID"].unique())
if missing_d1:
    fallback = (trepar[trepar["SubjectID"].isin(missing_d1)]
                .sort_values("StudyDay")
                .groupby("SubjectID").first().reset_index())
    d1 = pd.concat([d1, fallback], ignore_index=True)

d1 = d1.rename(columns={"StudyDate": "sample1_date"})
d1["sample1_date"] = pd.to_datetime(d1["sample1_date"], errors="coerce")

all_ids = set(d1["SubjectID"].dropna().unique())
print(f"  Patients (Day 1): {len(d1):,}")


# ─────────────────────────────────────────────
# 1. LOAD ALL SOURCES
# ─────────────────────────────────────────────
divider("1. LOAD ALL STEROID SOURCES")

# ── Charge ──
charge = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
charge["date"]      = pd.to_datetime(charge["date"], errors="coerce", dayfirst=False)
steroid_chg         = charge[charge["GK_group"].astype(str).str.lower() == "steroid"].copy()
steroid_chg         = steroid_chg.merge(d1[["SubjectID","sample1_date"]],
                                        on="SubjectID", how="left")
chg_steroid_ids      = set(steroid_chg["SubjectID"].unique()) & all_ids
chg_in_data_ids      = set(charge["SubjectID"].unique()) & all_ids
chg_confirmed_no_ids = chg_in_data_ids - chg_steroid_ids
print(f"  Charge — YES: {len(chg_steroid_ids)}  NO: {len(chg_confirmed_no_ids)}")

# ── Presample ──
presample = pd.read_excel(PRESAMPLE_PATH, sheet_name="Sheet1")
presample["SubjectID"] = pd.to_numeric(presample["SubjectID"], errors="coerce")
pre_yes_ids = set(presample.loc[presample["gc_pre1"]==1, "SubjectID"]) & all_ids
pre_no_ids  = set(presample.loc[presample["gc_pre1"]==0, "SubjectID"]) & all_ids
print(f"  Presample — YES: {len(pre_yes_ids)}  NO: {len(pre_no_ids)}")

# ── Manual ──
manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"]     = pd.to_numeric(manual["SubjectID"], errors="coerce")
manual["Time and Date"] = pd.to_datetime(manual["Time and Date"], errors="coerce")
manual = manual.merge(d1[["SubjectID","sample1_date"]], on="SubjectID", how="left")
man_steroid_ids = set(manual["SubjectID"].dropna().unique()) & all_ids
print(f"  Manual — records: {len(man_steroid_ids)} patients")

# ── ALIR ──
alir = pd.read_excel(ALIR_PATH)
alir["SubjectID"] = pd.to_numeric(alir["SubjectID"], errors="coerce")
alir["COVID"]     = alir["COVID"].astype(str).str.strip().str.upper()
alir_covid_yes    = alir[alir["COVID"] == "YES"].copy()

def get_alir_steroid(row):
    gc = pd.to_numeric(row.get("glucocorticoids"), errors="coerce")
    hc = pd.to_numeric(row.get("hydrocortisone"),  errors="coerce")
    if gc == 1 or hc == 1: return 1
    if gc == 0 or hc == 0: return 0
    return np.nan

alir_covid_yes["alir_steroid"] = alir_covid_yes.apply(get_alir_steroid, axis=1)
alir_pt = (alir_covid_yes.groupby("SubjectID")["alir_steroid"]
           .max().reset_index())
alir_yes_ids = set(alir_pt.loc[alir_pt["alir_steroid"]==1, "SubjectID"]) & all_ids
alir_no_ids  = set(alir_pt.loc[alir_pt["alir_steroid"]==0, "SubjectID"]) & all_ids
print(f"  ALIR — YES: {len(alir_yes_ids)}  NO: {len(alir_no_ids)}")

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
ha_is_no   = dict(zip(ha_status["SubjectID"],
                      ha_status["Steroids_YN"].eq("NO").astype(int)))
ha_indexed = ha_raw.dropna(subset=["ha_steroid_date"]).set_index("SubjectID")
print(f"  HA — YES: {len(ha_yes_ids)}  NO: {len(ha_no_ids)}")

# Index dated sources
chg_indexed = steroid_chg.dropna(subset=["date"]).set_index("SubjectID")
man_indexed = manual.dropna(subset=["Time and Date"]).set_index("SubjectID")


# ─────────────────────────────────────────────
# 2. CLASSIFY EACH PATIENT
#    Method 1: all sources, no date threshold
# ─────────────────────────────────────────────
divider("2. CLASSIFY PATIENTS")

def classify_patient(sid, sd1):
    """
    Classify one patient using all sources with no date threshold.
    Priority: YES evidence → timing from dates.
    HA NO / charge confirmed NO → No_Steroid.
    """
    # HA confirmed NO and no other YES → No_Steroid
    if ha_is_no.get(sid, 0) == 1:
        # Check if any other source says YES
        if not (sid in chg_steroid_ids or sid in pre_yes_ids or
                sid in man_steroid_ids or sid in alir_yes_ids or
                sid in ha_yes_ids):
            return "No_Steroid"

    # Any YES evidence?
    has_yes = (sid in chg_steroid_ids or sid in pre_yes_ids or
               sid in man_steroid_ids or sid in alir_yes_ids or
               sid in ha_yes_ids)

    if not has_yes:
        # Confirmed NO from any source
        if (sid in chg_confirmed_no_ids or sid in pre_no_ids or
                sid in alir_no_ids or sid in ha_no_ids):
            return "No_Steroid"
        return "Missing"

    # Has YES — determine timing
    if pd.isna(sd1):
        return "Before_Only"  # can't determine timing, default to before

    # Collect all dated records
    chg_dates = (chg_indexed.loc[[sid], "date"]
                 if sid in chg_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))
    man_dates = (man_indexed.loc[[sid], "Time and Date"]
                 if sid in man_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))
    ha_dates  = (ha_indexed.loc[[sid], "ha_steroid_date"]
                 if sid in ha_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))

    all_dates = pd.concat([
        chg_dates.dropna().reset_index(drop=True),
        man_dates.dropna().reset_index(drop=True),
        ha_dates.dropna().reset_index(drop=True),
    ]).dropna()

    has_before = False
    has_after  = False

    if len(all_dates) > 0:
        days       = (all_dates - sd1).dt.days
        has_before = bool((days < 0).any())
        has_after  = bool((days >= 0).any())

    # Presample = before enrollment by design
    if sid in pre_yes_ids:
        has_before = True
    # ALIR = after enrollment (COVID-era in-hospital)
    if sid in alir_yes_ids:
        has_after = True

    if has_before and has_after:   return "Both_Pre_And_Post"
    elif has_before:               return "Before_Only"
    elif has_after:                return "After_Only"
    else:
        # YES flag but no dated records and no presample/alir
        return "Before_Only"  # conservative — charge/manual YES without date

print(f"  Classifying {len(d1)} patients...")
d1["steroid_group"] = [
    classify_patient(row["SubjectID"], row["sample1_date"])
    for _, row in d1.iterrows()
]

print(f"\n  Classification results:")
print(d1["steroid_group"].value_counts().to_string())

# Also add per-source flags and presample column
d1["pre_gc1"]      = d1["SubjectID"].isin(pre_yes_ids).astype(float)
d1.loc[d1["SubjectID"].isin(pre_no_ids), "pre_gc1"] = 0.0
d1["alir_steroid"] = d1["SubjectID"].map(
    dict(zip(alir_pt["SubjectID"], alir_pt["alir_steroid"]))
)


# ─────────────────────────────────────────────
# 3. ADD DISCORDANCE FLAGS
# ─────────────────────────────────────────────
divider("3. DISCORDANCE FLAGS")

# True discordance: one dated source says YES, presample says NO (or vice versa)
def check_discordance(sid):
    chg_yes = sid in chg_steroid_ids
    man_yes = sid in man_steroid_ids
    pre_no  = sid in pre_no_ids
    chg_no  = sid in chg_confirmed_no_ids
    pre_yes = sid in pre_yes_ids
    # Charge/manual says YES but presample says NO
    if (chg_yes or man_yes) and pre_no:
        return 1
    # Presample says YES but charge says NO
    if pre_yes and chg_no:
        return 1
    return 0

d1["discordant_source"] = d1["SubjectID"].apply(check_discordance)
print(f"  Discordant patients: {d1['discordant_source'].sum()}")


# ─────────────────────────────────────────────
# 4. SAVE
# ─────────────────────────────────────────────
divider("4. SAVE")

# Save key columns
save_cols = (
    ["SubjectID", "sample1_date", "steroid_group",
     "pre_gc1", "alir_steroid", "discordant_source"] +
    [c for c in d1.columns
     if c not in ["SubjectID","sample1_date","steroid_group",
                  "pre_gc1","alir_steroid","discordant_source"]]
)
save_cols = [c for c in save_cols if c in d1.columns]

d1[save_cols].to_csv(OUTPUT_PATH, index=False)
print(f"\n  Saved: {OUTPUT_PATH}")
print(f"  Shape: {d1.shape[0]} rows × {len(save_cols)} columns")
print(f"\n  Final group counts:")
for grp, n in d1["steroid_group"].value_counts().items():
    print(f"    {grp:<22}: {n}")

log_file.flush()
log_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. steroid_source_classification.csv created.")