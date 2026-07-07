"""
3_steroid_drug_extraction.py
═══════════════════════════════════════════════════════════════════════════════
Extracts real medicine name, raw dosage, and dosing duration from the three
steroid source files that contain drug-level detail:

    1. Master Steroids File   (columns: StudyID, Time and Date,
                                Type of Steroid, Dose)
    2. ALIR 30 Steroids HA     (columns: SubjectID, Sample1Date, Steroids_YN,
       "Hamam" file              Steroids_by_name, date and time, Dose)
    3. Charge Data             (columns: subject_id, datetime, medication_name,
                                dose_mg — filtered to steroid rows only using
                                DRUG_CLASS_MAP; covers 459 patients vs 194 in
                                Master+Hamam combined)

NOTE: ALIR and Presample GC are NOT used here. Those sources confirm yes/no
steroid use for classification purposes only — they do not contain parseable
per-dose records (drug name, dose amount, administration date). They are used
exclusively in 0_build_master_table.py for steroid_group assignment.

It merges both into one long event-level table (one row per dose event),
classifies each drug into a Drug_Class_Group (Glucocorticoid / Mineralocorticoid
/ Unclassified) using an EDITABLE lookup table below, and computes per-patient
timing relative to enrollment (Sample1Date), pulled from TREPAR for ALL
patients (not just those in the Hamam file).

It then builds a per-patient rollup with:
    - Timing_Group   (Before_Only / Both_Pre_And_Post / After_Only / No_Steroid)
    - Duration_TotalSpanDays
    - Duration_LongestConsecutiveDays
    - Drug_Class_Groups_Used
    - Disease_Cohort (Pneumonia / ARDS / Sepsis+Vasopressor)

IMPORTANT — THINGS YOU SHOULD CHECK / EDIT BEFORE TRUSTING THE OUTPUT
─────────────────────────────────────────────────────────────────────────────
  1. DRUG_CLASS_MAP below — edit/extend freely. Any drug name not found in
     this map (after cleaning) is labeled "Unclassified" rather than guessed.
  2. Column auto-detection — this script tries to find your real column
     names even if they have slightly different capitalization / spacing.
     If a file fails to load with a "could not find column" error, open the
     file, check the actual header text, and add it to the relevant
     CANDIDATE_COLS list below.
  3. Dates/doses are kept RAW — no unit conversion, no steroid-equivalent
     dosing. "Dosage_Raw" is exactly what was in the source cell.
  4. Duration definitions used here:
       - Duration_TotalSpanDays        = (last dose date) - (first dose date)
       - Duration_LongestConsecutiveDays = longest run of CONSECUTIVE
         calendar days with >=1 dose event (gaps break the streak)
  5. Sample1Date (enrollment anchor) is pulled from TREPAR using the same
     "StudyDay == 1, else first row" logic as 0_build_master_table.py, so
     it is available for every patient, not just those in the Hamam file.

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install pandas numpy openpyxl xlrd

USAGE
─────────────────────────────────────────────────────────────────────────────
  Edit the file paths in the CONFIG block below, then:
      python 3_steroid_drug_extraction.py
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
import re
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — EDIT THESE PATHS
# ═══════════════════════════════════════════════════════════════════════════════

# --- Source files with drug-level detail -------------------------------------
MASTER_STEROIDS_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_Use_After_Study_Start/Data/"
    "Master Steroids File_040319.xlsx"
)

HAMAM_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_Use_After_Study_Start/Data/"
    "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
)

# Charge data — hospital billing extract covering ALL medications.
# Filtered to steroid rows only using DRUG_CLASS_MAP.
# NOTE: ALIR and Presample GC are deliberately NOT listed here.
# Those sources confirm yes/no steroid use for classification only
# and do not contain parseable per-dose records (drug name, dose, date).
# They are used exclusively in 0_build_master_table.py.
CHARGE_DATA_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "charge_reshaped_like_master.csv"
)

# --- TREPAR (for enrollment / Sample1Date, for ALL patients) -----------------
# Re-uses the same logic as 0_build_master_table.py — update path to match
# your actual config.py value for TREPAR_PATH.
TREPAR_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/TREPAR.csv"
)

# --- Analysis-ready dataset (for Disease_Cohort flags) -----------------------
ANALYSIS_READY_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "analysis_ready_dataset.csv"
)

# --- Output directory ---------------------------------------------------------
OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# EDITABLE DRUG CLASSIFICATION LOOKUP
# ═══════════════════════════════════════════════════════════════════════════════
# Add / remove / edit freely. Matching is done on a CLEANED version of the
# drug name string (lowercased, stripped, punctuation removed) using
# "contains" matching — so "Dexamethasone 4mg IV" will match the
# "dexamethasone" key below. Keys are checked LONGEST-FIRST automatically
# (see classify_drug below), so you do NOT need to worry about ordering —
# e.g. "fludrocortisone" will always be checked before the shorter
# "cortisone", even though "cortisone" is a substring of it.
#
# Anything that doesn't match any key below is labeled "Unclassified" — it
# is NEVER guessed.
DRUG_CLASS_MAP = {
    # ── Glucocorticoids ──────────────────────────────────────────────────────
    "dexamethasone"      : "Glucocorticoid",
    "decadron"           : "Glucocorticoid",   # brand name for dexamethasone
    "methylprednisolone" : "Glucocorticoid",
    "solu-medrol"        : "Glucocorticoid",   # brand name
    "solumedrol"         : "Glucocorticoid",
    "medrol"             : "Glucocorticoid",
    "prednisone"         : "Glucocorticoid",
    "prednisolone"       : "Glucocorticoid",
    "hydrocortisone"     : "Glucocorticoid",
    "solu-cortef"        : "Glucocorticoid",
    "solucortef"         : "Glucocorticoid",
    "cortisone"          : "Glucocorticoid",
    "betamethasone"      : "Glucocorticoid",
    "triamcinolone"      : "Glucocorticoid",
    "budesonide"         : "Glucocorticoid",
    "beclomethasone"     : "Glucocorticoid",

    # ── Mineralocorticoids ───────────────────────────────────────────────────
    "fludrocortisone"    : "Mineralocorticoid",
    "florinef"           : "Mineralocorticoid",   # brand name
    "desoxycorticosterone": "Mineralocorticoid",

    # NOTE: hydrocortisone has both glucocorticoid AND mineralocorticoid
    # activity. It is mapped to "Glucocorticoid" above since that's its
    # primary clinical classification in ICU steroid-replacement contexts.
    # Edit this if your study wants it labeled differently.
}


def classify_drug(raw_name):
    """
    Map a raw drug-name string to a Drug_Class_Group using DRUG_CLASS_MAP.
    Returns 'Unclassified' if nothing matches. Returns NaN if input is NaN.
    Uses substring matching on a cleaned (lowercased, punctuation-stripped)
    version of the name so formulations / strengths / routes in the same
    cell (e.g. "Dexamethasone 4mg IV Q6H") still match.

    IMPORTANT: keys are checked LONGEST-FIRST. This prevents short keys from
    falsely matching inside longer, more specific drug names — e.g. without
    this, "cortisone" (a glucocorticoid key) would match INSIDE
    "fludrocortisone" (a mineralocorticoid) before the more specific
    "fludrocortisone" key ever got checked, silently mis-classifying it.
    """
    if pd.isna(raw_name):
        return np.nan
    cleaned = str(raw_name).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    for key in sorted(DRUG_CLASS_MAP.keys(), key=len, reverse=True):
        if key in cleaned:
            return DRUG_CLASS_MAP[key]
    return "Unclassified"


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN AUTO-DETECTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
# Robust to minor header differences (case, extra spaces, underscores).

def _norm(s):
    return re.sub(r"[\s_]+", "", str(s).strip().lower())

def find_col(df, candidates, required=True, file_label=""):
    """
    Find a column in df matching any of the candidate names (case/space/
    underscore-insensitive). Returns the ACTUAL column name found in df.
    Raises a clear error if required and not found.
    """
    norm_map = {_norm(c): c for c in df.columns}
    for cand in candidates:
        nc = _norm(cand)
        if nc in norm_map:
            return norm_map[nc]
    # fallback: substring match
    for cand in candidates:
        nc = _norm(cand)
        for norm_actual, actual in norm_map.items():
            if nc in norm_actual or norm_actual in nc:
                return actual
    if required:
        raise KeyError(
            f"\n  Could not find a column matching any of {candidates} "
            f"in {file_label}.\n  Actual columns found: {df.columns.tolist()}\n"
            f"  --> Add the real column name to the CANDIDATE_COLS list "
            f"for this field near the top of the script."
        )
    return None


def read_any(path):
    """Read csv or excel based on extension."""
    path = str(path)
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


# Common US timezone abbreviations that show up in manually-entered date
# strings (e.g. "2026-01-05 10:00 EDT") and that pandas/dateutil cannot
# reliably resolve to a UTC offset on their own. Stripping the abbreviation
# before parsing avoids version-dependent crashes in pandas' vectorized
# to_datetime (seen as "AttributeError: 'NoneType' object has no attribute
# 'total_seconds'" on some pandas versions when EDT/EST/etc. appear mixed
# with timezone-naive strings in the same column).
_TZ_ABBREV_PATTERN = re.compile(
    r"\b(EDT|EST|CDT|CST|MDT|MST|PDT|PST|UTC|GMT|Z)\b\s*$", re.IGNORECASE
)

def safe_parse_dates(series, label=""):
    """
    Robustly parse a pandas Series of mixed/messy date strings into
    datetime64, WITHOUT crashing — no matter what garbage is in the column.

    Strategy:
      1. Strip trailing timezone abbreviations (EDT/EST/UTC/etc.) from each
         string first, since these cause known crashes in pandas' bulk
         to_datetime when mixed with naive datetime strings in the same
         column, even with errors="coerce".
      2. Try a single vectorized pd.to_datetime() pass (fast path).
      3. If that raises ANY exception, fall back to parsing row-by-row,
         so one malformed cell can never take down the whole column —
         it just becomes NaT, and gets logged.

    Returns: (parsed_series, n_unparseable, list_of_unparseable_raw_values)
    """
    raw = series.where(series.notna(), other=np.nan)
    cleaned = raw.apply(
        lambda x: _TZ_ABBREV_PATTERN.sub("", str(x)).strip() if pd.notna(x) else x
    )

    try:
        parsed = pd.to_datetime(cleaned, errors="coerce")
    except Exception as e:
        print(f"\n  ⚠️  Vectorized date parsing failed for '{label}' "
              f"({type(e).__name__}: {e}). Falling back to row-by-row "
              f"parsing — this is slower but cannot crash.")
        parsed_list = []
        for val in cleaned:
            if pd.isna(val):
                parsed_list.append(pd.NaT)
                continue
            try:
                parsed_list.append(pd.to_datetime(val, errors="coerce"))
            except Exception:
                parsed_list.append(pd.NaT)
        parsed = pd.Series(parsed_list, index=cleaned.index)

    n_unparseable_total = parsed.isna().sum()
    n_unparseable_from_real_value = int(((parsed.isna()) & (raw.notna())).sum())
    unparseable_examples = (
        raw[(parsed.isna()) & (raw.notna())].unique().tolist()[:15]
    )

    if n_unparseable_from_real_value > 0:
        print(f"\n  ⚠️  '{label}': {n_unparseable_from_real_value} non-blank date "
              f"value(s) could not be parsed and became NaT. Examples:")
        for ex in unparseable_examples:
            print(f"      - {ex!r}")

    return parsed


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
report_path = os.path.join(OUTPUT_DIR, f"steroid_drug_extraction_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script  : 3_steroid_drug_extraction.py")
print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD MASTER STEROIDS FILE
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 1 — Load Master Steroids File")

master_raw = read_any(MASTER_STEROIDS_PATH)
print(f"\n  Loaded: {MASTER_STEROIDS_PATH}")
print(f"  Shape : {master_raw.shape[0]} rows x {master_raw.shape[1]} cols")
print(f"  Columns: {master_raw.columns.tolist()}")

m_id_col   = find_col(master_raw, ["StudyID", "SubjectID"], file_label="Master Steroids File")
m_date_col = find_col(master_raw, ["Time and Date", "TimeAndDate", "Date"], file_label="Master Steroids File")
m_drug_col = find_col(master_raw, ["Type of Steroid", "TypeOfSteroid", "Steroid Type"], file_label="Master Steroids File")
m_dose_col = find_col(master_raw, ["Dose"], file_label="Master Steroids File")

master = pd.DataFrame({
    "SubjectID"     : pd.to_numeric(master_raw[m_id_col], errors="coerce"),
    "EventDateTime" : safe_parse_dates(master_raw[m_date_col], label="Master: Time and Date"),
    "Medicine_Raw"  : master_raw[m_drug_col],
    "Dosage_Raw"    : master_raw[m_dose_col],
})
master["Source"] = "Master"

n_bad_id   = master["SubjectID"].isna().sum()
n_bad_date = master["EventDateTime"].isna().sum()
print(f"\n  Rows with unparseable SubjectID : {n_bad_id}")
print(f"  Rows with unparseable date      : {n_bad_date}")

master = master.dropna(subset=["SubjectID"]).copy()
master["SubjectID"] = master["SubjectID"].astype(int)
print(f"  Usable rows after dropping bad SubjectID: {len(master)}")
print(f"  Unique patients in Master file          : {master['SubjectID'].nunique()}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LOAD HAMAM (ALIR 30 Steroids HA) FILE
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2 — Load Hamam (ALIR 30 Steroids HA) file")

hamam_raw = read_any(HAMAM_PATH)
print(f"\n  Loaded: {HAMAM_PATH}")
print(f"  Shape : {hamam_raw.shape[0]} rows x {hamam_raw.shape[1]} cols")
print(f"  Columns: {hamam_raw.columns.tolist()}")

h_id_col       = find_col(hamam_raw, ["SubjectID", "StudyID"], file_label="Hamam file")
h_sample1_col  = find_col(hamam_raw, ["Sample1Date", "Sample 1 Date"], file_label="Hamam file")
h_yn_col       = find_col(hamam_raw, ["Steroids_YN", "Steroids YN", "SteroidsYN"], required=False, file_label="Hamam file")
h_date_col     = find_col(hamam_raw, ["date and time", "Date and Time", "DateAndTime"], file_label="Hamam file")
h_drug_col     = find_col(hamam_raw, ["Steroids_by_name", "Steroids by name", "SteroidsByName"], file_label="Hamam file")
h_dose_col     = find_col(hamam_raw, ["Dose"], file_label="Hamam file")

hamam = pd.DataFrame({
    "SubjectID"      : pd.to_numeric(hamam_raw[h_id_col], errors="coerce"),
    "EventDateTime"  : safe_parse_dates(hamam_raw[h_date_col], label="Hamam: date and time"),
    "Medicine_Raw"   : hamam_raw[h_drug_col],
    "Dosage_Raw"     : hamam_raw[h_dose_col],
    "Sample1Date_Hamam": safe_parse_dates(hamam_raw[h_sample1_col], label="Hamam: Sample1Date"),
})
if h_yn_col is not None:
    hamam["Steroids_YN"] = hamam_raw[h_yn_col]
hamam["Source"] = "Hamam"

n_bad_id_h   = hamam["SubjectID"].isna().sum()
print(f"\n  Rows with unparseable SubjectID : {n_bad_id_h}")
hamam = hamam.dropna(subset=["SubjectID"]).copy()
hamam["SubjectID"] = hamam["SubjectID"].astype(int)
print(f"  Usable rows after dropping bad SubjectID: {len(hamam)}")
print(f"  Unique patients in Hamam file            : {hamam['SubjectID'].nunique()}")

# Rows where Steroids_YN explicitly says "No" but a drug name/date snuck in
# are left as-is (kept) — they will simply have no Medicine_Raw to report,
# which is fine. We do NOT drop them here; that decision is made later when
# building the per-patient rollup (a patient with NO drug rows in either
# source defaults to No_Steroid in Timing_Group).




# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2b — LOAD CHARGE DATA AND FILTER TO STEROID ROWS ONLY
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2b — Load charge data, filter to steroid rows only")

charge_rows = []
if os.path.exists(CHARGE_DATA_PATH):
    charge_raw = pd.read_csv(CHARGE_DATA_PATH, low_memory=False)
    print(f"\n  Loaded: {CHARGE_DATA_PATH}")
    print(f"  Shape : {charge_raw.shape[0]} rows x {charge_raw.shape[1]} cols")
    print(f"  Columns: {charge_raw.columns.tolist()}")

    charge_raw["subject_id"] = pd.to_numeric(charge_raw["subject_id"], errors="coerce")
    charge_raw = charge_raw.dropna(subset=["subject_id"]).copy()
    charge_raw["subject_id"] = charge_raw["subject_id"].astype(int)

    # Classify every medication name — keep only rows that map to a real
    # steroid class (Glucocorticoid or Mineralocorticoid). Unclassified rows
    # (all the non-steroid medications like heparin, melatonin, etc.) are
    # dropped. This is the key filter that makes charge data usable as a
    # drug-level source without including 158k non-steroid rows.
    charge_raw["_drug_class"] = charge_raw["medication_name"].apply(classify_drug)
    n_total_charge = len(charge_raw)
    steroid_mask = charge_raw["_drug_class"].isin(["Glucocorticoid", "Mineralocorticoid"])
    charge_steroids = charge_raw[steroid_mask].copy()
    n_steroid_rows = len(charge_steroids)
    n_steroid_patients = charge_steroids["subject_id"].nunique()

    print(f"\n  Total charge rows                        : {n_total_charge:,}")
    print(f"  Steroid rows after DRUG_CLASS_MAP filter  : {n_steroid_rows:,}")
    print(f"  Unique patients with steroid charge rows  : {n_steroid_patients:,}")

    if n_steroid_rows == 0:
        print("\n  WARNING: No steroid rows found in charge data after filtering.")
        print("  Check that DRUG_CLASS_MAP contains the right drug names and")
        print("  that medication_name column contains recognizable steroid names.")
    else:
        # Show what steroid names were found
        print(f"\n  Steroid medication names found in charge data:")
        for name, cnt in charge_steroids["medication_name"].value_counts().head(20).items():
            print(f"    {str(name):<55} {cnt:>6,}")

        charge = pd.DataFrame({
            "SubjectID"     : charge_steroids["subject_id"],
            "EventDateTime" : safe_parse_dates(charge_steroids["datetime"], label="Charge: datetime"),
            "Medicine_Raw"  : charge_steroids["medication_name"],
            "Dosage_Raw"    : charge_steroids.get("dose_mg", charge_steroids.get("dose", None)),
        })
        charge["Source"] = "Charge"
        charge = charge.dropna(subset=["SubjectID"]).copy()
        charge["SubjectID"] = charge["SubjectID"].astype(int)
        print(f"\n  Charge steroid rows ready for merge      : {len(charge):,}")
        print(f"  Unique patients                           : {charge['SubjectID'].nunique():,}")
        charge_rows = [charge]

    # Patients in charge that are NOT in Master or Hamam — net new coverage
    master_hamam_ids = set(master["SubjectID"].unique()) | set(hamam["SubjectID"].unique())
    charge_only_ids  = set(charge_steroids["subject_id"].unique()) - master_hamam_ids
    print(f"\n  Patients in charge NOT in Master or Hamam : {len(charge_only_ids):,}  (net new coverage)")

else:
    print(f"\n  WARNING: Charge data file not found at {CHARGE_DATA_PATH}")
    print(f"  Skipping charge data — drug-level coverage will be based on")
    print(f"  Master Steroids File and Hamam only.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — LOAD TREPAR FOR ENROLLMENT DATE (Sample1Date), ALL PATIENTS
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 3 — Load TREPAR for enrollment date (Sample1Date), all patients")

trepar_raw = read_any(TREPAR_PATH)
print(f"\n  Loaded: {TREPAR_PATH}")
print(f"  Shape : {trepar_raw.shape[0]} rows x {trepar_raw.shape[1]} cols")

t_id_col  = find_col(trepar_raw, ["SubjectID"], file_label="TREPAR")
t_day_col = find_col(trepar_raw, ["StudyDay"], file_label="TREPAR")

# Try to find an explicit enrollment/sample date column in TREPAR.
# Common candidates based on the rest of this pipeline's naming conventions —
# EDIT this list if your real TREPAR column is named something else.
t_date_col = find_col(
    trepar_raw,
    ["Sample1Date", "SampleDate", "EnrollmentDate", "StudyDate",
     "ICUAdmissionDate"],
    required=False,
    file_label="TREPAR",
)

if t_date_col is None:
    print(
        "\n  WARNING: No enrollment/sample date column auto-detected in "
        "TREPAR.\n  Add the real column name to the candidate list for "
        "t_date_col in STEP 3.\n  Falling back to Sample1Date from the "
        "Hamam file only (Master-only patients will have NaN enrollment "
        "date and cannot be classified into Timing_Group)."
    )
    trepar_anchor = pd.DataFrame(columns=["SubjectID", "Sample1Date"])
else:
    trepar_raw[t_id_col]  = pd.to_numeric(trepar_raw[t_id_col], errors="coerce")
    trepar_raw[t_day_col] = pd.to_numeric(trepar_raw[t_day_col], errors="coerce")
    trepar_raw[t_date_col] = safe_parse_dates(trepar_raw[t_date_col], label="TREPAR: enrollment date")

    # Same logic as 0_build_master_table.py: prefer StudyDay == 1, else
    # fall back to the first chronological row per patient.
    s1 = trepar_raw[trepar_raw[t_day_col] == 1].drop_duplicates("SubjectID").copy()
    missing_s1_ids = set(trepar_raw[t_id_col].dropna().unique()) - set(s1[t_id_col].unique())
    if missing_s1_ids:
        fallback = (
            trepar_raw[trepar_raw[t_id_col].isin(missing_s1_ids)]
            .sort_values(t_day_col)
            .groupby(t_id_col)
            .first()
            .reset_index()
        )
        s1 = pd.concat([s1, fallback], ignore_index=True)

    trepar_anchor = (
        s1[[t_id_col, t_date_col]]
        .rename(columns={t_id_col: "SubjectID", t_date_col: "Sample1Date"})
        .dropna(subset=["SubjectID"])
        .copy()
    )
    trepar_anchor["SubjectID"] = trepar_anchor["SubjectID"].astype(int)
    trepar_anchor = trepar_anchor.drop_duplicates("SubjectID")
    print(f"\n  Enrollment date available for {trepar_anchor['Sample1Date'].notna().sum()} "
          f"/ {len(trepar_anchor)} patients in TREPAR.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — LOAD DISEASE COHORT FLAGS FROM ANALYSIS-READY DATASET
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 4 — Load disease cohort flags")

try:
    analysis_ready = read_any(ANALYSIS_READY_PATH)
    a_id_col = find_col(analysis_ready, ["SubjectID"], file_label="analysis_ready_dataset.csv")
    cohort_cols_present = [
        c for c in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]
        if c in analysis_ready.columns
    ]
    analysis_ready[a_id_col] = pd.to_numeric(analysis_ready[a_id_col], errors="coerce")
    cohort_df = analysis_ready[[a_id_col] + cohort_cols_present].rename(
        columns={a_id_col: "SubjectID"}
    ).dropna(subset=["SubjectID"])
    cohort_df["SubjectID"] = cohort_df["SubjectID"].astype(int)
    cohort_df = cohort_df.drop_duplicates("SubjectID")
    print(f"\n  Loaded cohort flags for {len(cohort_df)} patients: {cohort_cols_present}")
except FileNotFoundError:
    print(f"\n  WARNING: {ANALYSIS_READY_PATH} not found. "
          f"Disease_Cohort will be blank for all patients. "
          f"Run 0_build_master_table.py first if you need this column.")
    cohort_df = pd.DataFrame(columns=["SubjectID", "cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"])


def cohort_label(row):
    labels = []
    if row.get("cohort_pneumonia") == 1:
        labels.append("Pneumonia")
    if row.get("cohort_ards") == 1:
        labels.append("ARDS")
    if row.get("cohort_sepsis_vaso") == 1:
        labels.append("Sepsis+Vasopressor")
    return "; ".join(labels) if labels else np.nan

if not cohort_df.empty:
    cohort_df["Disease_Cohort"] = cohort_df.apply(cohort_label, axis=1)
    cohort_df = cohort_df[["SubjectID", "Disease_Cohort"]]
else:
    cohort_df["Disease_Cohort"] = np.nan


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — MERGE EVENT TABLES (Master + Hamam) — LONG FORMAT
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 5 — Merge into one long event-level table")

# Build source list: always Master + Hamam, plus Charge if it loaded
event_sources = [
    master[["SubjectID", "Source", "EventDateTime", "Medicine_Raw", "Dosage_Raw"]],
    hamam[["SubjectID",  "Source", "EventDateTime", "Medicine_Raw", "Dosage_Raw"]],
]
if charge_rows:
    event_sources.append(
        charge_rows[0][["SubjectID", "Source", "EventDateTime", "Medicine_Raw", "Dosage_Raw"]]
    )

events = pd.concat(event_sources, ignore_index=True)

n_master_rows = int((events["Source"] == "Master").sum())
n_hamam_rows  = int((events["Source"] == "Hamam").sum())
n_charge_rows = int((events["Source"] == "Charge").sum()) if charge_rows else 0

print(f"\n  Combined event rows:")
print(f"    Master : {n_master_rows:,}")
print(f"    Hamam  : {n_hamam_rows:,}")
print(f"    Charge : {n_charge_rows:,}  (steroid rows only, filtered from {n_total_charge if charge_rows else 0:,} total)")
print(f"    Total  : {len(events):,}")
print(f"  Unique patients with >=1 event row   : {events['SubjectID'].nunique()}")

# Hamam is highest authority — if a patient appears in both Hamam and
# another source for the same day, Hamam's record is the one to trust.
# We keep all rows here and let the per-patient rollup aggregate them;
# the timing classification handles overlapping sources gracefully since
# it only cares about the date relative to enrollment, not the source.

# Attach enrollment date (Sample1Date) from TREPAR to every event row
events = events.merge(trepar_anchor, on="SubjectID", how="left")

n_no_anchor = events["Sample1Date"].isna().sum() if "Sample1Date" in events.columns else len(events)
if n_no_anchor > 0:
    print(f"\n  ⚠️  {n_no_anchor} event rows have NO enrollment date "
          f"(patient not found in TREPAR, or TREPAR date column missing). "
          f"These rows will have NaN Days_From_Enrollment and NaN Timing_Group "
          f"contribution.")

events["Days_From_Enrollment"] = (
    events["EventDateTime"] - events["Sample1Date"]
).dt.days

# Drug classification
events["Drug_Class_Group"] = events["Medicine_Raw"].apply(classify_drug)

n_unclassified = (events["Drug_Class_Group"] == "Unclassified").sum()
if n_unclassified > 0:
    unclassified_names = (
        events.loc[events["Drug_Class_Group"] == "Unclassified", "Medicine_Raw"]
        .dropna().unique().tolist()
    )
    print(f"\n  ⚠️  {n_unclassified} events have an UNCLASSIFIED drug name. "
          f"Unique unclassified raw names (add these to DRUG_CLASS_MAP if "
          f"they are steroids):")
    for name in unclassified_names[:30]:
        print(f"      - {name}")
    if len(unclassified_names) > 30:
        print(f"      ... and {len(unclassified_names) - 30} more")

# Attach disease cohort
events = events.merge(cohort_df, on="SubjectID", how="left")

events_out_path = os.path.join(OUTPUT_DIR, "steroid_events_merged_long.csv")
events_sorted = events.sort_values(["SubjectID", "EventDateTime"])
events_sorted.to_csv(events_out_path, index=False)
print(f"\n  Saved long event-level table: {events_out_path}")
print(f"  Columns: {events_sorted.columns.tolist()}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — PER-PATIENT ROLLUP
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 6 — Build per-patient rollup")

def longest_consecutive_days(dates):
    """
    Given an iterable of (possibly repeated) datetime-like values, return the
    length (in days) of the longest run of CONSECUTIVE CALENDAR DAYS that
    have at least one dose event. A gap of >=1 day breaks the streak.
    Returns np.nan if there are no valid dates.
    """
    days = sorted(set(pd.to_datetime(pd.Series(dates), errors="coerce").dropna().dt.date))
    if not days:
        return np.nan
    longest = 1
    current = 1
    for i in range(1, len(days)):
        gap = (days[i] - days[i - 1]).days
        if gap == 1:
            current += 1
            longest = max(longest, current)
        elif gap == 0:
            # same day, shouldn't happen after set(), but guard anyway
            continue
        else:
            current = 1
    return longest


def classify_timing(days_from_enrollment_series):
    """
    days_from_enrollment_series: Series of Days_From_Enrollment values for
    ONE patient's steroid events (NaNs already dropped by caller).
    Returns one of: 'Before_Only', 'Both_Pre_And_Post', 'After_Only', or
    NaN if there is no usable (non-null) timing info at all for this patient
    despite having steroid events (caller decides what NaN means downstream).
    """
    if len(days_from_enrollment_series) == 0:
        return np.nan
    has_before = (days_from_enrollment_series < 0).any()
    has_after  = (days_from_enrollment_series >= 0).any()
    if has_before and has_after:
        return "Both_Pre_And_Post"
    elif has_before:
        return "Before_Only"
    elif has_after:
        return "After_Only"
    return np.nan


rollup_rows = []
all_patient_ids = sorted(events["SubjectID"].unique())

for pid in all_patient_ids:
    sub = events[events["SubjectID"] == pid].copy()

    meds_present = sub["Medicine_Raw"].dropna()
    has_any_drug_row = len(meds_present) > 0

    timing_input = sub["Days_From_Enrollment"].dropna()
    timing_group = classify_timing(timing_input) if has_any_drug_row else "No_Steroid"

    valid_dates = sub.loc[sub["Medicine_Raw"].notna(), "EventDateTime"].dropna()
    if len(valid_dates) > 0:
        span_days = (valid_dates.max() - valid_dates.min()).days
        longest_run = longest_consecutive_days(valid_dates)
    else:
        span_days = np.nan
        longest_run = np.nan

    classes_used = sorted(
        sub.loc[sub["Drug_Class_Group"].notna(), "Drug_Class_Group"].unique().tolist()
    )

    disease_cohort_vals = sub["Disease_Cohort"].dropna().unique()
    disease_cohort = disease_cohort_vals[0] if len(disease_cohort_vals) > 0 else np.nan

    rollup_rows.append({
        "SubjectID"                      : pid,
        "Has_Any_Steroid_Event"          : has_any_drug_row,
        "Timing_Group"                   : timing_group,
        "Duration_TotalSpanDays"         : span_days,
        "Duration_LongestConsecutiveDays": longest_run,
        "N_Steroid_Events"               : int(len(meds_present)),
        "Drug_Class_Groups_Used"         : "; ".join(classes_used) if classes_used else np.nan,
        "Disease_Cohort"                 : disease_cohort,
    })

rollup = pd.DataFrame(rollup_rows)

print(f"\n  Per-patient rollup built for {len(rollup)} patients.")
print(f"\n  Timing_Group distribution:")
print(rollup["Timing_Group"].value_counts(dropna=False).to_string())

rollup_out_path = os.path.join(OUTPUT_DIR, "steroid_patient_rollup.csv")
rollup.to_csv(rollup_out_path, index=False)
print(f"\n  Saved per-patient rollup: {rollup_out_path}")
print(f"  Columns: {rollup.columns.tolist()}")


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
divider("FINAL SUMMARY")

print(f"""
  Outputs written:
    1. {events_out_path}
       Long event-level table — one row per dose event, all three sources
       merged (Master Steroids File + Hamam HA Review + Charge Data steroid
       rows), with Drug_Class_Group, Days_From_Enrollment, and Disease_Cohort
       attached to every row.
       Source column identifies which file each event came from.

    2. {rollup_out_path}
       Per-patient rollup — Timing_Group, both duration metrics, the set of
       drug classes the patient received, and their disease cohort.

  REMINDERS:
    - Doses and drug names are RAW / unconverted by design.
    - Any drug name not in DRUG_CLASS_MAP is "Unclassified" — check the
      warning list above and edit DRUG_CLASS_MAP if any are real steroids.
    - Duration_LongestConsecutiveDays breaks on ANY gap >= 1 day; review
      patients with large Duration_TotalSpanDays but small
      Duration_LongestConsecutiveDays — these are patients with
      interrupted/restarted steroid courses, which may be clinically
      meaningful on their own.
    - Patients with no enrollment date in TREPAR will have
      Timing_Group = NaN even if they have steroid events — check the
      warning above for the count of affected rows.

  Report: {report_path}
""")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Report saved to: {report_path}")