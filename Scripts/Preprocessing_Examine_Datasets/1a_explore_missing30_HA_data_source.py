"""
1a_explore_missing30_HA_data_source.py

PURPOSE
-------
Explore and validate the Hamam (HA) steroid source before integrating
it into the main steroid classification pipeline.

QUESTIONS
---------
1. How many patients are represented?
2. How many steroid administration records exist?
3. Which patients have dated steroid evidence?
4. How close are steroid administrations to Sample1Date?
5. Does date-based evidence agree with Steroids_YN?
"""

import pandas as pd
import os

# ============================================================
# FILE PATHS
# ============================================================

HA_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/"
    "OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
)

OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/"
    "OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/"
    "Outputs/analysis_outputs/1a_explore_missing30_HA_data_source"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
# Read spreadsheet and clean column names.

print("\n" + "=" * 70)
print("LOAD HA FILE")
print("=" * 70)

df = pd.read_excel(HA_PATH)

# Remove accidental spaces from Excel headers
df.columns = df.columns.str.strip()

print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")

print("\nColumn Names:")
for col in df.columns:
    print(f"  {col}")

# ============================================================
# INSPECT RAW STRUCTURE
# ============================================================
# Verify whether patient information only appears on the first row.

print("\nFIRST 50 RAW ROWS")

print(
    df[
        [
            "SubjectID",
            "Sample1Date",
            "Steroids_YN",
            "Steroids_by_name",
            "date and time",
            "Dose"
        ]
    ]
    .head(50)
    .to_string()
)

# ============================================================
# FORWARD FILL PATIENT INFORMATION
# ============================================================
# The spreadsheet is hierarchical:
#
# Patient 749
#     steroid event
#     steroid event
#
# Patient 2104
#     steroid event
#     steroid event
#
# Therefore SubjectID, Sample1Date, and Steroids_YN
# only appear once and must be propagated down.

df["SubjectID"] = df["SubjectID"].ffill()
df["Sample1Date"] = df["Sample1Date"].ffill()
df["Steroids_YN"] = df["Steroids_YN"].ffill()

print("\nFIRST 50 ROWS AFTER FORWARD FILL")

print(
    df[
        [
            "SubjectID",
            "Sample1Date",
            "Steroids_YN",
            "Steroids_by_name",
            "date and time",
            "Dose"
        ]
    ]
    .head(50)
    .to_string()
)

# ============================================================
# CLEAN DATA TYPES
# ============================================================

df["SubjectID"] = pd.to_numeric(
    df["SubjectID"],
    errors="coerce"
)

df["Sample1Date"] = pd.to_datetime(
    df["Sample1Date"],
    errors="coerce"
)

# Remove timezone abbreviations before parsing dates

df["date and time"] = (
    df["date and time"]
    .astype(str)
    .str.strip()
    .str.replace(
        r"\s+(EDT|EST|CDT|CST|MDT|MST|PDT|PST|UTC)$",
        "",
        regex=True
    )
)

df["date and time"] = pd.to_datetime(
    df["date and time"],
    errors="coerce"
)

print("\nDATE PARSING SUMMARY")
print(df["date and time"].describe())

# ============================================================
# CALCULATE TIMING RELATIVE TO SAMPLE1DATE
# ============================================================
# Negative values:
#     steroid before enrollment
#
# Zero:
#     same day
#
# Positive values:
#     steroid after enrollment

df["days_from_s1"] = (
    df["date and time"]
    - df["Sample1Date"]
).dt.days

print("\nDAYS FROM SAMPLE1DATE")
print(df["days_from_s1"].describe())

# ============================================================
# PATIENT-LEVEL THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("PATIENT-LEVEL THRESHOLD ANALYSIS")
print("=" * 70)

# Total unique patients

unique_patients = sorted(df["SubjectID"].dropna().unique())

print(f"\nTotal unique patients: {len(unique_patients)}")

# Any steroid exposure

any_steroid_patients = sorted(
    df.loc[
        df["date and time"].notna(),
        "SubjectID"
    ].unique()
)

print(f"\nPatients with ANY steroid date: {len(any_steroid_patients)}")

# Steroid within 7 days BEFORE Sample1Date

pre7_patients = sorted(
    df.loc[
        (df["days_from_s1"] >= -7)
        &
        (df["days_from_s1"] < 0),
        "SubjectID"
    ].unique()
)

print(f"\nPatients with steroid use 1-7 days BEFORE Sample1Date: {len(pre7_patients)}")
print(pre7_patients)

# Steroid on Sample1Date or within 7 days AFTER

post7_patients = sorted(
    df.loc[
        (df["days_from_s1"] >= 0)
        &
        (df["days_from_s1"] <= 7),
        "SubjectID"
    ].unique()
)

print(f"\nPatients with steroid use 0-7 days AFTER Sample1Date: {len(post7_patients)}")
print(post7_patients)

# Patients with BOTH

both_patients = sorted(
    set(pre7_patients).intersection(post7_patients)
)

print(f"\nPatients with BOTH pre-7 and post-7 steroid use: {len(both_patients)}")
print(both_patients)

# Patients with steroid use outside ±7 days only

outside_window_patients = sorted(
    set(any_steroid_patients)
    - set(pre7_patients)
    - set(post7_patients)
)

print(f"\nPatients with steroid use OUTSIDE the ±7 day window only: {len(outside_window_patients)}")
print(outside_window_patients)

# ============================================================
# YES/NO VS DATE-BASED EXPOSURE
# ============================================================

print("\n" + "=" * 70)
print("YES/NO VS DATE-BASED EXPOSURE")
print("=" * 70)

# Patient-level Yes/No

patient_yesno = (
    df.groupby("SubjectID")["Steroids_YN"]
      .first()
      .astype(str)
      .str.upper()
      .str.strip()
)

# Patient-level date evidence

patient_has_date = (
    df.groupby("SubjectID")["date and time"]
      .apply(lambda x: x.notna().any())
)

comparison = pd.DataFrame({
    "Steroids_YN": patient_yesno,
    "Has_Date": patient_has_date
}).reset_index()

# Expected value based on dates

comparison["Expected_YN"] = comparison["Has_Date"].map(
    {True: "YES", False: "NO"}
)

comparison["Match"] = (
    comparison["Steroids_YN"]
    ==
    comparison["Expected_YN"]
)

print("\nALL PATIENTS")

print(
    comparison
    .sort_values("SubjectID")
    .to_string(index=False)
)

print("\nMATCH SUMMARY")

print(
    comparison["Match"]
    .value_counts()
)

# Mismatches only

mismatches = comparison[
    ~comparison["Match"]
]

print("\nMISMATCHES")

if len(mismatches) == 0:
    print("No mismatches found.")
else:
    print(
        mismatches
        .sort_values("SubjectID")
        .to_string(index=False)
    )

# Helpful summaries

print("\nPATIENTS MARKED YES")

print(
    sorted(
        comparison.loc[
            comparison["Steroids_YN"] == "YES",
            "SubjectID"
        ].tolist()
    )
)

print("\nPATIENTS MARKED NO")

print(
    sorted(
        comparison.loc[
            comparison["Steroids_YN"] == "NO",
            "SubjectID"
        ].tolist()
    )
)

print("\nPATIENTS WITH DATED STEROID EVIDENCE")

print(
    sorted(
        comparison.loc[
            comparison["Has_Date"],
            "SubjectID"
        ].tolist()
    )
)

print("\nPATIENTS WITHOUT DATED STEROID EVIDENCE")

print(
    sorted(
        comparison.loc[
            ~comparison["Has_Date"],
            "SubjectID"
        ].tolist()
    )
)

# ============================================================
# FINAL PATIENT-LEVEL STEROID SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL PATIENT-LEVEL STEROID SUMMARY")
print("=" * 70)

# ------------------------------------------------------------
# Positive steroid exposure
# Definition:
# At least one dated steroid administration record
# ------------------------------------------------------------

positive_patients = sorted(
    df.loc[
        df["date and time"].notna(),
        "SubjectID"
    ].unique()
)

print("\nPOSITIVE STEROID EXPOSURE")
print(f"N = {len(positive_patients)}")
print(positive_patients)

# ------------------------------------------------------------
# Negative steroid exposure
# Definition:
# No dated steroid administration records
# ------------------------------------------------------------

all_patients = sorted(
    df["SubjectID"]
    .dropna()
    .unique()
)

negative_patients = sorted(
    set(all_patients) - set(positive_patients)
)

print("\nNEGATIVE STEROID EXPOSURE")
print(f"N = {len(negative_patients)}")
print(negative_patients)

# ------------------------------------------------------------
# Within 7 days BEFORE Sample1Date
# ------------------------------------------------------------

pre7_patients = sorted(
    df.loc[
        (df["days_from_s1"] >= -7)
        &
        (df["days_from_s1"] < 0),
        "SubjectID"
    ]
    .unique()
)

print("\nSTEROID USE WITHIN 7 DAYS BEFORE SAMPLE1DATE")
print(f"N = {len(pre7_patients)}")
print(pre7_patients)

# ------------------------------------------------------------
# Within 7 days AFTER Sample1Date
# ------------------------------------------------------------

post7_patients = sorted(
    df.loc[
        (df["days_from_s1"] >= 0)
        &
        (df["days_from_s1"] <= 7),
        "SubjectID"
    ]
    .unique()
)

print("\nSTEROID USE WITHIN 7 DAYS AFTER SAMPLE1DATE")
print(f"N = {len(post7_patients)}")
print(post7_patients)

# ------------------------------------------------------------
# BOTH pre and post
# ------------------------------------------------------------

both_patients = sorted(
    set(pre7_patients).intersection(post7_patients)
)

print("\nSTEROID USE BOTH BEFORE AND AFTER SAMPLE1DATE")
print(f"N = {len(both_patients)}")
print(both_patients)

# ------------------------------------------------------------
# Outside ±7 day window only
# ------------------------------------------------------------

outside_window_patients = sorted(
    set(positive_patients)
    - set(pre7_patients)
    - set(post7_patients)
)

print("\nPOSITIVE STEROID EXPOSURE OUTSIDE ±7 DAY WINDOW ONLY")
print(f"N = {len(outside_window_patients)}")
print(outside_window_patients)

# ------------------------------------------------------------
# Save summary table
# ------------------------------------------------------------

summary_df = pd.DataFrame({
    "Group": [
        "Positive Exposure",
        "Negative Exposure",
        "Pre7",
        "Post7",
        "Both",
        "OutsideWindow"
    ],
    "Count": [
        len(positive_patients),
        len(negative_patients),
        len(pre7_patients),
        len(post7_patients),
        len(both_patients),
        len(outside_window_patients)
    ]
})

summary_path = os.path.join(
    OUTPUT_DIR,
    "ha_final_patient_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

print("\nSaved:")
print(summary_path)