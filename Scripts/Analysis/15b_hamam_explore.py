"""
diagnose_hamam_subjectid.py
─────────────────────────────────────────────────────────────────────────────
Quick diagnostic: shows WHY 185/215 rows in the Hamam file are being dropped
for "unparseable SubjectID". Run this locally — it does not modify anything
and does not print any real patient data, only counts and raw SubjectID
cell values (which are IDs, not PHI, but printed sparingly anyway).

USAGE:
    python diagnose_hamam_subjectid.py
─────────────────────────────────────────────────────────────────────────────
"""
import pandas as pd

HAMAM_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_Use_After_Study_Start/Data/"
    "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
)

df = pd.read_excel(HAMAM_PATH)
print(f"Total rows loaded: {len(df)}")
print(f"Columns: {df.columns.tolist()}\n")

col = "SubjectID"
print(f"dtype of '{col}': {df[col].dtype}\n")

numeric = pd.to_numeric(df[col], errors="coerce")
bad_mask = numeric.isna()
n_bad = bad_mask.sum()

print(f"Rows where SubjectID fails numeric conversion: {n_bad}\n")

print("Breakdown of the BAD rows' raw SubjectID values (value -> count):")
print(df.loc[bad_mask, col].value_counts(dropna=False).head(30).to_string())

print("\nFirst 10 bad rows in full (all columns), to see if they're blank/note/footer rows:")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(df.loc[bad_mask].head(10))

print("\nLast 5 rows of the ENTIRE file (often where footer/notes live):")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(df.tail(5))

print(f"\nGood (numeric) SubjectID rows: {len(df) - n_bad}")
print(f"Unique GOOD SubjectIDs: {numeric.dropna().nunique()}")