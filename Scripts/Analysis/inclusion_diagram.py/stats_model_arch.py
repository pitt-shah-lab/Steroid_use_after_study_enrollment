
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_PATH, FIG_DIR

OUT_PATH = FIG_DIR / "stats_architecture.md"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset():

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    df = df[
        df["steroid_group"].isin(
            ["After_Only", "No_Steroid"]
        )
    ].copy()

    return df


# --------------------------------------------------
# COHORT FLAGS
# --------------------------------------------------

def create_cohort_flags(df):

    df["cohort_pneumonia"] = (
        pd.to_numeric(
            df["Pneumonia"],
            errors="coerce"
        ) == 1
    )

    df["cohort_ards"] = (
        df["GroupClass_SubjectBased"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("ARDS")
    )

    vaso = (
        df["VasopressorsOnSampleDay1"]
        .astype(str)
        .str.strip()
        .map(
            {
                "yes": 1,
                "no": 0,
                "1": 1,
                "0": 0,
                "1.0": 1,
                "0.0": 0,
            }
        )
    )

    df["VasopressorsOnSampleDay1"] = pd.to_numeric(
        vaso.combine_first(
            pd.to_numeric(
                df["VasopressorsOnSampleDay1"],
                errors="coerce"
            )
        ),
        errors="coerce"
    )

    sepsis = (
        df["SepsisType"]
        .astype(str)
        .str.strip()
    )

    df["cohort_sepsis_vaso"] = (
        (sepsis != "NoSepsis")
        & (df["VasopressorsOnSampleDay1"] == 1)
        & df["SepsisType"].notna()
    )

    return df


# --------------------------------------------------
# COUNTS
# --------------------------------------------------

def count(mask):
    return int(mask.sum())


def calculate_counts(df):

    counts = {}

    counts["N_AFTER"] = count(
        df["steroid_group"] == "After_Only"
    )

    counts["N_NONE"] = count(
        df["steroid_group"] == "No_Steroid"
    )

    counts["N_TOTAL"] = (
        counts["N_AFTER"]
        + counts["N_NONE"]
    )

    counts["N_PNEU"] = count(
        df["cohort_pneumonia"]
    )

    counts["N_ARDS"] = count(
        df["cohort_ards"]
    )

    counts["N_SEP"] = count(
        df["cohort_sepsis_vaso"]
    )

    counts["PNEU_A"] = count(
        df["cohort_pneumonia"]
        & (df["steroid_group"] == "After_Only")
    )

    counts["PNEU_N"] = count(
        df["cohort_pneumonia"]
        & (df["steroid_group"] == "No_Steroid")
    )

    counts["ARDS_A"] = count(
        df["cohort_ards"]
        & (df["steroid_group"] == "After_Only")
    )

    counts["ARDS_N"] = count(
        df["cohort_ards"]
        & (df["steroid_group"] == "No_Steroid")
    )

    counts["SEP_A"] = count(
        df["cohort_sepsis_vaso"]
        & (df["steroid_group"] == "After_Only")
    )

    counts["SEP_N"] = count(
        df["cohort_sepsis_vaso"]
        & (df["steroid_group"] == "No_Steroid")
    )

    return counts


# --------------------------------------------------
# BUILD MERMAID DOCUMENT
# --------------------------------------------------

def build_mermaid(counts):

    return f"""
# ALIR Study — Statistical Analysis Architecture

*After Study Enrollment vs No Steroid*

*Generated: {datetime.now():%Y-%m-%d %H:%M:%S}*

*Numbers read directly from: {DATA_PATH.name}*

```mermaid
flowchart TD

DATA["ANALYSIS DATASET
n = {counts['N_TOTAL']}
After = {counts['N_AFTER']}
No Steroid = {counts['N_NONE']}"]

PN["Pneumonia
n = {counts['N_PNEU']}
After={counts['PNEU_A']}
No Steroid={counts['PNEU_N']}"]

AR["ARDS
n = {counts['N_ARDS']}
After={counts['ARDS_A']}
No Steroid={counts['ARDS_N']}"]

SV["Sepsis + Vasopressor
n = {counts['N_SEP']}
After={counts['SEP_A']}
No Steroid={counts['SEP_N']}"]

DATA --> PN
DATA --> AR
DATA --> SV
````

"""

# --------------------------------------------------

# MAIN

# --------------------------------------------------

def main():

    print(f"Reading: {DATA_PATH}")

    df = load_dataset()

    df = create_cohort_flags(df)

    counts = calculate_counts(df)

    print(
        f"Total={counts['N_TOTAL']} "
        f"After={counts['N_AFTER']} "
        f"NoSteroid={counts['N_NONE']}"
    )

content = build_mermaid(counts)

with open(
    OUT_PATH,
    "w",
    encoding="utf-8"
) as f:
    f.write(content)

print(f"Saved: {OUT_PATH}")


if **name** == "**main**":
main()


