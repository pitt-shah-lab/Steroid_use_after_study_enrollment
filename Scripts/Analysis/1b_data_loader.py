"""
data_loader.py
═══════════════════════════════════════════════════════════════════════════════
This script is intended to load the analysis-ready dataset and build
exposure/cohorts. 

Every SUBSEQUENT script OR stats_utils module should get the necessary dataframe from here. Meaning you must run this FIRST.
DO NOT re-derive steroid_group filtering, cohort
flags, or exposure flags independently. 

That duplication is dangerous and error-prone, and has already caused a few bugs in the original pipeline.

WHAT THIS SCRIPT ACTUALLY DOES
─────────────────────────────────────────────────────────────────────────────
  1. It will load analysis_ready_dataset.csv
  2. It will apply any manual overrides (with full audit trail)
  - For this specific analysis, our study team has confirmed a few misclassified patients in the original steroid_group assignment. 
  These are listed in MANUAL_OVERRIDES below;
   - So, if you change this script or are writing another analysis script, add new confirmed overrides here, nowhere else.
   - Adding them elsewhere WILL cause problems. 
  3. Build the analysis cohort. Here, we wanted to look at: (Pneumonia / ARDS / Sepsis+Vasopressor)
  4. Builds EITHER exposure flag on request. It does NOT do both at once. You can change bassed on
  your analysis exporsure groups. 
  - the intention here, even if slower and more computationally intensive
  is to prevent mistakes. 
    Basically, we want it so that a script
     will always use the appropriate exposure. 
     - here, we use Any_Before-derived analyis OR Any_After-derived analysis without explicitly asking for both:
       - "any_before" : Before_Only + Both_Pre_And_Post  vs  No_Steroid
       - "any_after"  : After_Only  + Both_Pre_And_Post  vs  No_Steroid
     - Both EXCLUDE Both_Pre_And_Post

  5. Returns ONE dataframe with NO row duplication. 
   - since we are looking for the exposure it must always a single binary column (0/1), never achieved via duplicating rows under
     two labels
     - This avoids the df_full double-counting risk entirely.

ON THE MATTER OF NO ROW DUPLICATION 
─────────────────────────────────────────────────────────────────────────────
notes on my previous methodology thoughts (skip ahead if this is not of interest): 
- my original pipeline built a dataframe by concatenating it with a duplicated,
relabeled subset that had the specif 5 steroid timing groups. 
- I did this with the thought that it would appear on one KM plot or violin plot. That is fine for a SINGLE descriptive multi-group
plot
- this was poorly planned because I had to continously produce new dataset to derive calculations from
- since, for my analysis, I need two exposure groups, 
- they are steroid timing vs no steroids
    - specifically, i am seperately looking at 
           - any_after versus no steroid
            - any_before versus no steroid 
            - you can encode exposure is a single 0/1 column
            - Later, when it's needed for preprocessing figures and reports, we can generate local smaller tables but this script is intended to support 
            - data analysis and stats_utils modules.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from data_loader import load_analysis_data

    df_before = load_analysis_data(exposure_definition="any_before")
    df_after  = load_analysis_data(exposure_definition="any_after")

    # df_before / df_after each have:
    #   - SubjectID, steroid_group (original, untouched except for overrides)
    #   - cohort_pneumonia, cohort_ards, cohort_sepsis_vaso (0/1)
    #   - exposure (0/1) — meaning depends on exposure_definition
    #   - all original columns from analysis_ready_dataset.csv, passed through

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════════════════
# these are hardcoded configs, you could use config files or command lien arguments
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_DATA_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "analysis_ready_dataset.csv"
)

DEFAULT_TABLE_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "publication_tables"
)


# ═══════════════════════════════════════════════════════════════════════════════
# MANUAL OVERRIDES — confirmed by study team, with full audit trail.
# Add new confirmed overrides HERE ONLY
# DO NOT DO THIS ELSEWHERE — it will cause problems. 
# Every override MUST include a reason.
# ═══════════════════════════════════════════════════════════════════════════════

MANUAL_OVERRIDES = [
    {
        "SubjectID": 5382,
        "new_steroid_group": "No_Steroid",
        "reason": (
            "Manual chart review by study team determined the automated "
            "5-source classification (charge data, presample GC, manual "
            "records, ALIR, HA review) had misclassified this patient. "
            "Confirmed correct classification is No_Steroid."
        ),
        "reviewed_by": "Study team (manual chart review)",
    },
    # Add additional confirmed overrides here
    # the data type should be  one dict per patient. 
    # do not engage in poor practice! 
    # Every  override MUST include a reason — do not add bare SubjectID/value
    # pairs without one.
]


# ═══════════════════════════════════════════════════════════════════════════════
# EXPOSURE DEFINITIONS 
# ═══════════════════════════════════════════════════════════════════════════════

EXPOSURE_DEFINITIONS = {
    "any_before": {
        "exposed_groups"  : ["Before_Only", "Both_Pre_And_Post"],
        "comparator_group" : "No_Steroid",
        "label"            : "Any Steroid Received Before Study Enrollment Date",
        "excluded_groups"  : ["After_Only"],
        "exclusion_reason" : (
            "After_Only patients are excluded from the Any_Before "
            "comparison because their steroid exposure occurred AFTER "
            "enrollment."
        ),
    },
    "any_after": {
        "exposed_groups"  : ["After_Only", "Both_Pre_And_Post"],
        "comparator_group" : "No_Steroid",
        "label"            : "Any Steroid After Study Enrollment Date",
        "excluded_groups"  : ["Before_Only"],
        "exclusion_reason" : (
            "Before_Only patients are excluded from the Any_After "
            "comparison because their steroid exposure occurred BEFORE "
            "enrollment only."
        ),
    },
}


def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def apply_manual_overrides(df, overrides=MANUAL_OVERRIDES, table_dir=None, verbose=True):
    """
    Apply confirmed manual overrides to df['steroid_group'], with full
    console + CSV audit trail. This should not silently skips a not-found SubjectID but will 
    issue a printed warning instead bc if there's any sort of typo, we don't want issues with the ID failing.
    """
    applied_rows = []
    for ov in overrides:
        sid = ov["SubjectID"]
        mask = df["SubjectID"] == sid
        if not mask.any():
            if verbose:
                print(f"Manual override for SubjectID {sid} specified "
                      f"but this patient was NOT FOUND in the loaded "
                      f"dataset override NOT applied.")
            continue
        old_value = df.loc[mask, "steroid_group"].values[0]
        new_value = ov["new_steroid_group"]
        df.loc[mask, "steroid_group"] = new_value
        if verbose:
            print(f"  OVERRIDE: SubjectID {sid}  {old_value} → {new_value}")
            print(f"    Reason      : {ov['reason']}")
            print(f"    Reviewed by : {ov['reviewed_by']}")
        applied_rows.append({
            "SubjectID"        : sid,
            "old_steroid_group": old_value,
            "new_steroid_group": new_value,
            "reason"           : ov["reason"],
            "reviewed_by"      : ov["reviewed_by"],
            "applied_at"       : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    if applied_rows and table_dir is not None:
        os.makedirs(table_dir, exist_ok=True)
        out_path = os.path.join(table_dir, "manual_steroid_group_overrides.csv")
        pd.DataFrame(applied_rows).to_csv(out_path, index=False)
        if verbose:
            print(f"  Saved override audit trail: {out_path}")

    return df


def build_cohort_flags(df, verbose=True):
    """
    Build cohort_pneumonia, cohort_ards, cohort_sepsis_vaso as 0/1/NaN
    columns. NaN is preserved (not coerced to 0) when the underlying source
    column is missing, so "unknown ARDS status" is never silently treated
    as "confirmed no ARDS". this was a real risk flagged in the original
    pipeline review (cohort_ards / cohort_pneumonia did not preserve NaN
    the way cohort_sepsis_vaso did).
    """
    df = df.copy()

    if "Pneumonia" in df.columns:
        pneu_numeric = pd.to_numeric(df["Pneumonia"], errors="coerce")
        df["cohort_pneumonia"] = np.where(
            pneu_numeric.isna(), np.nan, (pneu_numeric == 1).astype(float)
        )
    else:
        df["cohort_pneumonia"] = np.nan
        if verbose:
            print("  'Pneumonia' column not found — cohort_pneumonia all NaN.")

    if "GroupClass_SubjectBased" in df.columns:
        ards_str = df["GroupClass_SubjectBased"].astype(str).str.strip().str.upper()
        df["cohort_ards"] = np.where(
            df["GroupClass_SubjectBased"].isna(), np.nan,
            (ards_str == "ARDS").astype(float)
        )
    else:
        df["cohort_ards"] = np.nan
        if verbose:
            print("  'GroupClass_SubjectBased' column not found — cohort_ards all NaN.")

    if "SepsisType" in df.columns and "VasopressorsOnSampleDay1" in df.columns:
        vaso_numeric = pd.to_numeric(df["VasopressorsOnSampleDay1"], errors="coerce")
        sepsis_str = df["SepsisType"].astype(str).str.strip()
        df["cohort_sepsis_vaso"] = np.where(
            df["SepsisType"].isna(), np.nan,
            np.where(sepsis_str == "NoSepsis", 0,
                     np.where(vaso_numeric == 1, 1, 0))
        )
    else:
        df["cohort_sepsis_vaso"] = np.nan
        if verbose:
            print(" 'SepsisType' or 'VasopressorsOnSampleDay1' column "
                  "not found  cohort_sepsis_vaso all NaN.")

    if verbose:
        n_pneu = (df["cohort_pneumonia"] == 1).sum()
        n_ards = (df["cohort_ards"] == 1).sum()
        n_seps = (df["cohort_sepsis_vaso"] == 1).sum()
        n_pneu_nan = df["cohort_pneumonia"].isna().sum()
        n_ards_nan = df["cohort_ards"].isna().sum()
        n_seps_nan = df["cohort_sepsis_vaso"].isna().sum()
        print(f"  Cohort flags built:")
        print(f"    Pneumonia          : {n_pneu:>4} confirmed, {n_pneu_nan:>4} unknown/missing")
        print(f"    ARDS               : {n_ards:>4} confirmed, {n_ards_nan:>4} unknown/missing")
        print(f"    Sepsis+Vasopressor : {n_seps:>4} confirmed, {n_seps_nan:>4} unknown/missing")

    return df


def build_exposure_flag(df, exposure_definition, verbose=True):
    """
    Build a single binary 'exposure' column (0/1, NaN for neither group),
    based on EXPOSURE_DEFINITIONS. Does NOT duplicate rows. Patients not in
    either the exposed or comparator groups (e.g. After_Only patients when
    exposure_definition='any_before') get exposure = NaN and should be
    dropped before any statistical test
    but, this function does NOT drop them
     the reason it does not drop them yet is so the data person can always see exactly who was excluded and why.
     this is important to remember, or you will get the wrong answer in your analysis.
    """
    if exposure_definition not in EXPOSURE_DEFINITIONS:
        raise ValueError(
            f"exposure_definition must be one of "
            f"{list(EXPOSURE_DEFINITIONS.keys())}, got: {exposure_definition!r}"
        )

    spec = EXPOSURE_DEFINITIONS[exposure_definition]
    df = df.copy()

    is_exposed    = df["steroid_group"].isin(spec["exposed_groups"])
    is_comparator = df["steroid_group"] == spec["comparator_group"]

    df["exposure"] = np.where(is_exposed, 1, np.where(is_comparator, 0, np.nan))

    if verbose:
        n_exposed    = int(is_exposed.sum())
        n_comparator = int(is_comparator.sum())
        n_excluded   = len(df) - n_exposed - n_comparator
        print(f"\n  Exposure definition : {exposure_definition} "
              f"({spec['label']})")
        print(f"    Exposed group(s)    : {spec['exposed_groups']} (N={n_exposed})")
        print(f"    Comparator group    : {spec['comparator_group']} (N={n_comparator})")
        print(f"    Excluded group(s)   : {spec['excluded_groups']} (N={n_excluded})")
        print(f"    Exclusion reason    : {spec['exclusion_reason']}")
        print(f"    NOTE: excluded patients are kept in the returned "
              f"dataframe with exposure=NaN. Drop them explicitly "
              f"(df.dropna(subset=['exposure'])) before running any "
              f"statistical test — do not filter on steroid_group "
              f"directly in downstream code, to keep this single "
              f"function as the only place that logic lives.")

    return df


def load_analysis_data(
    exposure_definition,
    data_path=None,
    table_dir=None,
    apply_overrides=True,
    verbose=True,
):
    """
    Main entry point. Loads the analysis-ready dataset, applies manual
    overrides, builds cohort flags, and builds the requested exposure
    flag. Returns ONE dataframe, no row duplication, with:

        SubjectID, steroid_group, exposure (0/1/NaN),
        cohort_pneumonia, cohort_ards, cohort_sepsis_vaso (0/1/NaN),
        + every other original column from analysis_ready_dataset.csv

    Parameters
    ----------
    exposure_definition : str
        Either "any_before" or "any_after" — see EXPOSURE_DEFINITIONS.
    data_path : str, optional
        Path to analysis_ready_dataset.csv. Defaults to DEFAULT_DATA_PATH.
    table_dir : str, optional
        Where to save the manual-overrides audit CSV. Defaults to
        DEFAULT_TABLE_DIR.
    apply_overrides : bool
        Set False to skip manual overrides (e.g. for testing).
    verbose : bool
        Print progress and summary statistics.
    """
    data_path = data_path or DEFAULT_DATA_PATH
    table_dir = table_dir or DEFAULT_TABLE_DIR

    if verbose:
        divider(f"Loading analysis data — exposure_definition={exposure_definition!r}")
        print(f"\n  Reading: {data_path}")

    df = pd.read_csv(data_path, low_memory=False)
    df["SubjectID"] = pd.to_numeric(df["SubjectID"], errors="coerce")
    df = df.dropna(subset=["SubjectID"]).copy()
    df["SubjectID"] = df["SubjectID"].astype(int)

    if verbose:
        print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} cols")

    if "steroid_group" not in df.columns:
        raise KeyError(
            f"'steroid_group' column not found in {data_path}. "
            f"Actual columns (first 20): {df.columns.tolist()[:20]}"
        )

    if apply_overrides:
        df = apply_manual_overrides(df, MANUAL_OVERRIDES, table_dir=table_dir, verbose=verbose)

    df = build_cohort_flags(df, verbose=verbose)
    df = build_exposure_flag(df, exposure_definition, verbose=verbose)

    return df


if __name__ == "__main__":
    # Quick self-check when run directly (not imported). Requires a real
    # data file at DEFAULT_DATA_PATH to do anything beyond confirm imports.
    print("data_loader.py finished running successfully :D")
    print(f"Valid exposure_definition values: {list(EXPOSURE_DEFINITIONS.keys())}")