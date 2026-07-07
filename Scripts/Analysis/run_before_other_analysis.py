"""
run_before_other_analysis.py
═══════════════════════════════════════════════════════════════════════════════
THE SCRIPT YOU ACTUALLY RUN to produce the complete "Any Steroid After
Study Enrollment Date" analysis.

WRITE-AS-YOU-GO DESIGN
─────────────────────────────────────────────────────────────────────────────
Every result is written to disk immediately after it is computed:
  - Chi-square results    → etable6_chi_square.csv          (appended per cohort)
  - Continuous results    → etable5_continuous_outcomes.csv (appended per cohort)
  - Logistic results      → etable3_logistic_results.csv    (appended per cohort)
  - Cox results           → etable4_cox_results.csv         (appended per cohort)
  - Characteristics rows  → etable2_characteristics.csv     (appended per cohort)
  - Boxplots              → figures/box_*.png                (saved per outcome)
  - KM curves             → figures/km_*.png                 (saved per cohort)
  - Forest plots          → figures/forest_*.png             (saved at end)
  - Word tables           → tables/etable*.docx              (built from CSVs at end)

If the script crashes mid-run, all results computed so far are already on
disk. Re-run after fixing the issue — the CSVs will be overwritten cleanly
(not appended to stale data) because they are cleared at the start of Step 2.

USAGE
─────────────────────────────────────────────────────────────────────────────
    python run_before_other_analysis.py
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import load_analysis_data
from stats_utils.chi_square import run_chi_square_multi
from stats_utils.ttest_mwu import run_continuous_comparison_multi
from stats_utils.regression import run_logistic_regression_multi
from stats_utils.cox_ph import run_cox_regression
from stats_utils.km_curves import run_km_comparison
from stats_utils.boxplots_iqr import plot_group_comparison
from stats_utils.table1_builder import build_table1_rows
from stats_utils.forest_plot import plot_forest
from stats_utils.publication_tables import (
    build_regression_table,
    build_characteristics_table,
    build_chi_square_table,
    build_continuous_table,
    logistic_result_to_row,
    cox_result_to_row,
)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

EXPOSURE_DEFINITION  = "any_before"
EXPOSED_LABEL        = "Any Steroid Before Study Enrollment Date"
COMPARATOR_LABEL     = "No Steroid"

OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "any_before_analysis"
)
FIG_DIR   = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
os.makedirs(FIG_DIR,   exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

COHORTS = {
    "Pneumonia"          : "cohort_pneumonia",
    "ARDS"               : "cohort_ards",
    "Sepsis+Vasopressor" : "cohort_sepsis_vaso",
}

MORTALITY_OUTCOMES = {
    "ICU mortality"     : "icu_mortality_recomputed",
    "30 day mortality"  : "Mortality30DayClean",
    "60 day mortality"  : "Mortality60DayClean",
    "90 day mortality"  : "event_90d_recomputed",
    "180 day mortality" : "Mortality180Day",
}

CONTINUOUS_OUTCOMES = {
    "VFD (days)"           : "VFD",
    "ICU LOS (days)"       : "durationICUstay",
    "Vent duration (days)" : "durationMechVentilation",
}

TABLE1_CONTINUOUS = {
    "Age (years)"          : "Age",
    "BMI"                  : "BMI",
    "ICU LOS (days)"       : "durationICUstay",
    "Vent duration (days)" : "durationMechVentilation",
    "VFD (days)"           : "VFD",
}
TABLE1_BINARY = {
    "Female sex"         : "sex_female",
    "Diabetes"           : "HistDiabetes",
    "COPD"               : "HistCOPD",
    "Vasopressors day 1" : "VasopressorsOnSampleDay1",
    "ICU mortality"      : "icu_mortality_recomputed",
    "30 day mortality"   : "Mortality30DayClean",
    "90 day mortality"   : "event_90d_recomputed",
}

SURVIVAL_TIME_COL  = "survival_time_90d_recomputed"
SURVIVAL_EVENT_COL = "event_90d_recomputed"

ADJUSTED_COVARIATES = ["sex_female", "Age", "BMI", "HistDiabetes", "HistCOPD"]

# ── CSV output paths (cleared at start of Step 2, appended per cohort) ────────
CSV_CHI      = os.path.join(TABLE_DIR, "etable6_chi_square.csv")
CSV_CONT     = os.path.join(TABLE_DIR, "etable5_continuous_outcomes.csv")
CSV_LOGISTIC = os.path.join(TABLE_DIR, "etable3_logistic_results.csv")
CSV_COX      = os.path.join(TABLE_DIR, "etable4_cox_results.csv")
CSV_CHAR     = os.path.join(TABLE_DIR, "etable2_characteristics.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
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
report_path = os.path.join(OUTPUT_DIR, f"any_before_analysis_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script  : run_before_other_analysis.py")
print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Exposure: {EXPOSURE_DEFINITION} — {EXPOSED_LABEL}")

def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# CSV WRITE HELPERS
# Write each result to disk immediately — do not accumulate in memory.
# ═══════════════════════════════════════════════════════════════════════════════

def _append_csv(path, rows, fieldnames):
    """Append a list of dicts to a CSV. Creates file with header if new."""
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for row in rows:
            w.writerow(row)


def write_chi_results(cohort_name, chi_results):
    fields = ["Cohort", "Outcome", "test_used", "n_exposed", "n_comparator",
              "events_exposed", "events_comparator",
              "pct_exposed", "pct_comparator", "p_value", "min_expected_cell"]
    rows = []
    for outcome_label, r in chi_results.items():
        if r is None:
            rows.append({"Cohort": cohort_name, "Outcome": outcome_label,
                         "test_used": "SKIPPED"})
            continue
        rows.append({
            "Cohort"            : cohort_name,
            "Outcome"           : outcome_label,
            "test_used"         : r.test_used,
            "n_exposed"         : r.n_exposed,
            "n_comparator"      : r.n_comparator,
            "events_exposed"    : r.events_exposed,
            "events_comparator" : r.events_comparator,
            "pct_exposed"       : round(r.pct_exposed, 2),
            "pct_comparator"    : round(r.pct_comparator, 2),
            "p_value"           : round(r.p_value, 6),
            "min_expected_cell" : round(r.min_expected_cell, 2),
        })
    _append_csv(CSV_CHI, rows, fields)
    print(f"    Written {len(rows)} rows to {CSV_CHI}")


def write_continuous_results(cohort_name, cont_results):
    fields = ["Cohort", "Outcome", "test_used",
              "n_exposed", "n_comparator",
              "median_exposed", "q1_exposed", "q3_exposed",
              "median_comparator", "q1_comparator", "q3_comparator",
              "mean_exposed", "mean_comparator",
              "p_value",
              "exposed_normal", "comparator_normal",
              "exposed_shapiro_p", "comparator_shapiro_p"]
    rows = []
    for outcome_label, r in cont_results.items():
        if r is None:
            rows.append({"Cohort": cohort_name, "Outcome": outcome_label,
                         "test_used": "SKIPPED"})
            continue
        rows.append({
            "Cohort"              : cohort_name,
            "Outcome"             : outcome_label,
            "test_used"           : r.test_used,
            "n_exposed"           : r.n_exposed,
            "n_comparator"        : r.n_comparator,
            "median_exposed"      : round(r.median_exposed, 3),
            "q1_exposed"          : round(r.iqr_exposed[0], 3),
            "q3_exposed"          : round(r.iqr_exposed[1], 3),
            "median_comparator"   : round(r.median_comparator, 3),
            "q1_comparator"       : round(r.iqr_comparator[0], 3),
            "q3_comparator"       : round(r.iqr_comparator[1], 3),
            "mean_exposed"        : round(r.mean_exposed, 3),
            "mean_comparator"     : round(r.mean_comparator, 3),
            "p_value"             : round(r.p_value, 6),
            "exposed_normal"      : r.exposed_normal,
            "comparator_normal"   : r.comparator_normal,
            "exposed_shapiro_p"   : round(r.exposed_shapiro_p, 6) if r.exposed_shapiro_p else None,
            "comparator_shapiro_p": round(r.comparator_shapiro_p, 6) if r.comparator_shapiro_p else None,
        })
    _append_csv(CSV_CONT, rows, fields)
    print(f"    Written {len(rows)} rows to {CSV_CONT}")


def write_logistic_results(cohort_name, logistic_rows):
    fields = ["Cohort", "Outcome", "Model",
              "OR", "CI_lo", "CI_hi", "p_value",
              "N", "n_events", "epv", "epv_adequate"]
    rows = []
    for r in logistic_rows:
        rows.append({
            "Cohort"      : cohort_name,
            "Outcome"     : r.get("outcome", ""),
            "Model"       : r.get("model", ""),
            "OR"          : round(r.get("effect", float("nan")), 4),
            "CI_lo"       : round(r.get("ci_lo", float("nan")), 4),
            "CI_hi"       : round(r.get("ci_hi", float("nan")), 4),
            "p_value"     : round(r.get("p_value", float("nan")), 6),
            "N"           : r.get("n", ""),
            "n_events"    : r.get("n_events", ""),
            "epv"         : r.get("epv", ""),
            "epv_adequate": r.get("epv_adequate", ""),
        })
    _append_csv(CSV_LOGISTIC, rows, fields)
    print(f"    Written {len(rows)} rows to {CSV_LOGISTIC}")


def write_cox_results(cohort_name, cox_rows):
    fields = ["Cohort", "Outcome", "Model",
              "HR", "CI_lo", "CI_hi", "p_value",
              "N", "n_events", "epv", "epv_adequate",
              "ph_assumption_held", "ph_test_p"]
    rows = []
    for r in cox_rows:
        rows.append({
            "Cohort"            : cohort_name,
            "Outcome"           : r.get("outcome", ""),
            "Model"             : r.get("model", ""),
            "HR"                : round(r.get("effect", float("nan")), 4),
            "CI_lo"             : round(r.get("ci_lo", float("nan")), 4),
            "CI_hi"             : round(r.get("ci_hi", float("nan")), 4),
            "p_value"           : round(r.get("p_value", float("nan")), 6),
            "N"                 : r.get("n", ""),
            "n_events"          : r.get("n_events", ""),
            "epv"               : r.get("epv", ""),
            "epv_adequate"      : r.get("epv_adequate", ""),
            "ph_assumption_held": r.get("ph_assumption_held", ""),
            "ph_test_p"         : r.get("ph_test_p", ""),
        })
    _append_csv(CSV_COX, rows, fields)
    print(f"    Written {len(rows)} rows to {CSV_COX}")


def write_characteristics(cohort_name, char_rows):
    fields = ["Cohort", "Type", "Variable",
              "Exposed", "Comparator", "p_value"]
    rows = []
    for r in char_rows:
        if "category" in r:
            rows.append({"Cohort": cohort_name, "Type": "header",
                         "Variable": r["category"],
                         "Exposed": "", "Comparator": "", "p_value": ""})
        else:
            rows.append({
                "Cohort"    : cohort_name,
                "Type"      : "data",
                "Variable"  : r.get("variable", ""),
                "Exposed"   : r.get("exposed_value", ""),
                "Comparator": r.get("comparator_value", ""),
                "p_value"   : r.get("p_value", ""),
            })
    _append_csv(CSV_CHAR, rows, fields)
    print(f"    Written {len(rows)} rows to {CSV_CHAR}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 1 — Load data")

df = load_analysis_data(exposure_definition=EXPOSURE_DEFINITION,
                        table_dir=TABLE_DIR)
n_before_drop = len(df)
df = df.dropna(subset=["exposure"])
n_after_drop  = len(df)
print(f"\n  Dropped {n_before_drop - n_after_drop} excluded patients "
      f"(blank exposure). Remaining: {n_after_drop}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — PER-COHORT ANALYSIS  (write to disk after each cohort)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2 — Per-cohort statistical analysis (write-as-you-go)")

# Clear CSVs from any previous run so we start fresh
for path in [CSV_CHI, CSV_CONT, CSV_LOGISTIC, CSV_COX, CSV_CHAR]:
    if os.path.exists(path):
        os.remove(path)
        print(f"  Cleared: {path}")

# These accumulate only the minimal info needed for Word table + forest plot
# at the end — they are lightweight wrappers, not the full result objects.
logistic_rows_by_cohort = {}
cox_rows_by_cohort      = {}
chi_results_by_cohort   = {}
cont_results_by_cohort  = {}
char_rows_by_cohort     = {}

for cohort_name, cohort_col in COHORTS.items():
    divider(f"Cohort: {cohort_name}")

    if cohort_col not in df.columns:
        print(f"  WARNING: column {cohort_col!r} not found — skipping.")
        continue

    cdf       = df[df[cohort_col] == 1].copy()
    n_exposed = int((cdf["exposure"] == 1).sum())
    n_comp    = int((cdf["exposure"] == 0).sum())
    print(f"\n  N = {len(cdf)}  (exposed={n_exposed}, comparator={n_comp})")

    # ── Patient characteristics ────────────────────────────────────────────────
    print(f"\n  -- Patient characteristics --")
    char_rows = build_table1_rows(
        cdf,
        continuous_cols=TABLE1_CONTINUOUS,
        binary_cols=TABLE1_BINARY,
        label_prefix=cohort_name,
    )
    char_rows_by_cohort[cohort_name] = char_rows
    write_characteristics(cohort_name, char_rows)

    # ── Chi-square ────────────────────────────────────────────────────────────
    print(f"\n  -- Chi-square --")
    chi_results = run_chi_square_multi(
        cdf, outcome_cols=MORTALITY_OUTCOMES,
        label_prefix=f"{cohort_name}:",
    )
    chi_results_by_cohort[cohort_name] = chi_results
    write_chi_results(cohort_name, chi_results)

    # ── Continuous outcomes ───────────────────────────────────────────────────
    print(f"\n  -- Continuous outcomes --")
    cont_results = run_continuous_comparison_multi(
        cdf, outcome_cols=CONTINUOUS_OUTCOMES,
        label_prefix=f"{cohort_name}:",
    )
    cont_results_by_cohort[cohort_name] = cont_results
    write_continuous_results(cohort_name, cont_results)

    for display_label, col in CONTINUOUS_OUTCOMES.items():
        cont_result = cont_results.get(display_label)
        safe_name   = (display_label.lower()
                       .replace(" ", "_").replace("(", "").replace(")", ""))
        plot_group_comparison(
            cdf, outcome_col=col,
            exposed_label=EXPOSED_LABEL, comparator_label=COMPARATOR_LABEL,
            title=f"{cohort_name}: {display_label}",
            p_value=cont_result.p_value if cont_result else None,
            out_path=os.path.join(
                FIG_DIR,
                f"box_{cohort_name.lower().replace('+','_')}_{safe_name}.png"),
            style="box",
        )

    # ── Logistic regression ───────────────────────────────────────────────────
    print(f"\n  -- Logistic regression --")
    rows = []
    for display_label, col in MORTALITY_OUTCOMES.items():
        if col not in cdf.columns:
            continue
        unadj = run_logistic_regression_multi(
            cdf, outcome_cols={display_label: col},
            label_prefix=f"{cohort_name} unadj:",
        ).get(display_label)
        adj = run_logistic_regression_multi(
            cdf, outcome_cols={display_label: col},
            covariate_cols=ADJUSTED_COVARIATES,
            label_prefix=f"{cohort_name} adj:",
        ).get(display_label)
        r1 = logistic_result_to_row(unadj, display_label, "Unadjusted")
        r2 = logistic_result_to_row(adj,   display_label, "Adjusted")
        if r1: rows.append(r1)
        if r2: rows.append(r2)
    logistic_rows_by_cohort[cohort_name] = rows
    write_logistic_results(cohort_name, rows)

    # ── Cox PH ────────────────────────────────────────────────────────────────
    print(f"\n  -- Cox proportional hazards --")
    cox_rows  = []
    cox_unadj = run_cox_regression(
        cdf, time_col=SURVIVAL_TIME_COL, event_col=SURVIVAL_EVENT_COL,
        label=f"{cohort_name} Cox unadjusted",
    )
    cox_adj = run_cox_regression(
        cdf, time_col=SURVIVAL_TIME_COL, event_col=SURVIVAL_EVENT_COL,
        covariate_cols=ADJUSTED_COVARIATES,
        label=f"{cohort_name} Cox adjusted",
    )
    r1 = cox_result_to_row(cox_unadj, "90 day survival (Cox)", "Unadjusted")
    r2 = cox_result_to_row(cox_adj,   "90 day survival (Cox)", "Adjusted")
    if r1: cox_rows.append(r1)
    if r2: cox_rows.append(r2)
    cox_rows_by_cohort[cohort_name] = cox_rows
    write_cox_results(cohort_name, cox_rows)

    # ── Kaplan-Meier ──────────────────────────────────────────────────────────
    print(f"\n  -- Kaplan-Meier --")
    run_km_comparison(
        cdf, time_col=SURVIVAL_TIME_COL, event_col=SURVIVAL_EVENT_COL,
        exposed_label=EXPOSED_LABEL, comparator_label=COMPARATOR_LABEL,
        title=f"{cohort_name}: 90 Day Survival",
        out_path=os.path.join(
            FIG_DIR,
            f"km_{cohort_name.lower().replace('+','_')}.png"),
    )

    print(f"\n  Cohort {cohort_name} complete — all results written to disk.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — PUBLICATION TABLES  (read from CSVs written above)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 3 — Build publication Word tables (reading from CSVs)")

build_characteristics_table(
    characteristics_by_cohort=char_rows_by_cohort,
    out_path=os.path.join(TABLE_DIR, "etable2_characteristics.docx"),
    exposed_label=EXPOSED_LABEL,
    comparator_label=COMPARATOR_LABEL,
    title="eTable 2: Patient characteristics. Any Steroid Before Study Enrollment Date vs No Steroid.",
)

build_regression_table(
    results_by_cohort=logistic_rows_by_cohort,
    out_path=os.path.join(TABLE_DIR, "etable3_logistic_results.docx"),
    effect_label="OR",
    title="eTable 3: Logistic regression. Any Steroid Before Study Enrollment Date vs No Steroid.",
)

build_regression_table(
    results_by_cohort=cox_rows_by_cohort,
    out_path=os.path.join(TABLE_DIR, "etable4_cox_results.docx"),
    effect_label="HR",
    title="eTable 4: Cox proportional hazards. Any Steroid Before Study Enrollment Date vs No Steroid.",
)

build_continuous_table(
    results_by_cohort=cont_results_by_cohort,
    out_path=os.path.join(TABLE_DIR, "etable5_continuous_outcomes.docx"),
    exposed_label=EXPOSED_LABEL,
    comparator_label=COMPARATOR_LABEL,
    title="eTable 5: Continuous outcomes. Any Steroid Before Study Enrollment Date vs No Steroid.",
)

build_chi_square_table(
    results_by_cohort=chi_results_by_cohort,
    out_path=os.path.join(TABLE_DIR, "etable6_chi_square.docx"),
    exposed_label=EXPOSED_LABEL,
    comparator_label=COMPARATOR_LABEL,
    title="eTable 6: Binary mortality outcomes. Any Steroid Before Study Enrollment Date vs No Steroid.",
)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — FOREST PLOTS
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 4 — Forest plots")

plot_forest(
    results_by_cohort=logistic_rows_by_cohort,
    out_path=os.path.join(FIG_DIR, "forest_logistic_or.png"),
    effect_label="OR",
    null_value=1.0,
    title=f"Logistic Regression: {EXPOSED_LABEL} vs {COMPARATOR_LABEL}",
)

plot_forest(
    results_by_cohort=cox_rows_by_cohort,
    out_path=os.path.join(FIG_DIR, "forest_cox_hr.png"),
    effect_label="HR",
    null_value=1.0,
    title=f"Cox PH 90-day Survival: {EXPOSED_LABEL} vs {COMPARATOR_LABEL}",
)


# ═══════════════════════════════════════════════════════════════════════════════
# DONE
# ═══════════════════════════════════════════════════════════════════════════════
divider("DONE")

# Print manifest of everything written
print(f"\n  CSVs written:")
for path in [CSV_CHAR, CSV_CHI, CSV_CONT, CSV_LOGISTIC, CSV_COX]:
    if os.path.exists(path):
        df_check = pd.read_csv(path)
        print(f"    {os.path.basename(path):<45} {len(df_check)} rows")

print(f"\n  Figures: {FIG_DIR}")
figs = sorted(f for f in os.listdir(FIG_DIR) if f.endswith(".png"))
for f in figs:
    print(f"    {f}")

print(f"\n  Word tables: {TABLE_DIR}")
docs = sorted(f for f in os.listdir(TABLE_DIR) if f.endswith(".docx"))
for f in docs:
    print(f"    {f}")

print(f"\n  Report: {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. Report: {report_path}")
