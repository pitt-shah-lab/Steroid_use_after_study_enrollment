"""
6_steroid_coverage_charts_by_overlap.py
═══════════════════════════════════════════════════════════════════════════════
WHAT "Has_Any_Steroid_Event" MEANS (read this first)
─────────────────────────────────────────────────────────────────────────────
There are TWO SEPARATE steroid classifications in this pipeline, built from
DIFFERENT sources, and this script compares them:

  1. steroid_group (in analysis_ready_dataset.csv)
     Built in 0_build_master_table.py from a 5-SOURCE merge: charge data,
     presample glucocorticoids, manual chart review, ALIR, and HA review.
     Every eligible patient gets a value here: Before_Only / Both_Pre_And_Post
     / After_Only / No_Steroid. There is no "unknown" bucket — this column
     already represents your best yes/no/timing classification for ALL
     eligible patients.

  2. Has_Any_Steroid_Event / Drug_Class_Groups_Used / Dosage_Raw / Duration
     (in steroid_patient_rollup.csv and steroid_events_merged_long.csv,
     built by 3_steroid_drug_extraction.py)
     Built from ONLY 2 of the 5 sources above: the Master Steroids File and
     the Hamam (ALIR 30 Steroids HA) file. These are the only two raw
     sources that record an actual DRUG NAME, DOSE, and DATE per
     administration — presample GC and ALIR confirm steroid exposure for classification only
     and do not contain parseable per-dose records. Charge data DOES have
     medication name, dose, and date — steroid rows are now filtered and
     extracted in 15_make_dosage_duration_list.py.

So a patient can correctly be steroid_group = "Both_Pre_And_Post" (because,
say, charge data confirms it) while ALSO having Has_Any_Steroid_Event =
False (because neither Master Steroids File nor Hamam happens to have a row
for them). That gap — confirmed steroid exposure with NO recoverable
drug-level detail — is exactly what this script visualizes.

WHAT THIS SCRIPT BUILDS
─────────────────────────────────────────────────────────────────────────────
One chart per steroid_group category (Before_Only, Both_Pre_And_Post,
After_Only, No_Steroid), plus one overall reference chart. Each chart's
x-axis is the 7 MUTUALLY EXCLUSIVE disease-cohort overlap regions:

    Pneumonia only | ARDS only | Sepsis+Vaso only |
    Pneumonia+ARDS | Pneumonia+Sepsis | ARDS+Sepsis | All three

(Mutually exclusive here means each patient appears in exactly ONE of these
7 bars, unlike the simple cohort flags used elsewhere in this pipeline where
a patient can count in multiple overlapping cohorts at once.)

Within each of the 7 x-axis groups, 5 bars show:
    Total N | Has ANY data | Has Name | Has Dosage | Has Duration

INPUTS
─────────────────────────────────────────────────────────────────────────────
  analysis_ready_dataset.csv     — steroid_group + disease cohort flags
  steroid_events_merged_long.csv — per-event long table (for dosage presence)
  steroid_patient_rollup.csv     — per-patient rollup (for name/duration)

OUTPUTS
─────────────────────────────────────────────────────────────────────────────
  steroid_coverage_by_overlap_group.csv   — underlying numbers, all charts
  figures/coverage_by_overlap_Before_Only.png
  figures/coverage_by_overlap_Both_Pre_And_Post.png
  figures/coverage_by_overlap_After_Only.png
  figures/coverage_by_overlap_No_Steroid.png
  figures/coverage_by_overlap_OVERALL.png

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install pandas numpy matplotlib

USAGE
─────────────────────────────────────────────────────────────────────────────
  Edit the file paths in the CONFIG block below, then:
      python 6_steroid_coverage_charts_by_overlap.py
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — EDIT THESE PATHS
# ═══════════════════════════════════════════════════════════════════════════════

ANALYSIS_READY_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "analysis_ready_dataset.csv"
)

STEROID_EVENTS_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "steroid_events_merged_long.csv"
)

STEROID_ROLLUP_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "steroid_patient_rollup.csv"
)

OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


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
report_path = os.path.join(OUTPUT_DIR, f"steroid_coverage_by_overlap_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Script  : 6_steroid_coverage_charts_by_overlap.py")
print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD ANALYSIS-READY DATASET (steroid_group + disease cohorts)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 1 — Load analysis-ready dataset")

analysis_ready = pd.read_csv(ANALYSIS_READY_PATH, low_memory=False)
print(f"\n  Loaded: {ANALYSIS_READY_PATH}")
print(f"  Shape : {analysis_ready.shape[0]} rows x {analysis_ready.shape[1]} cols")

analysis_ready["SubjectID"] = pd.to_numeric(analysis_ready["SubjectID"], errors="coerce")
analysis_ready = analysis_ready.dropna(subset=["SubjectID"]).copy()
analysis_ready["SubjectID"] = analysis_ready["SubjectID"].astype(int)

if "steroid_group" not in analysis_ready.columns:
    raise KeyError(
        "Column 'steroid_group' not found in analysis_ready_dataset.csv. "
        f"Actual columns: {analysis_ready.columns.tolist()}"
    )

cohort_cols = [c for c in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]
               if c in analysis_ready.columns]
missing_cohort_cols = [c for c in ["cohort_pneumonia", "cohort_ards", "cohort_sepsis_vaso"]
                        if c not in analysis_ready.columns]
if missing_cohort_cols:
    print(f"\n  ⚠️  WARNING: expected cohort columns not found: {missing_cohort_cols}")

for c in cohort_cols:
    analysis_ready[c] = pd.to_numeric(analysis_ready[c], errors="coerce")

eligible_mask = (analysis_ready[cohort_cols] == 1).any(axis=1)
eligible = analysis_ready.loc[eligible_mask].copy()

print(f"\n  Total rows in analysis_ready_dataset.csv : {len(analysis_ready)}")
print(f"  Eligible patients (any disease cohort)    : {len(eligible)}")
print(f"\n  steroid_group distribution (eligible only):")
print(eligible["steroid_group"].value_counts(dropna=False).to_string())

EXPECTED_TIMING_GROUPS = ["Before_Only", "Both_Pre_And_Post", "After_Only", "No_Steroid"]
found_groups = eligible["steroid_group"].dropna().unique().tolist()
extra_groups = [g for g in found_groups if g not in EXPECTED_TIMING_GROUPS]
TIMING_GROUPS_TO_PLOT = [g for g in EXPECTED_TIMING_GROUPS if g in found_groups] + extra_groups
if extra_groups:
    print(f"\n  ⚠️  Found steroid_group value(s) not in the expected list, "
          f"will still be charted: {extra_groups}")

n_null_steroid_group = eligible["steroid_group"].isna().sum()
if n_null_steroid_group > 0:
    print(f"\n  ⚠️  {n_null_steroid_group} eligible patients have a NULL "
          f"steroid_group — these will NOT appear in any per-group chart.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — BUILD MUTUALLY EXCLUSIVE COHORT-OVERLAP CATEGORY (7 REGIONS)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 2 — Build mutually exclusive cohort-overlap categories")

def overlap_category(row):
    p = row.get("cohort_pneumonia") == 1
    a = row.get("cohort_ards") == 1
    s = row.get("cohort_sepsis_vaso") == 1
    n_flags = sum([p, a, s])
    if n_flags == 0:
        return np.nan  # shouldn't happen given eligible_mask, but be safe
    if p and a and s:
        return "All three"
    if p and a:
        return "Pneumonia+ARDS"
    if p and s:
        return "Pneumonia+Sepsis"
    if a and s:
        return "ARDS+Sepsis"
    if p:
        return "Pneumonia only"
    if a:
        return "ARDS only"
    if s:
        return "Sepsis only"
    return np.nan

eligible["Overlap_Category"] = eligible.apply(overlap_category, axis=1)

# Fixed display order for the 7 regions (single cohorts first, then pairs,
# then the triple-overlap, roughly smallest-to-most-complex).
OVERLAP_ORDER = [
    "Pneumonia only", "ARDS only", "Sepsis only",
    "Pneumonia+ARDS", "Pneumonia+Sepsis", "ARDS+Sepsis",
    "All three",
]

# "All Patients" is a separate reference bar-group (the full eligible
# cohort, not a disease-overlap region) appended to every chart's x-axis
# so the 7 overlap groups can be visually compared against the whole
# population at a glance.
ALL_PATIENTS_LABEL = "All Patients"
CHART_X_ORDER = OVERLAP_ORDER + [ALL_PATIENTS_LABEL]

print(f"\n  Overlap category distribution (mutually exclusive, all "
      f"{len(eligible)} eligible patients should sum to this total):")
print(eligible["Overlap_Category"].value_counts(dropna=False)
      .reindex(OVERLAP_ORDER).to_string())

n_null_overlap = eligible["Overlap_Category"].isna().sum()
if n_null_overlap > 0:
    print(f"\n  ⚠️  {n_null_overlap} eligible patients have no cohort flag "
          f"set at all despite passing the eligibility filter — check the "
          f"underlying cohort columns for these patients.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — LOAD STEROID EVENTS (dosage) AND ROLLUP (name/duration)
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 3 — Load steroid events (long) and rollup (per-patient)")

events = pd.read_csv(STEROID_EVENTS_PATH, low_memory=False)
print(f"\n  Loaded events : {STEROID_EVENTS_PATH}  ({len(events)} rows)")
events["SubjectID"] = pd.to_numeric(events["SubjectID"], errors="coerce")
events = events.dropna(subset=["SubjectID"]).copy()
events["SubjectID"] = events["SubjectID"].astype(int)

has_dosage_set = set(
    events.loc[events["Dosage_Raw"].notna(), "SubjectID"].drop_duplicates()
)
print(f"  Patients with >=1 non-null Dosage_Raw event: {len(has_dosage_set)}")

rollup = pd.read_csv(STEROID_ROLLUP_PATH, low_memory=False)
print(f"\n  Loaded rollup : {STEROID_ROLLUP_PATH}  ({len(rollup)} rows)")
rollup["SubjectID"] = pd.to_numeric(rollup["SubjectID"], errors="coerce")
rollup = rollup.dropna(subset=["SubjectID"]).copy()
rollup["SubjectID"] = rollup["SubjectID"].astype(int)
rollup = rollup.drop_duplicates("SubjectID")

has_name_set = set(rollup.loc[rollup["Drug_Class_Groups_Used"].notna(), "SubjectID"])
print(f"  Patients with non-null Drug_Class_Groups_Used (has name): {len(has_name_set)}")

has_duration_set = set(rollup.loc[rollup["Duration_TotalSpanDays"].notna(), "SubjectID"])
print(f"  Patients with non-null Duration_TotalSpanDays (has duration): {len(has_duration_set)}")

if "Has_Any_Steroid_Event" in rollup.columns:
    has_any_set = set(rollup.loc[rollup["Has_Any_Steroid_Event"] == True, "SubjectID"])
else:
    has_any_set = set(rollup["SubjectID"])
print(f"  Patients with Has_Any_Steroid_Event = True: {len(has_any_set)}")

# Sanity check: are Name / Dosage / Duration always present TOGETHER, or do
# they ever diverge? (Useful for interpreting whether 100%-identical bars
# across these 3 metrics reflect real data completeness or just a property
# of how the source files are structured.)
n_any        = len(has_any_set)
n_name_only  = len(has_any_set & has_name_set - has_dosage_set - has_duration_set)
n_all_three  = len((has_any_set & has_name_set) & has_dosage_set & has_duration_set)
n_name_no_dose = len((has_any_set & has_name_set) - has_dosage_set)
n_name_no_dur  = len((has_any_set & has_name_set) - has_duration_set)
print(f"\n  Of {n_any} patients with Has_Any_Steroid_Event=True:")
print(f"    Have Name AND Dosage AND Duration (all 3) : {n_all_three}")
print(f"    Have Name but NOT Dosage                   : {n_name_no_dose}")
print(f"    Have Name but NOT Duration                 : {n_name_no_dur}")
if n_name_no_dose == 0 and n_name_no_dur == 0 and n_all_three == n_any:
    print(f"    --> Name/Dosage/Duration are PERFECTLY correlated in your "
          f"data: every patient with any record has all three. This is a "
          f"property of your source files (a row only exists if it has a "
          f"name+dose+date), not a script artifact.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — BUILD THE (steroid_group x overlap_category) COVERAGE TABLE
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 4 — Build coverage table for charting")

records = []
for timing_group in TIMING_GROUPS_TO_PLOT:
    tg_df = eligible[eligible["steroid_group"] == timing_group]
    for overlap_cat in OVERLAP_ORDER:
        sub = tg_df[tg_df["Overlap_Category"] == overlap_cat]
        ids = set(sub["SubjectID"])
        n_total = len(ids)
        records.append({
            "Timing_Group"    : timing_group,
            "Overlap_Category": overlap_cat,
            "N_Total"         : n_total,
            "N_Has_Any"       : len(ids & has_any_set),
            "N_Has_Name"      : len(ids & has_name_set),
            "N_Has_Dosage"    : len(ids & has_dosage_set),
            "N_Has_Duration"  : len(ids & has_duration_set),
        })
    # "All Patients" reference row: the FULL eligible cohort (578-ish),
    # NOT filtered to this timing_group — this is intentionally the same
    # value on every timing-group chart, so each chart shows how the 7
    # disease-overlap groups compare to the whole study population, not
    # just to this timing group's subset.
    all_ids = set(eligible["SubjectID"])
    records.append({
        "Timing_Group"    : timing_group,
        "Overlap_Category": ALL_PATIENTS_LABEL,
        "N_Total"         : len(all_ids),
        "N_Has_Any"       : len(all_ids & has_any_set),
        "N_Has_Name"      : len(all_ids & has_name_set),
        "N_Has_Dosage"    : len(all_ids & has_dosage_set),
        "N_Has_Duration"  : len(all_ids & has_duration_set),
    })
coverage_table = pd.DataFrame(records)

print(f"\n  Coverage table ({len(coverage_table)} rows = "
      f"{len(TIMING_GROUPS_TO_PLOT)} timing groups x "
      f"{len(OVERLAP_ORDER)} overlap categories + 1 'All Patients' "
      f"reference row each):")
print(coverage_table.to_string(index=False))

# Overall reference (all steroid_group categories combined)
overall_records = []
for overlap_cat in OVERLAP_ORDER:
    sub = eligible[eligible["Overlap_Category"] == overlap_cat]
    ids = set(sub["SubjectID"])
    overall_records.append({
        "Overlap_Category": overlap_cat,
        "N_Total"         : len(ids),
        "N_Has_Any"       : len(ids & has_any_set),
        "N_Has_Name"      : len(ids & has_name_set),
        "N_Has_Dosage"    : len(ids & has_dosage_set),
        "N_Has_Duration"  : len(ids & has_duration_set),
    })
all_ids = set(eligible["SubjectID"])
overall_records.append({
    "Overlap_Category": ALL_PATIENTS_LABEL,
    "N_Total"         : len(all_ids),
    "N_Has_Any"       : len(all_ids & has_any_set),
    "N_Has_Name"      : len(all_ids & has_name_set),
    "N_Has_Dosage"    : len(all_ids & has_dosage_set),
    "N_Has_Duration"  : len(all_ids & has_duration_set),
})
overall_table = pd.DataFrame(overall_records)
print(f"\n  Overall reference numbers (all steroid_group categories combined):")
print(overall_table.to_string(index=False))

out_csv = os.path.join(OUTPUT_DIR, "steroid_coverage_by_overlap_group.csv")
coverage_table.to_csv(out_csv, index=False)
overall_out_csv = os.path.join(OUTPUT_DIR, "steroid_coverage_by_overlap_overall.csv")
overall_table.to_csv(overall_out_csv, index=False)
print(f"\n  Saved: {out_csv}")
print(f"  Saved: {overall_out_csv}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — BUILD CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
divider("STEP 5 — Build charts")

METRICS = [
    ("N_Total",        "Total N",      "#7F8C8D"),
    ("N_Has_Any",      "Has ANY data", "#2C3E50"),
    ("N_Has_Name",     "Has Name",     "#2980B9"),
    ("N_Has_Dosage",   "Has Dosage",   "#27AE60"),
    ("N_Has_Duration", "Has Duration", "#C0392B"),
]

def plot_grouped_bars(df, x_col, title, out_path, x_label="Patient Pathology by Cohort of Patients",
                       ghost_category=None):
    """
    ghost_category: if set (e.g. "All Patients"), that x-axis category is
    drawn as DASHED/HOLLOW outline bars instead of filled ones, and its
    bars are visually CAPPED at the y-axis limit set by the rest of the
    data (so a much-larger reference total doesn't shrink all the other
    bars down to invisibility). The true value is always written as text,
    with a comma thousands-separator, regardless of the visual cap.
    """
    categories = df[x_col].tolist()
    n_cat = len(categories)
    n_metrics = len(METRICS)
    bar_width = 0.8 / n_metrics
    x = np.arange(n_cat)

    max_label_len = max(len(str(c)) for c in categories)
    needs_rotation = max_label_len > 14 or n_cat > 5
    fig_width = max(9, n_cat * (1.9 if needs_rotation else 2.2))

    fig, ax = plt.subplots(figsize=(fig_width, 6))

    # Determine the y-axis ceiling from the NON-ghost categories only, so a
    # much larger reference total (e.g. the full eligible cohort) never
    # compresses the bars we actually want to read.
    if ghost_category is not None and ghost_category in categories:
        non_ghost_mask = df[x_col] != ghost_category
        real_max = df.loc[non_ghost_mask, [m[0] for m in METRICS]].values.max() if non_ghost_mask.any() else 1
    else:
        real_max = df[[m[0] for m in METRICS]].values.max()
    y_ceiling = real_max * 1.18 if real_max > 0 else 1

    for i, (col, label, color) in enumerate(METRICS):
        offset = (i - (n_metrics - 1) / 2) * bar_width
        vals = df[col].values.astype(float)
        is_ghost = (df[x_col] == ghost_category).values if ghost_category is not None else np.zeros(n_cat, dtype=bool)

        # Real (non-ghost) bars: normal filled bars, true height.
        real_vals = np.where(is_ghost, np.nan, vals)
        bars = ax.bar(x + offset, real_vals, width=bar_width, color=color,
                      label=label if i == 0 or True else None)
        for xi, v in zip(x + offset, real_vals):
            if not np.isnan(v):
                ax.text(xi, v + y_ceiling * 0.012, f"{int(v):,}",
                        ha="center", va="bottom", fontsize=7.5)

        # Ghost bars: dashed/hollow outline, visually CAPPED at y_ceiling,
        # with the TRUE value written inside near the top of the bar.
        if is_ghost.any():
            ghost_vals = np.where(is_ghost, vals, np.nan)
            capped_vals = np.where(is_ghost, np.minimum(vals, y_ceiling * 0.97), np.nan)
            ax.bar(x + offset, capped_vals, width=bar_width,
                   facecolor="none", edgecolor=color, linewidth=1.4,
                   linestyle="--")
            for xi, true_v, cap_v in zip(x + offset, ghost_vals, capped_vals):
                if not np.isnan(true_v):
                    ax.text(xi, cap_v * 0.5, f"{int(true_v):,}",
                            ha="center", va="center", fontsize=7.5,
                            rotation=90, color=color, fontweight="bold")

    ax.set_ylim(0, y_ceiling)
    ax.set_xticks(x)
    if needs_rotation:
        ax.set_xticklabels(categories, fontsize=9.5, rotation=20, ha="right")
    else:
        ax.set_xticklabels(categories, fontsize=10)
    ax.margins(x=0.03)
    ax.set_ylabel("Number of patients")
    ax.set_xlabel(x_label, fontsize=10.5, labelpad=14)
    ax.set_title(title, fontsize=12, fontweight="bold")

    # Build a clean legend: solid swatches for the real metrics, plus one
    # extra dashed-outline swatch explaining the ghost/reference bars.
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=color, label=label) for _, label, color in METRICS]
    if ghost_category is not None and ghost_category in categories:
        legend_handles.append(
            Patch(facecolor="none", edgecolor="#333333", linestyle="--",
                  label=f"{ghost_category} (reference total, true value labeled)")
        )
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7.5, framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved figure: {out_path}")


# Human-readable parenthetical for each steroid_group value. No hyphens
# anywhere in chart titles per requirements below.
TIMING_GROUP_DISPLAY = {
    "Before_Only"      : "Before Study Enrollment Date",
    "Both_Pre_And_Post" : "Before and After Study Enrollment Date",
    "After_Only"       : "After Study Enrollment Date",
    "No_Steroid"        : "No Steroid Use",
}

for timing_group in TIMING_GROUPS_TO_PLOT:
    sub = coverage_table[coverage_table["Timing_Group"] == timing_group].copy()
    sub["Overlap_Category"] = pd.Categorical(sub["Overlap_Category"], categories=CHART_X_ORDER, ordered=True)
    sub = sub.sort_values("Overlap_Category")
    safe_name = timing_group.replace(" ", "_").replace("/", "_")
    out_path = os.path.join(FIG_DIR, f"coverage_by_overlap_{safe_name}.png")
    display_phrase = TIMING_GROUP_DISPLAY.get(timing_group, timing_group.replace("_", " "))
    plot_grouped_bars(
        sub, "Overlap_Category",
        title=f"Steroid Data Coverage by Cohort of Patients ({display_phrase})",
        out_path=out_path,
        ghost_category=ALL_PATIENTS_LABEL,
    )

overall_table["Overlap_Category"] = pd.Categorical(overall_table["Overlap_Category"], categories=CHART_X_ORDER, ordered=True)
overall_table_sorted = overall_table.sort_values("Overlap_Category")
out_path = os.path.join(FIG_DIR, "coverage_by_overlap_OVERALL.png")
plot_grouped_bars(
    overall_table_sorted, "Overlap_Category",
    title="Steroid Data Coverage by Cohort of Patients (All Steroid Groups Combined)",
    out_path=out_path,
    ghost_category=ALL_PATIENTS_LABEL,
)


# ── Simple bar chart: patient counts by steroid_group, no cohort breakdown ──
divider("STEP 5b — Build simple steroid_group count chart")

simple_counts = eligible["steroid_group"].value_counts()
simple_counts = simple_counts.reindex(
    [g for g in EXPECTED_TIMING_GROUPS if g in simple_counts.index]
    + [g for g in simple_counts.index if g not in EXPECTED_TIMING_GROUPS]
)
simple_labels = [TIMING_GROUP_DISPLAY.get(g, g.replace("_", " ")) for g in simple_counts.index]

fig, ax = plt.subplots(figsize=(max(8, len(simple_counts) * 2.0), 5.5))
bars = ax.bar(range(len(simple_counts)), simple_counts.values, color="#2C3E50", width=0.6)
ax.bar_label(bars, fontsize=10, padding=3)
ax.set_xticks(range(len(simple_counts)))
ax.set_xticklabels(simple_labels, fontsize=9.5, rotation=15, ha="right")
ax.set_ylabel("Number of patients")
ax.set_xlabel("Patient Pathology by Cohort of Patients", fontsize=10.5, labelpad=14)
ax.set_title("Patient Count by Steroid Group", fontsize=12, fontweight="bold")
ax.margins(y=0.08)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
simple_out_path = os.path.join(FIG_DIR, "patient_count_by_steroid_group.png")
fig.savefig(simple_out_path, dpi=150)
plt.close(fig)
print(f"\n  Saved figure: {simple_out_path}")
print(f"  Counts plotted: {simple_counts.to_dict()}")


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
divider("FINAL SUMMARY")

n_figs = len(TIMING_GROUPS_TO_PLOT) + 2
print(f"""
  Built {n_figs} figures in: {FIG_DIR}
    - One per steroid_group category: {TIMING_GROUPS_TO_PLOT}
    - One overall reference chart (coverage_by_overlap_OVERALL.png)
    - One simple patient-count-by-steroid_group chart
      (patient_count_by_steroid_group.png)

  Each coverage chart's x-axis = 7 mutually exclusive disease-cohort
  overlap groups, PLUS an 8th "All Patients" reference bar showing the
  full eligible cohort total on every chart:
    {CHART_X_ORDER}

  Underlying numbers saved to:
    {out_csv}
    {overall_out_csv}

  REMINDER — what "Has ANY data" means:
    It means the patient has a record in EITHER the Master Steroids File OR
    the Hamam file (the only 2 of 5 total sources that capture drug name/
    dose/date). steroid_group, by contrast, reflects ALL 5 sources. A
    patient can be a confirmed steroid_group recipient with NO Has_Any_Data
    — that gap is exactly what these charts are designed to show.

  Report: {report_path}
""")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\this script is all done running ;) Report saved to: {report_path}")