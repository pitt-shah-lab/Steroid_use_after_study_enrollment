# ALIR Steroid Study — Analysis Pipeline

**Exploring the role of timing of steroid use on clinical outcomes in
critically ill patients: Pre-Study Enrollment vs No Steroid, and
After-Study Enrollment vs No Steroid**
University of Pittsburgh (ALIR Study)

---

## Status

The original numbered pipeline (`script_0` through `script_6`) has been
superseded by the modular `data_loader.py` / `stats_utils/` pipeline
documented here. The numbered scripts are kept in `archive/` for audit
trail purposes only. **Do not run them.** Everything in this README
describes the current pipeline.

---

## Study overview

578 eligible patients with Pneumonia, ARDS, or Sepsis+Vasopressor,
classified into four mutually exclusive steroid timing groups based on
chart review and five data sources. Two separate primary analyses:

| Analysis | Exposed | Comparator | Excluded | N analyzable |
|----------|---------|------------|----------|-------------|
| any_after | After_Only + Both_Pre_And_Post | No_Steroid | Before_Only | 553 |
| any_before | Before_Only + Both_Pre_And_Post | No_Steroid | After_Only | 462 |

These are run as two separate scripts because they answer different
clinical questions. A steroid given before enrollment reflects a
pre-existing treatment decision. A steroid given after enrollment
reflects a decision made during the ICU stay. Mixing them would blur two
different effects into one number.

**Cohorts are non-exclusive.** A patient can be in Pneumonia, ARDS, and
Sepsis+Vasopressor simultaneously. All analyses run separately per cohort.

---

## Repository structure

```
Scripts/Analysis/
│
├── config.py                        Single source of truth for all file paths
│                                     and canonical column names. Edit only
│                                     PROJECT_ROOT when changing machines.
│
├── 0_build_master_table.py          Build analysis_ready_dataset.csv.
│                                     Run FIRST. Re-run whenever DOD or
│                                     steroid classification changes.
│
├── 2_preprocessing_spread.py        Distribution checks, normality, missingness.
│                                     QC only — does not change data.
│
├── full_pipeline_audit.py           End-to-end audit: verifies all patient
│   (1_full_pipeline_audit.py)        counts from TREPAR to final analysis
│                                     populations. All 25 checks must pass
│                                     before running analysis. Reconfigurable
│                                     via DATA_SOURCES and ANALYSIS_ARMS at
│                                     the top of the file.
│
├── 15_make_dosage_duration_list.py  Extract drug name, dose, and duration
│                                     from the THREE drug-detail sources:
│                                     Master Steroids File, Hamam HA Review,
│                                     and Charge Data (steroid rows only).
│                                     Produces steroid_events_merged_long.csv
│                                     and steroid_patient_rollup.csv.
│
├── 1b_data_loader.py                Single source of truth for exposure logic.
│   (data_loader.py)                  Called by both run scripts. Never run
│                                     directly.
│
├── run_after_analysis.py            THE SCRIPT YOU RUN for any_after analysis.
│                                     Write-as-you-go: every result written to
│                                     disk immediately after computed.
│
├── run_before_other_analysis.py     THE SCRIPT YOU RUN for any_before analysis.
│                                     Symmetric with run_after_analysis.py.
│
├── build_publication_tables.py      Optional standalone builder: reads CSVs
│                                     from both arms and regenerates all Word
│                                     tables without re-running statistics.
│
└── stats_utils/                     Statistical modules — imported, never
    │                                 run directly.
    ├── chi_square.py                 Chi-square / Fisher's exact
    ├── ttest_mwu.py                  Normality check → t-test or Mann-Whitney U
    ├── regression.py                 Logistic regression with EPV check
    ├── cox_ph.py                     Cox PH with EPV check + Schoenfeld test
    ├── km_curves.py                  Kaplan-Meier + log-rank
    ├── boxplots_iqr.py               Boxplots with median/IQR labels
    ├── table1_builder.py             Patient characteristics rows (eTable 2)
    ├── forest_plot.py                OR/HR forest plots per cohort
    └── publication_tables.py         Assembles results into Word documents
```

---

## Run order

```
1.  0_build_master_table.py              — builds analysis_ready_dataset.csv (578 patients)
2.  15_make_dosage_duration_list.py      — extracts drug detail from 3 sources into rollup
3.  full_pipeline_audit.py               — verifies all counts (25 checks must all pass)
4.  2_preprocessing_spread.py            — QC / distribution checks (optional but recommended)
5.  run_after_analysis.py                — any_after analysis: all stats + figures + tables
6.  run_before_other_analysis.py         — any_before analysis: all stats + figures + tables
```

Re-run from step 1 whenever:
- A new corrected DOD file is provided
- The steroid classification is updated
- New patients are added to the eligible cohort
- Charge data is updated

---

## Setup

```bash
pip install pandas numpy matplotlib scipy lifelines statsmodels python-docx openpyxl
```

Edit only `PROJECT_ROOT` in `config.py` when changing machines:

```python
PROJECT_ROOT = Path("/your/path/to/ALIR_All_Analysis")
```

All paths and canonical column names are derived from `PROJECT_ROOT`.

---

## Verified patient counts (audit-confirmed, all 25 checks pass)

| Step | N | Note |
|------|---|------|
| TREPAR unique patients | 896 | All have StudyDay == 1 row |
| After disease cohort filter | 578 | 318 not in any of the 3 cohorts |
| Before_Only | 25 | 4.3% |
| Both_Pre_And_Post | 258 | 44.6% |
| After_Only | 116 | 20.1% |
| No_Steroid | 179 | 31.0% |
| **any_after analyzable** | **553** | 374 exposed + 179 comparator + 25 excluded |
| **any_before analyzable** | **462** | 283 exposed + 179 comparator + 116 excluded |

Cohort sizes for any_after: Pneumonia 420 (297+123), ARDS 285 (206+79), Sepsis+Vaso 317 (220+97)
Cohort sizes for any_before: Pneumonia 359 (236+123), ARDS 236 (157+79), Sepsis+Vaso 250 (153+97)

---

## Data sources for steroid classification (5 sources)

| Source | Patients | Confirms | Drug detail |
|--------|----------|----------|-------------|
| Charge Data | 459 | YES/NO + timing | Has name/dose — steroid rows extracted by `15_make_dosage_duration_list.py` |
| Presample GC | 135 | YES/NO only | No |
| Manual Records | 138 | YES/NO only | No |
| ALIR Dataset | 157 | YES/NO only (COVID) | No |
| Hamam HA Review | 30 | YES/NO + full detail | Yes — highest authority, overrides all |

**Master Steroids File** (164 patients, 1,488 dose events) is a separate
curated steroid-only file used exclusively by `15_make_dosage_duration_list.py`
for drug-level extraction. It is not a classification source.

**Drug-level detail sources** (name + dose + duration):
- Master Steroids File — 164 patients, curated steroid-only
- Hamam HA Review — 30 patients, manually verified, final authority
- Charge Data — 459 patients, filtered to steroid rows by `DRUG_CLASS_MAP`

ALIR and Presample GC are YES/NO classification sources only. They do not
contain parseable per-dose records and are never used for drug extraction.

---

## Canonical column names

All scripts use these column names. Defined in `config.py`.

| Outcome | Column name | config.py constant |
|---------|------------|-------------------|
| ICU mortality | `icu_mortality_recomputed` | `MORT_ICU` |
| 30-day mortality | `Mortality30DayClean` | `MORT_30D` |
| 60-day mortality | `Mortality60DayClean` | `MORT_60D` |
| **90-day mortality (PRIMARY)** | `event_90d_recomputed` | `MORT_90D` |
| 180-day mortality | `Mortality180Day` | `MORT_180D` |
| 90-day survival time (capped at 90) | `survival_time_90d_recomputed` | `SURV_TIME_90D` |

---

## What each run script produces

Both `run_after_analysis.py` and `run_before_other_analysis.py` produce
an identical set of outputs in their respective output directories:

```
any_after_analysis/          (or any_before_analysis/)
├── tables/
│   ├── etable2_characteristics.csv      Patient characteristics rows
│   ├── etable2_characteristics.docx     Patient characteristics Word table
│   ├── etable3_logistic_results.csv     OR, 95% CI, p, N, events, EPV
│   ├── etable3_logistic_results.docx    Logistic regression Word table
│   ├── etable4_cox_results.csv          HR, 95% CI, p, N, events, EPV, PH test
│   ├── etable4_cox_results.docx         Cox PH Word table
│   ├── etable5_continuous_outcomes.csv  Median IQR, test type, p-value
│   ├── etable5_continuous_outcomes.docx Continuous outcomes Word table
│   ├── etable6_chi_square.csv           Event counts, percentages, p-value
│   └── etable6_chi_square.docx          Binary mortality Word table
├── figures/
│   ├── box_<cohort>_<outcome>.png       Boxplots per cohort per continuous outcome
│   ├── km_<cohort>.png                  Kaplan-Meier per cohort
│   ├── forest_logistic_or.png           OR forest plot across all cohorts
│   └── forest_cox_hr.png                HR forest plot across all cohorts
└── any_after_analysis_report_TIMESTAMP.txt   Full console log
```

**Write-as-you-go design:** every CSV is written immediately after each
cohort is computed, not held in memory until the end. If the script
crashes mid-run, all results computed so far are already on disk.
CSVs are cleared at the start of Step 2 so re-runs are always clean.

---

## Adjusted covariates

All adjusted logistic and Cox models use:
`sex_female`, `Age`, `BMI`, `HistDiabetes`, `HistCOPD`

SOFA score is excluded due to substantial missingness concentrated in
early enrollment years (data collection gap, not clinical bias).

**Note for senior engineer review:** consider whether to add
`VasopressorsOnSampleDay1` and/or `PaO2/FiO2 ratio` as severity-of-illness
confounders. Both are in the dataset and both are associated with steroid
receipt and mortality. To add them: update `ADJUSTED_COVARIATES` in both
run scripts.

---

## EPV thresholds

| Check | Threshold | Action if violated |
|-------|-----------|-------------------|
| Events per variable | ≥ 10 | Result flagged † in table — hypothesis-generating only |
| Minimum sample size | ≥ 20 | Model skipped entirely |
| PH assumption (Cox) | Schoenfeld p ≥ 0.05 | HR still reported, warning logged |

---

## Patient override

**SubjectID 5382** is overridden to `No_Steroid` in `data_loader.py`
`MANUAL_OVERRIDES`. Confirmed by manual chart review — automated
5-source classification was incorrect. This override is printed to
console and saved to `manual_steroid_group_overrides.csv` every run.

To add a new override: edit `MANUAL_OVERRIDES` in `data_loader.py`
only — not in any analysis script.

---

## Key notes for collaborators

- **Never run the archive scripts.** `0_analysis_on_all_pre_and_post_enrollment_steroid_use_trepars.py`
  and `0_preprocessing_for_pre_analysis_distribution_and_spread.py` are
  old exploratory scripts. They are superseded by the current pipeline.
- **`0_audit_pipeline.py` is a duplicate** of `full_pipeline_audit.py`.
  Delete `0_audit_pipeline.py` and keep `1_full_pipeline_audit.py`.
- **`16c` and `16d` are identical files.** Delete one.
- **The two run scripts are deliberately separate files**, not one script
  with a flag. This makes it visually obvious from the file list that
  there are two distinct analyses, and makes it impossible to
  accidentally run the wrong one.
- **`config.py` must be in the same directory as the scripts** that
  import it. Each script inserts its own parent directory into `sys.path`
  at load time, so the standard layout works without additional setup.
- **Cohort overlap** — patients can belong to more than one disease
  cohort. All analyses run separately per cohort. Patients are not
  deduplicated across cohorts.

---

## Contact

Jaspreet Singh — JAS1744@pitt.edu

## Code availability

Code is available on GitHub.# Steroid_use_after_study_enrollment_in_ALIR_patients
