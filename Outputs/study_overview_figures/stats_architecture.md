# ALIR Study — Statistical Analysis Architecture
*After Study Enrollment vs No Steroid*
*Generated: 2026-06-12 11:27:57*

```mermaid
flowchart TD

    classDef data      fill:#EBF5FB,stroke:#1A5276,stroke-width:2px,color:#1C2833
    classDef cohort    fill:#E8F8F5,stroke:#117A65,stroke-width:1.5px,color:#1C2833
    classDef unadj     fill:#FEF9E7,stroke:#D35400,stroke-width:1.5px,color:#1C2833
    classDef adj       fill:#EAFAF1,stroke:#1E8449,stroke-width:1.5px,color:#1C2833
    classDef primary   fill:#D35400,stroke:#922B21,stroke-width:2.5px,color:#FFFFFF
    classDef secondary fill:#1E8449,stroke:#117A65,stroke-width:2px,color:#FFFFFF
    classDef output    fill:#F2F3F4,stroke:#566573,stroke-width:1px,color:#1C2833
    classDef check     fill:#FDEDEC,stroke:#C0392B,stroke-width:1.5px,color:#1C2833
    classDef excluded  fill:#F2F3F4,stroke:#ABB2B9,stroke-width:1px,stroke-dasharray:5,color:#566573

    %% INPUT DATA
    DATA["ANALYSIS DATASET
    n = 296 patients
    After Study Enrollment: 138
    No Steroid: 158"]:::data

    DATA --> COMP["COMPARISON
    After Study Enrollment vs No Steroid
    Reference group = No Steroid"]:::data

    %% FOUR DISEASE COHORTS
    COMP --> FC["Full Cohort  n=296"]:::cohort
    COMP --> PN["Pneumonia  n=188"]:::cohort
    COMP --> AR["ARDS  n=130"]:::cohort
    COMP --> SV["Sepsis + Vasopressor  n=156"]:::cohort

    %% ALL COHORTS RUN THE SAME ANALYSIS TREE
    FC & PN & AR & SV --> TABLE1

    %% STEP 1: TABLE 1
    TABLE1["TABLE 1 -- Baseline Characteristics
    Age / Sex / Vasopressors / Intubation
    Cohort membership
    Continuous: Mann-Whitney U
    Binary: Fishers exact"]:::unadj

    TABLE1 --> BINARY
    TABLE1 --> CONT
    TABLE1 --> SURV

    %% BINARY OUTCOMES
    BINARY["BINARY OUTCOMES
    ICU mortality
    30-day mortality
    60-day mortality
    90-day mortality
    180-day mortality"]:::data

    BINARY --> UNADJ_BIN["UNADJUSTED
    Chi-square or Fishers exact
    Output: OR with 95% Wilson CI"]:::unadj

    BINARY --> ADJ_LOG["ADJUSTED -- SECONDARY
    Logistic Regression
    Output: adjusted OR with 95% CI
    Covariates: Age Sex Vasopressors
    Intubation Cohort flags"]:::secondary

    BINARY --> ADJ_COX["ADJUSTED -- PRIMARY
    Cox Proportional Hazards
    Output: adjusted HR with 95% CI
    Accounts for time-to-death
    and censoring
    Penalizer = 0.1 for stability"]:::primary

    ADJ_COX --> PHTEST["PH ASSUMPTION CHECK
    Schoenfeld residuals plot
    lifelines check-assumptions
    p greater 0.05 = assumption holds
    p less 0.05 = violation"]:::check

    PHTEST --> PHOK["PH holds
    Report Cox HR as primary"]:::secondary

    PHTEST --> PHFAIL["PH violated
    Add time x exposure interaction
    OR report RMST instead of HR"]:::excluded

    %% CONTINUOUS OUTCOMES
    CONT["CONTINUOUS OUTCOMES
    ICU length of stay days
    Ventilator duration days
    Ventilator-free days VFD
    90-day survival time days"]:::data

    CONT --> UNADJ_CONT["UNADJUSTED
    Mann-Whitney U test
    Output: median with IQR
    Non-parametric no normality
    assumption required"]:::unadj

    CONT --> ADJ_QREG["ADJUSTED -- PRIMARY
    Quantile Regression q=0.5
    Output: adjusted median
    difference with 95% CI
    Robust to outliers
    Matches what we report
    descriptively"]:::primary

    CONT --> ADJ_OLS["ADJUSTED -- SENSITIVITY
    OLS Linear Regression
    Output: adjusted mean
    difference with 95% CI
    If OLS beta much larger than
    quantreg beta then outliers
    are inflating the mean"]:::secondary

    ADJ_QREG --> OUTLIER["OUTLIER CHECK
    Tukey fence = Q3 + 1.5 x IQR
    Flag patients beyond fence
    Print SubjectIDs to report
    Compare OLS vs quantreg beta"]:::check

    %% SURVIVAL
    SURV["SURVIVAL ANALYSIS
    Time from ICU admission
    to death or censoring
    Horizons: 30 60 90 180 day"]:::data

    SURV --> KM["UNADJUSTED
    Kaplan-Meier curves
    Log-rank test
    Greenwood 95% CI bands
    One panel per cohort"]:::unadj

    SURV --> ADJ_COX

    %% OUTPUT FILES
    UNADJ_BIN  --> OUT1["table1_after_vs_no_steroid.csv"]:::output
    UNADJ_CONT --> OUT1
    ADJ_LOG    --> OUT2["after_vs_no_steroid_all_results.csv"]:::output
    ADJ_COX    --> OUT2
    ADJ_QREG   --> OUT2
    ADJ_OLS    --> OUT2

    OUT2 --> OUT3["after_vs_no_steroid_summary_table.csv
    One row per cohort x outcome
    Unadj OR / Logistic OR /
    Cox HR / QuantReg beta / OLS beta"]:::output

    KM      --> FIG1["fig1_km_unadjusted.png
    KM curves + log-rank p"]:::output

    OUTLIER --> FIG2["fig2_outliers_boxplot_jitter.png
    Boxplot + jittered points
    Red stars = outliers"]:::output

    ADJ_LOG --> FIG3["fig3_forest_all_methods.png
    Unadj OR / Logistic OR /
    Cox HR on same axes"]:::output
    ADJ_COX --> FIG3

    OUT3 --> REPORT["REPORTING CONVENTION
    Binary primary: Cox HR with 95% CI
    Binary secondary: Logistic OR
    Continuous primary: quantreg beta
    Continuous sensitivity: OLS beta
    All tests two-sided
    Significance: p less than 0.05"]:::data
```

---

## Method selection rationale

| Outcome type | Unadjusted | Adjusted primary | Adjusted sensitivity | Why |
|---|---|---|---|---|
| Binary mortality | Chi-sq / Fisher + OR | Cox HR | Logistic OR | Cox uses time-to-death and handles censoring — preferred in ICU literature |
| Continuous ICU metrics | Mann-Whitney + median | Quantile regression | OLS | ICU data is right-skewed — quantreg models the median directly and is robust to outliers |
| Survival curves | Kaplan-Meier + log-rank | Cox PH | — | KM is the standard visualisation for survival data in clinical papers |

---

## Covariate adjustment set

| Covariate | Type | Rationale |
|---|---|---|
| Age | Continuous | Older patients have higher baseline mortality independent of steroid use |
| Sex | Binary 1=M 0=F | Sex differences in steroid response and ICU outcomes reported in literature |
| Vasopressors Day 1 | Binary | Haemodynamic instability marker — sicker patients more likely to receive steroids AND die |
| Intubated | Binary | Severe respiratory failure marker — independent predictor of mortality |
| Pneumonia cohort flag | Binary | Disease type is a major independent outcome driver |
| ARDS cohort flag | Binary | Disease type is a major independent outcome driver |
| Sepsis+Vaso flag | Binary | Disease type is a major independent outcome driver |

*In cohort-specific models the cohort's own flag is dropped to avoid collinearity
(e.g. in the Pneumonia subgroup, all patients have cohort_pneumonia = 1 — zero variance)*

---

## Assumption checks

| Model | Assumption | How we check it |
|---|---|---|
| Cox PH | Proportional hazards — HR is constant over time | Schoenfeld residuals plot + lifelines check_assumptions — p greater 0.05 = OK |
| Logistic | No perfect separation | Monitor convergence warnings from statsmodels |
| Quantile regression | Sufficient sample size per model | Minimum n=20 check before fitting |
| OLS | Used as sensitivity only — not primary | Compare beta to quantreg beta — large difference signals outlier influence |
