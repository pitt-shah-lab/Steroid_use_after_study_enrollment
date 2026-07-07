# ALIR Study — Statistical Analysis Architecture
*After Study Enrollment vs No Steroid*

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

    %% ── INPUT DATA ──────────────────────────────────────────────
    DATA["ANALYSIS DATASET
    n = 296 patients
    After Study Enrollment: 138
    No Steroid: 158"]:::data

    %% ── GROUPS ──────────────────────────────────────────────────
    DATA --> COMP["COMPARISON
    After Study Enrollment vs No Steroid
    Reference group = No Steroid"]:::data

    %% ── FOUR DISEASE COHORTS ─────────────────────────────────────
    COMP --> FC["Full Cohort
    n = 296"]:::cohort
    COMP --> PN["Pneumonia
    n = 188"]:::cohort
    COMP --> AR["ARDS
    n = 130"]:::cohort
    COMP --> SV["Sepsis + Vasopressor
    n = 156"]:::cohort

    %% ── EACH COHORT RUNS THE SAME ANALYSIS TREE ─────────────────
    FC & PN & AR & SV --> TABLE1

    %% ── STEP 1: TABLE 1 ─────────────────────────────────────────
    TABLE1["TABLE 1 -- Baseline Characteristics
    Age / Sex / Vasopressors / Intubation
    Cohort membership
    Test: Mann-Whitney for continuous
    Test: Fishers exact for binary"]:::unadj

    TABLE1 --> BINARY
    TABLE1 --> CONT
    TABLE1 --> SURV

    %% ── BINARY OUTCOMES BRANCH ──────────────────────────────────
    BINARY["BINARY OUTCOMES
    ICU mortality
    30-day mortality
    60-day mortality
    90-day mortality
    180-day mortality"]:::data

    BINARY --> UNADJ_BIN["UNADJUSTED
    Chi-square or Fishers exact
    Output: OR with 95% CI
    Wilson CI for proportions"]:::unadj

    BINARY --> ADJ_LOG["ADJUSTED -- PRIMARY
    Logistic Regression
    Output: adjusted OR with 95% CI
    Covariates: Age, Sex,
    Vasopressors, Intubation,
    Cohort flags"]:::primary

    BINARY --> ADJ_COX["ADJUSTED -- PRIMARY
    Cox Proportional Hazards
    Output: adjusted HR with 95% CI
    Accounts for time-to-death
    and censoring
    Penalizer = 0.1"]:::primary

    ADJ_COX --> PHTEST["PH ASSUMPTION CHECK
    Schoenfeld residuals
    check-assumptions plot
    p greater than 0.05 = OK
    p less than 0.05 = violation"]:::check

    PHTEST --> PHOK["PH holds
    Report Cox HR
    as primary estimate"]:::secondary

    PHTEST --> PHFAIL["PH violated
    Add time-interaction term
    OR use RMST instead of HR"]:::excluded

    %% ── CONTINUOUS OUTCOMES BRANCH ──────────────────────────────
    CONT["CONTINUOUS OUTCOMES
    ICU length of stay
    Ventilator duration
    Ventilator-free days
    90-day survival time"]:::data

    CONT --> UNADJ_CONT["UNADJUSTED
    Mann-Whitney U test
    Output: median with IQR
    Non-parametric -- no
    normality assumption"]:::unadj

    CONT --> ADJ_QREG["ADJUSTED -- PRIMARY
    Quantile Regression
    Quantile = 0.5 median
    Output: adjusted median
    difference with 95% CI
    Robust to outliers"]:::primary

    CONT --> ADJ_OLS["ADJUSTED -- SENSITIVITY
    OLS Linear Regression
    Output: adjusted mean
    difference with 95% CI
    Compare to quantreg result
    to assess outlier influence"]:::secondary

    ADJ_QREG --> OUTLIER["OUTLIER CHECK
    Tukey fence: Q3 + 1.5xIQR
    Flag patients beyond fence
    Print SubjectIDs
    Compare OLS vs quantreg beta
    Large difference = OLS inflated"]:::check

    %% ── SURVIVAL BRANCH ─────────────────────────────────────────
    SURV["SURVIVAL ANALYSIS
    Time from ICU admission
    to death or censoring
    30 / 60 / 90 / 180-day
    horizons"]:::data

    SURV --> KM["UNADJUSTED
    Kaplan-Meier curves
    Log-rank test
    Greenwood CI bands
    One panel per cohort"]:::unadj

    SURV --> ADJ_COX

    %% ── OUTPUT TABLES ───────────────────────────────────────────
    UNADJ_BIN  --> OUT1["table1_after_vs_no_steroid.csv"]:::output
    ADJ_LOG    --> OUT2["after_vs_no_steroid_all_results.csv"]:::output
    ADJ_COX    --> OUT2
    UNADJ_CONT --> OUT2
    ADJ_QREG   --> OUT2
    ADJ_OLS    --> OUT2

    OUT2 --> OUT3["after_vs_no_steroid_summary_table.csv
    One row per cohort x outcome
    All estimates side by side
    Unadj OR / Logistic OR /
    Cox HR / QuantReg beta / OLS beta"]:::output

    %% ── OUTPUT FIGURES ──────────────────────────────────────────
    KM         --> FIG1["fig1_km_unadjusted.png
    KM curves with log-rank p
    One panel per cohort"]:::output

    OUTLIER    --> FIG2["fig2_outliers_boxplot_jitter.png
    Boxplot + all points
    Red stars = outliers"]:::output

    ADJ_LOG    --> FIG3["fig3_forest_all_methods.png
    Forest plot
    Unadj OR square
    Logistic OR diamond
    Cox HR circle
    All cohorts x outcomes"]:::output
    ADJ_COX    --> FIG3

    %% ── REPORTING CONVENTION ────────────────────────────────────
    OUT3 --> REPORT["REPORTING CONVENTION
    Binary: OR or HR with 95% CI and p
    Primary = Cox HR for mortality
    Continuous: median diff with 95% CI
    Primary = quantile regression beta
    All p-values two-sided
    Significance threshold p less than 0.05
    Stars: p-0.05=* / p-0.01=** / p-0.001=***"]:::data
```

---

## Method selection rationale

| Outcome type | Unadjusted | Adjusted primary | Adjusted sensitivity | Why |
|---|---|---|---|---|
| Binary mortality | Chi-sq / Fisher + OR | Cox HR | Logistic OR | Cox uses time-to-death and handles censoring |
| Continuous ICU metrics | Mann-Whitney + median | Quantile regression | OLS | ICU data is right-skewed; quantreg models median directly |
| Survival curves | Kaplan-Meier + log-rank | Cox PH | — | KM is the standard survival visualisation |

## Covariate adjustment set

| Covariate | Type | Rationale |
|---|---|---|
| Age | Continuous | Older patients have higher baseline mortality |
| Sex | Binary 1=M 0=F | Sex differences in steroid response reported in literature |
| Vasopressors Day 1 | Binary | Haemodynamic instability / shock severity marker |
| Intubated | Binary | Severe respiratory failure marker |
| Pneumonia cohort flag | Binary | Disease type drives outcome independently |
| ARDS cohort flag | Binary | Disease type drives outcome independently |
| Sepsis+Vaso flag | Binary | Disease type drives outcome independently |

*Note: in cohort-specific models the cohort's own flag is dropped to avoid collinearity*

## Assumptions checked

| Model | Assumption | Test |
|---|---|---|
| Cox PH | Proportional hazards | Schoenfeld residuals + check_assumptions |
| Logistic | No perfect separation | Convergence warnings monitored |
| Quantile reg | Sufficient sample size | n greater than 20 per model checked |
| OLS | Used as sensitivity only | Comparison to quantreg beta |