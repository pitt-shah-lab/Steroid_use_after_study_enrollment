"""
stats_utils/cox_ph.py
═══════════════════════════════════════════════════════════════════════════════
Reusable Cox proportional hazards regression utility: unadjusted +
adjusted hazard ratios for a survival-time outcome vs a binary exposure,
with the same EPV (events-per-variable) check used in regression.py, PLUS
a Schoenfeld residual test of the proportional-hazards ASSUMPTION itself
(matching the methodology already specified in this study's methodology
diagram, but — like the EPV check — never actually implemented in the
original pipeline's code).

NOT specific to steroids or this study — takes explicit column names as
arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.cox_ph import run_cox_regression

    result = run_cox_regression(
        df,
        time_col="survival_time_90d",
        event_col="event_90d",
        exposure_col="exposure",
        covariate_cols=["sex_female", "Age", "BMI", "HistDiabetes", "HistCOPD"],
        label="Pneumonia cohort, 90-day survival",
    )
    print(result)
    print(result.ph_assumption_held)

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy lifelines
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

try:
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


MIN_EPV = 10
MIN_N = 20
PH_TEST_ALPHA = 0.05   # PH assumption considered violated if p < this


@dataclass
class CoxResult:
    label: str
    n: int
    n_events: int
    n_predictors: int
    epv: float
    epv_adequate: bool
    exposure_hr: float
    exposure_ci_lo: float
    exposure_ci_hi: float
    exposure_p: float
    covariates_used: List[str]
    full_table: pd.DataFrame
    ph_assumption_held: Optional[bool]
    ph_test_p: Optional[float]
    warnings: List[str] = field(default_factory=list)

    def __repr__(self):
        flag = "" if self.epv_adequate else "  ⚠️ EPV < 10 — HYPOTHESIS-GENERATING ONLY"
        ph_flag = ""
        if self.ph_assumption_held is False:
            ph_flag = "  ⚠️ PH ASSUMPTION VIOLATED"
        elif self.ph_assumption_held is None:
            ph_flag = "  (PH assumption not tested)"
        return (
            f"CoxResult({self.label!r}: "
            f"HR={self.exposure_hr:.2f} "
            f"[{self.exposure_ci_lo:.2f}-{self.exposure_ci_hi:.2f}] "
            f"p={self.exposure_p:.4f}  N={self.n}  events={self.n_events}  "
            f"EPV={self.epv:.1f}{flag}{ph_flag})"
        )


def run_cox_regression(
    df,
    time_col,
    event_col,
    exposure_col="exposure",
    covariate_cols=None,
    label="",
    min_epv=MIN_EPV,
    min_n=MIN_N,
    test_ph_assumption=True,
    ph_test_alpha=PH_TEST_ALPHA,
    verbose=True,
):
    """
    Run a Cox proportional hazards regression of (time_col, event_col) on
    exposure_col (+ optional covariate_cols). Returns a CoxResult, or None
    if the model could not be fit.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain time_col, event_col, exposure_col.
    time_col : str
        Survival/follow-up time column (coerced to numeric; clipped to a
        minimum of 0.5 to avoid zero-duration issues, matching the
        original pipeline's convention).
    event_col : str
        Binary event indicator (1=event occurred, 0=censored).
    exposure_col : str
        Binary exposure column. Default "exposure".
    covariate_cols : list of str, optional
        Additional predictors for the adjusted model.
    label : str
        Human-readable label for logging/traceability.
    min_epv : float
        Events-per-variable threshold below which epv_adequate is False.
    min_n : int
        Minimum complete-case sample size required to attempt a fit.
    test_ph_assumption : bool
        If True, run a Schoenfeld-residual-based test of the proportional
        hazards assumption (lifelines' proportional_hazard_test) after
        fitting. If the assumption is violated (p < ph_test_alpha for any
        term), ph_assumption_held is set to False and a warning is
        printed/stored — the HR is still returned, since the original
        methodology diagram treats a PH violation as a flag to consider
        stratification/time-varying terms, not as grounds to discard the
        result outright.
    ph_test_alpha : float
        Significance threshold for the PH assumption test.
    verbose : bool
        Print a one-line summary.
    """
    if not HAS_LIFELINES:
        if verbose:
            print(f"  [{label}] SKIPPED — lifelines not installed.")
        return None

    covariate_cols = covariate_cols or []
    sub = df.copy()
    sub["__time__"] = pd.to_numeric(sub[time_col], errors="coerce")
    sub["__event__"] = pd.to_numeric(sub[event_col], errors="coerce")
    sub["__exposure__"] = pd.to_numeric(sub[exposure_col], errors="coerce")

    missing_covariates = [c for c in covariate_cols if c not in sub.columns]
    if missing_covariates and verbose:
        print(f"  [{label}] ⚠️  Requested covariate(s) not found in df, "
              f"will be skipped: {missing_covariates}")
    covariate_cols = [c for c in covariate_cols if c in sub.columns]
    for c in covariate_cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")

    keep_cols = ["__time__", "__event__", "__exposure__"] + covariate_cols
    sub = sub[keep_cols].dropna()
    sub = sub[sub["__exposure__"].isin([0, 1])]
    sub["__time__"] = sub["__time__"].clip(lower=0.5)

    n = len(sub)
    if n < min_n:
        if verbose:
            print(f"  [{label}] SKIPPED — only {n} complete rows "
                  f"(need >= {min_n}).")
        return None
    if sub["__exposure__"].nunique() < 2:
        if verbose:
            print(f"  [{label}] SKIPPED — exposure has no variation "
                  f"after dropping NaNs (N={n}).")
        return None
    if sub["__event__"].sum() == 0:
        if verbose:
            print(f"  [{label}] SKIPPED — zero events after dropping "
                  f"NaNs (N={n}); cannot fit a Cox model with no events.")
        return None

    predictors = ["__exposure__"] + covariate_cols
    n_events = int(sub["__event__"].sum())
    n_predictors = len(predictors)
    epv = n_events / n_predictors if n_predictors > 0 else np.inf
    epv_adequate = epv >= min_epv

    warnings_list = []
    if not epv_adequate:
        warnings_list.append(
            f"EPV={epv:.1f} < {min_epv} — results are HYPOTHESIS-GENERATING "
            f"ONLY, not confirmatory."
        )

    fit_cols = ["__time__", "__event__"] + predictors
    try:
        cpf = CoxPHFitter()
        cpf.fit(sub[fit_cols], duration_col="__time__", event_col="__event__")
    except Exception as e:
        if verbose:
            print(f"  [{label}] FAILED to fit: {e}")
        return None

    rows = []
    for var in predictors:
        coef = cpf.summary.loc[var, "coef"]
        lo = cpf.summary.loc[var, "coef lower 95%"]
        hi = cpf.summary.loc[var, "coef upper 95%"]
        pval = cpf.summary.loc[var, "p"]
        display_name = "exposure" if var == "__exposure__" else var
        rows.append({
            "Variable": display_name,
            "HR"      : np.exp(coef),
            "CI_lo"   : np.exp(lo),
            "CI_hi"   : np.exp(hi),
            "p_value" : pval,
        })
    full_table = pd.DataFrame(rows)
    exp_row = full_table[full_table["Variable"] == "exposure"].iloc[0]

    ph_assumption_held = None
    ph_test_p = None
    if test_ph_assumption:
        try:
            ph_test = proportional_hazard_test(cpf, sub[fit_cols], time_transform="rank")
            ph_p_values = ph_test.summary["p"]
            ph_test_p = float(ph_p_values.min())
            ph_assumption_held = bool(ph_test_p >= ph_test_alpha)
            if not ph_assumption_held:
                warnings_list.append(
                    f"Proportional hazards assumption VIOLATED "
                    f"(min Schoenfeld p={ph_test_p:.4f} < {ph_test_alpha}) "
                    f"for at least one term. Consider stratification or a "
                    f"time-varying coefficient — HR is still reported but "
                    f"may not be a valid single summary across follow-up."
                )
        except Exception as e:
            if verbose:
                print(f"    ⚠️  PH assumption test failed to run: {e}")

    result = CoxResult(
        label=label,
        n=n,
        n_events=n_events,
        n_predictors=n_predictors,
        epv=epv,
        epv_adequate=epv_adequate,
        exposure_hr=exp_row["HR"],
        exposure_ci_lo=exp_row["CI_lo"],
        exposure_ci_hi=exp_row["CI_hi"],
        exposure_p=exp_row["p_value"],
        covariates_used=covariate_cols,
        full_table=full_table,
        ph_assumption_held=ph_assumption_held,
        ph_test_p=ph_test_p,
        warnings=warnings_list,
    )

    if verbose:
        print(f"  {result}")
        for w in warnings_list:
            print(f"    ⚠️  {w}")

    return result


def run_cox_regression_multi(
    df,
    time_col,
    event_cols,
    exposure_col="exposure",
    covariate_cols=None,
    label_prefix="",
    min_epv=MIN_EPV,
    min_n=MIN_N,
    verbose=True,
):
    """
    Convenience wrapper for running the same exposure/time column against
    multiple event-indicator columns (rarely needed since most studies
    have one survival outcome, but included for symmetry with the other
    *_multi() helpers).

    event_cols : dict[str, str]
        {display_label: column_name}
    """
    results = {}
    for display_label, col in event_cols.items():
        if col not in df.columns:
            if verbose:
                print(f"  [{label_prefix} {display_label}] SKIPPED — "
                      f"column {col!r} not in dataframe.")
            results[display_label] = None
            continue
        full_label = f"{label_prefix} {display_label}".strip()
        results[display_label] = run_cox_regression(
            df, time_col=time_col, event_col=col, exposure_col=exposure_col,
            covariate_cols=covariate_cols, label=full_label,
            min_epv=min_epv, min_n=min_n, verbose=verbose,
        )
    return results


if __name__ == "__main__":
    print("stats_utils/cox_ph.py loaded successfully.")