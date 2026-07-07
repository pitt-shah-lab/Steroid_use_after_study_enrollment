"""
stats_utils/regression.py
═══════════════════════════════════════════════════════════════════════════════
Reusable logistic regression utility: unadjusted + adjusted odds ratios for
a binary outcome vs a binary exposure, with optional covariates.

NOT specific to steroids or this study — takes explicit column names as
arguments. Reusable on any binary-exposure / binary-outcome question.

KEY ADDITION vs the original pipeline's run_logistic(): an explicit
EVENTS-PER-VARIABLE (EPV) check. The original pipeline's own methodology
diagram (stats_method.py) documents "EPV >= 10" as a required check before
trusting a Cox/logistic model, flagging EPV < 10 results as
"hypothesis-generating only" — but the actual regression code never
implemented that check. This module does.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.regression import run_logistic_regression

    result = run_logistic_regression(
        df,
        outcome_col="event_90d",
        exposure_col="exposure",
        covariate_cols=["sex_female", "Age", "BMI", "HistDiabetes", "HistCOPD"],
        label="Pneumonia cohort, 90-day mortality",
    )

    if result is not None:
        print(result.exposure_or, result.exposure_ci_lo, result.exposure_ci_hi)
        print(result.epv, result.epv_adequate)

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy statsmodels
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


MIN_EPV = 10            # events-per-variable threshold below which results
                        # are flagged as hypothesis-generating only
MIN_N   = 20            # minimum sample size to even attempt a fit


@dataclass
class LogisticResult:
    """Container for a single logistic regression's results. One row per
    predictor is available in `full_table`; `exposure_*` fields are
    convenience accessors for the exposure term specifically, since that's
    almost always what the caller actually wants."""
    label: str
    n: int
    n_events: int
    n_predictors: int
    epv: float
    epv_adequate: bool
    exposure_or: float
    exposure_ci_lo: float
    exposure_ci_hi: float
    exposure_p: float
    covariates_used: List[str]
    full_table: pd.DataFrame
    warnings: List[str] = field(default_factory=list)

    def __repr__(self):
        flag = "" if self.epv_adequate else "  ⚠️ EPV < 10 — HYPOTHESIS-GENERATING ONLY"
        return (
            f"LogisticResult({self.label!r}: "
            f"OR={self.exposure_or:.2f} "
            f"[{self.exposure_ci_lo:.2f}-{self.exposure_ci_hi:.2f}] "
            f"p={self.exposure_p:.4f}  N={self.n}  events={self.n_events}  "
            f"EPV={self.epv:.1f}{flag})"
        )


def run_logistic_regression(
    df,
    outcome_col,
    exposure_col="exposure",
    covariate_cols=None,
    label="",
    min_epv=MIN_EPV,
    min_n=MIN_N,
    verbose=True,
):
    """
    Run a logistic regression of outcome_col on exposure_col (+ optional
    covariate_cols). Returns a LogisticResult, or None if the model could
    not be fit (insufficient sample size, no variation in outcome/exposure,
    or a statsmodels fitting error).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain outcome_col and exposure_col. exposure_col should
        already be a clean 0/1 column (e.g. from data_loader.py) — this
        function does NOT derive exposure from steroid_group or any other
        study-specific column; that's deliberately out of scope here so
        this module stays reusable.
    outcome_col : str
        Binary outcome column name (will be coerced to numeric).
    exposure_col : str
        Binary exposure column name. Default "exposure" matches
        data_loader.py's convention.
    covariate_cols : list of str, optional
        Additional predictors for the adjusted model. Pass None or [] for
        an unadjusted model.
    label : str
        Human-readable label for this run, used in print statements and
        stored on the result for traceability.
    min_epv : float
        Events-per-variable threshold below which epv_adequate is False
        and a warning is printed/stored.
    min_n : int
        Minimum sample size (after dropping NaNs) required to attempt a
        fit at all.
    verbose : bool
        Print a one-line summary of the fitted model.
    """
    if not HAS_STATSMODELS:
        if verbose:
            print(f"  [{label}] SKIPPED — statsmodels not installed.")
        return None

    covariate_cols = covariate_cols or []
    sub = df.copy()
    sub["__outcome__"] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub["__exposure__"] = pd.to_numeric(sub[exposure_col], errors="coerce")

    keep_cols = ["__outcome__", "__exposure__"] + covariate_cols
    for c in covariate_cols:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    missing_covariates = [c for c in covariate_cols if c not in sub.columns]
    if missing_covariates and verbose:
        print(f"  [{label}] ⚠️  Requested covariate(s) not found in df, "
              f"will be skipped: {missing_covariates}")
    covariate_cols = [c for c in covariate_cols if c in sub.columns]
    keep_cols = ["__outcome__", "__exposure__"] + covariate_cols

    sub = sub[keep_cols].dropna()

    n = len(sub)
    if n < min_n:
        if verbose:
            print(f"  [{label}] SKIPPED — only {n} complete rows "
                  f"(need >= {min_n}).")
        return None
    if sub["__outcome__"].nunique() < 2:
        if verbose:
            print(f"  [{label}] SKIPPED — outcome has no variation "
                  f"after dropping NaNs (N={n}).")
        return None
    if sub["__exposure__"].nunique() < 2:
        if verbose:
            print(f"  [{label}] SKIPPED — exposure has no variation "
                  f"after dropping NaNs (N={n}).")
        return None

    predictors = ["__exposure__"] + covariate_cols
    n_events = int(sub["__outcome__"].sum())
    n_predictors = len(predictors)
    epv = n_events / n_predictors if n_predictors > 0 else np.inf
    epv_adequate = epv >= min_epv

    warnings_list = []
    if not epv_adequate:
        warnings_list.append(
            f"EPV={epv:.1f} < {min_epv} — results are HYPOTHESIS-GENERATING "
            f"ONLY, not confirmatory. Consider reducing covariates or "
            f"combining cohorts."
        )

    try:
        X = sm.add_constant(sub[predictors])
        model = sm.Logit(sub["__outcome__"], X).fit(disp=0)
    except Exception as e:
        if verbose:
            print(f"  [{label}] FAILED to fit: {e}")
        return None

    rows = []
    for var in predictors:
        coef = model.params[var]
        se   = model.bse[var]
        pval = model.pvalues[var]
        lo   = coef - 1.96 * se
        hi   = coef + 1.96 * se
        display_name = "exposure" if var == "__exposure__" else var
        rows.append({
            "Variable": display_name,
            "OR"      : np.exp(coef),
            "CI_lo"   : np.exp(lo),
            "CI_hi"   : np.exp(hi),
            "p_value" : pval,
        })
    full_table = pd.DataFrame(rows)
    exp_row = full_table[full_table["Variable"] == "exposure"].iloc[0]

    result = LogisticResult(
        label=label,
        n=n,
        n_events=n_events,
        n_predictors=n_predictors,
        epv=epv,
        epv_adequate=epv_adequate,
        exposure_or=exp_row["OR"],
        exposure_ci_lo=exp_row["CI_lo"],
        exposure_ci_hi=exp_row["CI_hi"],
        exposure_p=exp_row["p_value"],
        covariates_used=covariate_cols,
        full_table=full_table,
        warnings=warnings_list,
    )

    if verbose:
        print(f"  {result}")
        for w in warnings_list:
            print(f"    ⚠️  {w}")

    return result


def run_logistic_regression_multi(
    df,
    outcome_cols,
    exposure_col="exposure",
    covariate_cols=None,
    label_prefix="",
    min_epv=MIN_EPV,
    min_n=MIN_N,
    verbose=True,
):
    """
    Convenience wrapper: run the same exposure/covariates against multiple
    outcome columns (e.g. ICU/30d/60d/90d/180d mortality) in one call.

    outcome_cols : dict[str, str]
        {display_label: column_name}, e.g.
        {"90-day mortality": "event_90d_recomputed"}

    Returns a dict[str, LogisticResult or None], keyed by display_label.
    """
    results = {}
    for display_label, col in outcome_cols.items():
        if col not in df.columns:
            if verbose:
                print(f"  [{label_prefix} {display_label}] SKIPPED — "
                      f"column {col!r} not in dataframe.")
            results[display_label] = None
            continue
        full_label = f"{label_prefix} {display_label}".strip()
        results[display_label] = run_logistic_regression(
            df, outcome_col=col, exposure_col=exposure_col,
            covariate_cols=covariate_cols, label=full_label,
            min_epv=min_epv, min_n=min_n, verbose=verbose,
        )
    return results


if __name__ == "__main__":
    print("stats_utils/regression.py has loaded successfully :D")