"""
stats_utils/ttest_mwu.py
═══════════════════════════════════════════════════════════════════════════════
Reusable continuous-outcome comparison utility: tests normality first
(Shapiro-Wilk), then automatically dispatches to an independent-samples
t-test (if both groups look normal) or Mann-Whitney U (if either doesn't).

NOT specific to steroids or this study — takes explicit column names as
arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.ttest_mwu import run_continuous_comparison

    result = run_continuous_comparison(
        df,
        outcome_col="VFD",
        exposure_col="exposure",
        label="Pneumonia cohort, ventilator-free days",
    )
    print(result)

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy scipy
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional

from scipy.stats import shapiro, mannwhitneyu, ttest_ind


MIN_GROUP_N_FOR_NORMALITY = 3     # scipy.stats.shapiro requires >= 3
MAX_N_FOR_SHAPIRO = 5000          # shapiro is unreliable/slow above this;
                                  # sample down rather than skip the check
MIN_GROUP_N = 3                  # minimum per-group N to attempt any test


@dataclass
class ContinuousComparisonResult:
    label: str
    test_used: str                # "t-test" or "mann-whitney-u"
    n_exposed: int
    n_comparator: int
    median_exposed: float
    iqr_exposed: tuple
    median_comparator: float
    iqr_comparator: tuple
    mean_exposed: float
    mean_comparator: float
    p_value: float
    exposed_normal: Optional[bool]
    comparator_normal: Optional[bool]
    exposed_shapiro_p: Optional[float]
    comparator_shapiro_p: Optional[float]

    def __repr__(self):
        return (
            f"ContinuousComparisonResult({self.label!r}: {self.test_used}  "
            f"p={self.p_value:.4f}  "
            f"exposed median={self.median_exposed:.1f} "
            f"[{self.iqr_exposed[0]:.1f}-{self.iqr_exposed[1]:.1f}] (N={self.n_exposed})  "
            f"comparator median={self.median_comparator:.1f} "
            f"[{self.iqr_comparator[0]:.1f}-{self.iqr_comparator[1]:.1f}] (N={self.n_comparator}))"
        )


def _test_normality(series, max_n=MAX_N_FOR_SHAPIRO, random_state=42):
    """
    Run Shapiro-Wilk on a series. Returns (is_normal, p_value), or
    (None, None) if there aren't enough points to test (< 3).
    Samples down to max_n points if the series is larger, since
    Shapiro-Wilk on very large N is both slow and over-sensitive (will
    flag trivial deviations from normality as significant).
    """
    s = series.dropna()
    if len(s) < MIN_GROUP_N_FOR_NORMALITY:
        return None, None
    if len(s) > max_n:
        s = s.sample(max_n, random_state=random_state)
    try:
        _, p = shapiro(s)
    except Exception:
        return None, None
    return (p > 0.05), p


def run_continuous_comparison(
    df,
    outcome_col,
    exposure_col="exposure",
    label="",
    min_group_n=MIN_GROUP_N,
    force_test=None,
    verbose=True,
):
    """
    Compare a continuous outcome between exposed (exposure==1) and
    comparator (exposure==0) groups. Runs Shapiro-Wilk on each group
    first; uses an independent-samples t-test only if BOTH groups look
    normal (p > 0.05), otherwise uses Mann-Whitney U.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain outcome_col and exposure_col.
    outcome_col : str
        Continuous outcome column (coerced to numeric).
    exposure_col : str
        Binary exposure column. Default "exposure".
    label : str
        Human-readable label for logging/traceability.
    min_group_n : int
        Minimum per-group N required to attempt any test.
    force_test : str, optional
        Set to "ttest" or "mwu" to skip the normality check and force a
        specific test (e.g. if a reviewer wants both reported side by
        side, or the normality check is known to be unreliable for a
        particular variable). Defaults to None (auto-select).
    verbose : bool
        Print a one-line summary.

    Returns
    -------
    ContinuousComparisonResult, or None if the comparison could not be
    run (insufficient N in either group).
    """
    sub = df.copy()
    sub["__outcome__"] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub["__exposure__"] = pd.to_numeric(sub[exposure_col], errors="coerce")
    sub = sub.dropna(subset=["__outcome__", "__exposure__"])
    sub = sub[sub["__exposure__"].isin([0, 1])]

    exposed = sub.loc[sub["__exposure__"] == 1, "__outcome__"]
    comparator = sub.loc[sub["__exposure__"] == 0, "__outcome__"]

    if len(exposed) < min_group_n or len(comparator) < min_group_n:
        if verbose:
            print(f"  [{label}] SKIPPED — exposed N={len(exposed)}, "
                  f"comparator N={len(comparator)} (need >= {min_group_n} "
                  f"each).")
        return None

    exposed_normal, exposed_p = _test_normality(exposed)
    comparator_normal, comparator_p = _test_normality(comparator)

    if force_test == "ttest":
        test_used = "t-test"
    elif force_test == "mwu":
        test_used = "mann-whitney-u"
    else:
        both_normal = bool(exposed_normal) and bool(comparator_normal)
        test_used = "t-test" if both_normal else "mann-whitney-u"

    if test_used == "t-test":
        _, p_value = ttest_ind(exposed, comparator, equal_var=False)  # Welch's
    else:
        _, p_value = mannwhitneyu(exposed, comparator, alternative="two-sided")

    result = ContinuousComparisonResult(
        label=label,
        test_used=test_used,
        n_exposed=len(exposed),
        n_comparator=len(comparator),
        median_exposed=float(np.median(exposed)),
        iqr_exposed=(float(np.percentile(exposed, 25)), float(np.percentile(exposed, 75))),
        median_comparator=float(np.median(comparator)),
        iqr_comparator=(float(np.percentile(comparator, 25)), float(np.percentile(comparator, 75))),
        mean_exposed=float(np.mean(exposed)),
        mean_comparator=float(np.mean(comparator)),
        p_value=float(p_value),
        exposed_normal=exposed_normal,
        comparator_normal=comparator_normal,
        exposed_shapiro_p=exposed_p,
        comparator_shapiro_p=comparator_p,
    )

    if verbose:
        print(f"  {result}")
        norm_str = (
            f"exposed normal={exposed_normal} (p={exposed_p:.4f})  "
            if exposed_p is not None else "exposed normal=N/A (too few points)  "
        )
        norm_str += (
            f"comparator normal={comparator_normal} (p={comparator_p:.4f})"
            if comparator_p is not None else "comparator normal=N/A (too few points)"
        )
        print(f"    Normality check: {norm_str}")

    return result


def run_continuous_comparison_multi(
    df,
    outcome_cols,
    exposure_col="exposure",
    label_prefix="",
    min_group_n=MIN_GROUP_N,
    verbose=True,
):
    """
    Convenience wrapper: run the same exposure against multiple continuous
    outcome columns in one call.

    outcome_cols : dict[str, str]
        {display_label: column_name}

    Returns a dict[str, ContinuousComparisonResult or None].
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
        results[display_label] = run_continuous_comparison(
            df, outcome_col=col, exposure_col=exposure_col,
            label=full_label, min_group_n=min_group_n, verbose=verbose,
        )
    return results


if __name__ == "__main__":
    print("stats_utils/ttest_mannwhitneyu.py loaded successfully.")