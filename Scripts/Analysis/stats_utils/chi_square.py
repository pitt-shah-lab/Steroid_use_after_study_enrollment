"""
stats_utils/chi_square.py
═══════════════════════════════════════════════════════════════════════════════
Reusable chi-square test utility for comparing a binary outcome between two
groups, with AUTOMATIC fallback to Fisher's exact test when any expected
cell count is below 5 (the standard threshold below which chi-square
becomes unreliable).

NOT specific to steroids or this study — takes explicit column names as
arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.chi_square import run_chi_square_test

    result = run_chi_square_test(
        df,
        outcome_col="event_90d",
        exposure_col="exposure",
        label="Pneumonia cohort, 90-day mortality",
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

from scipy.stats import chi2_contingency, fisher_exact


MIN_EXPECTED_CELL = 5   # below this, fall back to Fisher's exact
MIN_N = 4               # minimum total N to attempt any test at all


@dataclass
class ChiSquareResult:
    label: str
    test_used: str            # "chi-square" or "fisher_exact"
    n_exposed: int
    n_comparator: int
    events_exposed: int
    events_comparator: int
    pct_exposed: float
    pct_comparator: float
    p_value: float
    min_expected_cell: float
    contingency_table: list

    def __repr__(self):
        return (
            f"ChiSquareResult({self.label!r}: {self.test_used}  "
            f"p={self.p_value:.4f}  "
            f"exposed {self.events_exposed}/{self.n_exposed} "
            f"({self.pct_exposed:.1f}%)  "
            f"comparator {self.events_comparator}/{self.n_comparator} "
            f"({self.pct_comparator:.1f}%)  "
            f"min_expected_cell={self.min_expected_cell:.1f})"
        )


def run_chi_square_test(
    df,
    outcome_col,
    exposure_col="exposure",
    label="",
    min_expected_cell=MIN_EXPECTED_CELL,
    min_n=MIN_N,
    verbose=True,
):
    """
    Compare a binary outcome between exposed (exposure==1) and comparator
    (exposure==0) groups using chi-square, automatically falling back to
    Fisher's exact test if any expected cell count is below
    min_expected_cell.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain outcome_col and exposure_col. exposure_col should
        already be a clean 0/1 column (e.g. from data_loader.py).
    outcome_col : str
        Binary outcome column (coerced to numeric; treated as 0/1).
    exposure_col : str
        Binary exposure column. Default "exposure".
    label : str
        Human-readable label, used in print statements and stored on the
        result.
    min_expected_cell : float
        Threshold below which Fisher's exact is used instead of
        chi-square.
    min_n : int
        Minimum total complete-case N required to attempt any test.
    verbose : bool
        Print a one-line summary.

    Returns
    -------
    ChiSquareResult, or None if the test could not be run (insufficient N
    or no variation in outcome/exposure).
    """
    sub = df.copy()
    sub["__outcome__"] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub["__exposure__"] = pd.to_numeric(sub[exposure_col], errors="coerce")
    sub = sub.dropna(subset=["__outcome__", "__exposure__"])
    sub = sub[sub["__exposure__"].isin([0, 1])]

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

    exposed = sub[sub["__exposure__"] == 1]
    comparator = sub[sub["__exposure__"] == 0]

    k1, n1 = int(exposed["__outcome__"].sum()), len(exposed)
    k2, n2 = int(comparator["__outcome__"].sum()), len(comparator)

    table = [[k1, n1 - k1], [k2, n2 - k2]]

    chi2_stat, chi2_p, dof, expected = chi2_contingency(table)
    min_expected = float(np.min(expected))

    if min_expected < min_expected_cell:
        test_used = "fisher_exact"
        _, p_value = fisher_exact(table)
    else:
        test_used = "chi-square"
        p_value = chi2_p

    result = ChiSquareResult(
        label=label,
        test_used=test_used,
        n_exposed=n1,
        n_comparator=n2,
        events_exposed=k1,
        events_comparator=k2,
        pct_exposed=(k1 / n1 * 100) if n1 > 0 else np.nan,
        pct_comparator=(k2 / n2 * 100) if n2 > 0 else np.nan,
        p_value=p_value,
        min_expected_cell=min_expected,
        contingency_table=table,
    )

    if verbose:
        print(f"  {result}")
        if test_used == "fisher_exact":
            print(f"    (auto-switched to Fisher's exact: min expected "
                  f"cell {min_expected:.1f} < {min_expected_cell})")

    return result


def run_chi_square_multi(
    df,
    outcome_cols,
    exposure_col="exposure",
    label_prefix="",
    min_expected_cell=MIN_EXPECTED_CELL,
    min_n=MIN_N,
    verbose=True,
):
    """
    Convenience wrapper: run the same exposure against multiple binary
    outcome columns in one call.

    outcome_cols : dict[str, str]
        {display_label: column_name}

    Returns a dict[str, ChiSquareResult or None], keyed by display_label.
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
        results[display_label] = run_chi_square_test(
            df, outcome_col=col, exposure_col=exposure_col,
            label=full_label, min_expected_cell=min_expected_cell,
            min_n=min_n, verbose=verbose,
        )
    return results


if __name__ == "__main__":
    print("stats_utils/chi_square.py loaded successfully.")