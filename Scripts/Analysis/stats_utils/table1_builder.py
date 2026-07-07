"""
stats_utils/table1_builder.py
═══════════════════════════════════════════════════════════════════════════════
Builds the row data for eTable 2 (patient characteristics, "Table 1").
Computes median [IQR] for continuous variables and n (%) for binary
variables, with a Mann-Whitney U or chi-square p-value for each.

NOT specific to steroids — takes explicit column name dicts as arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.table1_builder import build_table1_rows

    rows = build_table1_rows(
        df,
        continuous_cols={"Age (years)": "Age", "BMI": "BMI"},
        binary_cols={"Female sex": "sex_female", "Diabetes": "HistDiabetes"},
        label_prefix="Pneumonia",
    )
    # rows is a list of dicts ready for build_characteristics_table()

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy scipy
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact


def _mwu_p(a, b):
    a = a.dropna().values
    b = b.dropna().values
    if len(a) < 3 or len(b) < 3:
        return None
    try:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except Exception:
        return None


def _chi_p(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return None
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    try:
        _, p, _, expected = chi2_contingency(table)
        if np.min(expected) < 5:
            _, p = fisher_exact(table)
        return float(p)
    except Exception:
        return None


def build_table1_rows(
    df,
    continuous_cols,
    binary_cols,
    exposure_col="exposure",
    label_prefix="",
    verbose=True,
):
    """
    Build a list of row dicts for build_characteristics_table().

    Parameters
    ----------
    df : pd.DataFrame
        Must contain exposure_col (0/1) and all columns listed in
        continuous_cols and binary_cols.
    continuous_cols : dict[str, str]
        {display_label: column_name} for continuous variables.
        Reported as median (Q1, Q3).
    binary_cols : dict[str, str]
        {display_label: column_name} for binary 0/1 variables.
        Reported as n (%).
    exposure_col : str
        Binary exposure column. Default "exposure".
    label_prefix : str
        Prepended to log messages for traceability.
    verbose : bool
        Print a summary line per variable.

    Returns
    -------
    list of dict — each dict is either:
        {"category": "<section heading>"}              — section divider
        {"variable": "...", "exposed_value": "...",
         "comparator_value": "...", "p_value": float or None}
    """
    sub = df.copy()
    sub[exposure_col] = pd.to_numeric(sub[exposure_col], errors="coerce")
    sub = sub[sub[exposure_col].isin([0, 1])]

    exposed    = sub[sub[exposure_col] == 1]
    comparator = sub[sub[exposure_col] == 0]

    rows = []

    # ── N row ──────────────────────────────────────────────────────────────────
    rows.append({
        "variable"         : "N",
        "exposed_value"    : str(len(exposed)),
        "comparator_value" : str(len(comparator)),
        "p_value"          : None,
    })

    # ── Continuous variables ───────────────────────────────────────────────────
    if continuous_cols:
        rows.append({"category": "Continuous variables — median (Q1, Q3)"})

    for label, col in continuous_cols.items():
        if col not in sub.columns:
            if verbose:
                print(f"  [{label_prefix} {label}] SKIPPED — column {col!r} not found.")
            continue

        e_vals = pd.to_numeric(exposed[col],    errors="coerce").dropna()
        c_vals = pd.to_numeric(comparator[col], errors="coerce").dropna()

        def fmt_median_iqr(vals):
            if len(vals) == 0:
                return "—"
            med = np.median(vals)
            q1  = np.percentile(vals, 25)
            q3  = np.percentile(vals, 75)
            return f"{med:.1f} ({q1:.1f}, {q3:.1f})"

        p = _mwu_p(e_vals, c_vals)

        rows.append({
            "variable"         : label,
            "exposed_value"    : fmt_median_iqr(e_vals),
            "comparator_value" : fmt_median_iqr(c_vals),
            "p_value"          : p,
        })
        if verbose:
            print(f"  [{label_prefix}] {label}: "
                  f"exposed {fmt_median_iqr(e_vals)}  "
                  f"comparator {fmt_median_iqr(c_vals)}  "
                  f"p={p:.4f}" if p else f"  p=N/A")

    # ── Binary variables ───────────────────────────────────────────────────────
    if binary_cols:
        rows.append({"category": "Binary variables — n (%)"})

    for label, col in binary_cols.items():
        if col not in sub.columns:
            if verbose:
                print(f"  [{label_prefix} {label}] SKIPPED — column {col!r} not found.")
            continue

        e_col = pd.to_numeric(exposed[col],    errors="coerce")
        c_col = pd.to_numeric(comparator[col], errors="coerce")

        k1 = int(e_col.sum(skipna=True))
        n1 = int(e_col.notna().sum())
        k2 = int(c_col.sum(skipna=True))
        n2 = int(c_col.notna().sum())

        e_str = f"{k1} ({k1/n1*100:.1f}%)" if n1 > 0 else "—"
        c_str = f"{k2} ({k2/n2*100:.1f}%)" if n2 > 0 else "—"
        p     = _chi_p(k1, n1, k2, n2)

        rows.append({
            "variable"         : label,
            "exposed_value"    : e_str,
            "comparator_value" : c_str,
            "p_value"          : p,
        })
        if verbose:
            print(f"  [{label_prefix}] {label}: "
                  f"exposed {e_str}  comparator {c_str}  "
                  f"p={p:.4f}" if p else f"  p=N/A")

    return rows


if __name__ == "__main__":
    print("stats_utils/table1_builder.py loaded successfully.")