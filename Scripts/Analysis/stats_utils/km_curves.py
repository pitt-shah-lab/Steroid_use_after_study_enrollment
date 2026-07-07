"""
stats_utils/km_curves.py
═══════════════════════════════════════════════════════════════════════════════
Reusable Kaplan-Meier survival curve + log-rank test utility. Plots a
single comparison (exposed vs comparator, using a clean binary exposure
column — NOT a multi-group steroid_group column), avoiding the row
duplication pattern used for descriptive 5-group plots elsewhere.

NOT specific to steroids or this study — takes explicit column names and
group labels as arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.km_curves import run_km_comparison

    result = run_km_comparison(
        df,
        time_col="survival_time_90d_recomputed",
        event_col="event_90d_recomputed",
        exposure_col="exposure",
        exposed_label="Any Steroid After Enrollment",
        comparator_label="No Steroid",
        title="Pneumonia Cohort — 90-Day Survival",
        out_path="figures/km_pneumonia_any_after.png",
    )
    print(result.logrank_p)

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy matplotlib lifelines
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


MIN_GROUP_N = 5     # minimum patients per group to even attempt a KM fit
MIN_N_FOR_CI = 30   # minimum patients per group before showing a CI band
                    # (small-N CI bands are visually misleading / very wide)


@dataclass
class KMResult:
    label: str
    n_exposed: int
    n_comparator: int
    events_exposed: int
    events_comparator: int
    logrank_p: Optional[float]
    fig_path: Optional[str]
    warnings: list

    def __repr__(self):
        p_str = f"{self.logrank_p:.4f}" if self.logrank_p is not None else "N/A"
        return (
            f"KMResult({self.label!r}: logrank p={p_str}  "
            f"exposed N={self.n_exposed} (events={self.events_exposed})  "
            f"comparator N={self.n_comparator} (events={self.events_comparator}))"
        )


def run_km_comparison(
    df,
    time_col,
    event_col,
    exposure_col="exposure",
    exposed_label="Exposed",
    comparator_label="Comparator",
    title="",
    out_path=None,
    min_group_n=MIN_GROUP_N,
    min_n_for_ci=MIN_N_FOR_CI,
    exposed_color="#C0392B",
    comparator_color="#2980B9",
    verbose=True,
):
    """
    Fit and plot a 2-group Kaplan-Meier comparison with log-rank test.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain time_col, event_col, exposure_col. exposure_col
        should be a clean 0/1 column (1=exposed, 0=comparator); rows with
        any other value (including NaN) are dropped before fitting — this
        function does not know or care what produced the exposure column.
    time_col, event_col : str
        Survival time and event indicator columns.
    exposure_col : str
        Binary exposure column. Default "exposure" matches
        data_loader.py's convention.
    exposed_label, comparator_label : str
        Display labels for the two curves/legend entries.
    title : str
        Plot title.
    out_path : str, optional
        If given, saves the figure here (directory created if needed). If
        None, the figure is still built and returned via plt.gcf() context
        but not saved — caller can save it themselves if needed.
    min_group_n : int
        Minimum patients in a group to plot its curve at all.
    min_n_for_ci : int
        Minimum patients in a group before a shaded 95% CI band is drawn
        (small-N CI bands are wide enough to be visually misleading).
    verbose : bool
        Print a one-line summary.
    """
    if not HAS_LIFELINES:
        if verbose:
            print(f"  [{title}] SKIPPED — lifelines not installed.")
        return None

    sub = df.copy()
    sub["__time__"] = pd.to_numeric(sub[time_col], errors="coerce")
    sub["__event__"] = pd.to_numeric(sub[event_col], errors="coerce")
    sub["__exposure__"] = pd.to_numeric(sub[exposure_col], errors="coerce")
    sub = sub.dropna(subset=["__time__", "__event__", "__exposure__"])
    sub = sub[sub["__exposure__"].isin([0, 1])]

    exposed = sub[sub["__exposure__"] == 1]
    comparator = sub[sub["__exposure__"] == 0]

    warnings_list = []
    if len(exposed) < min_group_n:
        warnings_list.append(
            f"Exposed group N={len(exposed)} < {min_group_n} — too small to plot reliably."
        )
    if len(comparator) < min_group_n:
        warnings_list.append(
            f"Comparator group N={len(comparator)} < {min_group_n} — too small to plot reliably."
        )
    if warnings_list:
        if verbose:
            print(f"  [{title}] SKIPPED:")
            for w in warnings_list:
                print(f"    ⚠️  {w}")
        return KMResult(
            label=title, n_exposed=len(exposed), n_comparator=len(comparator),
            events_exposed=int(exposed["__event__"].sum()) if len(exposed) else 0,
            events_comparator=int(comparator["__event__"].sum()) if len(comparator) else 0,
            logrank_p=None, fig_path=None, warnings=warnings_list,
        )

    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor="white")

    for grp_df, grp_label, color in [
        (exposed, exposed_label, exposed_color),
        (comparator, comparator_label, comparator_color),
    ]:
        kmf = KaplanMeierFitter()
        kmf.fit(
            grp_df["__time__"], event_observed=grp_df["__event__"],
            label=f"{grp_label} (n={len(grp_df)})",
        )
        show_ci = len(grp_df) >= min_n_for_ci
        kmf.plot_survival_function(ax=ax, color=color, ci_show=False, linewidth=2.6)
        if show_ci:
            ci = kmf.confidence_interval_survival_function_
            ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1],
                             color=color, alpha=0.12, linewidth=0)

    lr = logrank_test(
        exposed["__time__"], comparator["__time__"],
        event_observed_A=exposed["__event__"],
        event_observed_B=comparator["__event__"],
    )
    logrank_p = lr.p_value

    p_display = "<0.001" if logrank_p < 0.001 else f"{logrank_p:.3f}"
    ax.text(
        0.97, 0.97, f"Log-rank p = {p_display}",
        transform=ax.transAxes, fontsize=10, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                  edgecolor="#AAAAAA", alpha=0.92, linewidth=0.8),
    )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9, loc="lower left", framealpha=0.85)
    fig.tight_layout()

    fig_path = None
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        fig_path = out_path
        if verbose:
            print(f"  Saved figure: {out_path}")
    plt.close(fig)

    result = KMResult(
        label=title,
        n_exposed=len(exposed),
        n_comparator=len(comparator),
        events_exposed=int(exposed["__event__"].sum()),
        events_comparator=int(comparator["__event__"].sum()),
        logrank_p=logrank_p,
        fig_path=fig_path,
        warnings=warnings_list,
    )

    if verbose:
        print(f"  {result}")

    return result


if __name__ == "__main__":
    print("stats_utils/km_curves.py loaded successfully.")