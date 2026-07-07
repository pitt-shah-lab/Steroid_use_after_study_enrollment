"""
stats_utils/boxplots_iqr.py
═══════════════════════════════════════════════════════════════════════════════
Reusable boxplot/violin plot utility for comparing the distribution of a
continuous variable between two groups, with the median and IQR labeled
directly on the plot. Pairs naturally with ttest_mwu.py — pass in that
module's p-value to have it annotated on the figure.

NOT specific to steroids or this study — takes explicit column names as
arguments.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.boxplots_iqr import plot_group_comparison
    from stats_utils.ttest_mwu import run_continuous_comparison

    stat_result = run_continuous_comparison(df, outcome_col="VFD")
    plot_group_comparison(
        df,
        outcome_col="VFD",
        exposure_col="exposure",
        exposed_label="Any Steroid After Enrollment",
        comparator_label="No Steroid",
        title="Pneumonia Cohort — Ventilator-Free Days",
        p_value=stat_result.p_value if stat_result else None,
        out_path="figures/box_pneumonia_vfd.png",
        style="violin",
    )

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy matplotlib
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MIN_GROUP_N = 3   # minimum points per group to plot at all


def _fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return None
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def plot_group_comparison(
    df,
    outcome_col,
    exposure_col="exposure",
    exposed_label="Exposed",
    comparator_label="Comparator",
    title="",
    y_label=None,
    p_value=None,
    out_path=None,
    style="box",
    exposed_color="#C0392B",
    comparator_color="#2980B9",
    min_group_n=MIN_GROUP_N,
    show_points=True,
    verbose=True,
):
    """
    Plot a box or violin comparison of a continuous outcome between two
    groups, with median [IQR] labeled under each group and an optional
    p-value annotation.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain outcome_col and exposure_col.
    outcome_col : str
        Continuous outcome column (coerced to numeric).
    exposure_col : str
        Binary exposure column. Default "exposure".
    exposed_label, comparator_label : str
        Display labels for the two groups.
    title : str
        Plot title.
    y_label : str, optional
        Y-axis label. Defaults to outcome_col if not given.
    p_value : float, optional
        If given, annotated on the plot (formatted as "<0.001" below that
        threshold). Pass the p-value from ttest_mwu.py's
        ContinuousComparisonResult.p_value.
    out_path : str, optional
        If given, saves the figure here (directory created if needed).
    style : str
        "box" for a boxplot, "violin" for a violin plot with the median
        marked.
    min_group_n : int
        Minimum points per group required to plot at all.
    show_points : bool
        If True, overlay jittered individual data points on top of the
        box/violin.
    verbose : bool
        Print a one-line summary.

    Returns
    -------
    dict with keys: n_exposed, n_comparator, fig_path (or None if
    skipped), or None if the plot could not be built (insufficient N).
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
            print(f"  [{title}] SKIPPED — exposed N={len(exposed)}, "
                  f"comparator N={len(comparator)} (need >= "
                  f"{min_group_n} each).")
        return None

    groups = [exposed.values, comparator.values]
    labels = [f"{exposed_label}\n(n={len(exposed)})",
              f"{comparator_label}\n(n={len(comparator)})"]
    colors = [exposed_color, comparator_color]

    fig, ax = plt.subplots(figsize=(6.5, 5.5), facecolor="white")

    if style == "violin":
        parts = ax.violinplot(groups, positions=[0, 1], showmedians=True, showextrema=True)
        for pc, color in zip(parts["bodies"], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
            pc.set_edgecolor("white")
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2)
        for key in ("cmins", "cmaxes", "cbars"):
            parts[key].set_color("#555555")
    else:
        bp = ax.boxplot(groups, positions=[0, 1], widths=0.5, patch_artist=True,
                         showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(2)

    if show_points:
        rng = np.random.default_rng(42)
        for i, g in enumerate(groups):
            jitter = rng.uniform(-0.08, 0.08, len(g))
            ax.scatter(i + jitter, g, s=10, alpha=0.3, color=colors[i], zorder=3)

    # Median [IQR] labels under each group. Positioned in AXES fraction
    # coordinates (not data coordinates) so they land at a fixed vertical
    # spot below the x-axis regardless of the data's y-range, and use a
    # large enough negative y to clear the two-line "label\n(n=NN)" tick
    # labels above them — a fixed pixel offset from data coordinates
    # (the previous approach) collided with those tick labels whenever
    # the y-axis range was small.
    for i, g in enumerate(groups):
        med = np.median(g)
        q1, q3 = np.percentile(g, [25, 75])
        ax.annotate(
            f"median {med:.1f} [{q1:.1f}\u2013{q3:.1f}]",
            xy=(i, 0), xycoords=("data", "axes fraction"),
            xytext=(0, -58), textcoords="offset points",
            ha="center", fontsize=8.5,
        )

    if p_value is not None:
        p_str = _fmt_p(p_value)
        if p_str is not None:
            ax.text(
                0.5, 0.97, f"p = {p_str}", transform=ax.transAxes,
                ha="center", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                          edgecolor="#AAAAAA", alpha=0.9, linewidth=0.7),
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(y_label or outcome_col, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    # Extra bottom margin so the median/IQR annotation isn't clipped
    fig.subplots_adjust(bottom=0.30)

    fig_path = None
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        fig_path = out_path
        if verbose:
            print(f"  Saved figure: {out_path}")
    plt.close(fig)

    result = {
        "n_exposed": len(exposed),
        "n_comparator": len(comparator),
        "fig_path": fig_path,
    }
    if verbose and fig_path is None:
        print(f"  [{title}] Plot built but not saved (no out_path given).")

    return result


if __name__ == "__main__":
    print("stats_utils/boxplots_iqr.py loaded successfully.")