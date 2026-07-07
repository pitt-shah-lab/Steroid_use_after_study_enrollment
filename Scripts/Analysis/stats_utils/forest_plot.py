"""
stats_utils/forest_plot.py
═══════════════════════════════════════════════════════════════════════════════
Reusable forest plot for logistic regression (OR) or Cox PH (HR) results.
One panel per cohort, one row per outcome, unadjusted and adjusted side
by side. The null line is drawn at 1.0. EPV-inadequate results are shown
with a hollow marker and labelled with a dagger.

NOT specific to steroids — takes the same results_by_cohort dict produced
by the run scripts.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.forest_plot import plot_forest

    plot_forest(
        results_by_cohort=logistic_rows_by_cohort,
        out_path="figures/forest_logistic_or.png",
        effect_label="OR",
        null_value=1.0,
        title="Logistic Regression: Any Steroid After Enrollment vs No Steroid",
    )

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy matplotlib
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# Colours
COLOR_UNADJ  = "#2980B9"   # blue  — unadjusted
COLOR_ADJ    = "#C0392B"   # red   — adjusted
COLOR_NULL   = "#888888"   # gray  — null line
COLOR_SIG_BG = "#FFF9DB"   # pale yellow — significant result highlight


def plot_forest(
    results_by_cohort,
    out_path,
    effect_label="OR",
    null_value=1.0,
    title="",
    log_scale=True,
    figsize_per_cohort=(7, None),
    verbose=True,
):
    """
    Plot a forest plot from results_by_cohort.

    Parameters
    ----------
    results_by_cohort : dict[str, list[dict]]
        {cohort_name: [rows]} where each row has keys:
            outcome, model, effect, ci_lo, ci_hi, p_value,
            n, n_events, epv_adequate (optional, default True)
        This is exactly the format produced by logistic_result_to_row()
        and cox_result_to_row() in publication_tables.py.
    out_path : str
        Where to save the PNG figure.
    effect_label : str
        "OR" or "HR" — used in axis label and legend.
    null_value : float
        Where to draw the null line (1.0 for OR/HR).
    log_scale : bool
        If True, x-axis is log scale (standard for OR/HR plots).
    figsize_per_cohort : tuple
        (width, height_per_row). Height is auto-calculated if None.
    verbose : bool
        Print save path.
    """
    cohorts = [c for c, rows in results_by_cohort.items() if rows]
    if not cohorts:
        if verbose:
            print(f"  [forest_plot] SKIPPED — no results to plot.")
        return None

    n_cohorts = len(cohorts)
    fig_w     = figsize_per_cohort[0]

    # ── One subplot per cohort ─────────────────────────────────────────────────
    fig, axes = plt.subplots(
        1, n_cohorts,
        figsize=(fig_w * n_cohorts, None or 1),  # height set below
        squeeze=False,
    )
    plt.close(fig)  # rebuild with proper height

    # Calculate max rows across cohorts to set a consistent height
    max_rows = max(
        len([r for r in rows if r.get("model", "") == "Unadjusted"])
        for rows in results_by_cohort.values() if rows
    )
    row_height = 0.55
    fig_h      = max(4, max_rows * row_height * 2 + 2)

    fig, axes = plt.subplots(
        1, n_cohorts,
        figsize=(fig_w * n_cohorts, fig_h),
        squeeze=False,
        facecolor="white",
    )

    for ax_idx, cohort_name in enumerate(cohorts):
        ax   = axes[0][ax_idx]
        rows = results_by_cohort[cohort_name]

        # Separate unadjusted and adjusted rows, paired by outcome
        unadj_rows = [r for r in rows if r.get("model", "") == "Unadjusted"]
        adj_rows   = {r["outcome"]: r for r in rows if r.get("model", "") == "Adjusted"}

        outcomes = [r["outcome"] for r in unadj_rows]
        n_out    = len(outcomes)

        yticks     = []
        yticklbls  = []

        for i, row_u in enumerate(unadj_rows):
            outcome = row_u["outcome"]
            y_base  = n_out - i  # top to bottom

            row_a = adj_rows.get(outcome)

            # ── unadjusted ──
            eff_u  = row_u.get("effect")
            lo_u   = row_u.get("ci_lo")
            hi_u   = row_u.get("ci_hi")
            p_u    = row_u.get("p_value")
            epv_u  = row_u.get("epv_adequate", True)
            sig_u  = p_u is not None and p_u < 0.05

            if None not in (eff_u, lo_u, hi_u):
                marker = "D" if epv_u else "o"
                fc     = COLOR_UNADJ if epv_u else "white"
                ax.errorbar(
                    eff_u, y_base + 0.18,
                    xerr=[[eff_u - lo_u], [hi_u - eff_u]],
                    fmt=marker, color=COLOR_UNADJ,
                    markerfacecolor=fc, markeredgecolor=COLOR_UNADJ,
                    markersize=7 if sig_u else 5,
                    elinewidth=1.5, capsize=3, capthick=1.5,
                    zorder=3,
                )
                # p-value label
                p_txt = f"p{'<0.001' if p_u is not None and p_u < 0.001 else f'={p_u:.3f}' if p_u is not None else '=N/A'}"
                ax.text(
                    hi_u * 1.03 if log_scale else hi_u + 0.02,
                    y_base + 0.18, p_txt,
                    fontsize=7, va="center", color=COLOR_UNADJ,
                )

            # ── adjusted ──
            if row_a:
                eff_a  = row_a.get("effect")
                lo_a   = row_a.get("ci_lo")
                hi_a   = row_a.get("ci_hi")
                p_a    = row_a.get("p_value")
                epv_a  = row_a.get("epv_adequate", True)
                sig_a  = p_a is not None and p_a < 0.05

                if None not in (eff_a, lo_a, hi_a):
                    marker = "s" if epv_a else "o"
                    fc     = COLOR_ADJ if epv_a else "white"
                    ax.errorbar(
                        eff_a, y_base - 0.18,
                        xerr=[[eff_a - lo_a], [hi_a - eff_a]],
                        fmt=marker, color=COLOR_ADJ,
                        markerfacecolor=fc, markeredgecolor=COLOR_ADJ,
                        markersize=7 if sig_a else 5,
                        elinewidth=1.5, capsize=3, capthick=1.5,
                        zorder=3,
                    )
                    p_txt = f"p{'<0.001' if p_a is not None and p_a < 0.001 else f'={p_a:.3f}' if p_a is not None else '=N/A'}"
                    ax.text(
                        hi_a * 1.03 if log_scale else hi_a + 0.02,
                        y_base - 0.18, p_txt,
                        fontsize=7, va="center", color=COLOR_ADJ,
                    )

            yticks.append(y_base)
            yticklbls.append(outcome)

        # ── null line ──────────────────────────────────────────────────────────
        ax.axvline(null_value, color=COLOR_NULL, linewidth=1.2,
                   linestyle="--", zorder=1)

        # ── axes formatting ───────────────────────────────────────────────────
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklbls, fontsize=9)
        ax.set_ylim(0.3, n_out + 0.7)
        ax.set_xlabel(f"{effect_label} (95% CI)", fontsize=10)
        ax.set_title(f"{cohort_name}", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if log_scale:
            ax.set_xscale("log")
            # Force symmetric ticks around null
            ax.axvline(null_value, color=COLOR_NULL, linewidth=1.2,
                       linestyle="--", zorder=1)

        # Grid lines for readability
        ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)

    # ── shared legend ──────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=COLOR_UNADJ, label=f"Unadjusted {effect_label}"),
        mpatches.Patch(color=COLOR_ADJ,   label=f"Adjusted {effect_label}"),
        plt.Line2D([0], [0], marker="o", color="gray", markerfacecolor="white",
                   markersize=7, label="EPV < 10 (hypothesis-generating only)", linewidth=0),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=9,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if verbose:
        print(f"  Saved forest plot: {out_path}")
    return out_path


if __name__ == "__main__":
    print("stats_utils/forest_plot.py loaded successfully.")