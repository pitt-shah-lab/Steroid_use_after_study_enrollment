"""
stats_utils/publication_tables.py
═══════════════════════════════════════════════════════════════════════════════
Reusable publication-table builder: takes the result objects produced by
the other stats_utils modules (ChiSquareResult, ContinuousComparisonResult,
LogisticResult, CoxResult, SpearmanResult) and assembles them into
formatted Word documents: black header rows with white text, gray/white
striped (alternating) body rows, bold red p-values below 0.05, light
borders. Titles are plain text with no hyphens or dashes (use a colon or
just plain wording instead, e.g. "eTable 3: Logistic regression for Any
Steroid Before Study Enrollment vs No Steroid" rather than "... — Any
Steroid Before ... vs No Steroid").

NOT specific to steroids or this study in terms of the table-building
mechanics — but the COLUMN LAYOUTS below (e.g. "Exposed" / "Comparator"
headers) assume a two-group exposure-vs-comparator design, which matches
both Any_Before and Any_After analyses in this pipeline.

USAGE
─────────────────────────────────────────────────────────────────────────────
    from stats_utils.publication_tables import (
        build_missingness_table,
        build_characteristics_table,
        build_regression_table,
    )

    build_missingness_table(
        missingness_rows=[...],
        out_path="tables/etable1_missingness.docx",
        title="eTable 1: Missing data for variables used in the analysis.",
    )

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install python-docx
═══════════════════════════════════════════════════════════════════════════════
"""

import os
from datetime import datetime

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED WORD-FORMATTING HELPERS
# (same visual style as the original analysis_pretty_tables.py)
# ═══════════════════════════════════════════════════════════════════════════════

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
STRIPE_GRAY = "E8E8E8"   # hex string (used directly in _set_cell_bg)
STRIPE_WHITE = "FFFFFF"
BLACK = RGBColor(0x00, 0x00, 0x00)
RED   = RGBColor(0xC0, 0x00, 0x00)


def _set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    tcPr.append(shd)


def _cell_text(cell, text, bold=False, font_size=9,
                align=WD_ALIGN_PARAGRAPH.LEFT, color=BLACK, italic=False):
    cell.text = ""
    para = cell.paragraphs[0]
    para.alignment = align
    run = para.add_run(str(text))
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(font_size)
    run.font.color.rgb = color
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _add_header_row(table, headers, col_widths, bg_hex="000000"):
    row = table.rows[0]
    for i, (hdr, w) in enumerate(zip(headers, col_widths)):
        cell = row.cells[i]
        cell.width = w
        _set_cell_bg(cell, bg_hex)
        _cell_text(cell, hdr, bold=True, font_size=9,
                   align=WD_ALIGN_PARAGRAPH.CENTER, color=WHITE)


def _setup_doc(title, subtitle=""):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    tp = doc.add_paragraph()
    r = tp.add_run(title)
    r.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK
    tp.paragraph_format.space_after = Pt(2)

    if subtitle:
        sp = doc.add_paragraph(subtitle)
        for run in sp.runs:
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        sp.paragraph_format.space_after = Pt(10)

    return doc


def _add_category_row(table, text, n_cols, col_widths):
    row = table.add_row()
    cell = row.cells[0]
    for i in range(1, n_cols):
        cell = cell.merge(row.cells[i])
    _set_cell_bg(cell, "D5E8D4")
    _cell_text(cell, text, bold=True, font_size=9, color=RGBColor(0x1B, 0x5E, 0x20))


def _add_border(table):
    def make_border():
        b = OxmlElement("w:tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "CCCCCC")
            b.append(el)
        return b
    for row in table.rows:
        for cell in row.cells:
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            tcPr.append(make_border())


def _fmt_p(p):
    if p is None:
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _is_sig(p):
    return p is not None and p < 0.05


# ═══════════════════════════════════════════════════════════════════════════════
# eTABLE 1 — MISSINGNESS
# ═══════════════════════════════════════════════════════════════════════════════

def build_missingness_table(
    missingness_rows,
    out_path,
    title="eTable 1: Missing data for variables used in the analysis.",
    subtitle=None,
    verbose=True,
):
    """
    missingness_rows : list of dict, each either:
        {"category": "<category name>"}                      — section header
        {"variable": "...", "n_missing": "...", "in_adjusted": "X" or ""}
    """
    subtitle = subtitle or f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    doc = _setup_doc(title, subtitle)

    col_w = [Inches(3.5), Inches(2.5), Inches(2.5)]
    n_cols = 3
    table = doc.add_table(rows=1, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.width = Inches(8.5)

    _add_header_row(table, ["Variable", "Number Missing (%)", "Included in Adjusted Model"], col_w)

    for row in missingness_rows:
        if "category" in row and "variable" not in row:
            _add_category_row(table, row["category"], n_cols, col_w)
            continue

        var = str(row.get("variable", ""))
        nm = str(row.get("n_missing", "—"))
        adj = str(row.get("in_adjusted", ""))

        tr = table.add_row()
        is_alt = len(table.rows) % 2 == 0
        bg = STRIPE_GRAY if is_alt else STRIPE_WHITE

        c0 = tr.cells[0]; c0.width = col_w[0]
        _set_cell_bg(c0, bg)
        _cell_text(c0, f"  {var}", font_size=9)

        c1 = tr.cells[1]; c1.width = col_w[1]
        _set_cell_bg(c1, bg)
        _cell_text(c1, nm, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

        c2 = tr.cells[2]; c2.width = col_w[2]
        _set_cell_bg(c2, bg)
        _cell_text(c2, adj, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

    _add_border(table)
    doc.add_paragraph("")
    fn = doc.add_paragraph(
        "Data presented as N (%) with missing values. Adjusted model "
        "covariates listed where applicable."
    )
    for run in fn.runs:
        run.font.size = Pt(8)
        run.font.italic = True
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    if verbose:
        print(f"  Saved: {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# eTABLE 2 — PATIENT CHARACTERISTICS (Table 1)
# ═══════════════════════════════════════════════════════════════════════════════

def build_characteristics_table(
    characteristics_by_cohort,
    out_path,
    exposed_label="Exposed",
    comparator_label="Comparator",
    title="eTable 2: Patient characteristics by exposure group.",
    subtitle=None,
    verbose=True,
):
    """
    characteristics_by_cohort : dict[str, list[dict]]
        {cohort_name: [rows]}, where each row is either:
            {"category": "<category name>"}                  — section header
            {"variable": "...", "exposed_value": "...",
             "comparator_value": "...", "p_value": float or None}
    """
    subtitle = subtitle or (
        "Data presented as median (Q1, Q3) or n (%) as appropriate. "
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    )
    doc = _setup_doc(title, subtitle)

    for cohort_name, rows in characteristics_by_cohort.items():
        h = doc.add_heading(f"{cohort_name} Cohort", level=1)
        for run in h.runs:
            run.font.color.rgb = BLACK

        col_w = [Inches(3.2), Inches(2.2), Inches(2.0), Inches(1.0)]
        n_cols = 4
        table = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"

        _add_header_row(table, ["Variable", exposed_label, comparator_label, "P-value"], col_w)

        for row in rows:
            if "category" in row and "variable" not in row:
                _add_category_row(table, row["category"], n_cols, col_w)
                continue

            var = str(row.get("variable", ""))
            ev = str(row.get("exposed_value", "—"))
            cv = str(row.get("comparator_value", "—"))
            p = row.get("p_value", None)
            p_str = _fmt_p(p)
            sig = _is_sig(p)

            tr = table.add_row()
            is_alt = len(table.rows) % 2 == 0
            bg = STRIPE_GRAY if is_alt else STRIPE_WHITE

            c0 = tr.cells[0]; c0.width = col_w[0]
            _set_cell_bg(c0, bg)
            _cell_text(c0, f"  {var}", font_size=9)

            c1 = tr.cells[1]; c1.width = col_w[1]
            _set_cell_bg(c1, bg)
            _cell_text(c1, ev, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

            c2 = tr.cells[2]; c2.width = col_w[2]
            _set_cell_bg(c2, bg)
            _cell_text(c2, cv, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

            c3 = tr.cells[3]; c3.width = col_w[3]
            _set_cell_bg(c3, bg)
            _cell_text(c3, p_str, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
                       bold=sig, color=RED if sig else BLACK)

        _add_border(table)
        doc.add_paragraph("")

    fn = doc.add_paragraph(
        "Continuous variables: median (Q1, Q3). Binary variables: n (%). "
        "Bold p-values indicate p < 0.05."
    )
    fn.runs[0].font.size = Pt(8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    if verbose:
        print(f"  Saved: {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# eTABLE 3/4 — REGRESSION RESULTS (logistic OR or Cox HR)
# ═══════════════════════════════════════════════════════════════════════════════

def build_regression_table(
    results_by_cohort,
    out_path,
    effect_label="OR",
    title="eTable 3: Regression results.",
    subtitle=None,
    verbose=True,
):
    """
    results_by_cohort : dict[str, list[dict]]
        {cohort_name: [rows]}, where each row is:
            {"outcome": "...", "model": "Unadjusted"/"Adjusted",
             "effect": float, "ci_lo": float, "ci_hi": float,
             "p_value": float, "n": int, "n_events": int,
             "epv_adequate": bool (optional)}

    Designed to take rows built directly from LogisticResult or CoxResult
    objects (see the run_*_analysis.py orchestrators for the conversion).

    effect_label : str
        "OR" for logistic regression results, "HR" for Cox results —
        controls the column header only.
    """
    subtitle = subtitle or (
        f"{effect_label} = effect estimate. CI = 95% Confidence Interval. "
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    )
    doc = _setup_doc(title, subtitle)

    for cohort_name, rows in results_by_cohort.items():
        if not rows:
            continue
        h = doc.add_heading(f"{cohort_name} Cohort", level=1)
        for run in h.runs:
            run.font.color.rgb = BLACK

        col_w = [Inches(2.0), Inches(1.2), Inches(1.3), Inches(1.3), Inches(1.0), Inches(1.0), Inches(0.7)]
        n_cols = 7
        table = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"

        _add_header_row(table, ["Outcome", "Model", effect_label, "95% CI", "p-value", "N", "Events"], col_w)

        for row in rows:
            p = row.get("p_value")
            sig = _is_sig(p)
            epv_flag = row.get("epv_adequate", True)

            outcome_display = row.get("outcome", "")
            if not epv_flag:
                outcome_display += " †"

            vals = [
                (outcome_display, WD_ALIGN_PARAGRAPH.LEFT, False),
                (row.get("model", ""), WD_ALIGN_PARAGRAPH.CENTER, False),
                (f"{row.get('effect', float('nan')):.2f}", WD_ALIGN_PARAGRAPH.CENTER, sig),
                (f"{row.get('ci_lo', float('nan')):.2f}\u2013{row.get('ci_hi', float('nan')):.2f}",
                 WD_ALIGN_PARAGRAPH.CENTER, False),
                (_fmt_p(p), WD_ALIGN_PARAGRAPH.CENTER, sig),
                (str(row.get("n", "—")), WD_ALIGN_PARAGRAPH.CENTER, False),
                (str(row.get("n_events", "—")), WD_ALIGN_PARAGRAPH.CENTER, False),
            ]

            tr = table.add_row()
            is_alt = len(table.rows) % 2 == 0
            bg = STRIPE_GRAY if is_alt else STRIPE_WHITE
            for i, (txt, align, bold) in enumerate(vals):
                c = tr.cells[i]; c.width = col_w[i]
                _set_cell_bg(c, bg)
                _cell_text(c, txt, font_size=9, align=align, bold=bold,
                           color=RED if (bold and sig) else BLACK)

        _add_border(table)
        doc.add_paragraph("")

    fn = doc.add_paragraph(
        f"Bold values indicate p < 0.05. \u2020 indicates events-per-variable "
        f"(EPV) < 10 \u2014 result is hypothesis-generating only, not "
        f"confirmatory."
    )
    fn.runs[0].font.size = Pt(8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    if verbose:
        print(f"  Saved: {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE CONVERTERS — turn stats_utils result objects into the plain
# dict rows the table builders above expect. Optional; you can also build
# the dicts yourself if you want a different layout.
# ═══════════════════════════════════════════════════════════════════════════════

def logistic_result_to_row(result, outcome_label, model_label):
    """Convert a regression.LogisticResult into a build_regression_table() row."""
    if result is None:
        return None
    return {
        "outcome": outcome_label,
        "model": model_label,
        "effect": result.exposure_or,
        "ci_lo": result.exposure_ci_lo,
        "ci_hi": result.exposure_ci_hi,
        "p_value": result.exposure_p,
        "n": result.n,
        "n_events": result.n_events,
        "epv_adequate": result.epv_adequate,
    }


def cox_result_to_row(result, outcome_label, model_label):
    """Convert a cox_ph.CoxResult into a build_regression_table() row."""
    if result is None:
        return None
    return {
        "outcome": outcome_label,
        "model": model_label,
        "effect": result.exposure_hr,
        "ci_lo": result.exposure_ci_lo,
        "ci_hi": result.exposure_ci_hi,
        "p_value": result.exposure_p,
        "n": result.n,
        "n_events": result.n_events,
        "epv_adequate": result.epv_adequate,
    }




# ═══════════════════════════════════════════════════════════════════════════════
# eTABLE 5 — CONTINUOUS OUTCOMES
# ═══════════════════════════════════════════════════════════════════════════════

def build_continuous_table(
    results_by_cohort,
    out_path,
    exposed_label="Exposed",
    comparator_label="Comparator",
    title="eTable 5: Continuous outcomes.",
    subtitle=None,
    verbose=True,
):
    """
    results_by_cohort : dict[str, dict[str, ContinuousComparisonResult or None]]
        {cohort_name: {outcome_label: result}}
        Exactly the format returned by run_continuous_comparison_multi().
    """
    subtitle = subtitle or f"Continuous outcomes reported as median (Q1, Q3). P-values by Mann-Whitney U or t-test. Generated: {datetime.now().strftime('%Y-%m-%d')}"
    doc = _setup_doc(title, subtitle)

    col_w  = [Inches(2.0), Inches(1.8), Inches(1.8), Inches(0.8), Inches(0.8), Inches(1.0)]
    n_cols = 6
    headers = ["Outcome", exposed_label, comparator_label, "Test", "N", "p-value"]

    for cohort_name, results in results_by_cohort.items():
        if not results:
            continue
        h = doc.add_heading(f"{cohort_name} Cohort", level=1)
        for run in h.runs:
            run.font.color.rgb = BLACK

        table = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"
        _add_header_row(table, headers, col_w)

        for outcome_label, result in results.items():
            tr = table.add_row()
            is_alt = len(table.rows) % 2 == 0
            bg = STRIPE_GRAY if is_alt else STRIPE_WHITE
            for c, w in zip(tr.cells, col_w):
                c.width = w
                _set_cell_bg(c, bg)

            if result is None:
                _cell_text(tr.cells[0], f"  {outcome_label}", font_size=9)
                for c in tr.cells[1:]:
                    _cell_text(c, "—", font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
                continue

            def fmt_med(med, q1, q3):
                return f"{med:.1f} ({q1:.1f}, {q3:.1f})"

            p   = result.p_value
            sig = _is_sig(p)
            _cell_text(tr.cells[0], f"  {outcome_label}", font_size=9)
            _cell_text(tr.cells[1], fmt_med(result.median_exposed,    result.iqr_exposed[0],    result.iqr_exposed[1]),    font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[2], fmt_med(result.median_comparator, result.iqr_comparator[0], result.iqr_comparator[1]), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[3], result.test_used[:3].upper(), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[4], str(result.n_exposed + result.n_comparator), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[5], _fmt_p(p), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER, bold=sig, color=RED if sig else BLACK)

        _add_border(table)
        doc.add_paragraph("")

    fn = doc.add_paragraph("Median (Q1, Q3). MWU = Mann-Whitney U. TTT = t-test (Welch). Bold p < 0.05.")
    fn.runs[0].font.size = Pt(8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    if verbose:
        print(f"  Saved: {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# eTABLE 6 — CHI-SQUARE / BINARY MORTALITY
# ═══════════════════════════════════════════════════════════════════════════════

def build_chi_square_table(
    results_by_cohort,
    out_path,
    exposed_label="Exposed",
    comparator_label="Comparator",
    title="eTable 6: Binary mortality outcomes.",
    subtitle=None,
    verbose=True,
):
    """
    results_by_cohort : dict[str, dict[str, ChiSquareResult or None]]
        {cohort_name: {outcome_label: result}}
        Exactly the format returned by run_chi_square_multi().
    """
    subtitle = subtitle or f"Binary outcomes reported as n (%). P-values by chi-square or Fisher's exact test. Generated: {datetime.now().strftime('%Y-%m-%d')}"
    doc = _setup_doc(title, subtitle)

    col_w  = [Inches(1.8), Inches(1.6), Inches(1.6), Inches(0.8), Inches(1.0), Inches(1.0)]
    n_cols = 6
    headers = ["Outcome", f"{exposed_label} n (%)", f"{comparator_label} n (%)", "Test", "N", "p-value"]

    for cohort_name, results in results_by_cohort.items():
        if not results:
            continue
        h = doc.add_heading(f"{cohort_name} Cohort", level=1)
        for run in h.runs:
            run.font.color.rgb = BLACK

        table = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"
        _add_header_row(table, headers, col_w)

        for outcome_label, result in results.items():
            tr = table.add_row()
            is_alt = len(table.rows) % 2 == 0
            bg = STRIPE_GRAY if is_alt else STRIPE_WHITE
            for c, w in zip(tr.cells, col_w):
                c.width = w
                _set_cell_bg(c, bg)

            if result is None:
                _cell_text(tr.cells[0], f"  {outcome_label}", font_size=9)
                for c in tr.cells[1:]:
                    _cell_text(c, "—", font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
                continue

            p   = result.p_value
            sig = _is_sig(p)
            e_str = f"{result.events_exposed} ({result.pct_exposed:.1f}%)"
            c_str = f"{result.events_comparator} ({result.pct_comparator:.1f}%)"
            test_short = "FE" if result.test_used == "fisher_exact" else "X2"

            _cell_text(tr.cells[0], f"  {outcome_label}", font_size=9)
            _cell_text(tr.cells[1], e_str,   font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[2], c_str,   font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[3], test_short, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[4], str(result.n_exposed + result.n_comparator), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(tr.cells[5], _fmt_p(p), font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER, bold=sig, color=RED if sig else BLACK)

        _add_border(table)
        doc.add_paragraph("")

    fn = doc.add_paragraph("X2 = chi-square. FE = Fisher's exact (used when any expected cell < 5). Bold p < 0.05.")
    fn.runs[0].font.size = Pt(8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    if verbose:
        print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    print("stats_utils/publication_tables.py loaded successfully.")