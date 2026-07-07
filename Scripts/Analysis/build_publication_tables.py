"""
build_publication_tables.py
═══════════════════════════════════════════════════════════════════════════════
Builds publication-ready Word documents for BOTH analysis arms:

    any_after  — Any Steroid After Study Enrollment vs No Steroid
    any_before — Any Steroid Before Study Enrollment vs No Steroid

For each arm, produces:
    etable1_missingness_{arm}.docx        — variable list with N missing (%)
    etable2_characteristics_{arm}.docx    — Table 1, median [IQR] or n (%)
    etable3_logistic_{arm}.docx           — unadjusted + adjusted OR, 95% CI
    etable4_cox_{arm}.docx                — unadjusted + adjusted HR, 95% CI

HOW TO ADD A NEW ARM
─────────────────────────────────────────────────────────────────────────────
Add an entry to ANALYSIS_ARMS below. Each arm points to its own input CSV
directory. Re-run the script.

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
    pip install pandas numpy python-docx
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — edit this block to add arms or change paths
# ═══════════════════════════════════════════════════════════════════════════════

BASE = Path(
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)

# Each arm defines:
#   label           : human-readable name used in table titles and footnotes
#   exposed_label   : column header for the exposed group
#   comparator_label: column header for the comparator group
#   table_dir       : where the input CSVs live (produced by run_*_analysis.py)
#   out_dir         : where to write the Word documents
#   etable_numbers  : which eTable numbers to use in titles
#   adjusted_covariates : list of covariates used in the adjusted models

ANALYSIS_ARMS = {
    "any_after": {
        "label"             : "Any Steroid After Study Enrollment vs No Steroid",
        "exposed_label"     : "Any Steroid\nAfter Enrollment",
        "comparator_label"  : "No Steroid",
        "table_dir"         : BASE / "any_after_analysis/tables",
        "out_dir"           : BASE / "any_after_analysis/tables",
        "etable_numbers"    : {"miss": 1, "char": 2, "logistic": 3, "cox": 4},
        "adjusted_covariates": ["sex_female", "Age", "BMI", "HistDiabetes", "HistCOPD"],
    },
    "any_before": {
        "label"             : "Any Steroid Before Study Enrollment vs No Steroid",
        "exposed_label"     : "Any Steroid\nBefore Enrollment",
        "comparator_label"  : "No Steroid",
        "table_dir"         : BASE / "any_before_analysis/tables",
        "out_dir"           : BASE / "any_before_analysis/tables",
        "etable_numbers"    : {"miss": 1, "char": 2, "logistic": 3, "cox": 4},
        "adjusted_covariates": ["sex_female", "Age", "BMI", "HistDiabetes", "HistCOPD"],
    },
}

# ── Shared colour palette ──────────────────────────────────────────────────────
NAVY  = RGBColor(0x2C, 0x3E, 0x50)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
RED   = RGBColor(0xC0, 0x00, 0x00)
GREY  = RGBColor(0x55, 0x55, 0x55)
GREEN = RGBColor(0x1B, 0x5E, 0x20)


# ═══════════════════════════════════════════════════════════════════════════════
# WORD HELPERS — shared across all tables
# ═══════════════════════════════════════════════════════════════════════════════

def _set_cell_bg(cell, hex_color: str):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color.lstrip("#"))
    tcPr.append(shd)


def _cell_text(cell, text, bold=False, italic=False, font_size=9,
               align=WD_ALIGN_PARAGRAPH.LEFT, color=BLACK):
    cell.text = ""
    para = cell.paragraphs[0]
    para.alignment = align
    run = para.add_run(str(text))
    run.bold            = bold
    run.italic          = italic
    run.font.size       = Pt(font_size)
    run.font.color.rgb  = color
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _add_header_row(table, headers, col_widths, bg_hex="2C3E50"):
    row = table.rows[0]
    for i, (hdr, w) in enumerate(zip(headers, col_widths)):
        cell = row.cells[i]
        cell.width = w
        _set_cell_bg(cell, bg_hex)
        _cell_text(cell, hdr, bold=True, font_size=9,
                   align=WD_ALIGN_PARAGRAPH.CENTER, color=WHITE)


def _add_category_row(table, text, n_cols):
    row  = table.add_row()
    cell = row.cells[0]
    for i in range(1, n_cols):
        cell = cell.merge(row.cells[i])
    _set_cell_bg(cell, "D5E8D4")
    _cell_text(cell, text, bold=True, font_size=9, color=GREEN)


def _add_borders(table):
    def make_border():
        b = OxmlElement("w:tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"),   "single")
            el.set(qn("w:sz"),    "4")
            el.set(qn("w:color"), "CCCCCC")
            b.append(el)
        return b
    for row in table.rows:
        for cell in row.cells:
            cell._tc.get_or_add_tcPr().append(make_border())


def _setup_doc(title: str, subtitle: str = "") -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width    = Inches(8.5)
    sec.page_height   = Inches(11)
    sec.top_margin    = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin   = Inches(1)
    sec.right_margin  = Inches(1)

    tp = doc.add_paragraph()
    r  = tp.add_run(title)
    r.bold           = True
    r.font.size      = Pt(12)
    r.font.color.rgb = NAVY
    tp.paragraph_format.space_after = Pt(2)

    if subtitle:
        sp = doc.add_paragraph(subtitle)
        for run in sp.runs:
            run.font.size      = Pt(9)
            run.font.color.rgb = GREY
        sp.paragraph_format.space_after = Pt(10)

    return doc


def _footnote(doc: Document, text: str):
    p = doc.add_paragraph(text)
    for run in p.runs:
        run.font.size   = Pt(8)
        run.font.italic = True
        run.font.color.rgb = GREY


def _alt_bg(row_index: int) -> str:
    return "F2F3F4" if row_index % 2 == 0 else "FFFFFF"


def _fmt_p(val) -> tuple[str, bool]:
    """Return (display_string, is_significant). Handles <0.001 strings and floats."""
    s = str(val).strip()
    if s in ("—", "", "nan", "NaN", "None"):
        return "—", False
    if s.startswith("<"):
        try:
            return s, float(s.replace("<", "")) < 0.05
        except ValueError:
            return s, True
    try:
        f = float(s)
        return f"{f:.3f}", f < 0.05
    except ValueError:
        return s, False


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def build_etable1_missingness(arm_key: str, arm: dict) -> str:
    """eTable 1 — Missing data."""
    table_dir = arm["table_dir"]
    out_dir   = arm["out_dir"]
    en        = arm["etable_numbers"]["miss"]
    label     = arm["label"]

    csv_path = table_dir / "etable1_missingness.csv"
    if not csv_path.exists():
        print(f"  [eTable {en} — {arm_key}] SKIPPED — {csv_path} not found.")
        return None

    df  = pd.read_csv(csv_path)
    doc = _setup_doc(
        f"eTable {en}: Missing data for variables used in the analysis.",
        f"Analysis: {label}.  Generated: {datetime.now().strftime('%Y-%m-%d')}",
    )

    col_w  = [Inches(3.5), Inches(2.5), Inches(2.5)]
    n_cols = 3
    table  = doc.add_table(rows=1, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style     = "Table Grid"

    _add_header_row(table,
        ["Variable", "Number Missing (%)", "Included in Adjusted Model"],
        col_w)

    for idx, row in df.iterrows():
        cat = str(row.get("category", ""))
        var = str(row.get("variable", ""))
        nm  = str(row.get("n_missing", "—"))
        adj = str(row.get("in_adjusted", ""))

        if cat and not var.strip():
            _add_category_row(table, cat, n_cols)
            continue

        tr = table.add_row()
        bg = _alt_bg(len(table.rows))
        c0, c1, c2 = tr.cells
        for c, w in zip([c0, c1, c2], col_w):
            c.width = w
            _set_cell_bg(c, bg)
        _cell_text(c0, f"  {var}", font_size=9)
        _cell_text(c1, nm,  font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        _cell_text(c2, adj, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

    _add_borders(table)
    doc.add_paragraph("")
    covars = ", ".join(arm["adjusted_covariates"])
    _footnote(doc,
        f"Data presented as N (%). "
        f"Adjusted model covariates: {covars}.")

    out_path = out_dir / f"etable{en}_missingness_{arm_key}.docx"
    os.makedirs(out_dir, exist_ok=True)
    doc.save(out_path)
    print(f"  Saved: {out_path}")
    return str(out_path)


def build_etable2_characteristics(arm_key: str, arm: dict) -> str:
    """eTable 2 — Patient characteristics (Table 1)."""
    table_dir       = arm["table_dir"]
    out_dir         = arm["out_dir"]
    en              = arm["etable_numbers"]["char"]
    label           = arm["label"]
    exposed_label   = arm["exposed_label"]
    comparator_label = arm["comparator_label"]

    csv_path = table_dir / "etable2_characteristics.csv"
    if not csv_path.exists():
        print(f"  [eTable {en} — {arm_key}] SKIPPED — {csv_path} not found.")
        return None

    df      = pd.read_csv(csv_path)
    cohorts = df["Cohort"].dropna().unique().tolist()

    doc = _setup_doc(
        f"eTable {en}: Patient characteristics by steroid group.",
        f"Analysis: {label}.  "
        f"Continuous: median (Q1, Q3). Binary: n (%). "
        f"P-values: Mann-Whitney U or Chi-squared / Fisher's exact.  "
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}",
    )

    for cohort_name in cohorts:
        cdf = df[df["Cohort"] == cohort_name].copy()

        h = doc.add_heading(f"{cohort_name} Cohort", level=1)
        for run in h.runs:
            run.font.color.rgb = NAVY

        col_w  = [Inches(3.2), Inches(2.2), Inches(2.0), Inches(1.0)]
        n_cols = 4
        table  = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style     = "Table Grid"

        _add_header_row(table,
            ["Variable", exposed_label, comparator_label, "P-value"],
            col_w)

        for idx, row in cdf.iterrows():
            var  = str(row.get("Variable", ""))
            vtyp = str(row.get("Type", ""))
            vcat = str(row.get("Category", ""))

            if vtyp == "header" or not var.strip():
                _add_category_row(table, vcat, n_cols)
                continue

            tr = table.add_row()
            bg = _alt_bg(len(table.rows))
            c0, c1, c2, c3 = tr.cells
            for c, w in zip([c0, c1, c2, c3], col_w):
                c.width = w
                _set_cell_bg(c, bg)

            # Detect exposed/comparator column names flexibly
            exp_val  = str(row.get("Exposed",
                       row.get("Any_After",
                       row.get("Any_Before",
                       row.get("Any_Pre", "—")))))
            comp_val = str(row.get("Comparator",
                       row.get("No_Steroid", "—")))
            p_str, is_sig = _fmt_p(row.get("p_value", "—"))

            _cell_text(c0, f"  {var}", font_size=9)
            _cell_text(c1, exp_val,  font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(c2, comp_val, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
            _cell_text(c3, p_str, font_size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
                       bold=is_sig, color=RED if is_sig else BLACK)

        _add_borders(table)
        doc.add_paragraph("")

    _footnote(doc,
        "Continuous variables: median (Q1, Q3). Binary variables: n (%). "
        "Bold p-values indicate p < 0.05.")

    out_path = out_dir / f"etable{en}_characteristics_{arm_key}.docx"
    os.makedirs(out_dir, exist_ok=True)
    doc.save(out_path)
    print(f"  Saved: {out_path}")
    return str(out_path)


def _build_regression_table(arm_key: str, arm: dict,
                             csv_name: str, out_name: str,
                             en: int, effect_label: str,
                             title_suffix: str) -> str:
    """Shared builder for logistic (OR) and Cox (HR) regression tables."""
    table_dir = arm["table_dir"]
    out_dir   = arm["out_dir"]
    label     = arm["label"]
    covars    = ", ".join(arm["adjusted_covariates"])

    csv_path = table_dir / csv_name
    if not csv_path.exists():
        print(f"  [eTable {en} — {arm_key}] SKIPPED — {csv_path} not found.")
        return None

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"  [eTable {en} — {arm_key}] SKIPPED — CSV is empty.")
        return None

    doc = _setup_doc(
        f"eTable {en}: {title_suffix}",
        f"Analysis: {label}.  "
        f"{effect_label} = Effect estimate. CI = 95% Confidence Interval.  "
        f"Adjusted model covariates: {covars}.  "
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}",
    )

    cohorts = df["Cohort"].dropna().unique().tolist() if "Cohort" in df.columns else [""]

    for cohort_name in cohorts:
        if cohort_name:
            h = doc.add_heading(f"{cohort_name} Cohort", level=1)
            for run in h.runs:
                run.font.color.rgb = NAVY
            sub = df[df["Cohort"] == cohort_name].copy()
        else:
            sub = df.copy()

        if sub.empty:
            continue

        col_w  = [Inches(2.0), Inches(1.2), Inches(1.3), Inches(1.5),
                  Inches(1.0), Inches(0.8), Inches(0.7)]
        n_cols = 7
        table  = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style     = "Table Grid"

        _add_header_row(table,
            ["Outcome", "Model", effect_label, "95% CI",
             "p-value", "N", "Events"],
            col_w)

        for idx, row in sub.iterrows():
            tr = table.add_row()
            bg = _alt_bg(len(table.rows))

            # Effect estimate column (OR or HR)
            eff_col = next((c for c in ["OR", "HR", "effect", "estimate"]
                           if c in row.index), None)
            eff_val = str(row.get(eff_col, "—")) if eff_col else "—"

            ci_lo   = str(row.get("CI_lo", row.get("ci_lo", "—")))
            ci_hi   = str(row.get("CI_hi", row.get("ci_hi", "—")))
            ci_str  = f"{ci_lo}–{ci_hi}" if ci_lo != "—" else "—"
            p_str, is_sig = _fmt_p(row.get("p_value", "—"))

            # EPV warning flag
            epv_flag = ""
            if str(row.get("epv_adequate", "True")).lower() in ("false", "0"):
                epv_flag = " †"

            vals = [
                (str(row.get("Outcome", row.get("outcome", ""))),
                 WD_ALIGN_PARAGRAPH.LEFT, False),
                (str(row.get("Model", row.get("model", ""))),
                 WD_ALIGN_PARAGRAPH.CENTER, False),
                (eff_val + epv_flag,
                 WD_ALIGN_PARAGRAPH.CENTER, is_sig),
                (ci_str,
                 WD_ALIGN_PARAGRAPH.CENTER, False),
                (p_str,
                 WD_ALIGN_PARAGRAPH.CENTER, is_sig),
                (str(row.get("N", row.get("n", "—"))),
                 WD_ALIGN_PARAGRAPH.CENTER, False),
                (str(row.get("n_events", row.get("events", "—"))),
                 WD_ALIGN_PARAGRAPH.CENTER, False),
            ]

            for i, (txt, align, bold) in enumerate(vals):
                c = tr.cells[i]
                c.width = col_w[i]
                _set_cell_bg(c, bg)
                _cell_text(c, txt, font_size=9, align=align,
                           bold=bold,
                           color=RED if (bold and is_sig) else BLACK)

        _add_borders(table)
        doc.add_paragraph("")

    _footnote(doc,
        f"Bold values indicate p < 0.05.  "
        f"{effect_label} > 1 indicates higher risk in exposed group.  "
        f"† EPV < 10: result is hypothesis-generating only, not confirmatory.  "
        f"Adjusted model: {covars}.")

    out_path = out_dir / out_name
    os.makedirs(out_dir, exist_ok=True)
    doc.save(out_path)
    print(f"  Saved: {out_path}")
    return str(out_path)


def build_etable3_logistic(arm_key: str, arm: dict) -> str:
    """eTable 3 — Logistic regression (OR)."""
    en = arm["etable_numbers"]["logistic"]

    # Try the new unified CSV first, then fall back to old split CSVs
    table_dir = arm["table_dir"]
    csv_name  = "etable3_logistic_results.docx"   # produced by publication_tables.py

    # The run scripts produce etable3_logistic_results.docx directly.
    # But if a CSV version exists, use that.
    for candidate in [
        "etable3_logistic_results.csv",
        "etable3_logistic_unadjusted.csv",
    ]:
        if (table_dir / candidate).exists():
            csv_name = candidate
            break
    else:
        # Fall back to merging unadjusted + adjusted
        u_path = table_dir / "etable3_logistic_unadjusted.csv"
        a_path = table_dir / "etable4_logistic_adjusted.csv"
        if u_path.exists() or a_path.exists():
            dfs = []
            if u_path.exists():
                dfs.append(pd.read_csv(u_path))
            if a_path.exists():
                dfs.append(pd.read_csv(a_path))
            merged = pd.concat(dfs, ignore_index=True)
            csv_name = f"_merged_logistic_{arm_key}.csv"
            merged.to_csv(table_dir / csv_name, index=False)
        else:
            print(f"  [eTable {en} — {arm_key}] SKIPPED — no logistic CSV found in {table_dir}")
            return None

    return _build_regression_table(
        arm_key, arm,
        csv_name        = csv_name,
        out_name        = f"etable{en}_logistic_{arm_key}.docx",
        en              = en,
        effect_label    = "OR",
        title_suffix    = f"Logistic regression — {arm['label']}.",
    )


def build_etable4_cox(arm_key: str, arm: dict) -> str:
    """eTable 4 — Cox proportional hazards (HR)."""
    en        = arm["etable_numbers"]["cox"]
    table_dir = arm["table_dir"]

    csv_name = None
    for candidate in [
        "etable4_cox_results.csv",
        "etable4_cox_results.docx",
    ]:
        if (table_dir / candidate).exists():
            csv_name = candidate
            break

    if not csv_name:
        print(f"  [eTable {en} — {arm_key}] SKIPPED — no Cox CSV found in {table_dir}")
        return None

    return _build_regression_table(
        arm_key, arm,
        csv_name        = csv_name,
        out_name        = f"etable{en}_cox_{arm_key}.docx",
        en              = en,
        effect_label    = "HR",
        title_suffix    = f"Cox proportional hazards — {arm['label']}.",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — run all tables for all arms
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"build_publication_tables.py")
    print(f"Run time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    outputs = []

    for arm_key, arm in ANALYSIS_ARMS.items():
        print(f"{'='*60}")
        print(f"  ARM: {arm_key} — {arm['label']}")
        print(f"{'='*60}")
        print(f"  Input dir  : {arm['table_dir']}")
        print(f"  Output dir : {arm['out_dir']}")
        print()

        p = build_etable1_missingness(arm_key, arm)
        if p: outputs.append(p)

        p = build_etable2_characteristics(arm_key, arm)
        if p: outputs.append(p)

        p = build_etable3_logistic(arm_key, arm)
        if p: outputs.append(p)

        p = build_etable4_cox(arm_key, arm)
        if p: outputs.append(p)

        print()

    print(f"{'='*60}")
    print(f"  DONE — {len(outputs)} file(s) written:")
    for p in outputs:
        print(f"    {p}")


if __name__ == "__main__":
    main()