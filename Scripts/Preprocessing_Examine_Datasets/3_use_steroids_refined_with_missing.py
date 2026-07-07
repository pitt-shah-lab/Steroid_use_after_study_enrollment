"""
3_use_steroids_refined_with_missing.py
─────────────────────────────────────────────────────────────────────────────
Compares four steroid classification methods across the full cohort and
three disease cohorts (Pneumonia, ARDS, Sepsis+Vasopressor).

HA source (ALIR_30_Steroids_HA) covers the 30 previously-missing patients:
  - 19 patients: Steroids_YN = NO  → classified as No_Steroid
  - 11 patients: Steroids_YN = YES → dated records go through ±7d threshold
                                      same as charge and manual

Methods:
    1 — All sources, no threshold          (existing steroid_group column)
    2 — Dated sources only, no threshold   (charge + manual + HA, any date)
    3 — Dated sources only, ±7d threshold  (charge + manual + HA, ±7d of SD1)
    4 — Thresholded dated + presample + ALIR

Outputs:
    steroid_method_comparison.csv
    steroid_method_comparison_per_patient.csv
    ha_patient_group_breakdown.csv          ← who is in each group from HA
    steroid_method_comparison.pdf
    steroid_method_comparison.docx
    method_comparison_log_<timestamp>.txt
─────────────────────────────────────────────────────────────────────────────
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime

from reportlab.lib.pagesizes  import landscape, A4
from reportlab.lib.styles     import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units      import cm
from reportlab.lib            import colors
from reportlab.platypus       import (SimpleDocTemplate, Paragraph, Spacer,
                                      Table, TableStyle, PageBreak)

from docx                  import Document
from docx.shared           import Pt, RGBColor, Inches, Cm
from docx.enum.text        import WD_ALIGN_PARAGRAPH
from docx.enum.table       import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns          import qn
from docx.oxml             import OxmlElement

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
CLASSIFICATION_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "steroid_source_classification.csv"
)
CHARGE_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "alirchg_selectedgroup_12.4.24_gk1_noFIN.csv"
)
MANUAL_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "Master Steroids File_040319.xlsx"
)
HA_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/"
    "ALIR_30_Steroids_HA(Missing_Steroids_Hamam).xlsx"
)
COHORT_PATH = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/"
    "eligible_cohort_only.csv"
)
OUTPUT_DIR = (
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD_DAYS = 7

# ── Constants ─────────────────────────────────────────────────────────────────
GROUPS = [
    "Before_Only", "Both_Pre_And_Post", "After_Only",
    "No_Steroid", "Threshold_Exceeded", "Missing",
]
GROUP_LABELS = {
    "Before_Only"        : "Before Only",
    "Both_Pre_And_Post"  : "Before & After",
    "After_Only"         : "After Only",
    "No_Steroid"         : "No Steroid",
    "Threshold_Exceeded" : "Threshold Exceeded",
    "Missing"            : "Missing",
}
METHODS = {
    "M1": "Method 1 — All sources, no threshold",
    "M2": "Method 2 — Dated only (charge + manual + HA), no threshold",
    "M3": f"Method 3 — Dated only (charge + manual + HA), ±{THRESHOLD_DAYS}d window",
    "M4": f"Method 4 — Dated ±{THRESHOLD_DAYS}d + presample (before) + ALIR (after)",
}
COHORTS = {
    "Full Cohort"         : None,
    "Pneumonia"           : "cohort_pneumonia",
    "ARDS"                : "cohort_ards",
    "Sepsis + Vasopressor": "cohort_sepsis_vaso",
}

NAVY_HEX = "#2C3E50"
ALT_HEX  = "#F2F3F4"
HL_HEX   = "#D5E8D4"
GREY_HEX = "#555555"

# ── Tee ──────────────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path   = os.path.join(OUTPUT_DIR, f"method_comparison_log_{timestamp}.txt")
log_file   = open(log_path, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Threshold        : ±{THRESHOLD_DAYS} days from StudyDay1\n")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ── PDF helpers ───────────────────────────────────────────────────────────────
NAVY_C  = colors.HexColor(NAVY_HEX)
ALT_C   = colors.HexColor(ALT_HEX)
HL_C    = colors.HexColor(HL_HEX)
GREY_C  = colors.HexColor(GREY_HEX)
WHITE_C = colors.white

def _pdf_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("RTitle", parent=base["Title"],
                                fontSize=16, textColor=NAVY_C, spaceAfter=4),
        "meta" : ParagraphStyle("RMeta",  parent=base["Normal"],
                                fontSize=8, textColor=GREY_C, spaceAfter=14),
        "h2"   : ParagraphStyle("RH2",    parent=base["Heading2"],
                                fontSize=12, textColor=NAVY_C,
                                spaceBefore=14, spaceAfter=4),
        "body" : ParagraphStyle("RBody",  parent=base["Normal"],
                                fontSize=9, spaceAfter=8, leading=13),
        "note" : ParagraphStyle("RNote",  parent=base["Normal"],
                                fontSize=8, textColor=GREY_C,
                                fontName="Helvetica-Oblique", spaceAfter=8),
        "cap"  : ParagraphStyle("RCap",   parent=base["Normal"],
                                fontSize=8, textColor=GREY_C,
                                fontName="Helvetica-Oblique", spaceAfter=10),
    }

def _build_pdf(story, output_path):
    doc = SimpleDocTemplate(
        output_path, pagesize=landscape(A4),
        leftMargin=1.5*cm, rightMargin=1.5*cm,
        topMargin=1.5*cm,  bottomMargin=1.5*cm,
    )
    doc.build(story)
    print(f"  PDF saved : {output_path}")

def _pdf_table(df, styles, caption="", highlight_rows=None, font_size=7):
    highlight_rows = highlight_rows or []
    col_headers    = [""] + [str(c) for c in df.columns]
    data           = [col_headers]
    for idx, row in df.iterrows():
        data.append([str(idx)] + [str(v) for v in row])
    page_w     = landscape(A4)[0] - 3*cm
    n_cols     = len(col_headers)
    first_w    = min(page_w * 0.30, 7*cm)
    rest_w     = (page_w - first_w) / max(n_cols - 1, 1)
    col_widths = [first_w] + [rest_w] * (n_cols - 1)
    cmds = [
        ("BACKGROUND",    (0,0), (-1,0),  NAVY_C),
        ("TEXTCOLOR",     (0,0), (-1,0),  WHITE_C),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,0),  font_size),
        ("ALIGN",         (0,0), (-1,0),  "CENTER"),
        ("BOTTOMPADDING", (0,0), (-1,0),  6),
        ("TOPPADDING",    (0,0), (-1,0),  6),
        ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,1), (-1,-1), font_size),
        ("ALIGN",         (1,1), (-1,-1), "CENTER"),
        ("ALIGN",         (0,1), (0,-1),  "LEFT"),
        ("FONTNAME",      (0,1), (0,-1),  "Helvetica-Bold"),
        ("TEXTCOLOR",     (0,1), (0,-1),  NAVY_C),
        ("TOPPADDING",    (0,1), (-1,-1), 4),
        ("BOTTOMPADDING", (0,1), (-1,-1), 4),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#CCCCCC")),
        ("LINEBELOW",     (0,0), (-1,0),  1.0, NAVY_C),
    ]
    for i in range(1, len(data)):
        idx_label = df.index[i-1]
        bg = HL_C if idx_label in highlight_rows else (ALT_C if i % 2 == 0 else WHITE_C)
        cmds.append(("BACKGROUND", (0,i), (-1,i), bg))
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(cmds))
    story = [tbl]
    if caption:
        story.append(Paragraph(caption, styles["cap"]))
    return story

# ── Word helpers ──────────────────────────────────────────────────────────────
def _set_cell_bg(cell, hex_color):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color.lstrip("#"))
    tcPr.append(shd)

def _word_setup(doc):
    section             = doc.sections[0]
    section.page_width  = Cm(29.7)
    section.page_height = Cm(21.0)
    section.top_margin  = section.bottom_margin = Cm(2.0)
    section.left_margin = section.right_margin  = Cm(1.8)

def _word_title_block(doc, title, subtitle=""):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tp = doc.add_paragraph()
    tr = tp.add_run(title)
    tr.font.size      = Pt(18)
    tr.font.bold      = True
    tr.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    tp.paragraph_format.space_after = Pt(2)
    meta = f"Generated: {ts}" + (f"   |   {subtitle}" if subtitle else "")
    mp   = doc.add_paragraph(meta)
    for run in mp.runs:
        run.font.size      = Pt(9)
        run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    mp.paragraph_format.space_after = Pt(14)

def _word_table(doc, df, caption="", highlight_rows=None):
    highlight_rows = highlight_rows or []
    all_cols = [""] + list(df.columns)
    n_rows   = len(df) + 1
    n_cols   = len(all_cols)
    table    = doc.add_table(rows=n_rows, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style     = "Table Grid"
    page_w  = Inches(9.0)
    first_w = min(page_w * 0.28, Inches(2.5))
    rest_w  = (page_w - first_w) / max(n_cols - 1, 1)
    for i, col in enumerate(table.columns):
        w = first_w if i == 0 else rest_w
        for cell in col.cells:
            cell.width = w
    for i, col_name in enumerate(all_cols):
        cell = table.rows[0].cells[i]
        cell.text = str(col_name)
        _set_cell_bg(cell, NAVY_HEX)
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run  = para.runs[0] if para.runs else para.add_run(str(col_name))
        run.font.bold      = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.size      = Pt(8)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for row_i, (idx, row) in enumerate(df.iterrows()):
        word_row = table.rows[row_i + 1]
        is_hl    = idx in highlight_rows
        bg       = HL_HEX if is_hl else (ALT_HEX if row_i % 2 == 1 else "#FFFFFF")
        idx_cell = word_row.cells[0]
        idx_cell.text = str(idx)
        _set_cell_bg(idx_cell, bg)
        idx_para = idx_cell.paragraphs[0]
        idx_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if idx_para.runs:
            idx_para.runs[0].font.bold = True
            idx_para.runs[0].font.size = Pt(8)
        for col_i, val in enumerate(row):
            cell = word_row.cells[col_i + 1]
            cell.text = str(val)
            _set_cell_bg(cell, bg)
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if para.runs:
                para.runs[0].font.size = Pt(8)
                if is_hl:
                    para.runs[0].font.bold = True
    if caption:
        cp = doc.add_paragraph(caption)
        cp.paragraph_format.space_before = Pt(2)
        cp.paragraph_format.space_after  = Pt(10)
        for run in cp.runs:
            run.font.size      = Pt(8)
            run.font.italic    = True
            run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
divider("0. LOAD DATA")

# ── Classification file ──
clf = pd.read_csv(CLASSIFICATION_PATH, low_memory=False)
clf["SubjectID"]    = pd.to_numeric(clf["SubjectID"],     errors="coerce")
clf["sample1_date"] = pd.to_datetime(clf["sample1_date"], errors="coerce")
print(f"  Classification file : {len(clf)} patients")

# ── Cohort flags ──
cohort_full = pd.read_csv(COHORT_PATH, low_memory=False)
cohort_full["SubjectID"] = pd.to_numeric(cohort_full["SubjectID"], errors="coerce")
cohort_full["StudyDate"] = pd.to_datetime(cohort_full["StudyDate"], errors="coerce")
cohort_d1 = (cohort_full.sort_values("StudyDate")
             .groupby("SubjectID").first().reset_index())

cohort_d1["cohort_pneumonia"] = (
    pd.to_numeric(cohort_d1.get("Pneumonia", np.nan), errors="coerce") == 1
).astype(float)
cohort_d1["cohort_ards"] = (
    cohort_d1.get("GroupClass_SubjectBased", pd.Series(dtype=str))
    .astype(str).str.strip().str.upper() == "ARDS"
).astype(float)
sepsis_str = cohort_d1.get("SepsisType", pd.Series(dtype=str)).astype(str).str.strip()
vaso = pd.to_numeric(
    cohort_d1.get("VasopressorsOnSampleDay1", pd.Series(dtype=float)), errors="coerce")
cohort_d1["cohort_sepsis_vaso"] = np.where(
    cohort_d1.get("SepsisType", pd.Series(dtype=str)).isna(), np.nan,
    np.where(sepsis_str == "NoSepsis", 0, np.where(vaso == 1, 1, 0)))

clf = clf.merge(
    cohort_d1[["SubjectID","cohort_pneumonia","cohort_ards","cohort_sepsis_vaso"]],
    on="SubjectID", how="left")
print(f"  Cohort flags — pneumonia:{int(clf['cohort_pneumonia'].sum())}  "
      f"ards:{int(clf['cohort_ards'].sum())}  "
      f"sepsis+vaso:{int(clf['cohort_sepsis_vaso'].sum())}")

# ── Charge data ──
charge = pd.read_csv(CHARGE_PATH, low_memory=False)
charge["SubjectID"] = pd.to_numeric(charge["SubjectID"], errors="coerce")
charge["date"]      = pd.to_datetime(charge["date"], errors="coerce", dayfirst=False)
steroid_chg = charge[charge["GK_group"].astype(str).str.lower() == "steroid"].copy()
steroid_chg = steroid_chg.merge(clf[["SubjectID","sample1_date"]], on="SubjectID", how="left")
print(f"  Charge steroid rows : {len(steroid_chg)}")

# ── Manual data ──
manual = pd.read_excel(MANUAL_PATH, sheet_name="fsGlucoseStudySteroids")
manual.rename(columns={"StudyID": "SubjectID"}, inplace=True)
manual["SubjectID"]     = pd.to_numeric(manual["SubjectID"],      errors="coerce")
manual["Time and Date"] = pd.to_datetime(manual["Time and Date"], errors="coerce")
manual = manual.merge(clf[["SubjectID","sample1_date"]], on="SubjectID", how="left")
print(f"  Manual steroid rows : {len(manual)}")

# ─────────────────────────────────────────────
# LOAD AND PROCESS HA SOURCE
# ─────────────────────────────────────────────
divider("LOAD AND PROCESS HA SOURCE")

ha_raw = pd.read_excel(HA_PATH)
ha_raw.columns = ha_raw.columns.str.strip()

# Forward fill hierarchical Excel layout — patient info only on first row per patient
ha_raw["SubjectID"]   = ha_raw["SubjectID"].ffill()
ha_raw["Sample1Date"] = ha_raw["Sample1Date"].ffill()
ha_raw["Steroids_YN"] = ha_raw["Steroids_YN"].ffill()

ha_raw["SubjectID"]   = pd.to_numeric(ha_raw["SubjectID"], errors="coerce")
ha_raw["Sample1Date"] = pd.to_datetime(ha_raw["Sample1Date"], errors="coerce")

# Strip timezone abbreviations then parse datetime
ha_raw["date and time"] = (
    ha_raw["date and time"]
    .astype(str).str.strip()
    .str.replace(r"\s+(EDT|EST|CDT|CST|MDT|MST|PDT|PST|UTC)$", "", regex=True)
)
ha_raw["date and time"] = pd.to_datetime(ha_raw["date and time"], errors="coerce")
ha_raw.rename(columns={"date and time": "ha_steroid_date"}, inplace=True)

# Use classification sample1_date as the authoritative SD1 date
ha_raw = ha_raw.merge(clf[["SubjectID","sample1_date"]], on="SubjectID", how="left")

# ── Patient-level Steroids_YN ──
ha_status = (
    ha_raw.groupby("SubjectID")["Steroids_YN"]
    .first()
    .astype(str).str.upper().str.strip()
    .reset_index()
)
ha_status["ha_yes"] = ha_status["Steroids_YN"].eq("YES").astype(int)
ha_status["ha_no"]  = ha_status["Steroids_YN"].eq("NO").astype(int)

# ── Build lookup dicts — defined here so they are available in all methods ──
# ha_no_lookup  : SubjectID → 1 if HA says NO steroid
# ha_yes_lookup : SubjectID → 1 if HA says YES steroid
ha_no_lookup  = dict(zip(ha_status["SubjectID"], ha_status["ha_no"]))
ha_yes_lookup = dict(zip(ha_status["SubjectID"], ha_status["ha_yes"]))

# ── Merge ha_yes / ha_no flags into clf ──
clf = clf.merge(ha_status[["SubjectID","ha_yes","ha_no"]], on="SubjectID", how="left")
clf["ha_yes"] = clf["ha_yes"].fillna(0)
clf["ha_no"]  = clf["ha_no"].fillna(0)

# ── Summary of HA patients ──
ha_unique = ha_raw["SubjectID"].dropna().unique()
print(f"\n  HA patients total      : {len(ha_unique)}")
print(f"  Steroids_YN = YES      : {int(ha_status['ha_yes'].sum())} patients")
print(f"  Steroids_YN = NO       : {int(ha_status['ha_no'].sum())} patients")

# Of the YES patients, how many have dated records?
ha_yes_ids   = set(ha_status.loc[ha_status["ha_yes"]==1, "SubjectID"])
ha_with_date = set(ha_raw.loc[ha_raw["ha_steroid_date"].notna(), "SubjectID"])
print(f"\n  Of YES patients ({len(ha_yes_ids)}):")
print(f"    With dated steroid records : {len(ha_yes_ids & ha_with_date)}")
print(f"    Without dated records      : {len(ha_yes_ids - ha_with_date)}")

# Days from SD1 for HA dated records
ha_dated = ha_raw[ha_raw["ha_steroid_date"].notna() &
                  ha_raw["sample1_date"].notna()].copy()
ha_dated["days_from_sd1"] = (ha_dated["ha_steroid_date"] - ha_dated["sample1_date"]).dt.days
print(f"\n  HA dated records — days from SD1 distribution:")
print(ha_dated["days_from_sd1"].describe().to_string())

# Pre-index HA for fast lookup in the windowed classifier
ha_indexed = ha_raw.dropna(subset=["ha_steroid_date"]).set_index("SubjectID")

print(f"\n  HA source loaded and indexed — ready for classification")


# ─────────────────────────────────────────────
# 1. METHOD 1 — existing steroid_group column
# ─────────────────────────────────────────────
divider("1. METHOD 1 — All sources, existing classification")
clf["M1"] = clf["steroid_group"].fillna("Missing")
print(f"  Group counts:\n{clf['M1'].value_counts().to_string()}")


# ─────────────────────────────────────────────
# 2. METHOD 2 — Dated only (charge + manual + HA), no threshold
#
# HA YES patients: their dated records count as before/after SD1
# HA NO patients:  count as confirmed No_Steroid (no dated records needed)
# ─────────────────────────────────────────────
divider("2. METHOD 2 — Dated sources only, no threshold (incl. HA)")

chg_timing = (steroid_chg.dropna(subset=["date","sample1_date"])
              .groupby("SubjectID")
              .apply(lambda g: pd.Series({
                  "m2_chg_before": int((g["date"] < g["sample1_date"]).any()),
                  "m2_chg_after" : int((g["date"] >= g["sample1_date"]).any()),
              }), include_groups=False).reset_index())

man_timing = (manual.dropna(subset=["Time and Date","sample1_date"])
              .groupby("SubjectID")
              .apply(lambda g: pd.Series({
                  "m2_man_before": int((g["Time and Date"] < g["sample1_date"]).any()),
                  "m2_man_after" : int((g["Time and Date"] >= g["sample1_date"]).any()),
              }), include_groups=False).reset_index())

# HA timing — only YES patients with dated records contribute before/after flags
ha_timing_m2 = (ha_raw[ha_raw["SubjectID"].isin(ha_yes_ids)]
                .dropna(subset=["ha_steroid_date","sample1_date"])
                .groupby("SubjectID")
                .apply(lambda g: pd.Series({
                    "m2_ha_before": int((g["ha_steroid_date"] < g["sample1_date"]).any()),
                    "m2_ha_after" : int((g["ha_steroid_date"] >= g["sample1_date"]).any()),
                }), include_groups=False).reset_index())
print(f"  HA YES patients with dated records contributing to timing:")
print(f"    Before SD1 : {int(ha_timing_m2['m2_ha_before'].sum())}")
print(f"    After SD1  : {int(ha_timing_m2['m2_ha_after'].sum())}")

in_charge_ids        = set(charge["SubjectID"].unique())
cohort_ids           = set(clf["SubjectID"].unique())
chg_steroid_ids      = set(steroid_chg["SubjectID"].unique())
chg_confirmed_no_ids = (in_charge_ids & cohort_ids) - chg_steroid_ids

clf = clf.merge(chg_timing,   on="SubjectID", how="left")
clf = clf.merge(man_timing,   on="SubjectID", how="left")
clf = clf.merge(ha_timing_m2, on="SubjectID", how="left")
for col in ["m2_chg_before","m2_chg_after","m2_man_before","m2_man_after",
            "m2_ha_before","m2_ha_after"]:
    clf[col] = clf[col].fillna(0)

m2_before = ((clf["m2_chg_before"]==1) | (clf["m2_man_before"]==1) |
             (clf["m2_ha_before"]==1))
m2_after  = ((clf["m2_chg_after"] ==1) | (clf["m2_man_after"] ==1) |
             (clf["m2_ha_after"]==1))

# Confirmed No = charge confirmed no OR HA says NO
chg_conf_no  = clf["SubjectID"].isin(chg_confirmed_no_ids)
ha_conf_no   = clf["ha_no"] == 1
m2_no_steroid = (~m2_before) & (~m2_after) & (chg_conf_no | ha_conf_no)

clf["M2"] = np.select(
    [m2_before & m2_after, m2_before & ~m2_after,
     ~m2_before & m2_after, m2_no_steroid],
    ["Both_Pre_And_Post","Before_Only","After_Only","No_Steroid"],
    default="Missing")
print(f"  Group counts:\n{clf['M2'].value_counts().to_string()}")


# ─────────────────────────────────────────────
# 3. METHOD 3 — Dated only, ±THRESHOLD_DAYS window (incl. HA)
#
# For HA YES patients:
#   - Dated records within ±7d of SD1 → count as Before or After
#   - Dated records all outside ±7d   → Threshold_Exceeded
#   - No dated records at all         → Missing (can't threshold what has no date)
#
# For HA NO patients:
#   - Always No_Steroid regardless of window
# ─────────────────────────────────────────────
divider(f"3. METHOD 3 — Dated only, ±{THRESHOLD_DAYS}d threshold (incl. HA)")

chg_indexed = steroid_chg.dropna(subset=["date"]).set_index("SubjectID")
man_indexed = manual.dropna(subset=["Time and Date"]).set_index("SubjectID")
# ha_indexed already built in load section

def classify_windowed(sid, sd1, threshold):
    """
    Classify one patient using dated records within ±threshold days of SD1.

    HA NO patients → No_Steroid immediately (confirmed negative, no date needed).
    HA YES patients → their dated records go through the window like charge/manual.
    """
    # HA confirmed NO → No_Steroid regardless
    if ha_no_lookup.get(sid, 0) == 1:
        return "No_Steroid"

    if pd.isna(sd1):
        return "Missing"

    # Pull all dated records from charge, manual, and HA
    chg_dates = (chg_indexed.loc[[sid], "date"]
                 if sid in chg_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))
    man_dates = (man_indexed.loc[[sid], "Time and Date"]
                 if sid in man_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))
    ha_dates  = (ha_indexed.loc[[sid], "ha_steroid_date"]
                 if sid in ha_indexed.index
                 else pd.Series(dtype="datetime64[ns]"))

    all_dates = pd.concat([
        chg_dates.dropna().reset_index(drop=True),
        man_dates.dropna().reset_index(drop=True),
        ha_dates.dropna().reset_index(drop=True),
    ]).dropna()

    # No dated records at all → Missing for Method 3
    if len(all_dates) == 0:
        return "Missing"

    # Apply ±threshold window
    days       = (all_dates - sd1).dt.days
    in_window  = all_dates[days.abs() <= threshold]
    out_window = all_dates[days.abs() >  threshold]

    # All records outside window → Threshold_Exceeded
    if len(in_window) == 0 and len(out_window) > 0:
        return "Threshold_Exceeded"

    # Classify within-window records as before/after SD1
    in_days    = (in_window - sd1).dt.days
    has_before = (in_days < 0).any()
    has_after  = (in_days >= 0).any()

    if has_before and has_after:   return "Both_Pre_And_Post"
    elif has_before:               return "Before_Only"
    elif has_after:                return "After_Only"
    return "Missing"

clf["M3"] = [
    classify_windowed(row["SubjectID"], row["sample1_date"], THRESHOLD_DAYS)
    for _, row in clf.iterrows()
]
print(f"  Group counts:\n{clf['M3'].value_counts().to_string()}")


# ─────────────────────────────────────────────
# 4. METHOD 4 — Thresholded dated + presample + ALIR
# ─────────────────────────────────────────────
divider("4. METHOD 4 — Thresholded dated + presample + ALIR")

presample_yes = pd.to_numeric(clf.get("pre_gc1",      np.nan), errors="coerce") == 1
alir_yes      = pd.to_numeric(clf.get("alir_steroid", np.nan), errors="coerce") == 1

def apply_method4(m3_grp, has_pre, has_alir):
    m3_before  = m3_grp in ("Before_Only","Both_Pre_And_Post")
    m3_after   = m3_grp in ("After_Only", "Both_Pre_And_Post")
    eff_before = m3_before or has_pre
    eff_after  = m3_after  or has_alir
    if eff_before and eff_after:         return "Both_Pre_And_Post"
    elif eff_before:                     return "Before_Only"
    elif eff_after:                      return "After_Only"
    elif m3_grp == "Threshold_Exceeded": return "Threshold_Exceeded"
    elif m3_grp == "No_Steroid":         return "No_Steroid"
    else:                                return "Missing"

clf["M4"] = [
    apply_method4(m3, pre, alir)
    for m3, pre, alir in zip(clf["M3"], presample_yes, alir_yes)
]
print(f"  Group counts:\n{clf['M4'].value_counts().to_string()}")

m4_missing = clf[clf["M4"] == "Missing"]

print("Missing with ALIR=1:")
print(
    (
        pd.to_numeric(
            m4_missing["alir_steroid"],
            errors="coerce"
        ) == 1
    ).sum()
)

print("Missing with pre_gc1=1:")
print(
    (
        pd.to_numeric(
            m4_missing["pre_gc1"],
            errors="coerce"
        ) == 1
    ).sum()
)
# ─────────────────────────────────────────────
# HA PATIENT GROUP BREAKDOWN
# Who from the HA source lands in each group across all 4 methods
# ─────────────────────────────────────────────
divider("HA PATIENT GROUP BREAKDOWN")

ha_ids  = set(ha_raw["SubjectID"].dropna().unique())
ha_rows = clf[clf["SubjectID"].isin(ha_ids)].copy()

# Add HA-specific context columns
ha_rows = ha_rows.merge(
    ha_status[["SubjectID","Steroids_YN","ha_yes","ha_no"]],
    on="SubjectID", how="left"
)

# Add earliest HA steroid date and days from SD1
ha_date_summary = (
    ha_raw.dropna(subset=["ha_steroid_date"])
    .groupby("SubjectID")
    .agg(
        ha_earliest_date=("ha_steroid_date", "min"),
        ha_latest_date  =("ha_steroid_date", "max"),
        ha_n_records    =("ha_steroid_date", "count"),
    )
    .reset_index()
)
ha_rows = ha_rows.merge(ha_date_summary, on="SubjectID", how="left")
ha_rows["ha_earliest_days_from_sd1"] = (
    ha_rows["ha_earliest_date"] - ha_rows["sample1_date"]
).dt.days

# Print full breakdown
print(f"\n  All {len(ha_rows)} HA patients — group assignment across methods:\n")
print(f"  {'SubjectID':>10} {'YN':>5} {'N_dates':>8} {'EarliestDate':>13} "
      f"{'DaysFromSD1':>12} {'M1':<22} {'M2':<22} {'M3':<22} {'M4':<22}")
print(f"  {'─'*10} {'─'*5} {'─'*8} {'─'*13} {'─'*12} {'─'*22} {'─'*22} {'─'*22} {'─'*22}")

for _, r in ha_rows.sort_values("SubjectID").iterrows():
    yn       = str(r.get("Steroids_YN", "?"))
    n_rec    = f"{int(r['ha_n_records'])}" if pd.notna(r.get("ha_n_records")) else "0"
    earliest = (str(r["ha_earliest_date"].date())
                if pd.notna(r.get("ha_earliest_date")) else "no date")
    days     = (f"{int(r['ha_earliest_days_from_sd1'])}"
                if pd.notna(r.get("ha_earliest_days_from_sd1")) else "n/a")
    print(f"  {int(r['SubjectID']):>10} {yn:>5} {n_rec:>8} {earliest:>13} "
          f"{days:>12} {r['M1']:<22} {r['M2']:<22} {r['M3']:<22} {r['M4']:<22}")

# Summary by M3 group for HA patients
print(f"\n  HA patients — M3 group summary:")
print(ha_rows["M3"].value_counts().to_string())
print(f"\n  HA patients — M4 group summary:")
print(ha_rows["M4"].value_counts().to_string())

# Save HA breakdown CSV
ha_csv_cols = ["SubjectID","sample1_date","Steroids_YN","ha_yes","ha_no",
               "ha_n_records","ha_earliest_date","ha_latest_date",
               "ha_earliest_days_from_sd1","M1","M2","M3","M4"]
ha_csv_cols = [c for c in ha_csv_cols if c in ha_rows.columns]
ha_csv_path = os.path.join(OUTPUT_DIR, "ha_patient_group_breakdown.csv")
ha_rows[ha_csv_cols].sort_values("SubjectID").to_csv(ha_csv_path, index=False)
print(f"\n  HA breakdown CSV : {ha_csv_path}")


# ── M3 → M4 transition check ──
divider("M3 → M4 TRANSITION CHECK")
check = clf[clf["M3"] == "Before_Only"][
    ["SubjectID","M3","M4","pre_gc1","alir_steroid"]].copy()
print(f"\n  M3 Before_Only → M4 breakdown:")
print(check["M4"].value_counts().to_string())
moved = check[check["M4"] == "Both_Pre_And_Post"]
print(f"\n  Of {len(check)} M3 Before_Only patients:")
print(f"    Stay Before_Only          : {int((check['M4']=='Before_Only').sum())}")
print(f"    Move to Both_Pre_And_Post : {int((check['M4']=='Both_Pre_And_Post').sum())}")
print(f"    ALIR=1 among movers       : {int((moved['alir_steroid']==1).sum())}")
print(f"    pre_gc1=1 among movers    : {int((moved['pre_gc1']==1).sum())}")

m4_missing = clf[clf["M4"] == "Missing"]

print("\nM4 Missing patients by M1 group")

print(
    m4_missing["M1"]
    .value_counts()
)
# ─────────────────────────────────────────────
# 5. COMPARISON TABLES
# ─────────────────────────────────────────────
divider("5. BUILD COMPARISON TABLES")

def count_pct(series, group, n_total):
    n   = int((series == group).sum())
    pct = n / n_total * 100 if n_total > 0 else 0
    return f"{n} ({pct:.1f}%)"

def build_cohort_table(df, cohort_col=None):
    sub     = df[df[cohort_col]==1].copy() if cohort_col else df.copy()
    n_total = len(sub)
    rows    = {}
    for method_key, method_label in METHODS.items():
        row = {"N": n_total}
        for g in GROUPS:
            row[GROUP_LABELS[g]] = count_pct(sub[method_key], g, n_total)
        rows[method_label] = row
    return pd.DataFrame(rows).T

cohort_tables = {}
for cohort_name, cohort_col in COHORTS.items():
    tbl = build_cohort_table(clf, cohort_col)
    cohort_tables[cohort_name] = tbl
    print(f"\n  {cohort_name} (n={tbl['N'].iloc[0]}):")
    print(tbl.to_string())


# ─────────────────────────────────────────────
# 6. SAVE CSV
# ─────────────────────────────────────────────
divider("6. SAVE CSV")

all_rows = []
for cohort_name, tbl in cohort_tables.items():
    out         = tbl.copy().reset_index()
    out.columns = ["Method"] + list(tbl.columns)
    out.insert(0, "Cohort", cohort_name)
    all_rows.append(out)
flat_df  = pd.concat(all_rows, ignore_index=True)
csv_path = os.path.join(OUTPUT_DIR, "steroid_method_comparison.csv")
flat_df.to_csv(csv_path, index=False)
print(f"\n  Summary CSV     : {csv_path}")

patient_csv = os.path.join(OUTPUT_DIR, "steroid_method_comparison_per_patient.csv")
clf[["SubjectID","sample1_date","steroid_group","M1","M2","M3","M4"]].to_csv(
    patient_csv, index=False)
print(f"  Per-patient CSV : {patient_csv}")


# ─────────────────────────────────────────────
# 7. SAVE PDF
# ─────────────────────────────────────────────
divider("7. SAVE PDF REPORT")

pdf_styles = _pdf_styles()
story      = []
story.append(Paragraph("Steroid Classification — Method Comparison (HA Integrated)",
                        pdf_styles["title"]))
story.append(Paragraph(
    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   "
    f"±{THRESHOLD_DAYS}-day threshold   |   HA source integrated",
    pdf_styles["meta"]))
story.append(Spacer(1, 0.2*cm))
story.append(Paragraph(
    "Method 1: all sources, no threshold. "
    "Method 2: dated sources (charge + manual + HA), any date. "
    f"Method 3: dated sources ±{THRESHOLD_DAYS}d of StudyDay1 — HA NO patients → No_Steroid; "
    "HA YES patients → dated records through ±7d window; "
    "records all outside window → Threshold_Exceeded. "
    "Method 4: Method 3 + presample (gc_pre1=1) as Before + ALIR (alir_steroid=1) as After. "
    f"HA source covers 30 previously-missing patients "
    f"(19 NO → No_Steroid; 11 YES → thresholded by date).",
    pdf_styles["body"]))
story.append(Paragraph(
    f"N (%) shown per group. Threshold Exceeded = all dated records outside "
    f"±{THRESHOLD_DAYS} days of StudyDay1. Missing = no data for that method.",
    pdf_styles["note"]))

for cohort_name, tbl in cohort_tables.items():
    story.append(Paragraph(cohort_name, pdf_styles["h2"]))
    story.extend(_pdf_table(
        tbl.drop(columns=["N"]), pdf_styles,
        caption=f"{cohort_name} — N (%) per group. Total N={tbl['N'].iloc[0]}."))
    story.append(Spacer(1, 0.4*cm))

pdf_path = os.path.join(OUTPUT_DIR, "steroid_method_comparison.pdf")
_build_pdf(story, pdf_path)


# ─────────────────────────────────────────────
# 8. SAVE WORD
# ─────────────────────────────────────────────
divider("8. SAVE WORD REPORT")

doc = Document()
_word_setup(doc)
_word_title_block(
    doc,
    title    = "Steroid Classification — Method Comparison (HA Integrated)",
    subtitle = f"±{THRESHOLD_DAYS}-day threshold | HA source integrated | "
               f"{datetime.now().strftime('%Y-%m-%d')}",
)
doc.add_paragraph(
    "Method 1: all sources, no threshold. "
    "Method 2: dated sources (charge + manual + HA), any date. "
    f"Method 3: dated sources ±{THRESHOLD_DAYS}d of StudyDay1. "
    "HA NO patients → No_Steroid. HA YES patients → through ±7d window. "
    "Method 4: Method 3 + presample (Before) + ALIR (After). "
    "HA source covers 30 previously-missing patients (19 NO; 11 YES).")
note_para = doc.add_paragraph(
    f"N (%) per group. Threshold Exceeded = records outside ±{THRESHOLD_DAYS}d. "
    "Missing = no data.")
for run in note_para.runs:
    run.font.size      = Pt(8)
    run.font.italic    = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
doc.add_paragraph("")

for cohort_name, tbl in cohort_tables.items():
    heading = doc.add_heading(cohort_name, level=1)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    _word_table(
        doc, tbl.drop(columns=["N"]),
        caption=f"{cohort_name} — N (%) per group. Total N={tbl['N'].iloc[0]}.")
    doc.add_paragraph("")

docx_path = os.path.join(OUTPUT_DIR, "steroid_method_comparison.docx")
doc.save(docx_path)
print(f"  Word doc saved : {docx_path}")


# ─────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────
divider("OUTPUTS SAVED")
print(f"\n  Summary CSV      : {csv_path}")
print(f"  Per-patient CSV  : {patient_csv}")
print(f"  HA breakdown CSV : {ha_csv_path}")
print(f"  PDF              : {pdf_path}")
print(f"  Word             : {docx_path}")
print(f"  Log              : {log_path}")

log_file.flush()
log_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. All outputs saved to: {OUTPUT_DIR}")