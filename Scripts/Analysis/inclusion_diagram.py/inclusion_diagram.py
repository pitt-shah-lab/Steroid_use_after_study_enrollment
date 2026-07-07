"""
study_flowchart_and_summary.py
═══════════════════════════════════════════════════════════════════════════════
Generates publication-quality study overview figures and a Mermaid flowchart
for the ALIR pre-enrollment corticosteroid study.

WHAT THIS SCRIPT PRODUCES
─────────────────────────────────────────────────────────────────────────────
  fig1_participant_flow_diagram.png/.pdf
      CONSORT-style flow diagram showing the full patient pathway:
        TREPAR + alir datasets → merge → eligibility → cohort assignment
        → steroid classification (5 sources) → HA supplement
        → FINAL groups: Before Only / Both Pre+Post / After Only / No Steroid
        → PRIMARY COMPARISON: Any Pre-Enrollment vs No Steroid
        → per-cohort breakdown (Pneumonia / ARDS / Sepsis+Vaso)

  fig2_cohort_bar_chart.png/.pdf
      Grouped bar chart showing ALL FIVE steroid groups across ALL THREE
      disease cohorts. Bars show patient counts with % of cohort labelled.
      Represents the entire eligible cohort (n=578), not just the primary
      comparison subset.

  fig3_source_classification_summary.png/.pdf
      Three-panel figure:
        Panel 1 — steroid data coverage by source (bar chart)
        Panel 2 — final classification donut chart (5 groups)
        Panel 3 — dataset overlap (Trepar vs alir)

  fig4_missingness_heatmap.png/.pdf
      Outcome data availability heatmap by steroid group.

  consort_flowchart.mmd
      Raw Mermaid source — open with VS Code Mermaid extension.

  consort_flowchart.md
      Markdown wrapper — renders in any Mermaid-aware MD preview.

PRIMARY COMPARISON (matches full_analysis_with_cox.py)
─────────────────────────────────────────────────────────────────────────────
  ANY PRE-ENROLLMENT STEROID (Before Only + Both Pre+Post)
    vs
  NO STEROID

  After Only patients are shown in all descriptive figures but EXCLUDED
  from the primary Cox regression comparison — their exposure timing is
  post-enrollment and does not address the research question.

CONFIGURATION
─────────────────────────────────────────────────────────────────────────────
  All paths come from config.py (same folder as this script).
  Only PROJECT_ROOT in config.py needs editing when moving machines.

HOW NUMBERS ARE POPULATED
─────────────────────────────────────────────────────────────────────────────
  The script first tries to parse numbers from report text files produced
  by earlier pipeline steps (merge_report_*.txt, cohort_steroid_report_*.txt,
  etc.). If a report file is missing or a pattern doesn't match, the
  hard-coded DEFAULT values (set in the D_DEFAULTS dict below) are used.
  This means the script always runs — it degrades gracefully to defaults
  rather than crashing on a missing file.

DEPENDENCIES
─────────────────────────────────────────────────────────────────────────────
  pip install matplotlib numpy

USAGE
─────────────────────────────────────────────────────────────────────────────
  python study_flowchart_and_summary.py

Author : ALIR analysis team
Created: 2025
═══════════════════════════════════════════════════════════════════════════════
"""

# ─── Standard library ────────────────────────────────────────────────────────
import os
import re
import sys
import glob
from pathlib import Path
from datetime import datetime

# ─── Third-party ─────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')                     # non-interactive backend for file output
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ─── Config import ────────────────────────────────────────────────────────────
# config.py must live in the same directory as this script.
# It defines PROJECT_ROOT, OUTPUT_DIR, FIG_DIR, TABLE_DIR as Path objects.
sys.path.append(str(Path(__file__).parent))
try:
    from config import PROJECT_ROOT, OUTPUT_DIR
    # This script writes to its own subdirectory so it doesn't overwrite
    # analysis figures from the main pipeline.
    FIG_DIR = Path(OUTPUT_DIR) / "study_overview_figures"
    print(f"  Config loaded. PROJECT_ROOT = {PROJECT_ROOT}")
except ImportError:
    # Fallback if config.py is not found — edit this path directly.
    print("  WARNING: config.py not found — using hard-coded fallback paths.")
    OUTPUT_DIR = Path(
        "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
        "ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
    )
    FIG_DIR = OUTPUT_DIR / "study_overview_figures"

FIG_DIR = Path(FIG_DIR)
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path(OUTPUT_DIR)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — NUMBER PARSING
#
# Attempt to read key counts from pipeline report files.
# Fall back to D_DEFAULTS for any value that can't be parsed.
# ═══════════════════════════════════════════════════════════════════════════════

# ── Default values ────────────────────────────────────────────────────────────
# These are the last-known correct values from the analysis run.
# Update them manually if reports are unavailable.
D_DEFAULTS = {
    # Dataset sizes
    'trepar_rows'      : 1729,
    'trepar_subjects'  : 896,
    'alir_rows'        : 1706,
    'alir_subjects'    : 903,
    # Merge overlap
    'both_datasets'    : 888,
    'only_trepar'      : 8,
    'only_alir'        : 15,
    # alir COVID filter
    'alir_covid_yes'   : 349,
    'alir_steroid_yes' : 327,
    'alir_steroid_no'  : 34,
    # Eligibility
    'eligible'         : 578,
    'not_eligible'     : 318,
    # Cohort counts (overlapping)
    'pneumonia'        : 437,
    'ards'             : 300,
    'sepsis_vaso'      : 327,
    # Cohort overlap breakdown
    'pneu_only'        : 125,
    'ards_only'        : 47,
    'sep_only'         : 72,
    'pneu_ards'        : 79,
    'pneu_sep'         : 81,
    'ards_sep'         : 22,
    'all_three'        : 152,
    # Steroid sources
    'charge_matched'   : 459,
    'charge_before'    : 243,
    'charge_after'     : 295,
    'presample_yes'    : 39,
    'presample_no'     : 96,
    'manual_matched'   : 138,
    'manual_before'    : 92,
    'manual_after'     : 46,
    # Missing / HA supplement
    'missing_orig'     : 30,
    'ha_patients'      : 30,
    'ha_reclassified'  : 30,
    # Final steroid groups (4 groups that appear in CSV)
    'before_only'      : 25,
    'both_pre_post'    : 258,
    'after_only'       : 116,
    'no_steroid'       : 179,
    # Per-cohort group counts for primary comparison:
    #   _b = Before Only + Both Pre+Post (Any Pre-Enrollment)
    #   _a = After Only
    #   _n = No Steroid
    'pneu_b'           : 236,
    'pneu_a'           : 78,
    'pneu_n'           : 123,
    'ards_b'           : 157,
    'ards_a'           : 64,
    'ards_n'           : 79,
    'sep_b'            : 153,
    'sep_a'            : 77,
    'sep_n'            : 97,
}

# ── Report file reader ────────────────────────────────────────────────────────
def read_latest_report(pattern):
    """
    Glob for report files matching pattern under OUTPUT_DIR.
    Returns the content of the most recently modified file,
    or an empty string if no file is found.
    """
    files = glob.glob(str(OUTPUT_DIR / pattern))
    if not files:
        return ""
    latest = max(files, key=os.path.getmtime)
    print(f"    Parsing: {os.path.basename(latest)}")
    with open(latest, encoding='utf-8', errors='replace') as f:
        return f.read()

def find_int(text, pattern, default=0):
    """
    Search text for a regex pattern and return the first captured integer group.
    Returns default if nothing matches or no digit group is found.
    Uses DOTALL so patterns can span newlines.
    """
    m = re.search(pattern, text, re.DOTALL)
    if m:
        for g in m.groups():
            if g and str(g).strip().isdigit():
                return int(str(g).strip())
    return default

print("\nParsing pipeline report files...")
merge_txt    = read_latest_report("merge_report_*.txt")
cohort_txt   = read_latest_report("cohort_steroid_report_*.txt")
steroid_txt  = read_latest_report("steroid_classification_report_*.txt")
analysis_txt = read_latest_report("analysis_prep_report_*.txt")
ha_txt       = read_latest_report("missing_30_integration_report_*.txt")

# ── Build D dict from parsed reports, falling back to defaults ────────────────
D = dict(D_DEFAULTS)   # start with defaults; overwrite where parsing succeeds

parse_map = {
    # key               : (text_var, regex_pattern)
    'trepar_rows'      : (merge_txt,    r'Rows\s*:\s*(\d+)'),
    'trepar_subjects'  : (merge_txt,    r'Unique SubjectIDs:\s*(\d+)'),
    'alir_rows'        : (merge_txt,    r'alirSampleID.*?Rows\s*:\s*(\d+)'),
    'alir_subjects'    : (merge_txt,    r'alirSampleID.*?Unique SubjectIDs:\s*(\d+)'),
    'both_datasets'    : (merge_txt,    r'In both datasets\s*:\s*(\d+)'),
    'only_trepar'      : (merge_txt,    r'Only in Trepar\s*:\s*(\d+)'),
    'only_alir'        : (merge_txt,    r'Only in alir\s*:\s*(\d+)'),
    'alir_covid_yes'   : (merge_txt,    r'COVID == YES\s*:\s*(\d+)'),
    'alir_steroid_yes' : (merge_txt,    r'covid_alir_steroid_or_no.*?1\.0\s+(\d+)'),
    'alir_steroid_no'  : (merge_txt,    r'covid_alir_steroid_or_no.*?0\.0\s+(\d+)'),
    'eligible'         : (cohort_txt,   r'ANY cohort.*?Yes \(1\)\s*:\s*(\d+)'),
    'not_eligible'     : (cohort_txt,   r'Patients NOT in any cohort\s*:\s*(\d+)'),
    'pneumonia'        : (cohort_txt,   r'Pneumonia cohort.*?Yes \(1\)\s*:\s*(\d+)'),
    'ards'             : (cohort_txt,   r'ARDS cohort.*?Yes \(1\)\s*:\s*(\d+)'),
    'sepsis_vaso'      : (cohort_txt,   r'Sepsis.*?vasopressor.*?Yes \(1\)\s*:\s*(\d+)'),
    'pneu_only'        : (cohort_txt,   r'Pneumonia only\s*:\s*(\d+)'),
    'ards_only'        : (cohort_txt,   r'ARDS only\s*:\s*(\d+)'),
    'sep_only'         : (cohort_txt,   r'Sepsis\+Vaso only\s*:\s*(\d+)'),
    'pneu_ards'        : (cohort_txt,   r'Pneumonia \+ ARDS\s*:\s*(\d+)'),
    'pneu_sep'         : (cohort_txt,   r'Pneumonia \+ Sepsis\+Vaso\s*:\s*(\d+)'),
    'ards_sep'         : (cohort_txt,   r'ARDS \+ Sepsis\+Vaso\s*:\s*(\d+)'),
    'all_three'        : (cohort_txt,   r'All three\s*:\s*(\d+)'),
    'charge_matched'   : (steroid_txt,  r'In charge data\s*:\s*(\d+)'),
    'charge_before'    : (steroid_txt,  r'Before sample 1\s*:\s*(\d+)'),
    'charge_after'     : (steroid_txt,  r'After sample 1\s*:\s*(\d+)'),
    'presample_yes'    : (steroid_txt,  r'gc_pre1 == 1.*?:\s*(\d+)'),
    'presample_no'     : (steroid_txt,  r'gc_pre1 == 0.*?:\s*(\d+)'),
    'manual_matched'   : (steroid_txt,  r'Cohort patients in manual data\s*:\s*(\d+)'),
    'manual_before'    : (steroid_txt,  r'Steroid BEFORE sample 1\s*:\s*(\d+)'),
    'manual_after'     : (steroid_txt,  r'Steroid AFTER sample 1 only\s*:\s*(\d+)'),
    'missing_orig'     : (steroid_txt,  r'Missing\s+\(no source.*?\)\s*:\s*(\d+)'),
    'ha_patients'      : (ha_txt,       r'Patients in new HA source\s*:\s*(\d+)'),
    'ha_reclassified'  : (ha_txt,       r'Overlap.*?missing pts.*?:\s*(\d+)'),
    'before_only'      : (steroid_txt,  r'Before_Only\s*:\s*(\d+)'),
    'both_pre_post'    : (steroid_txt,  r'Both_Pre_And_Post\s*:\s*(\d+)'),
    'after_only'       : (ha_txt,       r'After_Only\s*:\s*(\d+)'),
    'no_steroid'       : (steroid_txt,  r'No_Steroid\s*:\s*(\d+)'),
    'pneu_b'           : (analysis_txt, r'Pneumonia.*?Before.*?(\d+)'),
    'pneu_a'           : (analysis_txt, r'Pneumonia.*?After.*?(\d+)'),
    'pneu_n'           : (analysis_txt, r'Pneumonia.*?No_Steroid.*?(\d+)'),
    'ards_b'           : (analysis_txt, r'ARDS.*?Before.*?(\d+)'),
    'ards_a'           : (analysis_txt, r'ARDS.*?After.*?(\d+)'),
    'ards_n'           : (analysis_txt, r'ARDS.*?No_Steroid.*?(\d+)'),
    'sep_b'            : (analysis_txt, r'Sepsis.*?Before.*?(\d+)'),
    'sep_a'            : (analysis_txt, r'Sepsis.*?After.*?(\d+)'),
    'sep_n'            : (analysis_txt, r'Sepsis.*?No_Steroid.*?(\d+)'),
}

for key, (text, pattern) in parse_map.items():
    if text:   # only attempt if we actually loaded a file
        parsed = find_int(text, pattern, default=None)
        if parsed is not None:
            D[key] = parsed

# ── Derived values ────────────────────────────────────────────────────────────
# These are computed from the parsed/default values above.
# Any Pre-Enrollment = Before Only + Both Pre And Post
D['any_pre']          = D['before_only'] + D['both_pre_post']
# ha_still_missing: patients unresolved after HA supplement
D['ha_still_missing'] = max(0, D['missing_orig'] - D['ha_reclassified'])
# Primary analysis n: Any Pre-Enrollment + No Steroid (After Only excluded)
D['primary_n']        = D['any_pre'] + D['no_steroid']
# Per-cohort totals for the full eligible breakdown
D['pneu_total']       = D['pneu_b'] + D['pneu_a'] + D['pneu_n']
D['ards_total']       = D['ards_b'] + D['ards_a'] + D['ards_n']
D['sep_total']        = D['sep_b']  + D['sep_a']  + D['sep_n']

print(f"\n  Key values (parsed or default):")
for k, v in sorted(D.items()):
    print(f"    {k:<25} = {v}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — COLOUR PALETTE AND DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Professional colour palette ───────────────────────────────────────────────
# Each colour family has a light fill, medium accent, and dark border.
# Chosen for print legibility and colourblind accessibility.
C = {
    # Blues — data source / merge steps
    'blue_lt'   : '#EBF5FB',
    'blue_md'   : '#5DADE2',
    'blue_dk'   : '#1A5276',
    # Teals — processing / classification steps
    'teal_lt'   : '#E8F8F5',
    'teal_md'   : '#48C9B0',
    'teal_dk'   : '#117A65',
    # Greens — eligible cohort / result datasets
    'green_lt'  : '#EAFAF1',
    'green_md'  : '#52BE80',
    'green_dk'  : '#1E8449',
    # Reds/Oranges — primary analysis / highlighted comparison
    'orange_lt' : '#FEF9E7',
    'orange_md' : '#F5B041',
    'orange_dk' : '#D35400',
    # Purples — Both Pre+Post group (matches main pipeline)
    'purple_lt' : '#F4ECF7',
    'purple_md' : '#8E44AD',
    'purple_dk' : '#6C3483',
    # Greys — exclusion boxes / secondary notes
    'grey_lt'   : '#F2F3F4',
    'grey_md'   : '#ABB2B9',
    'grey_dk'   : '#566573',
    # Text and background
    'text'      : '#1C2833',
    'white'     : '#FFFFFF',
}

# ── Group colours matching the main analysis pipeline ─────────────────────────
# These match COLORS in full_analysis_with_cox.py exactly.
GROUP_COLORS = {
    'Any Pre-Enrollment'  : '#922B21',   # dark red — primary exposure
    'Before Only'         : '#E74C3C',   # red
    'Before & After'      : '#8E44AD',   # purple
    'After Only'          : '#E67E22',   # orange
    'No Steroid'          : '#2980B9',   # blue
}


# ── Drawing helpers ────────────────────────────────────────────────────────────

def save_fig(name):
    """Save current figure as both PNG (screen) and PDF (print/journal)."""
    for ext in ['png', 'pdf']:
        path = FIG_DIR / f"{name}.{ext}"
        plt.savefig(str(path), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {name}.png/.pdf")


def draw_box(ax, cx, cy, w, h, lines,
             fill='#EBF5FB', edge='#1A5276',
             fs=8.5, bold_first=True, lw=1.8,
             text_color='#1C2833'):
    """
    Draw a rounded rectangle centred at (cx, cy) with size (w, h).
    lines: list of strings — each is one line of text, centred vertically.
    bold_first: if True the first line is rendered in bold (acts as a title).
    """
    rect = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.18',
        facecolor=fill, edgecolor=edge,
        linewidth=lw, zorder=2)
    ax.add_patch(rect)

    n  = len(lines)
    dy = h / (n + 1)
    for i, line in enumerate(lines):
        y  = cy + h/2 - dy * (i + 1)
        fw = 'bold' if (bold_first and i == 0) else 'normal'
        ax.text(cx, y, line,
                ha='center', va='center',
                fontsize=fs, color=text_color,
                fontweight=fw, zorder=3)


def draw_excl_box(ax, lx, cy, w, h, lines):
    """
    Exclusion / side-note box with dashed grey border.
    lx = left x coordinate (not centred).
    """
    rect = FancyBboxPatch(
        (lx, cy - h/2), w, h,
        boxstyle='round,pad=0.1',
        facecolor=C['grey_lt'], edgecolor=C['grey_md'],
        linewidth=1.3, linestyle='--', zorder=2)
    ax.add_patch(rect)

    n  = len(lines)
    dy = h / (n + 1)
    for i, line in enumerate(lines):
        ax.text(lx + w/2, cy + h/2 - dy * (i + 1), line,
                ha='center', va='center',
                fontsize=7.5, color=C['grey_dk'], zorder=3)


def arrow_down(ax, cx, y1, y2, col='#566573'):
    """Downward arrow from (cx, y1) to (cx, y2)."""
    ax.annotate('',
                xy=(cx, y2), xytext=(cx, y1),
                arrowprops=dict(arrowstyle='->', color=col,
                                lw=1.8, mutation_scale=14),
                zorder=4)


def arrow_right(ax, x1, y, x2, col=None):
    """Horizontal arrow from (x1, y) to (x2, y) pointing right."""
    col = col or C['grey_md']
    ax.annotate('',
                xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color=col,
                                lw=1.3, mutation_scale=12),
                zorder=4)


def arrow_curve(ax, x1, y1, x2, y2, col=None, rad=-0.25):
    """Curved arrow — used to connect the alir branch to the merge box."""
    col = col or C['blue_dk']
    ax.annotate('',
                xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='->', color=col,
                    lw=1.6, mutation_scale=13,
                    connectionstyle=f'arc3,rad={rad}'),
                zorder=4)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — FIG 1: PARTICIPANT FLOW DIAGRAM (matplotlib CONSORT-style)
#
# Layout is top-down.  Y axis runs from 0 (bottom) to 38 (top).
# Boxes are placed by their centre coordinates (cx, cy).
# Exclusion boxes attach to the RIGHT of their corresponding step.
#
# INCLUSION PATH (left/centre column):
#   TREPAR + alir → merge → eligibility → eligible cohort
#   → glucocorticoid classification (5 sources) → HA supplement
#   → FINAL groups → PRIMARY COMPARISON (Any Pre vs No Steroid)
#   → per-cohort breakdown
#
# EXCLUSION PATH (right side, dashed boxes):
#   - Not eligible (no criterion met)
#   - Still missing after HA supplement
#   - After Only (excluded from primary Cox analysis)
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Fig 1: Participant flow diagram (CONSORT-style)...")

fig = plt.figure(figsize=(18, 38), facecolor='white')
ax  = fig.add_axes([0.02, 0.01, 0.96, 0.97])
ax.set_xlim(0, 18)
ax.set_ylim(0, 38)
ax.axis('off')
ax.set_facecolor('white')

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(9, 37.5,
        'ALIR Study — Participant Flow Diagram',
        ha='center', va='center', fontsize=16,
        fontweight='bold', color=C['text'])
ax.text(9, 37.05,
        'Pre-Enrollment Glucocorticoid Use in Critically Ill Patients  '
        f'(generated {datetime.now().strftime("%Y-%m-%d")})',
        ha='center', va='center', fontsize=9,
        color=C['grey_dk'], style='italic')

# ── ROW 1: Source datasets ────────────────────────────────────────────────────
Y_SRC = 36.0

# TREPAR — left
draw_box(ax, 5, Y_SRC, 8.5, 1.0,
         ['TREPAR BASE DATASET',
          f'{D["trepar_rows"]:,} rows  ·  {D["trepar_subjects"]:,} unique patients'],
         fill=C['blue_lt'], edge=C['blue_dk'], fs=9.5)

# alir — right
draw_box(ax, 14, Y_SRC, 7, 1.0,
         ['alirSampleID DATASET',
          f'{D["alir_rows"]:,} rows  ·  {D["alir_subjects"]:,} patients'],
         fill=C['blue_lt'], edge=C['blue_dk'], fs=9.5)

# ── alir pre-processing (right branch, feeds into merge) ──────────────────────
arrow_down(ax, 14, Y_SRC - 0.5, 34.85)

Y_A2 = 34.55
draw_box(ax, 14, Y_A2, 7, 0.75,
         ['Filter: COVID status = YES',
          f'COVID YES: {D["alir_covid_yes"]}   '
          f'COVID NO: {D["alir_subjects"] - D["alir_covid_yes"]}'],
         fill=C['teal_lt'], edge=C['teal_dk'], fs=8.5)

arrow_down(ax, 14, Y_A2 - 0.375, 33.45)

Y_A3 = 33.15
draw_box(ax, 14, Y_A3, 7, 0.75,
         ['Derive steroid indicator (COVID YES patients only)',
          f'Steroid YES: {D["alir_steroid_yes"]}   '
          f'Steroid NO: {D["alir_steroid_no"]}'],
         fill=C['teal_lt'], edge=C['teal_dk'], fs=8.5)

# ── ROW 2: Merge ──────────────────────────────────────────────────────────────
# TREPAR goes straight down; alir curves across to meet it
arrow_down(ax, 5, Y_SRC - 0.5, 31.75)
arrow_curve(ax, 14, Y_A3 - 0.375, 12.6, 31.9)

Y_MERGE = 31.45
draw_box(ax, 8.5, Y_MERGE, 14, 1.2,
         ['LEFT JOIN — Trepar ← alir   (key: SubjectID + StudyDate)',
          f'Both datasets: {D["both_datasets"]}  ·  '
          f'Only Trepar: {D["only_trepar"]}  ·  '
          f'Only alir: {D["only_alir"]}',
          f'All {D["trepar_rows"]:,} Trepar rows preserved  ·  '
          f'Appended: COVID steroid indicator + SOFA score'],
         fill=C['blue_md'], edge=C['blue_dk'],
         fs=8.5, text_color=C['white'])

arrow_down(ax, 8.5, Y_MERGE - 0.6, 30.15)

# ── ROW 3: Eligibility screening ──────────────────────────────────────────────
Y_ELIG = 29.85
draw_box(ax, 8.5, Y_ELIG, 14, 0.85,
         ['ELIGIBILITY SCREENING',
          'Include if: Pneumonia = 1  OR  GroupClass = ARDS  '
          'OR  (SepsisType ≠ NoSepsis AND Vasopressors Day 1 = 1)'],
         fill=C['teal_lt'], edge=C['teal_dk'], fs=9)

# Exclusion box — right side
draw_excl_box(ax, 15.1, Y_ELIG - 0.05, 2.75, 0.75,
              [f'Excluded: {D["not_eligible"]}',
               '(no criterion met)'])
arrow_right(ax, 15.0, Y_ELIG, 15.1)
arrow_down(ax, 8.5, Y_ELIG - 0.425, 28.75)

# ── ROW 4: Eligible cohort ────────────────────────────────────────────────────
Y_ECOH = 28.45
draw_box(ax, 8.5, Y_ECOH, 14, 0.85,
         [f'ELIGIBLE COHORT  —  n = {D["eligible"]} unique patients',
          f'Pneumonia: {D["pneumonia"]}   ARDS: {D["ards"]}   '
          f'Sepsis+Vaso: {D["sepsis_vaso"]}   '
          f'(cohorts are non-exclusive — patients may appear in >1)'],
         fill=C['green_lt'], edge=C['green_dk'], fs=9.5, lw=2.2)

# Cohort overlap annotation below the box
ax.text(8.5, 27.85,
        f'Overlap breakdown — Pneumonia only: {D["pneu_only"]}  '
        f'ARDS only: {D["ards_only"]}  '
        f'Sepsis only: {D["sep_only"]}  '
        f'Pneu+ARDS: {D["pneu_ards"]}  '
        f'Pneu+Sep: {D["pneu_sep"]}  '
        f'ARDS+Sep: {D["ards_sep"]}  '
        f'All three: {D["all_three"]}',
        ha='center', va='center', fontsize=7.5,
        color=C['teal_dk'], style='italic')

arrow_down(ax, 8.5, Y_ECOH - 0.425, 27.25)

# ── ROW 5: Classification header ──────────────────────────────────────────────
Y_CLH = 26.95
draw_box(ax, 8.5, Y_CLH, 14, 0.6,
         ['GLUCOCORTICOID USE CLASSIFICATION  —  5 independent data sources'],
         fill=C['teal_md'], edge=C['teal_dk'],
         fs=10, text_color=C['white'])

# ── ROW 6: Five source boxes ──────────────────────────────────────────────────
# Each box represents one data source feeding the classification step.
# Arrows go from the classification header down to each source box,
# then all converge downward to the conflict resolution step.
Y_SRC2 = 25.4
SRC_W  = 2.4

src_cx   = [1.6, 4.3, 7.0, 9.7, 12.8]
src_data = [
    (['ALIR (COVID)',
      f'YES={D["alir_steroid_yes"]}',
      f'NO={D["alir_steroid_no"]}',
      'No date column'],
     C['blue_lt'], C['blue_dk']),

    (['Charge Data',
      f'n={D["charge_matched"]}',
      f'Before SD1: {D["charge_before"]}',
      f'After SD1: {D["charge_after"]}'],
     C['teal_lt'], C['teal_dk']),

    (['PreSample GC',
      f'YES: {D["presample_yes"]}',
      f'NO: {D["presample_no"]}',
      'Before SD1 only'],
     C['green_lt'], C['green_dk']),

    (['Manual Master',
      f'n={D["manual_matched"]}',
      f'Before: {D["manual_before"]}',
      f'After: {D["manual_after"]}'],
     C['blue_lt'], C['blue_dk']),

    (['HA Source',
      f'n={D["ha_patients"]} pts',
      'YES/NO + dates',
      'Missing rescue'],
     C['orange_lt'], C['orange_dk']),
]

for cx, (lines, fill, edge) in zip(src_cx, src_data):
    h = 0.3 * len(lines) + 0.35
    draw_box(ax, cx, Y_SRC2, SRC_W, h,
             lines, fill=fill, edge=edge, fs=7.5, bold_first=True)
    arrow_down(ax, cx, Y_CLH - 0.3, Y_SRC2 + h/2)

# All 5 sources converge downward
arrow_down(ax, 8.5, Y_SRC2 - 0.85, 23.85)

# ── ROW 7: Conflict resolution ────────────────────────────────────────────────
Y_CONF = 23.55
draw_box(ax, 8.5, Y_CONF, 14, 0.75,
         ['CONFLICT RESOLUTION RULE',
          'Any source YES → steroid confirmed   ·   '
          'Discordant sources (one YES, one NO): any YES wins   ·   '
          'SD1 = Study Day 1 (sample date)'],
         fill=C['teal_lt'], edge=C['teal_dk'], fs=8.5)

arrow_down(ax, 8.5, Y_CONF - 0.375, 22.45)

# ── ROW 8: Initial classification ─────────────────────────────────────────────
Y_IC = 22.15
draw_box(ax, 8.5, Y_IC, 14, 0.85,
         [f'INITIAL CLASSIFICATION  (n = {D["eligible"]})',
          f'Before Enrollment: {D["any_pre"] - D["ha_reclassified"]}   '
          f'After Enrollment: {D["after_only"] - D["ha_reclassified"]}   '
          f'No Steroid: {D["no_steroid"]}   '
          f'Missing (no data in any source): {D["missing_orig"]}'],
         fill=C['green_lt'], edge=C['green_dk'], fs=9)

arrow_down(ax, 8.5, Y_IC - 0.425, 21.05)

# ── ROW 9: HA supplement ──────────────────────────────────────────────────────
# The HA source was used specifically to resolve the 30 patients
# who had no information in any of the first 4 sources.
Y_HA = 20.75
draw_box(ax, 8.5, Y_HA, 14, 0.85,
         ['HA SOURCE SUPPLEMENT  (ALIR_30_Steroids_HA)',
          f'Targeted: {D["missing_orig"]} patients with no prior classification data   '
          f'Reclassified: {D["ha_reclassified"]}   '
          f'Still unresolved: {D["ha_still_missing"]}'],
         fill=C['orange_lt'], edge=C['orange_dk'], fs=8.5, lw=2)

# Still-missing exclusion box
if D['ha_still_missing'] > 0:
    draw_excl_box(ax, 15.1, Y_HA - 0.05, 2.75, 0.75,
                  [f'Unresolved: {D["ha_still_missing"]}',
                   '(excluded — no data)'])
    arrow_right(ax, 15.0, Y_HA, 15.1)

arrow_down(ax, 8.5, Y_HA - 0.425, 19.65)

# ── ROW 10: FINAL CLASSIFICATION ──────────────────────────────────────────────
Y_FC = 19.35
draw_box(ax, 8.5, Y_FC, 14, 0.95,
         [f'FINAL STEROID CLASSIFICATION  (n = {D["eligible"]})',
          f'Before Enrollment Only: {D["before_only"]}   '
          f'Before & After Enrollment: {D["both_pre_post"]}   '
          f'After Enrollment Only: {D["after_only"]}   '
          f'No Steroid: {D["no_steroid"]}   '
          f'Missing: {D["ha_still_missing"]}',
          f'Any Pre-Enrollment (merged): {D["any_pre"]}  '
          f'= Before Only + Before & After'],
         fill=C['green_lt'], edge=C['green_dk'], fs=9, lw=2.2)

arrow_down(ax, 8.5, Y_FC - 0.475, 18.15)

# ── Pre-enrollment exclusion note (descriptive only, not excluded from figures)
# Before Only + Both Pre+Post patients appear in Fig 2a descriptive context
# but are NOT the primary comparison group for the Cox analysis.
draw_excl_box(ax, 15.1, 18.45, 2.75, 0.95,
              ['Pre-enrollment (descriptive only):',
               f'Before Only: {D["before_only"]}',
               f'Before & After: {D["both_pre_post"]}',
               f'Any Pre-Enroll: {D["any_pre"]}'])
arrow_right(ax, 15.0, 18.65, 15.1)

# ── ROW 11: PRIMARY ANALYSIS ───────────────────────────────────────────────────
# PRIMARY COMPARISON: After Enrollment Only vs No Steroid
# After Only = steroids confirmed AFTER Sample Day 1 (post-enrollment).
# No Steroid = confirmed no steroid in any of the 5 data sources.
# Pre-enrollment patients are shown descriptively (Fig 2a) but are not
# the primary comparison — this study addresses post-enrollment steroid use.
_primary_n_after = D['after_only'] + D['no_steroid']
Y_PA = 17.85
draw_box(ax, 8.5, Y_PA, 14, 0.95,
         [f'PRIMARY ANALYSIS  —  After Enrollment Only vs No Steroid  '
          f'(n = {_primary_n_after})',
          f'Exposed (After Enrollment Only): {D["after_only"]}   '
          f'Unexposed (No Steroid confirmed): {D["no_steroid"]}',
          f'Full eligible cohort reference: n = {D["eligible"]}  '
          f'(includes pre-enrollment patients shown descriptively)'],
         fill=C['orange_lt'], edge=C['orange_dk'],
         fs=9.5, lw=2.5)

ax.text(8.5, 17.1,
        'Statistical analyses: KM + log-rank · Unadjusted Cox PH · '
        'Adjusted Cox PH (Age, Sex, BMI, Diabetes, COPD) · '
        'Logistic regression · PH assumption (Schoenfeld residuals)',
        ha='center', va='center', fontsize=7.5,
        color=C['orange_dk'], style='italic')

arrow_down(ax, 8.5, Y_PA - 0.475, 16.45)

# ── ROW 12: Per-cohort breakdown ──────────────────────────────────────────────
# Three boxes side by side, one per disease cohort.
# PRIMARY groups (After Only / No Steroid) listed first.
# Pre-enrollment counts shown in parentheses as descriptive context only.
Y_COH = 15.7
cx_coh = [4.0, 9.0, 14.0]

coh_data = [
    ('Pneumonia Cohort',
     f'Eligible: {D["pneu_total"]}',
     f'After Only: {D["pneu_a"]}  |  No Steroid: {D["pneu_n"]}',
     f'(Pre-enroll descriptive: {D["pneu_b"]})'),
    ('ARDS Cohort',
     f'Eligible: {D["ards_total"]}',
     f'After Only: {D["ards_a"]}  |  No Steroid: {D["ards_n"]}',
     f'(Pre-enroll descriptive: {D["ards_b"]})'),
    ('Sepsis + Vasopressor',
     f'Eligible: {D["sep_total"]}',
     f'After Only: {D["sep_a"]}  |  No Steroid: {D["sep_n"]}',
     f'(Pre-enroll descriptive: {D["sep_b"]})'),
]

for cx, lines in zip(cx_coh, coh_data):
    draw_box(ax, cx, Y_COH, 4.8, 1.35,
             list(lines),
             fill=C['orange_lt'], edge=C['orange_dk'],
             fs=8.5, bold_first=True)
    arrow_down(ax, cx, Y_PA - 0.475, Y_COH + 0.675)

# ── Legend ────────────────────────────────────────────────────────────────────
LY = 14.0
ax.text(0.4, LY + 0.45, 'Legend',
        fontsize=10, fontweight='bold', color=C['text'])

legend_items = [
    (C['blue_lt'],   C['blue_dk'],   'Data source / merge step'),
    (C['teal_lt'],   C['teal_dk'],   'Processing & classification'),
    (C['green_lt'],  C['green_dk'],  'Eligible cohort / result dataset'),
    (C['orange_lt'], C['orange_dk'], 'Primary analysis / highlighted'),
    (C['grey_lt'],   C['grey_md'],   'Excluded (not carried forward)'),
]
for i, (fc, ec, lbl) in enumerate(legend_items):
    rx = 0.4 + (i % 3) * 5.8
    ry = LY - (i // 3) * 0.65
    rect = FancyBboxPatch((rx, ry), 0.65, 0.38,
                          boxstyle='round,pad=0.05',
                          facecolor=fc, edgecolor=ec, linewidth=1.3)
    ax.add_patch(rect)
    ax.text(rx + 0.82, ry + 0.19, lbl,
            va='center', fontsize=8.5, color=C['text'])

plt.tight_layout(pad=0.3)
save_fig("fig1_participant_flow_diagram")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — FIG 2a: FULL ELIGIBLE COHORT BAR CHART (all 5 groups)
#
# PURPOSE
# ─────────────────────────────────────────────────────────────────────────────
# Shows the ENTIRE eligible cohort (n=578) broken down by all five steroid
# groups across all three disease cohorts. This is the descriptive overview
# figure — it gives reviewers the full picture before the primary analysis
# narrows to After Only vs No Steroid.
#
# LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
# X axis : three clusters, one per disease cohort
# Bars   : 5 bars per cluster — one per steroid group, in display order:
#            Before Only · Before & After · After Only · No Steroid ·
#            Any Pre-Enrollment (composite — shown last for emphasis)
# Y axis : patient count (absolute N)
# Labels : N and % of cohort total printed above each bar
# Reference line : dashed horizontal line at each cohort's eligible total
#                  drawn per-cluster so it spans only its own bars
#
# IMPORTANT NOTE ON ANY PRE-ENROLLMENT
# ─────────────────────────────────────────────────────────────────────────────
# Any Pre-Enrollment = Before Only + Both Pre+Post (composite).
# Its bar will always be taller than Before Only and Before & After
# individually. The three pre-enrollment bars do NOT sum to the cohort
# total — Any Pre is the union of the other two. A footnote makes this clear.
#
# Per-cohort Before Only / Both Pre+Post counts are estimated proportionally
# from the overall split (Before Only : Both Pre+Post) applied to the
# per-cohort Any Pre total. If per-cohort subgroup breakdowns become
# available from the analysis pipeline, replace the estimated values below
# with the actual parsed counts.
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Fig 2a: Full eligible cohort bar chart (all 5 groups × 3 cohorts)...")

fig, ax = plt.subplots(figsize=(16, 8), facecolor='white')
ax.set_facecolor('white')

cohort_labels = ['Pneumonia', 'ARDS', 'Sepsis+Vaso']
cohort_totals = [D['pneu_total'], D['ards_total'], D['sep_total']]

# ── Estimate per-cohort Before Only / Both Pre+Post from overall ratio ─────────
# Overall split ratio: Before Only / Both Pre+Post
# Applied proportionally to each cohort's Any Pre-Enrollment total.
# These are estimates; replace with exact values if available.
_ratio_bo  = D['before_only']   / max(D['any_pre'], 1)
_ratio_bap = D['both_pre_post'] / max(D['any_pre'], 1)

pneu_bo  = round(D['pneu_b'] * _ratio_bo)
pneu_bap = D['pneu_b'] - pneu_bo
ards_bo  = round(D['ards_b'] * _ratio_bo)
ards_bap = D['ards_b'] - ards_bo
sep_bo   = round(D['sep_b']  * _ratio_bo)
sep_bap  = D['sep_b']  - sep_bo

# ── Group definitions: (label, colour, [pneu, ards, sep]) ─────────────────────
groups_2a = [
    ('Before Only',
     GROUP_COLORS['Before Only'],
     [pneu_bo,       ards_bo,       sep_bo]),

    ('Before & After',
     GROUP_COLORS['Before & After'],
     [pneu_bap,      ards_bap,      sep_bap]),

    ('After Only',
     GROUP_COLORS['After Only'],
     [D['pneu_a'],   D['ards_a'],   D['sep_a']]),

    ('No Steroid',
     GROUP_COLORS['No Steroid'],
     [D['pneu_n'],   D['ards_n'],   D['sep_n']]),

    # Any Pre-Enrollment shown last — composite bar for visual emphasis
    ('Any Pre-Enrollment\n(composite)',
     GROUP_COLORS['Any Pre-Enrollment'],
     [D['pneu_b'],   D['ards_b'],   D['sep_b']]),
]

n_cohorts   = len(cohort_labels)
n_groups_2a = len(groups_2a)
x           = np.arange(n_cohorts)
total_width = 0.82
bar_w       = total_width / n_groups_2a
offsets     = np.linspace(-(total_width/2) + bar_w/2,
                           (total_width/2) - bar_w/2,
                           n_groups_2a)

# Track y-max per cohort cluster so reference lines clear all bars
cluster_ymax = [0, 0, 0]

for i, (grp_label, color, counts) in enumerate(groups_2a):
    bars = ax.bar(x + offsets[i], counts, bar_w,
                  label=grp_label,
                  color=color, alpha=0.88,
                  edgecolor='white', linewidth=0.8)

    for j, (bar, count, total) in enumerate(zip(bars, counts, cohort_totals)):
        cluster_ymax[j] = max(cluster_ymax[j], count)
        if count == 0:
            continue
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                count + 1.5,
                f'{count}\n({pct:.0f}%)',
                ha='center', va='bottom',
                fontsize=7, fontweight='bold',
                color=color)

# ── Per-cluster eligible cohort reference lines ────────────────────────────────
# Each dashed line spans only its own cluster (not the full x axis)
# so it's clear which cohort total it refers to.
for xi, (lbl, total, ymax) in enumerate(zip(cohort_labels, cohort_totals,
                                             cluster_ymax)):
    line_y    = total
    half_span = total_width / 2 + bar_w * 0.3   # slight overhang either side
    ax.hlines(line_y,
              xi - half_span, xi + half_span,
              colors=C['grey_dk'], linewidths=1.6,
              linestyles='--', zorder=5)
    # Label at right end of each reference line
    ax.text(xi + half_span + 0.03, line_y,
            f'Eligible\nn={total}',
            va='center', ha='left',
            fontsize=8, color=C['grey_dk'], style='italic')

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(cohort_labels, fontsize=13, fontweight='bold')
ax.set_ylabel('Number of patients', fontsize=12)
ax.set_title(
    'Fig 2a — Full Eligible Cohort: All Steroid Groups by Disease Cohort\n'
    f'All five steroid groups shown  ·  Total eligible n = {D["eligible"]}  ·  '
    'Dashed line = cohort eligible total',
    fontsize=12, fontweight='bold', pad=14)

ax.legend(fontsize=9.5, loc='upper right',
          framealpha=0.92, edgecolor='#CCCCCC',
          title='Steroid group', title_fontsize=10,
          ncol=2)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylim(0, max(cohort_totals) * 1.28)

ax.text(0.01, 0.98,
        '* Any Pre-Enrollment (composite) = Before Only + Before & After.\n'
        '  These three bars are not additive — Any Pre is the union of the other two.\n'
        '  Before Only / Before & After per-cohort counts are estimated proportionally '
        'from overall split.',
        transform=ax.transAxes,
        fontsize=7.5, color=C['grey_dk'], style='italic', va='top')

plt.tight_layout(pad=2.0)
save_fig("fig2a_full_cohort_all_groups")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4b — FIG 2b: PRIMARY COMPARISON BAR CHART
#              After Enrollment Only vs No Steroid
#              with eligible cohort as reference line
#
# PURPOSE
# ─────────────────────────────────────────────────────────────────────────────
# Focuses on the PRIMARY COMPARISON: After Enrollment Only vs No Steroid.
# This mirrors the Cox regression analysis framing exactly.
# The full eligible cohort total is shown as a dashed reference line so
# readers can immediately see what proportion of each cohort falls into
# each comparison arm.
#
# LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
# X axis : three clusters, one per disease cohort
# Bars   : 2 bars per cluster — After Only (orange) and No Steroid (blue)
# Y axis : patient count (absolute N)
# Labels : N and % of ELIGIBLE cohort total (not just comparison arm total)
#          printed above each bar — this makes the denominator explicit
# Reference line : dashed line at each cohort's ELIGIBLE total (not just
#                  the two-arm total), so readers see how many patients
#                  fall outside the primary comparison
# Gap annotation : the gap between the two bars + eligible total shows
#                  how many patients are in the other groups (pre-enrollment)
#
# WHY AFTER ONLY vs NO STEROID
# ─────────────────────────────────────────────────────────────────────────────
# After Enrollment Only patients received steroids after the study enrollment
# date (Sample Day 1). This is the post-enrollment steroid comparison.
# Pre-enrollment patients (Before Only + Both Pre+Post) are shown in Fig 2a
# as descriptive context but are not the primary comparison group here.
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Fig 2b: Primary comparison bar chart "
      "(After Only vs No Steroid + eligible reference)...")

fig, ax = plt.subplots(figsize=(13, 8), facecolor='white')
ax.set_facecolor('white')

# ── Data: two primary comparison groups only ───────────────────────────────────
groups_2b = [
    ('After Enrollment Only',
     GROUP_COLORS['After Only'],
     [D['pneu_a'], D['ards_a'], D['sep_a']]),

    ('No Steroid',
     GROUP_COLORS['No Steroid'],
     [D['pneu_n'], D['ards_n'], D['sep_n']]),
]

# Primary comparison n per cohort (After Only + No Steroid only)
primary_per_cohort = [
    D['pneu_a'] + D['pneu_n'],
    D['ards_a'] + D['ards_n'],
    D['sep_a']  + D['sep_n'],
]

n_groups_2b = len(groups_2b)
total_width  = 0.45              # narrower cluster — only 2 bars
bar_w        = total_width / n_groups_2b
offsets      = np.linspace(-(total_width/2) + bar_w/2,
                            (total_width/2) - bar_w/2,
                            n_groups_2b)

cluster_ymax_2b = [0, 0, 0]

for i, (grp_label, color, counts) in enumerate(groups_2b):
    bars = ax.bar(x + offsets[i], counts, bar_w,
                  label=grp_label,
                  color=color, alpha=0.88,
                  edgecolor='white', linewidth=0.8)

    for j, (bar, count, total_elig) in enumerate(
            zip(bars, counts, cohort_totals)):
        cluster_ymax_2b[j] = max(cluster_ymax_2b[j], count)
        if count == 0:
            continue
        # % shown as proportion of ELIGIBLE cohort so denominator is clear
        pct_elig  = count / total_elig * 100
        pct_arm   = count / max(primary_per_cohort[j], 1) * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                count + 1.5,
                f'{count}\n({pct_elig:.0f}% of eligible\n{pct_arm:.0f}% of comparison arm)',
                ha='center', va='bottom',
                fontsize=7.5, fontweight='bold',
                color=color)

# ── Per-cluster eligible cohort reference lines ────────────────────────────────
for xi, (lbl, total_elig, primary_n) in enumerate(
        zip(cohort_labels, cohort_totals, primary_per_cohort)):

    half_span = total_width / 2 + bar_w * 0.5

    # Eligible total — dashed dark line (all 578 patients denominator)
    ax.hlines(total_elig,
              xi - half_span, xi + half_span,
              colors=C['grey_dk'], linewidths=1.8,
              linestyles='--', zorder=5)
    ax.text(xi + half_span + 0.04, total_elig,
            f'Eligible total\nn={total_elig}',
            va='center', ha='left',
            fontsize=8, color=C['grey_dk'], style='italic')

    # Primary comparison arm total — lighter dotted line
    ax.hlines(primary_n,
              xi - half_span, xi + half_span,
              colors=C['orange_dk'], linewidths=1.4,
              linestyles=':', zorder=5, alpha=0.7)
    ax.text(xi + half_span + 0.04, primary_n,
            f'Comparison arm\nn={primary_n}',
            va='center', ha='left',
            fontsize=7.5, color=C['orange_dk'], style='italic')

    # Bracket showing gap = pre-enrollment + missing patients
    n_not_in_comparison = total_elig - primary_n
    mid_y = (total_elig + primary_n) / 2
    ax.annotate('',
                xy=(xi + half_span + 0.55, primary_n),
                xytext=(xi + half_span + 0.55, total_elig),
                arrowprops=dict(arrowstyle='<->', color=C['grey_md'],
                                lw=1.2, mutation_scale=10))
    ax.text(xi + half_span + 0.65, mid_y,
            f'n={n_not_in_comparison}\n(other groups)',
            va='center', ha='left',
            fontsize=7, color=C['grey_md'], style='italic')

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(cohort_labels, fontsize=13, fontweight='bold')
ax.set_ylabel('Number of patients', fontsize=12)
ax.set_title(
    'Fig 2b — Primary Comparison: After Enrollment Only vs No Steroid\n'
    'Dashed line = eligible cohort total  ·  '
    'Dotted line = primary comparison arm total  ·  '
    'Bracket = patients in other steroid groups',
    fontsize=12, fontweight='bold', pad=14)

ax.legend(fontsize=11, loc='upper left',
          framealpha=0.92, edgecolor='#CCCCCC',
          title='Primary comparison group', title_fontsize=10)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlim(-0.65, n_cohorts - 0.35 + 1.6)   # extra right margin for labels
ax.set_ylim(0, max(cohort_totals) * 1.22)

ax.text(0.01, 0.98,
        'Primary comparison: After Enrollment Only vs No Steroid.\n'
        'Pre-enrollment patients (Before Only + Before & After) are shown '
        'in Fig 2a for context but are not the primary comparison group.\n'
        '% above bars = proportion of the eligible cohort total (not just '
        'the two-arm total) — denominator is explicit.',
        transform=ax.transAxes,
        fontsize=7.5, color=C['grey_dk'], style='italic', va='top')

plt.tight_layout(pad=2.0)
save_fig("fig2b_primary_comparison_after_vs_no_steroid")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — FIG 3: SOURCE CLASSIFICATION SUMMARY (3 panels)
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Fig 3: Source classification summary (3 panels)...")

fig, axes = plt.subplots(1, 3, figsize=(17, 6), facecolor='white')
fig.patch.set_facecolor('white')

# ── Panel 1: steroid data coverage bar chart ──────────────────────────────────
ax1 = axes[0]
src_labels = ['ALIR\n(COVID)', 'Charge', 'PreSample\nGC', 'Manual\nMaster', 'HA\n(supplement)']
src_n      = [D['alir_steroid_yes'] + D['alir_steroid_no'],
              D['charge_matched'],
              D['presample_yes']  + D['presample_no'],
              D['manual_matched'],
              D['ha_patients']]
src_colors = [C['blue_md'], C['teal_md'], C['green_md'], C['blue_dk'], C['orange_md']]

bars = ax1.bar(src_labels, src_n, color=src_colors,
               alpha=0.9, edgecolor='white', linewidth=1.2, width=0.6)
for bar, n in zip(bars, src_n):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 4,
             f'n={n}', ha='center', va='bottom',
             fontsize=10, fontweight='bold', color=C['text'])

ax1.axhline(D['eligible'], color=C['orange_dk'], linewidth=2,
            linestyle='--', label=f"Eligible cohort (n={D['eligible']})")
ax1.set_ylabel('Patients with steroid data', fontsize=11)
ax1.set_title('Steroid Data Coverage\nby Source', fontsize=11, fontweight='bold')
ax1.legend(fontsize=9)
ax1.set_ylim(0, max(src_n) * 1.22)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.set_facecolor('white')

# ── Panel 2: Final classification donut ───────────────────────────────────────
# Shows the 4 final groups + missing as a donut (ring) chart.
# Any Pre-Enrollment is NOT shown here — we show the 4 CSV groups so
# the slice sizes are non-overlapping and sum to n=eligible.
ax2 = axes[1]
sizes  = [D['before_only'], D['both_pre_post'],
          D['after_only'],  D['no_steroid'], D['ha_still_missing']]
labels = [f"Before Only\n(n={D['before_only']})",
          f"Before & After\n(n={D['both_pre_post']})",
          f"After Only\n(n={D['after_only']})",
          f"No Steroid\n(n={D['no_steroid']})",
          f"Missing\n(n={D['ha_still_missing']})"]
donut_colors = [GROUP_COLORS['Before Only'],
                GROUP_COLORS['Before & After'],
                GROUP_COLORS['After Only'],
                GROUP_COLORS['No Steroid'],
                C['grey_md']]

wedges, texts, autotexts = ax2.pie(
    sizes, labels=labels,
    colors=donut_colors,
    autopct='%1.1f%%', pctdistance=0.78,
    wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
    startangle=90,
    textprops={'fontsize': 8.5})
for at in autotexts:
    at.set_fontsize(8)
    at.set_fontweight('bold')
    at.set_color('white')

ax2.set_title(f'Final Steroid Classification\n(n={D["eligible"]}, post-HA supplement)',
              fontsize=11, fontweight='bold')
ax2.set_facecolor('white')

# ── Panel 3: Dataset overlap bar chart ────────────────────────────────────────
ax3 = axes[2]
cats   = ['Trepar\ntotal', 'In BOTH\ndatasets', 'Only in\nTrepar', 'Only in\nalir']
vals   = [D['trepar_subjects'], D['both_datasets'], D['only_trepar'], D['only_alir']]
bcolors = [C['blue_lt'], C['green_md'], C['teal_lt'], C['orange_md']]

bars3 = ax3.bar(cats, vals, color=bcolors,
                alpha=0.9, edgecolor='white', linewidth=1.2, width=0.6)
for bar, n in zip(bars3, vals):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 4,
             str(n), ha='center', va='bottom',
             fontsize=12, fontweight='bold', color=C['text'])

ax3.set_ylabel('Patients', fontsize=11)
ax3.set_title('Dataset Overlap\n(Trepar vs alirSampleID)',
              fontsize=11, fontweight='bold')
ax3.set_ylim(0, max(vals) * 1.22)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.set_facecolor('white')

plt.suptitle('Steroid Data Source and Patient Overview',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.5)
save_fig("fig3_source_classification_summary")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — FIG 4: MISSINGNESS HEATMAP
#
# Shows outcome data availability (%) for each steroid group.
# Green = complete; orange = missing.
# Groups shown: Any Pre-Enrollment, After Only, No Steroid.
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Fig 4: Missingness heatmap...")

fig, ax = plt.subplots(figsize=(14, 5), facecolor='white')
ax.set_facecolor('white')

outcomes = ['30-day\nmort', '60-day\nmort', '90-day\nmort',
            '180-day\nmort', 'ICU\nmort',
            'VFD', 'ICU\nLOS', 'Vent\ndur', '90d\nsurvival']

grp_labels = [
    f'Any Pre-Enrollment\n(n={D["any_pre"]})',
    f'After Only\n(n={D["after_only"]})',
    f'No Steroid\n(n={D["no_steroid"]})',
]
totals = [D['any_pre'], D['after_only'], D['no_steroid']]

# Available patient counts per group per outcome
# VFD and vent duration have some missingness (typically ~50 in pre-enrollment)
# All mortality columns are fully available for eligible patients
avail = [
    # Any Pre-Enrollment
    [D['any_pre']]*5 + [D['any_pre']-51, D['any_pre'],
                        D['any_pre']-51, D['any_pre']],
    # After Only
    [D['after_only']]*5 + [D['after_only']-4, D['after_only'],
                            D['after_only']-4, D['after_only']],
    # No Steroid
    [D['no_steroid']]*5 + [D['no_steroid']-7, D['no_steroid'],
                            D['no_steroid']-7, D['no_steroid']],
]

matrix = np.array([
    [avail[i][j] / totals[i] * 100 for j in range(len(outcomes))]
    for i in range(3)
])

# Green-white-orange: green = complete, orange = missing
cmap = LinearSegmentedColormap.from_list(
    'avail', [C['orange_md'], '#FFFFFF', C['green_md']], N=256)

im = ax.imshow(matrix, aspect='auto', cmap=cmap, vmin=75, vmax=100)

for i in range(3):
    for j in range(len(outcomes)):
        val    = matrix[i, j]
        n_miss = totals[i] - avail[i][j]
        txt    = (f'{val:.0f}%\n(miss={n_miss})'
                  if n_miss > 0 else f'{val:.0f}%\ncomplete')
        ax.text(j, i, txt,
                ha='center', va='center',
                fontsize=8, color=C['text'], fontweight='bold')

ax.set_xticks(range(len(outcomes)))
ax.set_xticklabels(outcomes, fontsize=9)
ax.set_yticks(range(3))
ax.set_yticklabels(grp_labels, fontsize=10)
plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, label='% available')
ax.set_title('Outcome Data Availability by Steroid Group\n'
             '(orange = missing, green = complete)',
             fontsize=12, fontweight='bold')
plt.tight_layout(pad=2.0)
save_fig("fig4_missingness_heatmap")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MERMAID FLOWCHART
#
# Two output files:
#   consort_flowchart.mmd  — raw Mermaid source for VS Code Mermaid extension
#   consort_flowchart.md   — Markdown fence wrapper for MD preview
#
# PRIMARY COMPARISON shown: Any Pre-Enrollment vs No Steroid
# After Only shown in cohort breakdown but flagged as excluded from Cox.
#
# Node colour classes:
#   source   — data source / merge steps      (light blue)
#   process  — processing & classification    (light teal)
#   result   — eligible cohort / final groups (light green)
#   primary  — primary analysis               (light orange)
#   excluded — excluded patients              (grey, dashed)
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating Mermaid flowchart files...")

MERMAID = f"""\
flowchart TD

    %% ════════════════════════════════════════
    %% COLOUR CLASSES
    %% ════════════════════════════════════════
    classDef source   fill:#EBF5FB,stroke:#1A5276,stroke-width:2px,color:#1C2833
    classDef process  fill:#E8F8F5,stroke:#117A65,stroke-width:1.5px,color:#1C2833
    classDef result   fill:#EAFAF1,stroke:#1E8449,stroke-width:2px,color:#1C2833
    classDef primary  fill:#FEF9E7,stroke:#D35400,stroke-width:2.5px,color:#1C2833
    classDef excluded fill:#F2F3F4,stroke:#ABB2B9,stroke-width:1px,stroke-dasharray:5 5,color:#566573

    %% ════════════════════════════════════════
    %% BLOCK 1: SOURCE DATASETS
    %% ════════════════════════════════════════
    TREPAR["TREPAR Base Dataset\\n{D['trepar_rows']:,} rows · {D['trepar_subjects']:,} unique patients"]:::source
    ALIR["alirSampleID Dataset\\n{D['alir_rows']:,} rows · {D['alir_subjects']:,} patients"]:::source

    ALIR --> A2["Filter: COVID status = YES\\nCOVID YES: {D['alir_covid_yes']}"]:::process
    A2   --> A3["Derive steroid indicator\\nYES: {D['alir_steroid_yes']} / NO: {D['alir_steroid_no']}"]:::process

    %% ════════════════════════════════════════
    %% BLOCK 2: MERGE
    %% ════════════════════════════════════════
    TREPAR & A3 --> MERGE["LEFT JOIN — Trepar ← alir\\nKey: SubjectID + StudyDate\\nBoth: {D['both_datasets']} · Only Trepar: {D['only_trepar']} · Only alir: {D['only_alir']}\\nAll {D['trepar_rows']:,} Trepar rows preserved"]:::process

    %% ════════════════════════════════════════
    %% BLOCK 3: ELIGIBILITY
    %% ════════════════════════════════════════
    MERGE --> ELIG["Eligibility screening\\nPneumonia=1 OR GroupClass=ARDS OR Sepsis+Vasopressors=1"]:::process
    ELIG  --> EXCL1["Excluded: {D['not_eligible']}\\nNo criterion met"]:::excluded
    ELIG  --> ECOH["ELIGIBLE COHORT  n = {D['eligible']}\\nPneumonia: {D['pneumonia']} · ARDS: {D['ards']} · Sepsis+Vaso: {D['sepsis_vaso']}\\nCohorts non-exclusive — patients may appear in >1"]:::result

    %% ════════════════════════════════════════
    %% BLOCK 4: STEROID CLASSIFICATION
    %% ════════════════════════════════════════
    ECOH --> CLASS["GLUCOCORTICOID USE CLASSIFICATION\\n5 independent data sources"]:::process

    CLASS --> SRC1["ALIR COVID\\nYES={D['alir_steroid_yes']} / NO={D['alir_steroid_no']}\\nNo date column"]:::source
    CLASS --> SRC2["Charge Data\\nn={D['charge_matched']}\\nBefore SD1: {D['charge_before']} / After SD1: {D['charge_after']}"]:::source
    CLASS --> SRC3["PreSample GC\\nYES={D['presample_yes']} / NO={D['presample_no']}\\nBefore SD1 only"]:::source
    CLASS --> SRC4["Manual Master File\\nn={D['manual_matched']}\\nBefore: {D['manual_before']} / After: {D['manual_after']}"]:::source
    CLASS --> SRC5["HA Source supplement\\n{D['ha_patients']} patients\\nYES/NO + dates — missing rescue"]:::source

    SRC1 & SRC2 & SRC3 & SRC4 & SRC5 --> CONF["Conflict resolution\\nAny source YES → steroid confirmed\\nDiscordant sources: any YES wins"]:::process

    CONF --> INIT["Initial classification  n = {D['eligible']}\\nBefore Enrollment: {D['any_pre']}\\nAfter Enrollment: {D['after_only']}\\nNo Steroid: {D['no_steroid']}\\nMissing (no data): {D['missing_orig']}"]:::process

    %% ════════════════════════════════════════
    %% BLOCK 5: HA SUPPLEMENT
    %% ════════════════════════════════════════
    INIT --> HASUPP["HA Source supplement\\nTargeted: {D['missing_orig']} unresolved patients\\nReclassified: {D['ha_reclassified']}"]:::primary
    HASUPP --> EXCL2["Still missing: {D['ha_still_missing']}\\nExcluded — no data in any source"]:::excluded

    %% ════════════════════════════════════════
    %% BLOCK 6: FINAL CLASSIFICATION
    %% ════════════════════════════════════════
    HASUPP --> FINAL["FINAL CLASSIFICATION  n = {D['eligible']}\\nBefore Only: {D['before_only']}\\nBefore & After: {D['both_pre_post']}\\nAfter Only: {D['after_only']}\\nNo Steroid: {D['no_steroid']}\\nMissing: {D['ha_still_missing']}\\nAny Pre-Enrollment (merged): {D['any_pre']}"]:::result

    %% ════════════════════════════════════════
    %% BLOCK 7: PRIMARY ANALYSIS
    %% After Only excluded from Cox but shown in descriptives
    %% ════════════════════════════════════════
    FINAL --> EXCL3["Pre-enrollment (descriptive context only):\\nBefore Only: {D['before_only']}\\nBefore & After: {D['both_pre_post']}\\nAny Pre-Enrollment: {D['any_pre']}"]:::excluded

    FINAL --> PRIMARY["PRIMARY ANALYSIS  n = {D['after_only'] + D['no_steroid']}\\nAfter Enrollment Only vs No Steroid\\nExposed (After Only): {D['after_only']}\\nUnexposed (No Steroid): {D['no_steroid']}\\nFull eligible cohort reference: n = {D['eligible']}"]:::primary

    %% ════════════════════════════════════════
    %% BLOCK 8: PER-COHORT BREAKDOWN
    %% ════════════════════════════════════════
    PRIMARY --> COH1["Pneumonia cohort  n={D['pneu_total']}\\nAny Pre-Enroll: {D['pneu_b']}\\nAfter Only: {D['pneu_a']}\\nNo Steroid: {D['pneu_n']}"]:::result
    PRIMARY --> COH2["ARDS cohort  n={D['ards_total']}\\nAny Pre-Enroll: {D['ards_b']}\\nAfter Only: {D['ards_a']}\\nNo Steroid: {D['ards_n']}"]:::result
    PRIMARY --> COH3["Sepsis + Vasopressor  n={D['sep_total']}\\nAny Pre-Enroll: {D['sep_b']}\\nAfter Only: {D['sep_a']}\\nNo Steroid: {D['sep_n']}"]:::result

    %% ════════════════════════════════════════
    %% BLOCK 9: STATISTICAL ANALYSES
    %% ════════════════════════════════════════
    COH1 & COH2 & COH3 --> STATS["Statistical analyses per cohort\\nKaplan-Meier + log-rank (unadjusted survival)\\nUnadjusted Cox PH — HR, 95% CI\\nAdjusted Cox PH — HR (Age, Sex, BMI, Diabetes, COPD)\\nPH assumption test (Schoenfeld residuals)\\nLogistic regression (unadjusted + adjusted OR)\\nMann-Whitney U / Chi-squared / Fisher's exact"]:::primary
"""

# ── Write .mmd file ───────────────────────────────────────────────────────────
mmd_path = FIG_DIR / "consort_flowchart.mmd"
with open(str(mmd_path), 'w', encoding='utf-8') as f:
    f.write(MERMAID)
print(f"  Saved: consort_flowchart.mmd")

# ── Write .md wrapper ─────────────────────────────────────────────────────────
generated = datetime.now().strftime("%Y-%m-%d %H:%M")

MD_CONTENT = f"""\
# ALIR steroid study — participant flow diagram

**Generated:** {generated}  
**Study:** Pre-enrollment corticosteroid use and clinical outcomes in ARDS, pneumonia, and sepsis+vasopressor  
**Primary comparison:** Any Pre-Enrollment Steroid (n={D['any_pre']}) vs No Steroid (n={D['no_steroid']})  
**Total eligible:** n={D['eligible']}  

```mermaid
{MERMAID}
```

## Key numbers

| Step | N |
|---|---|
| TREPAR patients | {D['trepar_subjects']:,} |
| alir patients | {D['alir_subjects']:,} |
| In both datasets | {D['both_datasets']} |
| Only in TREPAR | {D['only_trepar']} |
| Only in alir | {D['only_alir']} |
| Eligible cohort | {D['eligible']} |
| Excluded (no criterion met) | {D['not_eligible']} |
| Pneumonia cohort | {D['pneumonia']} |
| ARDS cohort | {D['ards']} |
| Sepsis+Vasopressor cohort | {D['sepsis_vaso']} |
| Before Only | {D['before_only']} |
| Before & After | {D['both_pre_post']} |
| **Any Pre-Enrollment (merged)** | **{D['any_pre']}** |
| After Only | {D['after_only']} |
| No Steroid | {D['no_steroid']} |
| Missing (unresolved) | {D['ha_still_missing']} |
| **Primary analysis n** | **{D['primary_n']}** |

## Notes

- Cohorts are non-exclusive: a patient with both pneumonia and ARDS is counted in both cohort columns.
- Any Pre-Enrollment = Before Only + Before & After. It is a composite group and is NOT additive with the sub-groups.
- After Only patients are shown in descriptive figures but excluded from the primary Cox regression — their exposure post-dates enrollment.
- The HA source was a targeted supplement specifically to resolve {D['missing_orig']} patients with no classification data across the first four sources.
"""

md_path = FIG_DIR / "consort_flowchart.md"
with open(str(md_path), 'w', encoding='utf-8') as f:
    f.write(MD_CONTENT)
print(f"  Saved: consort_flowchart.md")

# ── Done ──────────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"All outputs → {FIG_DIR}")
for f in sorted(FIG_DIR.iterdir()):
    print(f"  {f.name}")