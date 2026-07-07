"""
sofa_from_tblSOFA.py
═══════════════════════════════════════════════════════════════
Step 1 — Explore tblSOFA.xlsx: columns, patient counts, values
Step 2 — Join to eligible cohort (578 pts) on SubjectID
Step 3 — Report how many cohort patients have SOFA overall
Step 4 — Report how many per disease cohort (Pneumonia/ARDS/Sepsis)
═══════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import os, sys
from datetime import datetime

SOFA_PATH    = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_Use_After_Study_Start/Data/tblSOFA.xlsx"
REDCAP_PATH  = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Data/redcap_reshaped.csv"
COHORT_PATH  = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/eligible_cohort_only.csv"
OUTPUT_DIR   = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_Use_After_Study_Start/Outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 
# https://www.geeksforgeeks.org/python/ways-to-save-python-terminal-output-to-a-text-file/
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"sofa_tblSOFA_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

def divider(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

# ─────────────────────────────────────────────
# EXPLORE tblSOFA.xlsx
# ─────────────────────────────────────────────
divider("0. EXPLORE tblSOFA.xlsx")

# Check sheet names first
xl   = pd.ExcelFile(SOFA_PATH)
print(f"\n  Sheet names: {xl.sheet_names}")

# Load first sheet (or all if multiple)
sofa_sheets = {}
for sheet in xl.sheet_names:
    sofa_sheets[sheet] = pd.read_excel(SOFA_PATH, sheet_name=sheet)
    print(f"\n  Sheet '{sheet}': "
          f"{sofa_sheets[sheet].shape[0]} rows × "
          f"{sofa_sheets[sheet].shape[1]} columns")

# Work with the first sheet
sofa_raw = sofa_sheets[xl.sheet_names[0]]

print(f"\n  All columns in tblSOFA:")
for i, col in enumerate(sofa_raw.columns):
    nn   = sofa_raw[col].notna().sum()
    samp = sofa_raw[col].dropna().unique()[:5].tolist()
    print(f"    [{i:>2}] '{col}'  "
          f"dtype={sofa_raw[col].dtype}  "
          f"non-null={nn}  "
          f"sample={samp}")

print(f"\n  First 5 rows:")
print(sofa_raw.head().to_string())

# ─────────────────────────────────────────────
# 1. IDENTIFY KEY COLUMNS
# ─────────────────────────────────────────────
divider("1. IDENTIFY KEY COLUMNS")

# Auto-detect SubjectID column
id_col = next((c for c in sofa_raw.columns
               if 'subject' in c.lower()
               or c.lower() in ['subjectid','id','patientid']),
              sofa_raw.columns[0])

# Auto-detect SOFA score column(s)
sofa_score_cols = [c for c in sofa_raw.columns
                   if 'sofa' in c.lower()]

# Auto-detect date column
date_col = next((c for c in sofa_raw.columns
                 if 'date' in c.lower() or 'time' in c.lower()
                 or 'day' in c.lower()), None)

print(f"\n  SubjectID column : '{id_col}'")
print(f"  SOFA score cols  : {sofa_score_cols}")
print(f"  Date/day column  : '{date_col}'")

# Parse SubjectID
sofa_raw[id_col] = pd.to_numeric(sofa_raw[id_col], errors='coerce')
sofa_raw = sofa_raw.dropna(subset=[id_col]).copy()
sofa_raw[id_col] = sofa_raw[id_col].astype(int)

print(f"\n  Total rows with valid SubjectID : {len(sofa_raw)}")
print(f"  Unique patients                 : {sofa_raw[id_col].nunique()}")

# SOFA score distributions
for col in sofa_score_cols:
    sofa_raw[col] = pd.to_numeric(sofa_raw[col], errors='coerce')
    nn  = sofa_raw[col].notna().sum()
    d   = sofa_raw[col].dropna()
    print(f"\n  '{col}':")
    print(f"    Non-null rows    : {nn}")
    print(f"    Patients with ≥1 : {sofa_raw.loc[sofa_raw[col].notna(), id_col].nunique()}")
    if len(d) > 0:
        print(f"    Range            : {d.min():.0f} – {d.max():.0f}")
        print(f"    Median [IQR]     : {np.median(d):.1f} "
              f"[{np.percentile(d,25):.1f}–{np.percentile(d,75):.1f}]")

# ─────────────────────────────────────────────
# 2. LOAD ELIGIBLE COHORT + BUILD COHORT FLAGS
# ─────────────────────────────────────────────
divider("2. LOAD ELIGIBLE COHORT")

cohort = pd.read_csv(COHORT_PATH, low_memory=False)
cohort["SubjectID"] = pd.to_numeric(cohort["SubjectID"], errors='coerce')
cohort["StudyDate"] = pd.to_datetime(cohort["StudyDate"], errors='coerce')

# One row per patient (earliest study day = enrollment)
cohort_pt = (cohort.sort_values("StudyDate")
             .groupby("SubjectID").first().reset_index())

# Build cohort flags
cohort_pt["cohort_pneumonia"] = (
    pd.to_numeric(cohort_pt.get("Pneumonia", np.nan),
                  errors='coerce') == 1)
cohort_pt["cohort_ards"] = (
    cohort_pt.get("GroupClass_SubjectBased", pd.Series(dtype=str))
    .astype(str).str.strip().str.upper() == "ARDS")

sepsis_str = cohort_pt.get(
    "SepsisType", pd.Series(dtype=str)).astype(str).str.strip()
vaso = pd.to_numeric(
    cohort_pt.get("VasopressorsOnSampleDay1", pd.Series(dtype=float)),
    errors='coerce')
cohort_pt["cohort_sepsis_vaso"] = (
    (sepsis_str != "NoSepsis") &
    (vaso == 1) &
    cohort_pt["SepsisType"].notna())

N_COHORT = len(cohort_pt)
print(f"\n  Eligible cohort patients : {N_COHORT}")
print(f"  Pneumonia cohort         : {cohort_pt['cohort_pneumonia'].sum()}")
print(f"  ARDS cohort              : {cohort_pt['cohort_ards'].sum()}")
print(f"  Sepsis+Vaso cohort       : {cohort_pt['cohort_sepsis_vaso'].sum()}")

# ─────────────────────────────────────────────
# 3. JOIN tblSOFA TO COHORT
# ─────────────────────────────────────────────
divider("3. JOIN tblSOFA TO ELIGIBLE COHORT")

# Explicitly pin to SOFAScRSD (consistent with alir merge pipeline)
# Never use SOFAID (row ID) or SOFADate or OldSofaScore
SCORE_PRIORITY = ['SOFAScRSD', 'SOFAScore']
primary_sofa = next((c for c in SCORE_PRIORITY
                     if c in sofa_raw.columns), None)
if primary_sofa is None:
    # fallback: any col with sofa in name that isn't an ID/date
    primary_sofa = next((c for c in sofa_score_cols
                         if 'id' not in c.lower()
                         and 'date' not in c.lower()
                         and 'old' not in c.lower()), None)

if primary_sofa is None:
    print("  ⚠️  No SOFA score column found — check column names above")
else:
    print(f"\n  Using SOFA column: '{primary_sofa}'")

    # Per patient: take max SOFA score across all rows
    sofa_pt = (sofa_raw.groupby(id_col)[primary_sofa]
               .agg(sofa_max='max', sofa_min='min',
                    sofa_mean='mean', sofa_n='count')
               .reset_index()
               .rename(columns={id_col: 'SubjectID'}))

    print(f"\n  tblSOFA unique patients          : "
          f"{sofa_pt['SubjectID'].nunique()}")
    print(f"  Overlap with eligible cohort     : "
          f"{sofa_pt['SubjectID'].isin(cohort_pt['SubjectID']).sum()}")
    print(f"  In tblSOFA but NOT in cohort     : "
          f"{(~sofa_pt['SubjectID'].isin(cohort_pt['SubjectID'])).sum()}")

    # Merge SOFA onto cohort
    cohort_pt = cohort_pt.merge(sofa_pt, on='SubjectID', how='left')

    has_sofa  = cohort_pt['sofa_max'].notna()
    miss_sofa = ~has_sofa

    # ─────────────────────────────────────────
    # 4. OVERALL SOFA COVERAGE IN COHORT
    # ─────────────────────────────────────────
    divider("4. SOFA COVERAGE — OVERALL COHORT")

    d = cohort_pt.loc[has_sofa, 'sofa_max'].dropna()
    print(f"""
  Total eligible cohort patients   : {N_COHORT}
  Patients WITH SOFA in tblSOFA    : {has_sofa.sum()} ({has_sofa.mean()*100:.1f}%)
  Patients MISSING SOFA            : {miss_sofa.sum()} ({miss_sofa.mean()*100:.1f}%)

  SOFA score distribution (max per patient):
    Median [IQR]  : {np.median(d):.1f} [{np.percentile(d,25):.1f}–{np.percentile(d,75):.1f}]
    Mean ± SD     : {d.mean():.1f} ± {d.std():.1f}
    Range         : {d.min():.0f} – {d.max():.0f}
    """)

    # ─────────────────────────────────────────
    # 5. BY DISEASE COHORT
    # ─────────────────────────────────────────
    divider("5. SOFA COVERAGE — BY DISEASE COHORT")

    COHORTS = {
        "Pneumonia"   : "cohort_pneumonia",
        "ARDS"        : "cohort_ards",
        "Sepsis+Vaso" : "cohort_sepsis_vaso",
    }

    print(f"\n  {'Cohort':<16} {'N cohort':>10} {'With SOFA':>10} "
          f"{'%':>7} {'Missing':>9} {'%':>7} "
          f"{'Median':>8} {'IQR':>16}")
    print(f"  {'─'*16} {'─'*10} {'─'*10} {'─'*7} "
          f"{'─'*9} {'─'*7} {'─'*8} {'─'*16}")

    # Full cohort row first
    n_tot = N_COHORT
    n_have= int(has_sofa.sum())
    n_miss= int(miss_sofa.sum())
    d_all = cohort_pt.loc[has_sofa, 'sofa_max'].dropna()
    print(f"  {'Full Cohort':<16} {n_tot:>10} {n_have:>10} "
          f"{n_have/n_tot*100:>6.1f}% {n_miss:>9} "
          f"{n_miss/n_tot*100:>6.1f}% "
          f"{np.median(d_all):>8.1f} "
          f"[{np.percentile(d_all,25):.1f}–"
          f"{np.percentile(d_all,75):.1f}]")

    for cohort_name, flag_col in COHORTS.items():
        sub       = cohort_pt[cohort_pt[flag_col] == True]
        n_sub     = len(sub)
        n_have_c  = int(sub['sofa_max'].notna().sum())
        n_miss_c  = n_sub - n_have_c
        d_c       = sub['sofa_max'].dropna()
        med_str   = f"{np.median(d_c):.1f}" if len(d_c)>0 else "—"
        iqr_str   = (f"[{np.percentile(d_c,25):.1f}–"
                     f"{np.percentile(d_c,75):.1f}]"
                     if len(d_c)>0 else "—")
        print(f"  {cohort_name:<16} {n_sub:>10} {n_have_c:>10} "
              f"{n_have_c/n_sub*100 if n_sub>0 else 0:>6.1f}% "
              f"{n_miss_c:>9} "
              f"{n_miss_c/n_sub*100 if n_sub>0 else 0:>6.1f}% "
              f"{med_str:>8} {iqr_str:>16}")

    # ─────────────────────────────────────────
    # 6. MISSINGNESS BY ENROLLMENT YEAR
    # ─────────────────────────────────────────
    divider("6. SOFA MISSINGNESS BY ENROLLMENT YEAR")

    cohort_pt["enroll_year"] = cohort_pt["StudyDate"].dt.year
    yr = (cohort_pt.groupby("enroll_year")
          .agg(n_total    = ("SubjectID", "count"),
               n_with_sofa= ("sofa_max",
                             lambda x: x.notna().sum()))
          .assign(n_missing   = lambda d: d.n_total - d.n_with_sofa,
                  pct_avail   = lambda d: d.n_with_sofa/d.n_total*100)
          .reset_index())

    print(f"\n  {'Year':>6} {'N total':>9} {'With SOFA':>10} "
          f"{'Missing':>9} {'% available':>13}")
    print(f"  {'─'*6} {'─'*9} {'─'*10} {'─'*9} {'─'*13}")
    for _, r in yr.iterrows():
        if pd.notna(r["enroll_year"]):
            print(f"  {int(r['enroll_year']):>6} "
                  f"{int(r['n_total']):>9} "
                  f"{int(r['n_with_sofa']):>10} "
                  f"{int(r['n_missing']):>9} "
                  f"{r['pct_avail']:>12.1f}%")

    # ── Explicit pre/post 2020 breakdown ──
    divider("6b. EXPLICIT PRE vs POST 2020 SOFA CHECK")

    cohort_pt["pre2020"] = cohort_pt["enroll_year"] < 2020

    pre  = cohort_pt[cohort_pt["pre2020"] == True]
    post = cohort_pt[cohort_pt["pre2020"] == False]

    pre_sofa  = int(pre["sofa_max"].notna().sum())
    post_sofa = int(post["sofa_max"].notna().sum())

    print(f"""
  ── Pre-2020 patients (enrolled before Jan 1 2020) ────
  N patients                       : {len(pre)}
  With SOFA                        : {pre_sofa} ({pre_sofa/len(pre)*100:.1f}%)
  Missing SOFA                     : {len(pre)-pre_sofa} ({(len(pre)-pre_sofa)/len(pre)*100:.1f}%)

  ── Post-2020 patients (enrolled Jan 1 2020 or later) ──
  N patients                       : {len(post)}
  With SOFA                        : {post_sofa} ({post_sofa/len(post)*100:.1f}%)
  Missing SOFA                     : {len(post)-post_sofa} ({(len(post)-post_sofa)/len(post)*100:.1f}%)

  ── Of the {int(has_sofa.sum())} patients WITH SOFA ──────────────────────
  Enrolled pre-2020                : {int(pre[pre['sofa_max'].notna()].shape[0])} ({int(pre[pre['sofa_max'].notna()].shape[0])/int(has_sofa.sum())*100:.1f}%)
  Enrolled post-2020               : {int(post[post['sofa_max'].notna()].shape[0])} ({int(post[post['sofa_max'].notna()].shape[0])/int(has_sofa.sum())*100:.1f}%)
""")

    # Print the specific post-2020 patients who somehow have SOFA
    post_with_sofa = post[post["sofa_max"].notna()]
    if len(post_with_sofa) > 0:
        print(f"   {len(post_with_sofa)} post-2020 patients HAVE SOFA — "
              f"check these:")
        print(post_with_sofa[["SubjectID","enroll_year",
                               "sofa_max"]].to_string(index=False))
    else:
        print(f"  ✅ Confirmed: ALL patients with SOFA enrolled pre-2020")

    # ─────────────────────────────────────────
    # 7. REDCAP SOFA COMPARISON
    # ─────────────────────────────────────────
    divider("7. REDCAP SOFA — t_sofa_score_sofa")

    RC_SOFA_COL = "t_sofa_score_sofa"

    if not os.path.exists(REDCAP_PATH):
        print(f"\n  ⚠️  REDCap file not found: {REDCAP_PATH}")
    else:
        rc = pd.read_csv(REDCAP_PATH, low_memory=False)
        rc["SubjectID"] = pd.to_numeric(rc.get("subject_id",
                          rc.get("SubjectID", np.nan)), errors="coerce")

        # Find SOFA column
        if RC_SOFA_COL not in rc.columns:
            candidates = [c for c in rc.columns if 'sofa' in c.lower()]
            print(f"  ⚠️  '{RC_SOFA_COL}' not found.")
            print(f"  SOFA-like columns in REDCap: {candidates}")
            RC_SOFA_COL = candidates[0] if candidates else None

        if RC_SOFA_COL:
            rc[RC_SOFA_COL] = pd.to_numeric(rc[RC_SOFA_COL], errors="coerce")

            # One row per patient — take max SOFA across all study days
            rc_pt = (rc.groupby("SubjectID")[RC_SOFA_COL]
                       .agg(rc_sofa_max="max",
                            rc_sofa_n="count")
                       .reset_index())

            n_rc_total   = rc_pt["SubjectID"].nunique()
            n_rc_sofa    = int(rc_pt["rc_sofa_max"].notna().sum())
            n_rc_missing = n_rc_total - n_rc_sofa
            d_rc         = rc_pt["rc_sofa_max"].dropna()

            print(f"""
  REDCap SOFA column used : '{RC_SOFA_COL}'

  Total REDCap patients            : {n_rc_total}
  Patients WITH SOFA in REDCap     : {n_rc_sofa} ({n_rc_sofa/n_rc_total*100:.1f}%)
  Patients MISSING SOFA in REDCap  : {n_rc_missing} ({n_rc_missing/n_rc_total*100:.1f}%)""")

            if len(d_rc) > 0:
                print(f"""
  REDCap SOFA distribution (max per patient):
    Median [IQR]  : {np.median(d_rc):.1f} [{np.percentile(d_rc,25):.1f}–{np.percentile(d_rc,75):.1f}]
    Mean ± SD     : {d_rc.mean():.1f} ± {d_rc.std():.1f}
    Range         : {d_rc.min():.0f} – {d_rc.max():.0f}""")

            # How many REDCap patients overlap with eligible cohort
            rc_in_cohort = rc_pt[
                rc_pt["SubjectID"].isin(cohort_pt["SubjectID"])]
            n_rc_cohort      = len(rc_in_cohort)
            n_rc_cohort_sofa = int(rc_in_cohort["rc_sofa_max"].notna().sum())

            print(f"""
  ── REDCap patients who are ALSO in eligible cohort ──
  REDCap patients in cohort        : {n_rc_cohort}
  Of those, WITH SOFA              : {n_rc_cohort_sofa} ({n_rc_cohort_sofa/n_rc_cohort*100:.1f}% if {n_rc_cohort}>0)
  Of those, MISSING SOFA           : {n_rc_cohort - n_rc_cohort_sofa}""")

            # Merge REDCap SOFA onto cohort
            cohort_pt = cohort_pt.merge(
                rc_pt[["SubjectID","rc_sofa_max","rc_sofa_n"]],
                on="SubjectID", how="left")

            # Combined: has SOFA from either tblSOFA OR REDCap
            cohort_pt["has_any_sofa"] = (
                cohort_pt["sofa_max"].notna() |
                cohort_pt["rc_sofa_max"].notna())

            n_either = int(cohort_pt["has_any_sofa"].sum())
            n_neither= N_COHORT - n_either

            print(f"""
  ── COMBINED: tblSOFA + REDCap ────────────────────────
  Has SOFA from tblSOFA only       : {int((cohort_pt['sofa_max'].notna() & cohort_pt['rc_sofa_max'].isna()).sum())}
  Has SOFA from REDCap only        : {int((cohort_pt['sofa_max'].isna() & cohort_pt['rc_sofa_max'].notna()).sum())}
  Has SOFA from BOTH sources       : {int((cohort_pt['sofa_max'].notna() & cohort_pt['rc_sofa_max'].notna()).sum())}
  Has SOFA from EITHER source      : {n_either} ({n_either/N_COHORT*100:.1f}%)
  MISSING from ALL sources         : {n_neither} ({n_neither/N_COHORT*100:.1f}%)""")

        else:
            print(" No SOFA column found in REDCap dataset")

    # ─────────────────────────────────────────
    # 8. SAVE
    # ─────────────────────────────────────────
    divider("8. SAVE OUTPUTS")

    out_path = os.path.join(OUTPUT_DIR,
                            "cohort_sofa_from_tblSOFA.csv")
    save_cols = (["SubjectID", "StudyDate", "enroll_year",
                  "cohort_pneumonia", "cohort_ards",
                  "cohort_sepsis_vaso",
                  "sofa_max", "sofa_min", "sofa_mean", "sofa_n"])
    save_cols = [c for c in save_cols if c in cohort_pt.columns]
    cohort_pt[save_cols].to_csv(out_path, index=False)

    print(f"\n  Cohort + SOFA CSV : {out_path}")
    print(f"  Report            : {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nScript is done :)")