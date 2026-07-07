import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys, warnings
warnings.filterwarnings('ignore')
from datetime import datetime
from scipy.stats import kruskal, chi2_contingency, mannwhitneyu
from itertools import combinations

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    print("WARNING: lifelines not installed — run: pip install lifelines\n")

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
DATA_PATH  = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs/analysis_ready_dataset.csv"
OUTPUT_DIR = "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis/Steroid_use_prior_to_study_start/Outputs/analysis_outputs"
FIG_DIR    = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR  = os.path.join(OUTPUT_DIR, "tables")
os.makedirs(FIG_DIR,   exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ── Tee ──
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()

timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
report_path = os.path.join(OUTPUT_DIR, f"full_analysis_report_{timestamp}.txt")
report_file = open(report_path, "w", encoding="utf-8")
sys.stdout  = Tee(sys.__stdout__, report_file)

print(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def divider(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

# ── Constants ──
# Five reporting groups shown in every analysis:
#
#   Any_Pre_Enrollment  — Before_Only + Both_Pre_And_Post merged (n=282).
#                         Primary exposure: "had steroids before enrollment?"
#                         Created at load time by row-duplication.
#
#   Before_Only         — steroid evidence only before enrollment (n=26).
#                         Strict definition; nothing after.
#
#   Both_Pre_And_Post   — steroids before AND after (n=256).
#                         Continuous or re-initiated use spanning enrollment.
#
#   After_Only          — steroids only after enrollment (n=108).
#
#   No_Steroid          — confirmed no steroid in any source (comparator, n=158).

# Groups that exist in the CSV file
CSV_GROUPS = ['Before_Only', 'Both_Pre_And_Post', 'After_Only', 'No_Steroid']

# All 5 reporting groups in display order
ALL_GROUPS = ['Any_Pre_Enrollment', 'Before_Only', 'Both_Pre_And_Post',
              'After_Only', 'No_Steroid']

GROUP_LABELS = {
    'Any_Pre_Enrollment' : 'Any Pre-Enroll\nSteroid',
    'Before_Only'        : 'Before\nEnrollment Only',
    'Both_Pre_And_Post'  : 'Before &\nAfter Enroll',
    'After_Only'         : 'After\nEnrollment Only',
    'No_Steroid'         : 'No Steroids',
}
GROUP_LABELS_SHORT = {
    'Any_Pre_Enrollment' : 'Any Pre-Enroll',
    'Before_Only'        : 'Before Only',
    'Both_Pre_And_Post'  : 'Before & After',
    'After_Only'         : 'After Only',
    'No_Steroid'         : 'No Steroid',
}
COLORS = {
    'Any_Pre_Enrollment' : '#922B21',   # dark red  — primary exposure
    'Before_Only'        : '#E74C3C',   # red
    'Both_Pre_And_Post'  : '#8E44AD',   # purple
    'After_Only'         : '#E67E22',   # orange
    'No_Steroid'         : '#2980B9',   # blue
}
COHORTS = {
    'Pneumonia'  : 'cohort_pneumonia',
    'ARDS'       : 'cohort_ards',
    'Sepsis+Vaso': 'cohort_sepsis_vaso',
}
MORTALITY_COLS = {
    '30-day' : 'Mortality30DayClean',
    '60-day' : 'Mortality60DayClean',
    '90-day' : 'Mortality90DayClean',
    '180-day': 'Mortality180Day',
    'ICU'    : 'ICUMortality',
}
CONTINUOUS_COLS = {
    'VFD (days)'            : 'VFD',
    'ICU Length of Stay (LOS) (days)'        : 'durationICUstay',
    'Vent duration (days)'  : 'durationMechVentilation',
    '90-day survival (days)': 'survival_time90_fromICUAdmission',
}

# ── Helpers ──
def wilson_ci(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1 + z**2/n
    c = (p + z**2/(2*n)) / d
    m = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / d
    return (max(0, c-m)*100, min(100, c+m)*100)

def boot_ci(data, n_boot=2000):
    d = data.dropna().values
    if len(d) < 3: return (np.nan, np.nan)
    boots = [np.median(np.random.choice(d, len(d), replace=True)) for _ in range(n_boot)]
    return (np.percentile(boots, 2.5), np.percentile(boots, 97.5))

def kw_p(groups_data):
    valid = [g.dropna().values for g in groups_data if len(g.dropna()) >= 3]
    if len(valid) < 2: return np.nan
    _, p = kruskal(*valid)
    return p

def mwu_p(a, b):
    a, b = a.dropna().values, b.dropna().values
    if len(a) < 3 or len(b) < 3: return np.nan
    _, p = mannwhitneyu(a, b, alternative='two-sided')
    return p

def chi2_p(ct):
    ct = np.array(ct)
    try: _, p, _, _ = chi2_contingency(ct)
    except Exception: p = np.nan
    return p

def pairwise_chi2(g1_data, g2_data):
    k1,n1 = int(g1_data.sum()), len(g1_data.dropna())
    k2,n2 = int(g2_data.sum()), len(g2_data.dropna())
    if n1==0 or n2==0: return np.nan
    from scipy.stats import fisher_exact
    ct = [[k1,n1-k1],[k2,n2-k2]]
    if min(np.array(ct).flatten()) < 5:
        _, p = fisher_exact(ct)
    else:
        _, p, _, _ = chi2_contingency(ct)
    return p

def stars(p):
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

def save_fig(name):
    for ext in ['png', 'pdf']:
        plt.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"),
                    dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {name}.png/.pdf")

# ─────────────────────────────────────────────
# 0. LOAD
# ─────────────────────────────────────────────
divider("0. LOAD DATA")
df = pd.read_csv(DATA_PATH, low_memory=False)
df = df[df['steroid_group'].isin(CSV_GROUPS)].copy()

# Create Any_Pre_Enrollment by duplicating Before_Only + Both_Pre_And_Post rows
# with a new label. These extra rows participate in every downstream loop
# so Any_Pre_Enrollment appears alongside the individual groups automatically.
df_any = df[df['steroid_group'].isin(['Before_Only','Both_Pre_And_Post'])].copy()
df_any['steroid_group'] = 'Any_Pre_Enrollment'
df = pd.concat([df, df_any], ignore_index=True)

# Fix vasopressor
df['VasopressorsOnSampleDay1'] = (
    df['VasopressorsOnSampleDay1'].astype(str).str.strip().str.lower()
    .map({'yes':1,'no':0,'1':1,'0':0,'1.0':1,'0.0':0}))

# Fix cohort flags
sepsis_str = df['SepsisType'].astype(str).str.strip()
df['cohort_pneumonia']   = (pd.to_numeric(df['Pneumonia'], errors='coerce') == 1).astype(float)
df['cohort_ards']        = (df['GroupClass_SubjectBased'].astype(str).str.strip().str.upper() == 'ARDS').astype(float)
df['cohort_sepsis_vaso'] = np.where(df['SepsisType'].isna(), np.nan,
                           np.where(sepsis_str=='NoSepsis', 0,
                           np.where(df['VasopressorsOnSampleDay1']==1, 1, 0)))

for col in list(MORTALITY_COLS.values()) + list(CONTINUOUS_COLS.values()):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"\n  Group sizes (Any_Pre_Enrollment patients counted twice — once merged, once split):")
for g in ALL_GROUPS:
    n = (df['steroid_group']==g).sum()
    print(f"    {GROUP_LABELS_SHORT[g]:<18}: {n}")

# ─────────────────────────────────────────────
# 1. TABLE 1 — FULL DESCRIPTIVE TABLE
# ─────────────────────────────────────────────
divider("1. TABLE 1 — DESCRIPTIVE STATISTICS (all 5 groups)")

rows = []
for cohort_name, cohort_col in COHORTS.items():
    cdf = df[df[cohort_col]==1].copy()

    for label, col in CONTINUOUS_COLS.items():
        if col not in cdf.columns: continue
        row = {'Cohort': cohort_name, 'Variable': label, 'Type': 'continuous'}
        kw_data = []
        for g in ALL_GROUPS:
            d = cdf[cdf['steroid_group']==g][col].dropna()
            n = len(d)
            row[f'{g}_n']     = n
            row[f'{g}_med']   = np.median(d)    if n>0 else np.nan
            row[f'{g}_q1']    = np.percentile(d,25) if n>0 else np.nan
            row[f'{g}_q3']    = np.percentile(d,75) if n>0 else np.nan
            lo, hi = boot_ci(d)
            row[f'{g}_ci_lo'] = lo
            row[f'{g}_ci_hi'] = hi
            kw_data.append(d)
        row['kw_p'] = kw_p(kw_data)
        for g1,g2 in combinations(ALL_GROUPS,2):
            row[f'mwu_{g1}_vs_{g2}'] = mwu_p(
                cdf[cdf['steroid_group']==g1][col],
                cdf[cdf['steroid_group']==g2][col])
        rows.append(row)

    for label, col in MORTALITY_COLS.items():
        if col not in cdf.columns: continue
        row = {'Cohort': cohort_name, 'Variable': f'{label} mortality', 'Type': 'binary'}
        ct_all = []
        for g in ALL_GROUPS:
            d  = cdf[cdf['steroid_group']==g][col].dropna()
            k  = int(d.sum()); n = len(d)
            lo, hi = wilson_ci(k, n)
            row[f'{g}_n']     = n
            row[f'{g}_k']     = k
            row[f'{g}_pct']   = k/n*100 if n>0 else np.nan
            row[f'{g}_ci_lo'] = lo
            row[f'{g}_ci_hi'] = hi
            ct_all.append([k, n-k])
        row['chi2_p'] = chi2_p(np.array(ct_all).T)
        for g1,g2 in combinations(ALL_GROUPS,2):
            row[f'chi2_{g1}_vs_{g2}'] = pairwise_chi2(
                cdf[cdf['steroid_group']==g1][col].dropna(),
                cdf[cdf['steroid_group']==g2][col].dropna())
        rows.append(row)

t1 = pd.DataFrame(rows)
t1.to_csv(os.path.join(TABLE_DIR,'table1_descriptive_stats_5groups.csv'), index=False)

# Print header + rows
G = ALL_GROUPS
hdr  = f"  {'Cohort':<12} {'Variable':<25}"
hdr += "".join([f" {GROUP_LABELS_SHORT[g]:>22}" for g in G]) + f" {'p':>8}"
sep  = f"  {'─'*12} {'─'*25}" + "".join([" " + "─"*22 for _ in G]) + " " + "─"*8
print(f"\n  Median [IQR] for continuous; N/% (95% CI) for binary")
print(hdr); print(sep)

for _, r in t1.iterrows():
    line = f"  {r['Cohort']:<12} {r['Variable']:<25}"
    if r['Type'] == 'continuous':
        for g in G:
            if pd.isna(r[f'{g}_med']):
                line += f" {'—':>22}"
            else:
                s = f"{r[f'{g}_med']:.1f} [{r[f'{g}_q1']:.1f}–{r[f'{g}_q3']:.1f}]"
                line += f" {s:>22}"
        p = r['kw_p']
        line += f" {(str(round(p,3))+stars(p)) if not pd.isna(p) else 'n/a':>8}"
    else:
        for g in G:
            if pd.isna(r[f'{g}_pct']):
                line += f" {'—':>22}"
            else:
                s = f"{r[f'{g}_k']}/{r[f'{g}_n']} ({r[f'{g}_pct']:.1f}%)"
                line += f" {s:>22}"
        p = r['chi2_p']
        line += f" {(str(round(p,3))+stars(p)) if not pd.isna(p) else 'n/a':>8}"
    print(line)

# ─────────────────────────────────────────────
# 2. FIGURE 1 — MORTALITY BAR CHARTS
#    5 bars per cohort × 5 mortality timepoints
# ─────────────────────────────────────────────
divider("2. FIGURE 1 — MORTALITY BY COHORT & STEROID GROUP (5 groups)")

cohort_names = list(COHORTS.keys())
n_mort = len(MORTALITY_COLS)
n_grps = len(ALL_GROUPS)
fig, axes = plt.subplots(1, n_mort, figsize=(4.5*n_mort, 6), sharey=True)

for ax, (mort_label, mort_col) in zip(axes, MORTALITY_COLS.items()):
    x     = np.arange(len(cohort_names))
    width = 0.15                          # 5 bars × 0.15 = 0.75 total width
    for i, g in enumerate(ALL_GROUPS):
        pcts, yerr_lo, yerr_hi = [], [], []
        for cn, cc in COHORTS.items():
            d   = df[(df[cc]==1) & (df['steroid_group']==g)][mort_col].dropna()
            k   = int(d.sum()); n = len(d)
            pct = k/n*100 if n>0 else 0
            lo, hi = wilson_ci(k, n)
            pcts.append(pct); yerr_lo.append(pct-lo); yerr_hi.append(hi-pct)
        offset = (i - (n_grps-1)/2) * width   # centres all 5 bars on each tick
        bars = ax.bar(x + offset, pcts, width,
                      label=GROUP_LABELS_SHORT[g],
                      color=COLORS[g], alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.errorbar(x + offset, pcts, yerr=[yerr_lo, yerr_hi],
                    fmt='none', color='#333333', capsize=2.5, linewidth=1.1)
        for bar, pct in zip(bars, pcts):
            if pct > 4:
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+1.2,
                        f'{pct:.0f}%', ha='center', va='bottom',
                        fontsize=6.5, fontweight='bold')

    # Chi-square p across all 5 groups for each cohort
    for ci, (cn, cc) in enumerate(COHORTS.items()):
        ct = []
        for g in ALL_GROUPS:
            d = df[(df[cc]==1) & (df['steroid_group']==g)][mort_col].dropna()
            ct.append([int(d.sum()), len(d)-int(d.sum())])
        p = chi2_p(np.array(ct).T)
        s = stars(p)
        if s not in ('ns', ''):
            ax.text(ci, 57, s, ha='center', fontsize=12, color='red', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(cohort_names, fontsize=9)
    ax.set_title(f'{mort_label}\nmortality', fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.set_ylim(0, 65)

axes[0].set_ylabel('Mortality (%)', fontsize=12)
handles = [plt.Rectangle((0,0),1,1, color=COLORS[g], label=GROUP_LABELS_SHORT[g])
           for g in ALL_GROUPS]
fig.legend(handles=handles, loc='upper center', ncol=5,
           fontsize=9, bbox_to_anchor=(0.5, 1.03), frameon=False)
fig.suptitle('Mortality by Disease Cohort and Steroid Group — All Timepoints\n'
             '(error bars = 95% Wilson CI)',
             fontsize=12, fontweight='bold', y=1.09)
plt.tight_layout()
save_fig("fig1_mortality_by_cohort_5groups")

# ─────────────────────────────────────────────
# 3. FIGURE 2 — BOX PLOTS CONTINUOUS OUTCOMES
# ─────────────────────────────────────────────
divider("3. FIGURE 2 — CONTINUOUS OUTCOMES BY COHORT & STEROID GROUP (5 groups)")

n_cont = len(CONTINUOUS_COLS)
fig, axes = plt.subplots(1, n_cont, figsize=(5.5*n_cont, 6))
if n_cont == 1: axes = [axes]

for ax, (label, col) in zip(axes, CONTINUOUS_COLS.items()):
    if col not in df.columns: ax.set_visible(False); continue

    positions, box_data, box_colors = [], [], []
    cohort_centers = []
    pos = 0

    for cn, cc in COHORTS.items():
        grp_positions = []
        for g in ALL_GROUPS:
            d = df[(df[cc]==1) & (df['steroid_group']==g)][col].dropna()
            if len(d) >= 3:
                box_data.append(d.values)
                box_colors.append(COLORS[g])
                positions.append(pos)
                grp_positions.append(pos)
            pos += 1
        if grp_positions:
            cohort_centers.append((cn, np.mean(grp_positions)))
        pos += 2   # gap between cohorts

    if not box_data: ax.set_visible(False); continue

    bp = ax.boxplot(box_data, positions=positions,
                    patch_artist=True, widths=0.7,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2),
                    flierprops=dict(marker='o', markersize=2.5, alpha=0.3))
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color); patch.set_alpha(0.78)

    for cn, cc in COHORTS.items():
        kw_data = [df[(df[cc]==1) & (df['steroid_group']==g)][col] for g in ALL_GROUPS]
        p = kw_p(kw_data)
        cx = [c for c2,c in cohort_centers if c2==cn]
        if cx and not pd.isna(p):
            vals = [d.dropna() for d in kw_data if len(d.dropna())>0]
            ymax = max([np.percentile(d,75)+1.5*(np.percentile(d,75)-np.percentile(d,25))
                        for d in vals], default=0)
            color = 'red' if p<0.05 else 'gray'
            ax.text(cx[0], ymax*1.05, f'p={p:.3f}{stars(p)}',
                    ha='center', fontsize=8, color=color)

    ax.set_xticks([c for _,c in cohort_centers])
    ax.set_xticklabels([c for c,_ in cohort_centers], fontsize=10)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

handles = [plt.Rectangle((0,0),1,1, color=COLORS[g], label=GROUP_LABELS_SHORT[g])
           for g in ALL_GROUPS]
fig.legend(handles=handles, loc='upper center', ncol=5,
           fontsize=9, bbox_to_anchor=(0.5, 1.03), frameon=False)
fig.suptitle('Continuous Outcomes by Disease Cohort and Steroid Group',
             fontsize=12, fontweight='bold', y=1.09)
plt.tight_layout()
save_fig("fig2_continuous_outcomes_by_cohort_5groups")

# ─────────────────────────────────────────────
# 4. FIGURE 3 — KAPLAN-MEIER SURVIVAL CURVES
#    One panel per disease cohort, 5 lines
# ─────────────────────────────────────────────
divider("4. FIGURE 3 — KAPLAN-MEIER SURVIVAL CURVES (5 groups)")

TIME_COL  = 'survival_time90_fromICUAdmission'
EVENT_COL = 'Mortality90DayClean'

if HAS_LIFELINES:
    fig, axes = plt.subplots(1, len(COHORTS), figsize=(6*len(COHORTS), 5), sharey=True)

    for ax, (cohort_name, cohort_col) in zip(axes, COHORTS.items()):
        cdf = df[df[cohort_col]==1][[TIME_COL, EVENT_COL, 'steroid_group']].dropna()
        kmfs = {}
        for g in ALL_GROUPS:
            gdf = cdf[cdf['steroid_group']==g]
            if len(gdf) < 5: continue
            kmf = KaplanMeierFitter()
            kmf.fit(gdf[TIME_COL], event_observed=gdf[EVENT_COL])
            kmf.plot_survival_function(
                ax=ax, color=COLORS[g], ci_show=True, linewidth=2.2,
                alpha=0.9, label=f"{GROUP_LABELS_SHORT[g]} (n={len(gdf)})")
            kmfs[g] = gdf

        if len(kmfs) >= 2:
            all_t   = pd.concat([kmfs[g][TIME_COL]  for g in kmfs])
            all_e   = pd.concat([kmfs[g][EVENT_COL] for g in kmfs])
            all_grp = pd.concat([pd.Series([g]*len(kmfs[g])) for g in kmfs])
            res = multivariate_logrank_test(all_t, all_grp, all_e)
            ax.text(0.03, 0.06, f'Log-rank p = {res.p_value:.4f}',
                    transform=ax.transAxes, fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='lightyellow',
                              edgecolor='gray', alpha=0.7))

        ax.set_title(cohort_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Days from ICU Admission', fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(fontsize=7.5, loc='lower left')

    axes[0].set_ylabel('Survival Probability', fontsize=11)
    fig.suptitle('90-Day Kaplan-Meier Survival by Disease Cohort and Steroid Group',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_fig("fig3_km_survival_by_cohort_5groups")
else:
    print("  Skipped — pip install lifelines")

# ─────────────────────────────────────────────
# 5. FIGURE 4 — HISTOGRAMS
# ─────────────────────────────────────────────
divider("5. FIGURE 4 — HISTOGRAMS BY COHORT AND STEROID GROUP (5 groups)")

n_outcomes = len(CONTINUOUS_COLS)
n_cohorts  = len(COHORTS)
fig, axes  = plt.subplots(n_outcomes, n_cohorts,
                          figsize=(5*n_cohorts, 4*n_outcomes),
                          sharex='row')

for row_i, (label, col) in enumerate(CONTINUOUS_COLS.items()):
    if col not in df.columns: continue
    for col_i, (cn, cc) in enumerate(COHORTS.items()):
        ax  = axes[row_i, col_i]
        cdf = df[df[cc]==1]
        all_vals = cdf[col].dropna()
        if len(all_vals) == 0: ax.set_visible(False); continue
        lo_val = np.percentile(all_vals, 1)
        hi_val = np.percentile(all_vals, 99)
        bins   = np.linspace(lo_val, hi_val, 30)

        for g in ALL_GROUPS:
            d = cdf[cdf['steroid_group']==g][col].dropna()
            if len(d) < 3: continue
            ax.hist(d, bins=bins, color=COLORS[g], alpha=0.45,
                    edgecolor='white', linewidth=0.3,
                    label=f"{GROUP_LABELS_SHORT[g]} (n={len(d)})")
            ax.axvline(np.median(d), color=COLORS[g], linewidth=1.8,
                       linestyle='--', alpha=0.9)

        if row_i == 0: ax.set_title(cn, fontsize=11, fontweight='bold')
        if col_i == 0: ax.set_ylabel(label, fontsize=9)
        ax.set_xlabel('Value', fontsize=8)
        ax.legend(fontsize=6.5, loc='upper right')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

fig.suptitle('Distribution of Continuous Outcomes by Cohort and Steroid Group\n'
             '(dashed lines = group medians)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
save_fig("fig4_histograms_by_cohort_5groups")

# ─────────────────────────────────────────────
# 6. PAIRWISE TEST TABLE
# ─────────────────────────────────────────────
divider("6. PAIRWISE STATISTICAL TESTS (all group pairs)")

prows = []
for cn, cc in COHORTS.items():
    cdf = df[df[cc]==1]
    for label, col in CONTINUOUS_COLS.items():
        if col not in df.columns: continue
        for g1,g2 in combinations(ALL_GROUPS,2):
            p = mwu_p(cdf[cdf['steroid_group']==g1][col],
                      cdf[cdf['steroid_group']==g2][col])
            prows.append({'Cohort':cn,'Variable':label,'Test':'MWU',
                          'Group1':GROUP_LABELS_SHORT[g1],
                          'Group2':GROUP_LABELS_SHORT[g2],
                          'p_value':p,'sig':stars(p)})
    for label, col in MORTALITY_COLS.items():
        if col not in df.columns: continue
        for g1,g2 in combinations(ALL_GROUPS,2):
            p = pairwise_chi2(cdf[cdf['steroid_group']==g1][col].dropna(),
                              cdf[cdf['steroid_group']==g2][col].dropna())
            prows.append({'Cohort':cn,'Variable':f'{label} mortality',
                          'Test':'Chi2/Fisher',
                          'Group1':GROUP_LABELS_SHORT[g1],
                          'Group2':GROUP_LABELS_SHORT[g2],
                          'p_value':p,'sig':stars(p)})

pw = pd.DataFrame(prows)
pw.to_csv(os.path.join(TABLE_DIR,'pairwise_tests_5groups.csv'), index=False)

sig = pw[pw['p_value']<0.05].sort_values(['Cohort','p_value'])
print(f"\n  Significant pairwise results (p<0.05), {len(sig)} of {len(pw)} pairs:")
print(f"  {'Cohort':<13} {'Variable':<25} {'Group1':<18} {'Group2':<18} {'p':>9} {'sig':>5}")
print(f"  {'─'*13} {'─'*25} {'─'*18} {'─'*18} {'─'*9} {'─'*5}")
for _, r in sig.iterrows():
    print(f"  {r['Cohort']:<13} {r['Variable']:<25} {r['Group1']:<18} {r['Group2']:<18} {r['p_value']:>9.4f} {r['sig']:>5}")

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
divider("OUTPUTS SAVED")
figs = sorted(os.listdir(FIG_DIR))
tabs = sorted(os.listdir(TABLE_DIR))
print(f"\n  Figures ({len(figs)}) → {FIG_DIR}")
for f in figs: print(f"    {f}")
print(f"\n  Tables ({len(tabs)}) → {TABLE_DIR}")
for t in tabs: print(f"    {t}")
print(f"\n  Report → {report_path}")

report_file.flush()
report_file.close()
sys.stdout = sys.__stdout__
print(f"\nDone. All outputs saved to: {OUTPUT_DIR}")