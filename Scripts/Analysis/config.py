from pathlib import Path

PROJECT_ROOT = Path(
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis"
)

# ── Input data ────────────────────────────────────────────────────────────────
DATA_PATH = (
    PROJECT_ROOT
    / "Steroid_use_prior_to_study_start"
    / "Outputs"
    / "analysis_outputs"
    / "analysis_ready_dataset.csv"
)

# ── Output directories ────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "Steroid_use_prior_to_study_start" / "Outputs" / "analysis_outputs"
FIG_DIR    = OUTPUT_DIR / "figures"
TABLE_DIR  = OUTPUT_DIR / "tables"