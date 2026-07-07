# config.py

from pathlib import Path

PROJECT_ROOT = Path(
    "/Users/jaspreetsingh/Library/CloudStorage/OneDrive-UniversityofPittsburgh/ALIR_All_Analysis"
)

DATA_PATH = (
    PROJECT_ROOT
    / "Steroid_use_prior_to_study_start"
    / "Outputs"
    / "analysis_outputs"
    / "analysis_ready_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Steroid_Use_After_Study_Start"
    / "Outputs"
)