from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

# Other directories
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
