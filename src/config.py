from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "pizza_steak_sushi"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

DATASET_CSV = PROCESSED_DIR / "dataset.csv"

CLASSES = ["pizza", "steak", "sushi"]

SEED = 42

# cross validation
N_SPLITS = 5
N_REPEATS = 3

# grid for the SVM C parameter (picked inside each training fold)
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
INNER_SPLITS = 3

# assignment 1
VOCAB_SIZES = [10, 50, 100, 200, 400]

# assignment 2 - names from the Hugging Face hub (timm)
CNN_MODELS = [
    "resnet50.a1_in1k",
    "efficientnet_b0.ra_in1k",
    "densenet121.tv_in1k",
    "convnext_tiny.fb_in22k_ft_in1k",
    "resnetv2_50x1_bit.goog_in21k",
]
