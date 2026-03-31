from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SANITY_DIR = DATA_DIR / "sanity"

TRAIN_DIR = RAW_DATA_DIR / "train"
VAL_DIR = RAW_DATA_DIR / "val"
TEST_DIR = RAW_DATA_DIR / "test"

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
EXPORTS_DIR = MODELS_DIR / "exports"
REPORTS_DIR = MODELS_DIR / "reports"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

CLASS_ID_TO_NAME = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "other_corruption",
    4: "pothole",
}

CLASS_NAME_TO_ID = {name: idx for idx, name in CLASS_ID_TO_NAME.items()}

NUM_CLASSES = len(CLASS_ID_TO_NAME)

DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IMAGE_SIZE = 640

# Use the already-trained saved run as the canonical model for now
CANONICAL_MODEL_PATH = RUNS_DIR / "rdd2022_safe" / "weights" / "best.pt"