from pathlib import Path

BASE_DIR = Path(r"D:\TESTTT")

UPLOAD_DIR = BASE_DIR / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OPTIONS = {
    "BiLSTM": {
        "model_path": BASE_DIR / "5" / "lstm" / "best_model.pt",
    },
    "BiGRU": {
        "model_path": BASE_DIR / "5" / "gru" / "best_gru_model.pt",
    },
}

TARGET_FPS = 10.0
FRAME_INTERVAL_SEC = 1.0 / TARGET_FPS

LEFT_HAND_DIM = 63
RIGHT_HAND_DIM = 63
LEFT_ARM_DIM = 9
RIGHT_ARM_DIM = 9
PRESENCE_DIM = 2

FRAME_FEAT_DIM = (
    LEFT_HAND_DIM
    + RIGHT_HAND_DIM
    + LEFT_ARM_DIM
    + RIGHT_ARM_DIM
    + PRESENCE_DIM
)

SCALE_EPS = 1e-6

MIN_DET_CONF = 0.5
MIN_TRK_CONF = 0.5

DEVICE = "cpu"
