from pathlib import Path


class Config:
    """Central configuration for the Classroom Focus Detector."""

    PROJECT_NAME = "Classroom Focus Detector"
    CODE_NAME = "Inverse Challenge 9"
    VERSION = "1.0.0"
    DEBUG = True

    ROOT = Path(__file__).resolve().parent.parent

    DATA_DIR = ROOT / "data"
    LOG_DIR = ROOT / "logs"
    MODEL_DIR = ROOT / "models"
    OUTPUT_DIR = ROOT / "output"
    API_DIR = ROOT / "api"
    UI_DIR = ROOT / "ui"
    TEST_DIR = ROOT / "tests"
    DOCS_DIR = ROOT / "docs"
    MODULES_DIR = ROOT / "modules"

    INPUT_DIR = DATA_DIR / "input"
    CACHE_DIR = DATA_DIR / "cache"
    TEMP_DIR = DATA_DIR / "temp"
    OUTPUT_DATA_DIR = DATA_DIR / "output"

    WEIGHTS_DIR = MODEL_DIR / "weights"
    CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
    MODEL_CONFIG_DIR = MODEL_DIR / "configs"

    DIRECTORIES = [
        DATA_DIR, LOG_DIR, MODEL_DIR, OUTPUT_DIR, API_DIR, UI_DIR,
        TEST_DIR, DOCS_DIR, MODULES_DIR,
        INPUT_DIR, CACHE_DIR, TEMP_DIR, OUTPUT_DATA_DIR,
        WEIGHTS_DIR, CHECKPOINT_DIR, MODEL_CONFIG_DIR,
    ]

    # ---- Ingestion ----
    DEFAULT_DEVICE = 0
    DEFAULT_RTSP_URL = ""
    FRAME_RATE_FPS = 1.5
    MAX_FRAMES = 0

    # ---- Detection ----
    DETECTOR_BACKEND = "mediapipe"
    MIN_DETECTION_CONFIDENCE = 0.5
    MIN_TRACKING_CONFIDENCE = 0.5
    MAX_NUM_FACES = 8
    MODEL_COMPLEXITY = 1

    # ---- Tracking ----
    TRACK_MAX_MISSED = 15
    TRACK_MAX_DISTANCE = 80.0

    # ---- Features ----
    GAZE_CENTER_TOLERANCE_DEG = 18.0
    POSTURE_SLOUCH_RATIO = 0.12
    MOTION_WINDOW = 5

    # ---- Temporal aggregation ----
    TEMPORAL_WINDOW_SEC = 45.0
    MIN_FRAMES_FOR_PREDICTION = 5

    # Prefer engaged slightly at inference when probabilities are close.
    ENGAGED_DECISION_MULTIPLIER = 1.45
    DISTRACTED_DECISION_MULTIPLIER = 1.35

    # ---- Classroom aggregation ----
    AGG_WINDOW_SEC = 30.0
    AGG_STEP_SEC = 10.0

    # ---- Trend analysis ----
    TREND_ROLLING_WINDOW_SEC = 120.0
    CHANGEPOINT_PENALTY = 20.0

    # ---- Privacy ----
    STORE_RAW_FRAMES = False
    BLUR_FACES_ON_SAVE = True
    AUDIT_LOG = True

    # ---- API ----
    API_HOST = "127.0.0.1"
    API_PORT = 8000

    # ---- Model ----
    ENGAGEMENT_MODEL_NAME = "engagement_gb"
    ENGAGEMENT_MODEL_PATH = WEIGHTS_DIR / "engagement_gb.joblib"
    USE_HEURISTIC_FALLBACK = True
