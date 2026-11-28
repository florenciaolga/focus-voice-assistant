from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SAMPLE_RATE = 16000
CLIP_SECONDS = 2.0

MAX_LEADING_ZERO_SECONDS = 0.6
ZERO_THRESHOLD = 8

MODEL_INPUT_SECONDS = 1.5
MODEL_INPUT_SAMPLES = int(MODEL_INPUT_SECONDS * SAMPLE_RATE)

HOP_SECONDS = 0.05
HOP_SAMPLES = round(HOP_SECONDS * SAMPLE_RATE)

WAKE_THRESHOLD = 0.15
WAKE_CONSECUTIVE_WINDOWS = 2

COMMAND_THRESHOLD = 0.5
COMMAND_CONSECUTIVE_WINDOWS = 2

LISTEN_TIMEOUT_SECONDS = 6.0

CLASSES = [
    "focus",
    "start", "pause", "continue", "break", "stop", "status",
    "take-a-break", "end-session", "how-much-time", "add-five-minutes",
    "silence", "unknown",
]
WAKE_WORD = "focus"
COMMANDS = [c for c in CLASSES if c not in (WAKE_WORD, "silence", "unknown")]
