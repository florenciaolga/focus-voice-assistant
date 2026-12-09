import csv
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import config

FILENAME_RE = re.compile(r"^(speaker\d+)_(.+)_(\d+)\.wav$")


def read_wav(path):
    sr, x = wavfile.read(str(path))
    if x.ndim > 1:
        x = x[:, 0]
    return sr, x


def leading_zero_samples(x_int16):
    limit = int(config.MAX_LEADING_ZERO_SECONDS * config.SAMPLE_RATE)
    nz = np.flatnonzero(np.abs(x_int16[:limit].astype(np.int32)) > config.ZERO_THRESHOLD)
    return int(nz[0]) if nz.size else limit


def load_clip(path):
    _, x = read_wav(path)
    x = x[leading_zero_samples(x):]
    return x.astype(np.float32) / 32768.0


ENERGY_FRAME = 160
CROP_MARGIN_DB = 6.0


def energy_db(x, frame=ENERGY_FRAME):
    n = len(x) // frame * frame
    if n == 0:
        return np.zeros(0)
    return 10 * np.log10(np.mean(x[:n].reshape(-1, frame) ** 2, axis=1) + 1e-10)


def speech_bounds(x, margin_db=15.0, range_db=25.0):
    e = energy_db(x)
    if e.size == 0:
        return None
    thr = max(np.percentile(e, 10) + margin_db, e.max() - range_db)
    active = np.flatnonzero(e > thr)
    if active.size == 0:
        return None
    return int(active[0] * ENERGY_FRAME), int((active[-1] + 1) * ENERGY_FRAME)


def fix_length(x, n=config.MODEL_INPUT_SAMPLES):
    if len(x) <= n:
        return np.pad(x, (0, n - len(x)))
    bounds = speech_bounds(x) or speech_bounds(x, margin_db=CROP_MARGIN_DB)
    if bounds is None:
        center = len(x) // 2
    elif bounds[1] - bounds[0] <= n:
        center = (bounds[0] + bounds[1]) // 2
    else:
        p = 10 ** (energy_db(x) / 10)
        t = (np.arange(p.size) + 0.5) * ENERGY_FRAME
        center = int(np.sum(t * p) / np.sum(p))
    start = int(np.clip(center - n // 2, 0, len(x) - n))
    return x[start:start + n]


def parse_name(path):
    m = FILENAME_RE.match(Path(path).name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def list_clips(root=config.DATASET_DIR):
    items = []
    for path in sorted(Path(root).glob("*/*.wav")):
        parsed = parse_name(path)
        speaker = parsed[0] if parsed else "?"
        idx = parsed[2] if parsed else -1
        items.append({"path": path, "speaker": speaker, "label": path.parent.name, "idx": idx})
    return items


def read_metadata(root=config.DATASET_DIR):
    meta = Path(root) / "metadata.csv"
    if not meta.exists():
        return []
    with open(meta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
