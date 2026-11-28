import csv
import re

import numpy as np

from . import config


def wake_word_rates(y_true, y_pred):
    wake = config.CLASSES.index(config.WAKE_WORD)
    is_wake, pred_wake = y_true == wake, y_pred == wake
    frr = float(np.mean(~pred_wake[is_wake])) if is_wake.any() else float("nan")
    far = float(np.mean(pred_wake[~is_wake])) if (~is_wake).any() else float("nan")
    return far, frr


def wake_word_sweep(y_true, focus_prob, thresholds=None):
    wake = config.CLASSES.index(config.WAKE_WORD)
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    is_wake = y_true == wake
    rows = []
    for t in thresholds:
        accept = focus_prob >= t
        rows.append({"threshold": float(t),
                     "far": float(np.mean(accept[~is_wake])),
                     "frr": float(np.mean(~accept[is_wake]))})
    return rows


def equal_error_rate(sweep):
    best = min(sweep, key=lambda r: abs(r["far"] - r["frr"]))
    return (best["far"] + best["frr"]) / 2, best["threshold"]


def save_confusion(cm, stem, title=None):
    config.REPORTS_DIR.mkdir(exist_ok=True)
    with open(config.REPORTS_DIR / (stem + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + config.CLASSES)
        for cls, row in zip(config.CLASSES, cm):
            w.writerow([cls] + list(row))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(config.CLASSES)))
    ax.set_yticks(range(len(config.CLASSES)))
    ax.set_xticklabels(config.CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(config.CLASSES, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("prediksi")
    ax.set_ylabel("label asli")
    ax.set_title(title or stem)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / (stem + ".png"), dpi=120)
    plt.close(fig)


def _words(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def wer(reference, hypothesis):
    ref, hyp = _words(reference), _words(hypothesis)
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0] = np.arange(len(ref) + 1)
    d[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return d[-1, -1] / float(max(len(ref), 1))
