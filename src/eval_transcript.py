import argparse
import csv
import time

import numpy as np
from sklearn.metrics import confusion_matrix

from . import config, data, intent
from .asr import ASR
from .evaluate import save_confusion


def text_to_label(text):
    command = intent.parse(text)
    if command:
        return command
    if intent.has_wake_word(text):
        return config.WAKE_WORD
    if not intent.normalize(text):
        return "silence"
    return "unknown"


class VoskASR:
    """Adapter Vosk dengan antarmuka sama seperti ASR: transcribe(audio) -> (teks, ms)."""

    def __init__(self):
        from .asr_vosk import VoskStream
        self.stream = VoskStream()

    def warmup(self):
        self.stream.warmup()
        return self

    def transcribe(self, audio):
        t0 = time.perf_counter()
        self.stream.feed(audio)
        text = self.stream.finish()
        return text, (time.perf_counter() - t0) * 1000.0


def engine_name(size):
    return "vosk" if size == "vosk" else "whisper_%s" % size


def run(size):
    asr = (VoskASR() if size == "vosk" else ASR(size)).warmup()
    items = [it for it in data.list_clips() if it["label"] in config.CLASSES]
    rows = []
    for k, it in enumerate(items, 1):
        text, ms = asr.transcribe(data.load_clip(it["path"]))
        rows.append({"file": it["path"].name, "speaker": it["speaker"], "label": it["label"],
                     "text": text, "pred": text_to_label(text), "latency_ms": round(ms, 1)})
        if k % 100 == 0:
            print("  %s: %d/%d" % (size, k, len(items)))
    return rows


def report(size, rows):
    y = np.array([config.CLASSES.index(r["label"]) for r in rows])
    p = np.array([config.CLASSES.index(r["pred"]) for r in rows])
    lat = np.array([r["latency_ms"] for r in rows])
    name = engine_name(size)
    title = "Vosk small-en" if size == "vosk" else "Whisper %s" % size
    print("\n%s -> intent parser" % title)
    for spk in sorted({r["speaker"] for r in rows}):
        m = np.array([r["speaker"] == spk for r in rows])
        print("  %-10s akurasi %.1f%%" % (spk, 100 * np.mean(y[m] == p[m])))
    print("  %-10s akurasi %.1f%%" % ("semua", 100 * np.mean(y == p)))
    print("  latency per klip: rata-rata %.0f ms, p95 %.0f ms" % (lat.mean(), np.percentile(lat, 95)))
    cm = confusion_matrix(y, p, labels=range(len(config.CLASSES)))
    save_confusion(cm, "cm_transcript_%s" % name, title="%s + intent parser" % title)
    out = config.REPORTS_DIR / ("transcript_%s.csv" % name)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  detail: %s" % out.relative_to(config.ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["tiny", "base"],
                    help="ukuran Whisper, atau 'vosk' untuk Vosk small-en")
    ap.add_argument("--rescore", action="store_true",
                    help="pakai transcript yang sudah tersimpan, hanya hitung ulang intent parser")
    args = ap.parse_args()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    for size in args.sizes:
        if args.rescore:
            with open(config.REPORTS_DIR / ("transcript_%s.csv" % engine_name(size)), newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                r["pred"] = text_to_label(r["text"])
                r["latency_ms"] = float(r["latency_ms"])
        else:
            rows = run(size)
        report(size, rows)


if __name__ == "__main__":
    main()
