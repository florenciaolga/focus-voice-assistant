import csv

import numpy as np

from . import config
from .evaluate import false_activation, load_confusion, per_class_metrics


def main():
    paths = sorted(config.REPORTS_DIR.glob("cm_*.csv"))
    if not paths:
        raise SystemExit("Belum ada confusion matrix di reports/. Jalankan baselines / train dulu.")

    per_class_rows, summary_rows = [], []
    for path in paths:
        name = path.stem[3:]
        cm = load_confusion(path)
        metrics = per_class_metrics(cm)
        fa = false_activation(cm)
        for m in metrics:
            per_class_rows.append(dict(model=name, **m))
        macro = {k: float(np.mean([m[k] for m in metrics])) for k in ("precision", "recall", "f1")}
        summary_rows.append(dict(model=name, accuracy=float(np.trace(cm) / cm.sum()),
                                 **{"macro_" + k: v for k, v in macro.items()}, **fa))

    print("%-24s %8s %8s %8s %8s | %8s %8s %8s %9s" % (
        "model (LOSO)", "akurasi", "macroP", "macroR", "macroF1", "FA unk", "FA sil", "FA total", "wake FA"))
    for r in summary_rows:
        print("%-24s %7.1f%% %7.1f%% %7.1f%% %7.1f%% | %7.1f%% %7.1f%% %7.1f%% %8.1f%%" % (
            r["model"], 100 * r["accuracy"], 100 * r["macro_precision"], 100 * r["macro_recall"],
            100 * r["macro_f1"], 100 * r["far_unknown"], 100 * r["far_silence"], 100 * r["far_total"],
            100 * r["wake_far_nonspeech"]))
    print("\nFA = false activation: persen klip unknown/silence yang diprediksi sebagai focus atau command")
    print("wake FA = persen klip unknown/silence yang diprediksi sebagai 'focus'")

    best = "cnn_mfcc_aug_loso"
    rows = [r for r in per_class_rows if r["model"] == best]
    if rows:
        print("\nPer kelas, %s:" % best)
        print("%-18s %9s %9s %9s %8s" % ("kelas", "precision", "recall", "F1", "support"))
        for r in rows:
            print("%-18s %8.1f%% %8.1f%% %8.1f%% %8d" % (
                r["class"], 100 * r["precision"], 100 * r["recall"], 100 * r["f1"], r["support"]))

    for fname, rows, cols in [
        ("per_class_metrics.csv", per_class_rows, ["model", "class", "precision", "recall", "f1", "support"]),
        ("summary_metrics.csv", summary_rows, list(summary_rows[0].keys())),
    ]:
        with open(config.REPORTS_DIR / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\nDisimpan: reports/per_class_metrics.csv, reports/summary_metrics.csv")


if __name__ == "__main__":
    main()
