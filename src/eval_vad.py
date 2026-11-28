import csv
from collections import defaultdict

import numpy as np

from . import config, data, vad


def evaluate_clip(item):
    x = data.load_clip(item["path"])
    segs = vad.detect(x)
    ref = data.speech_bounds(x)
    covered = None
    if ref is not None and segs:
        inside = sum(max(0, min(e, ref[1]) - max(s, ref[0])) for s, e in segs)
        covered = inside / float(ref[1] - ref[0])
    return {
        "file": item["path"].name,
        "speaker": item["speaker"],
        "label": item["label"],
        "n_segments": len(segs),
        "segment_s": sum(e - s for s, e in segs) / float(config.SAMPLE_RATE),
        "ref_found": ref is not None,
        "coverage": covered,
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        kind = "silence" if r["label"] == "silence" else "ucapan"
        groups[(r["speaker"], kind)].append(r)

    print("%-10s %-8s %5s %10s %10s %10s %12s" % (
        "speaker", "jenis", "n", "terdeteksi", ">1 segmen", "durasi", "cakupan ref"))
    summary = []
    for (spk, kind), rs in sorted(groups.items()):
        det = np.mean([r["n_segments"] > 0 for r in rs])
        multi = np.mean([r["n_segments"] > 1 for r in rs])
        dur = np.mean([r["segment_s"] for r in rs if r["n_segments"] > 0] or [0])
        cov = [r["coverage"] for r in rs if r["coverage"] is not None]
        cov_s = "%.1f%%" % (100 * np.mean(cov)) if cov else "-"
        print("%-10s %-8s %5d %9.1f%% %9.1f%% %9.2fs %12s" % (spk, kind, len(rs), 100 * det, 100 * multi, dur, cov_s))
        summary.append((spk, kind, len(rs), det, multi, dur))
    print("\nucapan: 'terdeteksi' harus tinggi (miss rate = 100% - terdeteksi)")
    print("silence: 'terdeteksi' = false trigger rate, harus rendah")
    print("cakupan ref: berapa persen ucapan (versi data.speech_bounds) masuk ke segmen VAD")
    return summary


def main():
    rows = [evaluate_clip(it) for it in data.list_clips()]
    if not rows:
        raise SystemExit("Tidak ada klip di %s" % config.DATASET_DIR)
    summarize(rows)

    missed = [r for r in rows if r["label"] != "silence" and r["n_segments"] == 0]
    false_trig = [r for r in rows if r["label"] == "silence" and r["n_segments"] > 0]
    print("\nucapan tidak terdeteksi: %d | silence memicu VAD: %d" % (len(missed), len(false_trig)))

    config.REPORTS_DIR.mkdir(exist_ok=True)
    out = config.REPORTS_DIR / "vad_clips.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Detail per klip: %s" % out.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
