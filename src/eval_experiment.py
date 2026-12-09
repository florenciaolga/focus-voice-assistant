import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.io import wavfile

from . import config, data, vad
from .eval_wer import (MODEL1, SYSTEMS, Model1Runner, corpus, list_recordings, load_audio, make_asr, score,
                       write_csv)

DETAIL = config.REPORTS_DIR / "experiment_detail.csv"
SUMMARY = config.REPORTS_DIR / "experiment_summary.csv"
AUDIO_DIR = config.REPORTS_DIR / "experiment_audio"
NOISE_TYPES = {"kipas": "nyalakan kipas / AC", "keyboard": "ketik di keyboard", "ngobrol": "orang ngobrol jauh"}
SNRS = [20, 10, 5]
MIN_NOISE_DB = -50.0


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def load_noise_bank():
    with open(config.DATASET_DIR / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] == "silence"]
    bank = defaultdict(list)
    for name, prompt in NOISE_TYPES.items():
        for r in rows:
            if r["prompt"] != prompt:
                continue
            x = data.load_clip(config.DATASET_DIR / "silence" / r["file"])
            if len(x) and rms_db(x) > MIN_NOISE_DB:
                bank[name].append(x - x.mean())
    missing = [n for n in NOISE_TYPES if not bank[n]]
    if missing:
        raise SystemExit("Tidak ada klip noise untuk: %s" % ", ".join(missing))
    return bank


def noise_for(bank, kind, n, rng):
    parts, total = [], 0
    clips = bank[kind]
    while total < n:
        clip = clips[rng.integers(len(clips))]
        parts.append(clip)
        total += len(clip)
    return np.concatenate(parts)[:n]


def speech_power(x):
    segs = vad.detect(x)
    active = np.concatenate([x[a:b] for a, b in segs]) if segs else x
    return float(np.mean(np.square(active, dtype=np.float64)))


def add_noise(clean, noise, snr_db):
    ps = speech_power(clean)
    pn = float(np.mean(np.square(noise, dtype=np.float64))) + 1e-12
    scaled = noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10.0)))
    return np.clip(clean + scaled, -1.0, 1.0).astype(np.float32)


def build_conditions(items, baseline_speaker, snrs, seed):
    base = [it for it in items if it["speaker"] == baseline_speaker]
    if not base:
        raise SystemExit("Tidak ada rekaman untuk speaker baseline %s" % baseline_speaker)
    conds = [("baseline", "bersih", "", it, None) for it in base]
    for it in items:
        if it["speaker"] != baseline_speaker:
            conds.append(("E1_speaker", it["speaker"], "", it, None))
    bank = load_noise_bank()
    kinds = list(NOISE_TYPES)
    rng = np.random.default_rng(seed)
    for j, snr in enumerate(snrs):
        for k, it in enumerate(base):
            kind = kinds[(k + j) % len(kinds)]
            conds.append(("E2_noise", "SNR %d dB" % snr, kind, it, (bank, kind, snr, int(rng.integers(1 << 31)))))
    return conds


def make_audio(cond):
    _, _, _, it, noise_spec = cond
    clean = load_audio(it["path"])
    if noise_spec is None:
        return clean
    bank, kind, snr, seed = noise_spec
    noise = noise_for(bank, kind, len(clean), np.random.default_rng(seed))
    return add_noise(clean, noise, snr)


def run(systems, conds, save_audio=False):
    audio_cache = {}
    for i, cond in enumerate(conds):
        audio_cache[i] = make_audio(cond)
        if save_audio and cond[0] == "E2_noise":
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            name = "%s_%s_%s.wav" % (cond[3]["path"].stem, cond[1].replace(" ", ""), cond[2])
            wavfile.write(AUDIO_DIR / name, config.SAMPLE_RATE, (audio_cache[i] * 32767).astype(np.int16))

    rows = []
    for name in systems:
        print("== %s ==" % name)
        runner = Model1Runner() if name == MODEL1 else make_asr(name)
        for i, (exp, cond, noise, it, _) in enumerate(conds):
            audio = audio_cache[i]
            event_ms, labels = "", ""
            if name == MODEL1:
                found, ms, ev_ms = runner.run(audio)
                labels = " ".join(found)
                text = labels
                event_ms = "" if ev_ms is None else round(ev_ms, 2)
            else:
                text, ms = runner.transcribe(audio)
            row = {"experiment": exp, "condition": cond, "noise": noise, "system": name,
                   "file": it["path"].name, "speaker": it["speaker"], "id": it["id"], "category": it["category"],
                   "reference": it["text"], "hypothesis": text, "hyp_labels": labels,
                   "audio_s": round(len(audio) / config.SAMPLE_RATE, 2), "latency_ms": round(ms, 1),
                   "event_ms": event_ms, "first_partial_s": "", "chunk_ms": ""}
            rows.append(score(row))
            if (i + 1) % 25 == 0:
                print("  %d/%d" % (i + 1, len(conds)))
    return rows


def summarize(rows):
    out = []
    keys = list(dict.fromkeys((r["experiment"], r["condition"]) for r in rows))
    for exp, cond in keys:
        for name in dict.fromkeys(r["system"] for r in rows):
            sub = [r for r in rows if r["experiment"] == exp and r["condition"] == cond and r["system"] == name]
            if sub:
                out.append({"experiment": exp, "condition": cond, "system": name, **corpus(sub)})
    for name in dict.fromkeys(r["system"] for r in rows):
        for kind in NOISE_TYPES:
            sub = [r for r in rows if r["experiment"] == "E2_noise" and r["noise"] == kind and r["system"] == name]
            if sub:
                out.append({"experiment": "E2_noise_type", "condition": kind, "system": name, **corpus(sub)})
    return out


def cell(v, spec="%.1f"):
    return "-" if v == "" else spec % v


def print_pivot(summary, metric, title, systems, spec="%.1f"):
    print("\n%s" % title)
    print("%-14s %-12s" % ("eksperimen", "kondisi") + "".join("%10s" % s for s in systems))
    for exp, cond in dict.fromkeys((r["experiment"], r["condition"]) for r in summary):
        vals = {r["system"]: r[metric] for r in summary if r["experiment"] == exp and r["condition"] == cond}
        print("%-14s %-12s" % (exp, cond) + "".join("%10s" % cell(vals.get(s, ""), spec) for s in systems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, help="model1, tiny, base, vosk")
    ap.add_argument("--baseline-speaker", default="speaker01")
    ap.add_argument("--snr", nargs="+", type=int, default=SNRS, help="SNR untuk E2 (dB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-audio", action="store_true", help="simpan audio bising ke reports/experiment_audio/")
    args = ap.parse_args()
    config.REPORTS_DIR.mkdir(exist_ok=True)

    items = list_recordings()
    if not items:
        raise SystemExit("Belum ada rekaman di sentences/. Jalankan dulu: python record_sentences.py")
    conds = build_conditions(items, args.baseline_speaker, args.snr, args.seed)
    counts = defaultdict(int)
    for exp, cond, *_ in conds:
        counts[(exp, cond)] += 1
    print("Kondisi:", ", ".join("%s/%s (%d)" % (e, c, n) for (e, c), n in counts.items()))
    if not any(e == "E1_speaker" for e, _ in counts):
        print("Catatan: E1 belum ada karena baru ada rekaman %s." % args.baseline_speaker)

    rows = run(args.systems, conds, save_audio=args.save_audio)
    write_csv(DETAIL, rows)
    summary = summarize(rows)
    write_csv(SUMMARY, summary)

    asr = [s for s in args.systems if s != MODEL1]
    if asr:
        print_pivot(summary, "wer", "WER % (kesalahan kata, transcript)", asr)
    print_pivot(summary, "ler", "LER % (kesalahan urutan label focus + command)", args.systems)
    print_pivot(summary, "intent_acc", "Akurasi command % (wake + command benar, kalimat s01-s08)", args.systems)
    print_pivot(summary, "rtf", "Real-time factor (waktu proses / durasi audio)", args.systems, "%.3f")
    fw = {(r["experiment"], r["condition"], r["system"]): "%d/%d" % (r["false_wake"], r["non_command"])
          for r in summary}
    print("\nSalah aktivasi wake word (kalimat non-command yang memicu \"focus\")")
    print("%-14s %-12s" % ("eksperimen", "kondisi") + "".join("%10s" % s for s in args.systems))
    for exp, cond in dict.fromkeys((r["experiment"], r["condition"]) for r in summary):
        print("%-14s %-12s" % (exp, cond) + "".join("%10s" % fw.get((exp, cond, s), "-") for s in args.systems))
    print("\nTersimpan: %s, %s" % (DETAIL.relative_to(config.ROOT), SUMMARY.relative_to(config.ROOT)))


if __name__ == "__main__":
    main()
