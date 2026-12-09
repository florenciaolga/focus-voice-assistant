import argparse
import csv
import re
import time

import numpy as np

from . import config, data, intent, vad

SENTENCES_DIR = config.ROOT / "sentences"
LIST_FILE = SENTENCES_DIR / "sentences.csv"
DETAIL = config.REPORTS_DIR / "wer_detail.csv"
SUMMARY = config.REPORTS_DIR / "wer_summary.csv"
SYSTEMS = ["model1", "tiny", "base", "vosk"]
MODEL1 = "model1"
CHUNK = 1600
TAIL_SECONDS = 1.0

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    return " ".join(ONES[int(d)] for d in str(n))


def normalize(text):
    text = text.lower().replace("’", "'").replace("-", " ")
    text = re.sub(r"\d+", lambda m: " %s " % number_words(int(m.group())), text)
    text = re.sub(r"[^a-z' ]", " ", text)
    return text.split()


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, dl, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dl += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, dl, ins


def command_of(text):
    rest = intent.after_wake_word(text)
    return intent.parse(rest) if rest else None


def ref_labels(category, reference):
    if category != "command":
        return []
    return [config.WAKE_WORD, command_of(reference)]


def transcript_labels(text):
    if intent.after_wake_word(text) is None:
        return []
    command = command_of(text)
    return [config.WAKE_WORD] + ([command] if command else [])


def read_sentences():
    with open(LIST_FILE, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def list_recordings():
    sentences = read_sentences()
    items = []
    for path in sorted(SENTENCES_DIR.glob("speaker*_s*.wav")):
        speaker, sid = path.stem.split("_", 1)
        if sid in sentences:
            items.append({"path": path, "speaker": speaker, **sentences[sid]})
    return items


def load_audio(path):
    _, x = data.read_wav(path)
    return x.astype(np.float32) / 32768.0


def make_asr(name):
    if name == "vosk":
        from .eval_transcript import VoskASR
        return VoskASR().warmup()
    from .asr import ASR
    return ASR(name).warmup()


class Model1Runner:
    def __init__(self, path=None):
        from .model import Model1
        self.model = Model1.load(path or (config.MODELS_DIR / "model1_mfcc.pt"))
        self.classify = lambda w: self.model.predict_proba([w])[0]
        self.classify(np.zeros(config.MODEL_INPUT_SAMPLES, dtype=np.float32))

    def run(self, audio):
        from .pipeline import Pipeline
        pipe = Pipeline(self.classify, mode="always")
        rng = np.random.default_rng(0)
        quiet = audio[: int(0.2 * config.SAMPLE_RATE)]
        level = float(np.std(quiet)) if len(quiet) else 1e-3
        tail = (level * rng.standard_normal(int(TAIL_SECONDS * config.SAMPLE_RATE))).astype(np.float32)
        x = np.concatenate([audio, tail])
        events = []
        t0 = time.perf_counter()
        for i in range(0, len(x), CHUNK):
            events += pipe.process(x[i:i + CHUNK])
        events += pipe.close()
        total_ms = (time.perf_counter() - t0) * 1000.0
        events = [e for e in events if e.type in ("wake", "command")]
        labels = [config.WAKE_WORD if e.type == "wake" else e.label for e in events]
        event_ms = max((e.latency_ms for e in events), default=None)
        return labels, total_ms, event_ms


def first_partial_delay(audio):
    from .asr_vosk import VoskStream
    segs = vad.detect(audio)
    onset = segs[0][0] if segs else 0
    stream = VoskStream()
    delay, ms = None, []
    for i in range(0, len(audio), CHUNK):
        t0 = time.perf_counter()
        partial = stream.feed(audio[i:i + CHUNK])
        ms.append((time.perf_counter() - t0) * 1000.0)
        if delay is None and partial:
            delay = max(0.0, (min(i + CHUNK, len(audio)) - onset) / config.SAMPLE_RATE)
    stream.finish()
    return delay, float(np.mean(ms))


def score(row):
    is_model = row["system"] == MODEL1
    if is_model:
        row.update(n_ref=0, sub=0, del_=0, ins=0, wer="")
    else:
        ref, hyp = normalize(row["reference"]), normalize(row["hypothesis"])
        s, dl, ins = align(ref, hyp)
        row.update(n_ref=len(ref), sub=s, del_=dl, ins=ins, wer=round((s + dl + ins) / max(len(ref), 1), 4))
        row["hyp_labels"] = " ".join(transcript_labels(row["hypothesis"]))

    ref_l = ref_labels(row["category"], row["reference"])
    hyp_l = row["hyp_labels"].split()
    row["ref_labels"] = " ".join(ref_l)
    ls, ld, li = align(ref_l, hyp_l)
    row.update(n_labels=len(ref_l), label_errors=ls + ld + li)
    row["false_wake"] = int(row["category"] != "command" and config.WAKE_WORD in hyp_l)

    if row["category"] == "command":
        row["intent_ok"] = int(hyp_l == ref_l)
    elif row["category"] == "study_log" and not is_model:
        row["intent_ok"] = int(intent.parse_study_log(row["hypothesis"]) == intent.parse_study_log(row["reference"]))
    else:
        row["intent_ok"] = ""
    return row


def run(systems, items, partial_delay=True):
    rows = []
    for name in systems:
        print("== %s ==" % name)
        runner = Model1Runner() if name == MODEL1 else make_asr(name)
        for k, it in enumerate(items, 1):
            audio = load_audio(it["path"])
            event_ms, labels = "", ""
            if name == MODEL1:
                found, ms, ev_ms = runner.run(audio)
                labels = " ".join(found)
                text = labels
                event_ms = "" if ev_ms is None else round(ev_ms, 2)
            else:
                text, ms = runner.transcribe(audio)
            row = {"system": name, "file": it["path"].name, "speaker": it["speaker"], "id": it["id"],
                   "category": it["category"], "reference": it["text"], "hypothesis": text,
                   "hyp_labels": labels, "audio_s": round(len(audio) / config.SAMPLE_RATE, 2),
                   "latency_ms": round(ms, 1), "event_ms": event_ms, "first_partial_s": "", "chunk_ms": ""}
            if name == "vosk" and partial_delay:
                delay, chunk_ms = first_partial_delay(audio)
                row["first_partial_s"] = "" if delay is None else round(delay, 2)
                row["chunk_ms"] = round(chunk_ms, 2)
            rows.append(score(row))
            if k % 25 == 0:
                print("  %d/%d" % (k, len(items)))
    return rows


def corpus(rows):
    n = sum(r["n_ref"] for r in rows)
    s, dl, ins = (sum(r[k] for r in rows) for k in ("sub", "del_", "ins"))
    has_words = any(r["wer"] != "" for r in rows)
    n_lab = sum(r["n_labels"] for r in rows)
    ok = [r["intent_ok"] for r in rows if r["intent_ok"] != ""]
    others = [r for r in rows if r["category"] != "command"]
    lat = [r["latency_ms"] for r in rows]
    ev = [r["event_ms"] for r in rows if r.get("event_ms", "") != ""]
    rtf = sum(r["latency_ms"] / 1000.0 for r in rows) / max(sum(r["audio_s"] for r in rows), 1e-9)
    fp = [r["first_partial_s"] for r in rows if r["first_partial_s"] != ""]
    return {"utterances": len(rows), "ref_words": n,
            "wer": round(100.0 * (s + dl + ins) / max(n, 1), 2) if has_words else "",
            "sub": s, "del": dl, "ins": ins,
            "ref_labels": n_lab,
            "ler": round(100.0 * sum(r["label_errors"] for r in rows) / n_lab, 2) if n_lab else "",
            "intent_acc": round(100.0 * np.mean(ok), 1) if ok else "",
            "false_wake": sum(r["false_wake"] for r in others), "non_command": len(others),
            "latency_ms_mean": round(float(np.mean(lat)), 1), "rtf": round(rtf, 3),
            "event_ms_mean": round(float(np.mean(ev)), 2) if ev else "",
            "event_ms_max": round(float(np.max(ev)), 2) if ev else "",
            "first_partial_s_mean": round(float(np.mean(fp)), 2) if fp else ""}


def summarize(rows):
    out = []
    for name in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == name]
        groups = [("all", "all", mine)]
        groups += [("speaker", s, [r for r in mine if r["speaker"] == s]) for s in sorted({r["speaker"] for r in mine})]
        groups += [("category", c, [r for r in mine if r["category"] == c]) for c in dict.fromkeys(r["category"] for r in mine)]
        for kind, value, sub in groups:
            out.append({"system": name, "group": kind, "value": value, **corpus(sub)})
    return out


def fmt(v, spec):
    return "-" if v == "" else spec % v


def print_summary(summary):
    print("\n%-7s %-9s %-10s %4s %7s %4s %4s %4s %7s %8s %6s %8s %6s" % (
        "sistem", "grup", "nilai", "utt", "WER%", "S", "D", "I", "LER%", "intent%", "salah", "lat ms", "RTF"))
    for r in summary:
        print("%-7s %-9s %-10s %4d %7s %4s %4s %4s %7s %8s %6s %8.1f %6.3f" % (
            r["system"], r["group"], r["value"], r["utterances"], fmt(r["wer"], "%.2f"),
            fmt(r["wer"] and r["sub"], "%d"), fmt(r["wer"] and r["del"], "%d"), fmt(r["wer"] and r["ins"], "%d"),
            fmt(r["ler"], "%.2f"), fmt(r["intent_acc"], "%.1f"),
            "%d/%d" % (r["false_wake"], r["non_command"]) if r["non_command"] else "-",
            r["latency_ms_mean"], r["rtf"]))
        if r["group"] == "all" and r["event_ms_mean"] != "":
            print("        waktu proses Model 1 per keputusan: rata-rata %.1f ms, maksimum %.1f ms (syarat <= 100 ms)"
                  % (r["event_ms_mean"], r["event_ms_max"]))
        if r["group"] == "all" and r["first_partial_s_mean"] != "":
            print("        teks sementara pertama (Vosk streaming): rata-rata %.2f s setelah mulai bicara"
                  % r["first_partial_s_mean"])
    print("\nWER = kesalahan kata (hanya transcript).  LER = kesalahan urutan label wake+command, sama rumusnya"
          " dengan WER.\nintent% = kalimat command yang menghasilkan wake + command yang benar."
          "  salah = kalimat non-command yang memicu wake word.")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_detail():
    with open(DETAIL, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("audio_s", "latency_ms"):
            r[k] = float(r[k])
        for k in ("first_partial_s", "chunk_ms", "event_ms"):
            r[k] = float(r[k]) if r.get(k, "") != "" else ""
        r.setdefault("hyp_labels", "")
    return [score(r) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, help="model1, tiny, base (Whisper) dan/atau vosk")
    ap.add_argument("--rescore", action="store_true", help="pakai hasil transcript yang sudah tersimpan")
    ap.add_argument("--no-partial", action="store_true", help="lewati pengukuran teks sementara Vosk")
    args = ap.parse_args()
    config.REPORTS_DIR.mkdir(exist_ok=True)

    if args.rescore:
        rows = [r for r in read_detail() if r["system"] in args.systems]
    else:
        items = list_recordings()
        if not items:
            raise SystemExit("Belum ada rekaman di sentences/. Jalankan dulu: python record_sentences.py")
        speakers = sorted({it["speaker"] for it in items})
        print("%d rekaman dari %s" % (len(items), ", ".join(speakers)))
        rows = run(args.systems, items, partial_delay=not args.no_partial)
        if DETAIL.exists():
            kept = [r for r in read_detail() if r["system"] not in args.systems]
            rows = kept + rows
        write_csv(DETAIL, rows)

    summary = summarize(rows)
    write_csv(SUMMARY, summary)
    print_summary(summary)
    worst = sorted((r for r in rows if r["wer"] != "" and r["wer"] > 0), key=lambda r: -r["wer"])[:8]
    if worst:
        print("\nContoh kesalahan terbesar:")
        for r in worst:
            print("  [%s %s] %.0f%%  ref: %s\n%s hyp: %s" % (
                r["system"], r["file"], 100 * r["wer"], r["reference"], " " * (len(r["system"]) + len(r["file"]) + 10),
                r["hypothesis"]))
    model_err = [r for r in rows if r["system"] == MODEL1 and r["label_errors"]]
    if model_err:
        print("\nKesalahan Model 1 (label diharapkan -> label keluar):")
        for r in model_err:
            print("  [%s] %-45s %-26s -> %s" % (r["file"], r["reference"], r["ref_labels"] or "(tidak ada)",
                                                r["hyp_labels"] or "(tidak ada)"))
    print("\nTersimpan: %s, %s" % (DETAIL.relative_to(config.ROOT), SUMMARY.relative_to(config.ROOT)))


if __name__ == "__main__":
    main()
