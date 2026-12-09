"""Rekam kalimat untuk evaluasi WER.

    python record_sentences.py

Tekan Enter untuk mulai merekam, Enter lagi untuk berhenti. Hasilnya
sentences/speakerXX_sNN.wav (16 kHz mono int16). Kalimat yang sudah direkam dilewati,
jadi script bisa dihentikan dan dilanjutkan kapan saja.
"""
import csv
import queue
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

SAMPLE_RATE = 16000
OUT_DIR = Path("sentences")
LIST_FILE = OUT_DIR / "sentences.csv"
MAX_SECONDS = 15


def read_sentences():
    with open(LIST_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def record_until_enter():
    q = queue.Queue()

    def callback(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        input("  REKAM... (Enter untuk berhenti) ")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    return audio[: MAX_SECONDS * SAMPLE_RATE]


def main():
    speaker_num = input("Nomor speaker (misal 1): ").strip() or "1"
    speaker = "speaker%02d" % int(speaker_num)
    items = read_sentences()
    print("Speaker: %s, %d kalimat." % (speaker, len(items)))
    print("Bicara biasa saja (tidak perlu dieja), beri jeda ~0.5 detik sebelum mulai bicara.")
    print("Perintah: Enter=rekam, r=ulang kalimat sebelumnya, s=lewati, q=keluar\n")

    k = 0
    last = None
    while k < len(items):
        it = items[k]
        path = OUT_DIR / ("%s_%s.wav" % (speaker, it["id"]))
        if path.exists():
            k += 1
            continue
        cmd = input('[%s %d/%d] "%s"  > ' % (it["id"], k + 1, len(items), it["text"])).strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            k += 1
            continue
        if cmd == "r" and last is not None:
            last.unlink(missing_ok=True)
            k = next(i for i, x in enumerate(items) if last.stem.endswith(x["id"]))
            print("  Rekaman %s dihapus, ulangi." % last.name)
            last = None
            continue
        audio = record_until_enter()
        if len(audio) < 0.5 * SAMPLE_RATE:
            print("  Terlalu pendek, ulangi.")
            continue
        peak = int(np.abs(audio.astype(np.int32)).max())
        if peak < 500:
            print("  Suara terlalu pelan / mic tidak menangkap, ulangi.")
            continue
        if peak > 32000:
            print("  Peringatan: kemungkinan clipping, tetap disimpan.")
        wavfile.write(path, SAMPLE_RATE, audio)
        print("  Tersimpan %s (%.1f s)" % (path.name, len(audio) / SAMPLE_RATE))
        last = path
        k += 1
    done = len(list(OUT_DIR.glob("%s_s*.wav" % speaker)))
    print("\n%s: %d/%d kalimat sudah direkam." % (speaker, done, len(items)))


if __name__ == "__main__":
    main()
