import argparse
import random

import numpy as np

from . import config, data
from .pipeline import build_default

SR = config.SAMPLE_RATE
CHUNK = SR // 10


def quiet_noise(clips, speaker, k=5):
    sil = [data.load_clip(c["path"]) for c in clips if c["speaker"] == speaker and c["label"] == "silence"]
    return sorted(sil, key=lambda s: float(np.mean(s ** 2)))[:k]


def gap(noise, n, rng):
    s = np.tile(noise, int(np.ceil(3.0 * n / max(len(noise), 1))) + 1)
    i = rng.randint(0, len(s) - n)
    return s[i:i + n]


def run_trial(x):
    pipe = build_default(use_whisper=False)
    events = []
    for i in range(0, len(x), CHUNK):
        events += pipe.process(x[i:i + CHUNK])
    return events + pipe.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20, help="percobaan per speaker")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    clips = data.list_clips()
    total = {"wake": 0, "cmd_ok": 0, "cmd_wrong": 0, "no_cmd": 0, "n": 0}
    print("WAKE_THRESHOLD=%.2f COMMAND_THRESHOLD=%.2f" % (config.WAKE_THRESHOLD, config.COMMAND_THRESHOLD))
    for spk in sorted({c["speaker"] for c in clips}):
        focus = [c for c in clips if c["speaker"] == spk and c["label"] == config.WAKE_WORD]
        cmds = [c for c in clips if c["speaker"] == spk and c["label"] in config.COMMANDS]
        pool = quiet_noise(clips, spk)
        if not focus or not cmds or not pool:
            continue
        res = {k: 0 for k in total}
        for _ in range(args.trials):
            f, c = rng.choice(focus), rng.choice(cmds)
            noise = rng.choice(pool)
            x = np.concatenate([gap(noise, SR, rng), data.load_clip(f["path"]), gap(noise, int(0.4 * SR), rng),
                                data.load_clip(c["path"]), gap(noise, int(0.8 * SR), rng)]).astype(np.float32)
            ev = run_trial(x)
            wakes = [e for e in ev if e.type == "wake"]
            cmd = [e for e in ev if e.type == "command"]
            res["n"] += 1
            res["wake"] += bool(wakes)
            if not cmd:
                res["no_cmd"] += 1
            else:
                res["cmd_ok" if cmd[0].label == c["label"] else "cmd_wrong"] += 1
        for k in total:
            total[k] += res[k]
        print("%-10s wake %2d/%d | command benar %2d, salah %2d, tidak terdeteksi %2d" % (
            spk, res["wake"], res["n"], res["cmd_ok"], res["cmd_wrong"], res["no_cmd"]))
    print("total      wake %2d/%d | command benar %2d (%.0f%%), salah %2d, tidak terdeteksi %2d" % (
        total["wake"], total["n"], total["cmd_ok"], 100.0 * total["cmd_ok"] / max(total["n"], 1),
        total["cmd_wrong"], total["no_cmd"]))
    print("Catatan: klip yang sama ikut dipakai untuk training model final, jadi angka ini optimis.")


if __name__ == "__main__":
    main()
