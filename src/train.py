import argparse
import copy
import csv
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

from . import config, data, vad
from .dataset import FEATURES, extract
from .evaluate import equal_error_rate, save_confusion, wake_word_rates, wake_word_sweep
from .model import Model1, SmallCNN, count_params
from .pipeline import CONTEXT_SECONDS, center_window

SEED = 0
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
VAL_FRACTION = 0.15

SHIFT_SAMPLES = int(0.05 * config.SAMPLE_RATE)
TAIL_SECONDS = (0.0, 0.3)
EVAL_TAIL_SECONDS = 0.15
START_JITTER_SECONDS = 0.05
PARTIAL_FRACTION = 0.2
PARTIAL_RANGE = (0.3, 0.6)
GAIN_DB = (-10.0, 6.0)
NOISE_PROB = 0.5
SNR_DB = (5.0, 20.0)


def speech_span(x):
    segs = vad.detect(x)
    if not segs:
        return 0, len(x)
    start = segs[0][0]
    end = max(e for _, e in segs)
    return int(start), int(end)


def stream_window(x, span, rng=None):
    sr = config.SAMPLE_RATE
    s, e = span
    if rng is None:
        e = e + int(EVAL_TAIL_SECONDS * sr)
    else:
        e = e + int(rng.uniform(*TAIL_SECONDS) * sr)
        s = s + int(rng.uniform(-START_JITTER_SECONDS, START_JITTER_SECONDS) * sr)
    s, e = max(0, s), min(len(x), max(e, s + 1))
    return center_window(x[s:e][-int(CONTEXT_SECONDS * sr):])


def partial_window(x, span, rng):
    s, e = span
    cut = s + int((e - s) * rng.uniform(*PARTIAL_RANGE))
    return center_window(x[s:max(cut, s + 1)])


def load_audio():
    items = [it for it in data.list_clips() if it["label"] in config.CLASSES]
    if not items:
        raise SystemExit("Tidak ada klip di %s" % config.DATASET_DIR)
    raw = [data.load_clip(it["path"]) for it in items]
    spans = [speech_span(x) for x in raw]
    audio = np.stack([stream_window(x, sp) for x, sp in zip(raw, spans)])
    y = np.array([config.CLASSES.index(it["label"]) for it in items])
    speakers = np.array([it["speaker"] for it in items])
    return audio, raw, spans, y, speakers


def noise_pool(raw, y, idx):
    silence = config.CLASSES.index("silence")
    return [raw[i] for i in idx if y[i] == silence and len(raw[i]) > 0]


def augment(x, rng, pool):
    n = len(x)
    s = int(rng.integers(-SHIFT_SAMPLES, SHIFT_SAMPLES + 1))
    out = np.zeros_like(x)
    if s >= 0:
        out[s:] = x[:n - s]
    else:
        out[:n + s] = x[-s:]
    out *= 10 ** (rng.uniform(*GAIN_DB) / 20)
    if pool and rng.random() < NOISE_PROB:
        noise = pool[int(rng.integers(len(pool)))]
        if len(noise) < n:
            noise = np.tile(noise, int(np.ceil(n / float(len(noise)))))
        start = int(rng.integers(0, len(noise) - n + 1))
        noise = noise[start:start + n]
        p_sig = np.mean(out ** 2) + 1e-10
        p_noise = np.mean(noise ** 2) + 1e-10
        snr = rng.uniform(*SNR_DB)
        out = out + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr / 10)))
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def featurize(audios, kind):
    return torch.from_numpy(np.stack([extract(a, kind) for a in audios])).unsqueeze(1)


def class_weights(y):
    counts = np.bincount(y, minlength=len(config.CLASSES)).astype(np.float64)
    w = len(y) / (len(config.CLASSES) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_proba(net, X):
    net.eval()
    return torch.softmax(net(X), dim=1).numpy()


def augmented_batch(raw, spans, y, fit_idx, rng, pool):
    unknown = config.CLASSES.index("unknown")
    no_partial = {config.CLASSES.index("unknown"), config.CLASSES.index("silence")}
    audios = [augment(stream_window(raw[i], spans[i], rng), rng, pool) for i in fit_idx]
    labels = list(y[fit_idx])
    cands = [i for i in fit_idx if y[i] not in no_partial]
    n_partial = int(PARTIAL_FRACTION * len(fit_idx))
    for i in rng.choice(cands, size=min(n_partial, len(cands)), replace=False):
        audios.append(augment(partial_window(raw[i], spans[i], rng), rng, pool))
        labels.append(unknown)
    return audios, np.array(labels)


def train_one(audio, raw, spans, y, tr_idx, kind, epochs, use_augment, seed=SEED, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    fit_idx, val_idx = train_test_split(tr_idx, test_size=VAL_FRACTION, stratify=y[tr_idx], random_state=seed)
    pool = noise_pool(raw, y, fit_idx) if use_augment else []
    X_val = featurize(audio[val_idx], kind)
    y_val = y[val_idx]
    y_clean = torch.from_numpy(y[fit_idx])
    X_clean = None if use_augment else featurize(audio[fit_idx], kind)

    net = SmallCNN()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y[fit_idx]), label_smoothing=LABEL_SMOOTHING)

    best = (-1.0, None, 0)
    for epoch in range(1, epochs + 1):
        if use_augment:
            batch_audio, batch_y = augmented_batch(raw, spans, y, fit_idx, rng, pool)
            X_fit, y_fit = featurize(batch_audio, kind), torch.from_numpy(batch_y)
        else:
            X_fit, y_fit = X_clean, y_clean
        net.train()
        order = torch.from_numpy(rng.permutation(len(y_fit)))
        total = 0.0
        for b in range(0, len(order), BATCH):
            batch = order[b:b + BATCH]
            opt.zero_grad()
            loss = loss_fn(net(X_fit[batch]), y_fit[batch])
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        sched.step()
        val_acc = accuracy_score(y_val, predict_proba(net, X_val).argmax(1))
        if val_acc >= best[0]:
            best = (val_acc, copy.deepcopy(net.state_dict()), epoch)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print("    epoch %3d  loss %.3f  val %.1f%%" % (epoch, total / len(y_fit), 100 * val_acc))
    net.load_state_dict(best[1])
    return net.eval(), best[0], best[2]


def evaluate_fold(net, audio, y, te_idx, kind):
    probs = predict_proba(net, featurize(audio[te_idx], kind))
    pred = probs.argmax(1)
    far, frr = wake_word_rates(y[te_idx], pred)
    return probs, pred, {
        "n_test": len(te_idx),
        "accuracy": accuracy_score(y[te_idx], pred),
        "macro_f1": f1_score(y[te_idx], pred, average="macro"),
        "focus_far": far, "focus_frr": frr,
    }


def run_protocol(protocol, audio, raw, spans, y, speakers, kind, epochs, use_augment):
    if protocol == "loso":
        folds = [("test=" + s, np.flatnonzero(speakers != s), np.flatnonzero(speakers == s))
                 for s in np.unique(speakers)]
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = [("split%d" % (k + 1), tr, te) for k, (tr, te) in enumerate(skf.split(audio, y))]

    rows, y_all, p_all, prob_all = [], [], [], []
    for name, tr, te in folds:
        t0 = time.time()
        print("  [%s %s %s]" % (kind, protocol, name))
        net, val_acc, best_epoch = train_one(audio, raw, spans, y, tr, kind, epochs, use_augment)
        probs, pred, row = evaluate_fold(net, audio, y, te, kind)
        row.update({"protocol": protocol, "fold": name, "val_acc": val_acc, "best_epoch": best_epoch,
                    "seconds": round(time.time() - t0, 1)})
        print("    -> akurasi %.1f%%  macroF1 %.1f%%  focusFAR %.1f%%  focusFRR %.1f%%  (%.0fs)" % (
            100 * row["accuracy"], 100 * row["macro_f1"], 100 * row["focus_far"], 100 * row["focus_frr"],
            row["seconds"]))
        rows.append(row)
        y_all.append(y[te])
        p_all.append(pred)
        prob_all.append(probs)
    return rows, np.concatenate(y_all), np.concatenate(p_all), np.concatenate(prob_all)


def write_csv(path, rows, cols):
    config.REPORTS_DIR.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def train_final(audio, raw, spans, y, kind, epochs, use_augment):
    print("  [%s final, semua speaker]" % kind)
    net, val_acc, best_epoch = train_one(audio, raw, spans, y, np.arange(len(y)), kind, epochs, use_augment)
    config.MODELS_DIR.mkdir(exist_ok=True)
    path = config.MODELS_DIR / ("model1_%s.pt" % kind)
    Model1(net, kind).save(path)
    print("    disimpan: %s (val %.1f%%, epoch %d)" % (path.relative_to(config.ROOT), 100 * val_acc, best_epoch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["mfcc"], choices=FEATURES)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--protocols", nargs="+", default=["loso"], choices=["loso", "mixed"])
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--final", action="store_true", help="latih di semua data dan simpan models/model1_<fitur>.pt")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    use_augment = not args.no_augment
    tag = "aug" if use_augment else "noaug"

    audio, raw, spans, y, speakers = load_audio()
    print("data: %d klip, %d speaker | CNN %d parameter | augmentasi: %s" % (
        len(y), len(np.unique(speakers)), count_params(SmallCNN()), "ya" if use_augment else "tidak"))

    all_rows = []
    for kind in args.features:
        if not args.skip_eval:
            for protocol in args.protocols:
                rows, y_true, y_pred, probs = run_protocol(protocol, audio, raw, spans, y, speakers, kind,
                                                           args.epochs, use_augment)
                accs = [r["accuracy"] for r in rows]
                print("  %s %s rata-rata: %.1f%% (+-%.1f)\n" % (kind, protocol, 100 * np.mean(accs), 100 * np.std(accs)))
                for r in rows:
                    r.update({"feature": kind, "augment": tag})
                all_rows += rows
                if protocol == "loso":
                    stem = "cnn_%s_%s_loso" % (kind, tag)
                    cm = confusion_matrix(y_true, y_pred, labels=range(len(config.CLASSES)))
                    save_confusion(cm, "cm_" + stem)
                    sweep = wake_word_sweep(y_true, probs[:, config.CLASSES.index(config.WAKE_WORD)])
                    write_csv(config.REPORTS_DIR / ("wake_sweep_%s.csv" % stem), sweep, ["threshold", "far", "frr"])
                    eer, thr = equal_error_rate(sweep)
                    print("  wake word '%s': EER %.1f%% di threshold %.2f\n" % (config.WAKE_WORD, 100 * eer, thr))
        if args.final:
            train_final(audio, raw, spans, y, kind, args.epochs, use_augment)

    if all_rows:
        out = config.REPORTS_DIR / ("cnn_results_%s.csv" % tag)
        key = lambda r: (r["feature"], r["protocol"], r["fold"])
        new_keys = {key(r) for r in all_rows}
        old = []
        if out.exists():
            with open(out, newline="", encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if key(r) not in new_keys]
        write_csv(out, old + all_rows, ["feature", "augment", "protocol", "fold", "n_test", "accuracy", "macro_f1",
                                        "focus_far", "focus_frr", "val_acc", "best_epoch", "seconds"])
        print("Hasil: %s | confusion matrix: reports/cm_cnn_*.png" % out.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
