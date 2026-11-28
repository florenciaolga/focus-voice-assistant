import numpy as np

from . import config, data, features

FEATURES = ("mfcc", "logmel")


def extract(x, kind="mfcc", normalize=True):
    if kind == "mfcc":
        return features.mfcc(x, normalize=normalize)
    if kind == "logmel":
        feat = features.logmel(x)
        return features.cmvn(feat).astype(np.float32) if normalize else feat
    raise ValueError("fitur tidak dikenal: %s" % kind)


def load_features(kind="mfcc", normalize=True, root=config.DATASET_DIR):
    items = [it for it in data.list_clips(root) if it["label"] in config.CLASSES]
    if not items:
        raise SystemExit("Tidak ada klip di %s" % root)
    X = np.stack([extract(data.fix_length(data.load_clip(it["path"])), kind, normalize) for it in items])
    y = np.array([config.CLASSES.index(it["label"]) for it in items])
    speakers = np.array([it["speaker"] for it in items])
    files = [it["path"].name for it in items]
    return X, y, speakers, files
