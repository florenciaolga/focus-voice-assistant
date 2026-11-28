import argparse
import csv

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .dataset import FEATURES, load_features
from .evaluate import save_confusion, wake_word_rates

N_CHUNKS = 5
SEED = 0

MODELS = {
    "svm": (SVC(kernel="rbf", class_weight="balanced"), {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}),
    "knn": (KNeighborsClassifier(), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9],
                                     "kneighborsclassifier__weights": ["uniform", "distance"]}),
}


def summary_vector(feat):
    centered = feat - feat.mean(0)
    chunks = np.array_split(centered, N_CHUNKS, axis=0)
    return np.concatenate([centered.std(0)] + [c.mean(0) for c in chunks])


def build_search(name, groups_in_train):
    est, grid = MODELS[name]
    pipe = make_pipeline(StandardScaler(), est)
    if groups_in_train >= 2:
        cv = GroupKFold(n_splits=groups_in_train)
    else:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)


def fit_predict(name, X_tr, y_tr, g_tr, X_te):
    n_groups = len(np.unique(g_tr))
    search = build_search(name, n_groups)
    if n_groups >= 2:
        search.fit(X_tr, y_tr, groups=g_tr)
    else:
        search.fit(X_tr, y_tr)
    return search.predict(X_te), search.best_params_


def run_loso(name, X, y, speakers):
    rows, y_all, p_all = [], [], []
    for spk in np.unique(speakers):
        te = speakers == spk
        pred, params = fit_predict(name, X[~te], y[~te], speakers[~te], X[te])
        far, frr = wake_word_rates(y[te], pred)
        rows.append({"protocol": "loso", "fold": "test=" + spk, "n_test": int(te.sum()),
                     "accuracy": accuracy_score(y[te], pred),
                     "macro_f1": f1_score(y[te], pred, average="macro"),
                     "focus_far": far, "focus_frr": frr, "params": params})
        y_all.append(y[te])
        p_all.append(pred)
    return rows, np.concatenate(y_all), np.concatenate(p_all)


def run_mixed(name, X, y, speakers, n_splits=5):
    rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(X, y)):
        pred, params = fit_predict(name, X[tr], y[tr], speakers[tr], X[te])
        far, frr = wake_word_rates(y[te], pred)
        rows.append({"protocol": "mixed", "fold": "split%d" % (k + 1), "n_test": len(te),
                     "accuracy": accuracy_score(y[te], pred),
                     "macro_f1": f1_score(y[te], pred, average="macro"),
                     "focus_far": far, "focus_frr": frr, "params": params})
    return rows


def print_rows(feature, name, rows):
    for r in rows:
        print("%-7s %-4s %-6s %-16s %5d %8.1f%% %8.1f%% %8.1f%% %8.1f%%" % (
            feature, name, r["protocol"], r["fold"], r["n_test"], 100 * r["accuracy"],
            100 * r["macro_f1"], 100 * r["focus_far"], 100 * r["focus_frr"]))
    accs = [r["accuracy"] for r in rows]
    print("%-7s %-4s %-6s %-16s %5s %8.1f%% (+-%.1f)" % (
        feature, name, rows[0]["protocol"], "rata-rata", "", 100 * np.mean(accs), 100 * np.std(accs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=list(FEATURES), choices=FEATURES)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--no-mixed", action="store_true")
    args = ap.parse_args()

    all_rows = []
    print("%-7s %-4s %-6s %-16s %5s %9s %9s %9s %9s" % (
        "fitur", "model", "proto", "fold", "n", "akurasi", "macroF1", "focusFAR", "focusFRR"))
    for feature in args.features:
        X_seq, y, speakers, _ = load_features(feature, normalize=False)
        X = np.stack([summary_vector(f) for f in X_seq])
        for name in args.models:
            rows, y_true, y_pred = run_loso(name, X, y, speakers)
            print_rows(feature, name, rows)
            cm = confusion_matrix(y_true, y_pred, labels=range(len(config.CLASSES)))
            save_confusion(cm, "cm_baseline_%s_%s_loso" % (feature, name))
            if not args.no_mixed:
                mixed = run_mixed(name, X, y, speakers)
                print_rows(feature, name, mixed)
                rows += mixed
            for r in rows:
                r.update({"feature": feature, "model": name})
            all_rows += rows

    out = config.REPORTS_DIR / "baseline_results.csv"
    config.REPORTS_DIR.mkdir(exist_ok=True)
    cols = ["feature", "model", "protocol", "fold", "n_test", "accuracy", "macro_f1",
            "focus_far", "focus_frr", "params"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    print("\nloso  = latih di speaker lain, uji di 1 speaker baru")
    print("mixed = 5-fold acak, speaker yang sama bisa ada di train dan test")
    print("Hasil: %s | confusion matrix: reports/cm_baseline_*.png" % out.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
