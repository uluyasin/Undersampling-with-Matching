"""LightGBM check: refit LightGBM on the training sets of the main benchmark.

For every dataset, cross-validation fold and sampler of the main benchmark, the
training set is rebuilt exactly and LightGBM is fitted and evaluated with the
benchmark's own preprocessing, seed and metric function (bench_runner.py):

  * selection-based undersamplers (RUS, NM1-3, TL, ENN, NCR, OSS, CNN, IHT, CC,
    MUS-BS/BO/CS/CO): all training-minority rows plus the stored kept-majority
    rows from results/selections_main_final.joblib (no sampler is re-run);
  * NONE: the full training fold;
  * SMOTE: re-run with the benchmark seed;
  * CW: the full training fold with class_weight="balanced".

Two LightGBM configurations are fitted on every training set:

  * "LGBM"   : library defaults except min_child_samples=5;
  * "LGBM-d" : library defaults (min_child_samples=20).

With the default minimum leaf size of 20, no split is admissible on balanced
training sets with fewer than 40 rows (13 of the 55 datasets have fewer than 20
training-minority rows), and the model then predicts a constant.

Usage (from the repository root):
  python pipeline/lightgbm_check.py run --shard 0 --nshards 8
  python pipeline/lightgbm_check.py collect
Output: results/additional/lightgbm/results_lightgbm.parquet
"""
import argparse
import glob
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_runner import compute_metrics  # noqa: E402

DATA_PATH = "data/benchmark_datasets.joblib"
FOLDS_PATH = "data/cv_folds.joblib"
SEL_PATH = "results/selections_main_final.joblib"
OUT_DIR = "results/additional/lightgbm"
SELECTION_SAMPLERS = ["RUS", "NM1", "NM2", "NM3", "TL", "ENN", "NCR", "OSS", "CNN", "IHT", "CC",
                      "MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO"]
SAMPLERS = ["NONE"] + SELECTION_SAMPLERS + ["SMOTE", "CW"]
CONFIGS = {"LGBM": dict(min_child_samples=5), "LGBM-d": dict()}


def make_lgbm(config, seed, class_weight=None):
    return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, class_weight=class_weight,
                          **CONFIGS[config])


def fold_data(data, folds, ds, k):
    D = data[ds]
    X, y = np.asarray(D["X"], dtype=float), np.asarray(D["y"]).astype(int)
    f = folds[ds]["folds"][k]
    tr, te = np.asarray(f["train_idx"]), np.asarray(f["test_idx"])
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    sc = MinMaxScaler()
    X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
    X_te = sc.transform(imp.transform(X[te]))
    seed = int(folds[ds]["seed"]) * 100 + k          # same seed as bench_runner.run_unit
    return X_tr, y[tr], X_te, y[te], tr, int(f["repeat"]), int(f["fold"]), seed


def run_unit(data, folds, selmap, ds, k):
    X_tr, y_tr, X_te, y_te, tr, rep, fold, seed = fold_data(data, folds, ds, k)
    pos = {r: i for i, r in enumerate(tr)}
    minority = np.flatnonzero(y_tr == 1)
    rows = []
    for sname in SAMPLERS:
        cw = None
        if sname in ("NONE", "CW"):
            X_res, y_res = X_tr, y_tr
            cw = "balanced" if sname == "CW" else None
        elif sname == "SMOTE":
            X_res, y_res = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
        else:
            km = selmap[(ds, rep, fold, sname)]
            idx = np.concatenate([minority, np.array([pos[r] for r in km], dtype=int)])
            X_res, y_res = X_tr[idx], y_tr[idx]
        for config in CONFIGS:
            r = dict(tag="lightgbm", dataset=ds, repeat=rep, fold=fold, sampler=sname, classifier=config,
                     n_min_res=int((y_res == 1).sum()), n_maj_res=int((y_res == 0).sum()))
            try:
                if len(np.unique(y_res)) < 2:
                    raise ValueError("resampled training set has a single class")
                clf = make_lgbm(config, seed, class_weight=cw)
                t1 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_res, y_res)
                    r["t_fit"] = time.perf_counter() - t1
                    r.update(compute_metrics(y_te, clf.predict(X_te), clf.predict_proba(X_te)[:, 1]))
                r["n_trees_with_split"] = int(sum(t["num_leaves"] > 1 for t in clf.booster_.dump_model()["tree_info"]))
            except Exception as e:  # recorded, never silently dropped
                r["clf_error"] = f"{type(e).__name__}: {e}"[:300]
            rows.append(r)
    return rows


def units(data, folds):
    return [(ds, k) for ds in sorted(data) for k in range(len(folds[ds]["folds"]))]


def cmd_run(a):
    data, folds = joblib.load(DATA_PATH), joblib.load(FOLDS_PATH)
    selmap = {(s["dataset"], int(s["repeat"]), int(s["fold"]), s["sampler"]): np.asarray(s["kept_majority"])
              for s in joblib.load(SEL_PATH)}
    U = units(data, folds)
    # balance shards by training-fold size (largest first, round-robin)
    U.sort(key=lambda u: -len(folds[u[0]]["folds"][u[1]]["train_idx"]))
    mine = U[a.shard::a.nshards]
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, t0 = [], time.time()
    for i, (ds, k) in enumerate(mine):
        rows.extend(run_unit(data, folds, selmap, ds, k))
        if (i + 1) % 25 == 0:
            print(f"shard {a.shard}: {i + 1}/{len(mine)} units, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(os.path.join(OUT_DIR, f"shard_{a.shard:02d}.parquet"), index=False)
    print(f"shard {a.shard}: done, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


def cmd_collect(a):
    parts = sorted(glob.glob(os.path.join(OUT_DIR, "shard_*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.sort_values(["dataset", "repeat", "fold", "sampler", "classifier"]).reset_index(drop=True)
    df.to_parquet(os.path.join(OUT_DIR, "results_lightgbm.parquet"), index=False)
    for p in parts:
        os.remove(p)
    print(f"{len(parts)} shards -> {len(df)} rows; errors: {int(df.get('clf_error', pd.Series(dtype=str)).notna().sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    sub.add_parser("collect")
    a = ap.parse_args()
    {"run": cmd_run, "collect": cmd_collect}[a.cmd](a)
