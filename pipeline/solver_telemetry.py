"""Solver telemetry of the exact MUS-CO rounds (linear programming with odd-set cuts, blossom fallback).

For the first training fold of every dataset (repeat 0, fold 0; benchmark preprocessing and seed, exactly
as in pipeline/timing_isolated.py, part A), MUS-CO is run once, and every call of the exact matching
solver (one call per pair-thinning round) is recorded: the size of the set, the number of candidate
edges, the method that finished the round (the linear program with odd-set cuts, 'lp-cuts', or the Edmonds
blossom fallback, 'edmonds'), the number of linear programs solved and of odd-set cuts added, and the
time spent in the HiGHS solves, in the separation of odd-set cuts, in the candidate graph, in the
fallback and in the whole call. The solver is not modified: thin timers wrap its internal functions.

Each dataset runs in its own single-threaded worker process; times are only used as shares of the
solver time of a round, which do not depend on the number of parallel workers.

Usage (from the package root):  python pipeline/solver_telemetry.py [--jobs N]
Outputs: results/additional/solver_telemetry_rounds.csv   (one row per round)
         results/additional/solver_telemetry_datasets.csv (one row per dataset)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, hashlib, argparse
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
MS = os.path.join(ROOT, "src", "matchsampling.py")
OUT = os.path.join(ROOT, "results", "additional")


def _instrument(ms):
    """Wrap the solver's internal functions with timers; return the list that collects round records."""
    import networkx as nx
    rec, cur = [], dict(t_lp=0.0, t_sep=0.0, t_cand=0.0, t_fallback=0.0)

    def timed(fn, key):
        def wrapper(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                cur[key] += time.perf_counter() - t0
        return wrapper

    ms._HighsLP.solve = timed(ms._HighsLP.solve, "t_lp")
    ms._odd_set_cuts = timed(ms._odd_set_cuts, "t_sep")
    ms.candidate_graph = timed(ms.candidate_graph, "t_cand")
    nx.min_weight_matching = timed(nx.min_weight_matching, "t_fallback")
    orig = ms.min_weight_matching

    def mwm(X, *a, **k):
        for key in cur:
            cur[key] = 0.0
        t0 = time.perf_counter()
        pairs, costs, info = orig(X, *a, **k)
        rec.append(dict(s=int(len(X)), n_edges=int(info["n_edges"]), solver=info["solver"],
                        lp_solves=int(info["lp_solves"]), cuts=int(info["cuts"]),
                        t_call=time.perf_counter() - t0, **{key: float(v) for key, v in cur.items()}))
        return pairs, costs, info

    ms.min_weight_matching = mwm
    return rec


def run_dataset(ds):
    import bench_runner as br
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler
    ms = br._load_matchsampling(MS)
    rec = _instrument(ms)
    data = joblib.load(os.path.join(ROOT, "data", "benchmark_datasets.joblib"))
    folds = joblib.load(os.path.join(ROOT, "data", "cv_folds.joblib"))
    D = data[ds]
    X, y = np.asarray(D["X"], dtype=float), np.asarray(D["y"]).astype(int)
    tr = np.asarray(folds[ds]["folds"][0]["train_idx"])
    seed = int(folds[ds]["seed"]) * 100 + 0                      # as in timing_isolated.py, part A
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    X_tr = MinMaxScaler().fit_transform(imp.fit_transform(X[tr]))
    y_tr = y[tr]
    rng = np.random.default_rng(1)                               # untimed warm-up on a small synthetic set
    Xw = rng.random((220, X_tr.shape[1])); yw = np.r_[np.zeros(200, dtype=int), np.ones(20, dtype=int)]
    br.make_sampler("MUS-CO", 1, MS, {}).fit_resample(Xw, yw)
    del rec[:]
    smp = br.make_sampler("MUS-CO", seed, MS, {})
    t0 = time.perf_counter()
    smp.fit_resample(X_tr, y_tr)
    t_total = time.perf_counter() - t0
    idx = np.sort(np.asarray(getattr(smp, "sample_indices_", []), dtype=np.int64))
    rounds = [dict(dataset=ds, round=i + 1, **r) for i, r in enumerate(rec)]
    summ = dict(dataset=ds, n_maj=int((y_tr == 0).sum()), n_min=int((y_tr == 1).sum()), d=int(X_tr.shape[1]),
                rounds=len(rec), t_fit_resample=t_total, t_solver=float(sum(r["t_call"] for r in rec)),
                sel_sha1=hashlib.sha1(idx.tobytes()).hexdigest())
    return rounds, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    names = sorted(joblib.load(os.path.join(ROOT, "data", "benchmark_datasets.joblib")))
    if a.jobs > 1:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=a.jobs, backend="loky", verbose=5)(delayed(run_dataset)(ds) for ds in names)
    else:
        res = [run_dataset(ds) for ds in names]
    pd.DataFrame([r for rr, _ in res for r in rr]).to_csv(os.path.join(OUT, "solver_telemetry_rounds.csv"), index=False)
    pd.DataFrame([s for _, s in res]).to_csv(os.path.join(OUT, "solver_telemetry_datasets.csv"), index=False)
    print("done:", len(res), "datasets,", sum(len(rr) for rr, _ in res), "rounds")


if __name__ == "__main__":
    main()
