"""Operational check: credit-scoring and churn data with profit- and cost-based measures.

Five public datasets from OpenML (three credit-scoring, two churn) are prepared with
the preprocessing of the main benchmark (one-hot encoding of nominal attributes,
removal of constant columns; median imputation and min-max scaling fitted on each
training fold) and evaluated with the protocol of the main benchmark (5 x 5
stratified cross-validation, the same 18 samplers and seeds per fold), with five
classifiers of the main benchmark plus LightGBM (min_child_samples=5, see
lightgbm_check.py).  Datasets with more than 5,000 instances are reduced to a
stratified random sample of 5,000, which keeps the instance counts within the range
of the main benchmark.

Measures (event of interest = default / churn = class 1):
  * EMP, the expected maximum profit per applicant (credit; Verbraken et al., 2014:
    ROI = 0.2644, P(lambda=0) = 0.55, P(lambda=1) = 0.10, uniform in between) or per
    customer (churn, EMPC; Verbraken et al., 2013: CLV = 200, delta = 10, phi = 1,
    gamma ~ Beta(6, 14)); threshold-free, computed from the test-fold ROC curve;
  * EMC_R, the expected misclassification cost per instance in units of the cost of a
    false positive, for cost ratios R = c_FN / c_FP in {2, 5, 10}, at the Bayes
    threshold 1 / (1 + R) applied to the predicted probability after correcting it
    for the class prior of the (resampled or weighted) training set; not defined for
    the SVM, which has no probability output;
  * the metrics of the main benchmark (bench_runner.compute_metrics).

Usage (from the repository root):
  python pipeline/operational_check.py prepare            # downloads from OpenML, verifies MD5
  python pipeline/operational_check.py run --shard 0 --nshards 8
  python pipeline/operational_check.py collect
Outputs: data/operational/{operational_datasets,operational_folds}.joblib,
         data/operational/operational_registry.csv,
         results/additional/operational/{results_operational.parquet,scores_operational.joblib}
"""
import argparse
import glob
import hashlib
import io
import os
import re
import sys
import time
import urllib.request
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import beta as beta_dist
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_runner import compute_metrics, make_classifier, make_sampler, scores_of  # noqa: E402
from lightgbm_check import make_lgbm  # noqa: E402

DATA_DIR = "data/operational"
OUT_DIR = "results/additional/operational"
MS_PATH = "src/matchsampling.py"
BASE_SEED = 20261115           # as in curate_keel_benchmark.py
SUBSAMPLE_SEED = 20261122
MAX_N = 5000
# (OpenML id, name, domain, target, positive label, dropped columns, numeric string columns)
DATASETS = [
    (31, "german_credit", "credit", "class", "bad", [], []),
    (42477, "taiwan_default", "credit", "y", "1", ["id"], []),
    (46929, "give_me_some_credit", "credit", "FinancialDistressNextTwoYears", "Yes", [], []),
    (40701, "telecom_churn", "churn", "class", "1", [], []),
    (42178, "telco_churn", "churn", "Churn", "Yes", ["customerID"], ["TotalCharges"]),
]
# OpenML dataset files (version 1 of each dataset) and their MD5 checksums
OPENML_FILES = {
    31: ("https://openml.org/data/v1/download/31/credit-g.arff", "9a475053fed0c26ee95cd4525e50074c"),
    42477: ("https://openml.org/data/v1/download/21854402/default-of-credit-card-clients.arff",
            "4efbcc48d388c8cff428950006198b4e"),
    46929: ("https://openml.org/data/v1/download/22125240/GiveMeSomeCredit.arff", "6d013a631b97b13d5372f097697e25a1"),
    40701: ("https://openml.org/data/v1/download/4965302/churn.arff", "607c0c779ce118bcd68b7668b01582c2"),
    42178: ("https://openml.org/data/v1/download/21756251/telco-customer-churn.arff", "283f18cbb7d53861816d248848f0ec00"),
}
SAMPLERS = ["NONE", "RUS", "NM1", "NM2", "NM3", "TL", "ENN", "NCR", "OSS", "CNN", "IHT", "CC",
            "MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO", "SMOTE", "CW"]
CLASSIFIERS = ["CART", "kNN", "SVM", "LR", "RF", "LGBM"]
COST_RATIOS = [2, 5, 10]
EMP_CREDIT = dict(roi=0.2644, p0=0.55, p1=0.10)
EMP_CHURN = dict(clv=200.0, delta=10.0, phi=1.0, a=6.0, b=14.0)
GRID = 2001


# ----------------------------------------------------------------------------- measures
def emp_credit(y, s, roi=0.2644, p0=0.55, p1=0.10):
    """Expected maximum profit per applicant (fraction of the loan), Verbraken et al. (2014).

    y = 1 for defaulters; applicants with high scores s are rejected.  For a loss given
    default lambda, rejecting a fraction tpr of the defaulters and fpr of the good
    applicants yields lambda*pi1*tpr - ROI*pi0*fpr relative to accepting everybody."""
    fpr, tpr, _ = roc_curve(y, s)
    pi1 = float(np.mean(y)); pi0 = 1.0 - pi1
    lam = np.linspace(0.0, 1.0, GRID)
    best = np.max(lam[:, None] * pi1 * tpr[None, :] - roi * pi0 * fpr[None, :], axis=1)
    return float(p1 * best[-1] + (1.0 - p0 - p1) * trapezoid(best, lam))


def emp_churn(y, s, clv=200.0, delta=10.0, phi=1.0, a=6.0, b=14.0):
    """Expected maximum profit per customer (EMPC), Verbraken et al. (2013).

    y = 1 for churners; customers with high scores s are targeted with a retention
    offer of cost delta (contact cost phi), accepted by churners with probability gamma."""
    fpr, tpr, _ = roc_curve(y, s)
    pi1 = float(np.mean(y)); pi0 = 1.0 - pi1
    g = np.linspace(0.0, 1.0, GRID)
    benefit = g * (clv - delta) - phi            # per targeted churner
    cost = delta + phi                           # per targeted non-churner
    best = np.max(benefit[:, None] * pi1 * tpr[None, :] - cost * pi0 * fpr[None, :], axis=1)
    return float(trapezoid(best * beta_dist.pdf(g, a, b), g))


def emc_bayes(y, p_s, pi_train, pi_fit, R):
    """Expected misclassification cost per instance (units of c_FP) at the Bayes threshold.

    p_s is the predicted P(y=1) of a model fitted with minority share pi_fit; it is
    corrected to the class prior pi_train of the training fold before thresholding."""
    a = p_s * (pi_train / pi_fit)
    b = (1.0 - p_s) * ((1.0 - pi_train) / (1.0 - pi_fit))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(a + b > 0, a / (a + b), 0.5)
    pred = p >= 1.0 / (1.0 + R)
    fn = np.sum((y == 1) & ~pred)
    fp = np.sum((y == 0) & pred)
    return float((R * fn + fp) / len(y))


# ----------------------------------------------------------------------------- data
def _read_arff(text):
    head, data = re.split(r"(?im)^\s*@data\s*$", text, maxsplit=1)
    attrs = []
    for m in re.finditer(r"(?im)^\s*@attribute\s+('(?:[^']|\\')*'|\"[^\"]*\"|\S+)\s+(.+?)\s*$", head):
        typ = m.group(2).strip()
        attrs.append((m.group(1).strip("'\""), "nominal" if typ.startswith("{") else typ.lower().split()[0]))
    df = pd.read_csv(io.StringIO(data), header=None, names=[a[0] for a in attrs], quotechar="'",
                     skipinitialspace=True, na_values=["?"], keep_default_na=False, comment="%", dtype=str)
    return df, dict(attrs)


def _download(did, raw_dir):
    """Return the path of the OpenML file, downloading it if absent; verifies the MD5 checksum."""
    url, md5_expected = OPENML_FILES[did]
    path = os.path.join(raw_dir, f"{did}.arff")
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    if hashlib.md5(open(path, "rb").read()).hexdigest() != md5_expected:
        raise ValueError(f"OpenML {did}: MD5 mismatch")
    return path, dict(name=os.path.basename(url)[:-5], version=1, md5_checksum=md5_expected)


def cmd_prepare(a):
    raw_dir = os.path.join(DATA_DIR, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    data, folds, reg = {}, {}, []
    for di, (did, name, domain, target, pos, drop, numstr) in enumerate(DATASETS):
        path, desc = _download(did, raw_dir)
        df, types = _read_arff(open(path, encoding="utf8", errors="replace").read())
        y = (df[target].astype(str).str.strip() == pos).astype(int).to_numpy()
        X = df.drop(columns=[target] + drop)
        cat = [c for c in X.columns if types[c] in ("nominal", "string") and c not in numstr]
        num = [c for c in X.columns if c not in cat]
        Xn = X[num].apply(lambda s: pd.to_numeric(s.astype(str).str.strip().replace("", np.nan), errors="coerce"))
        Xc = (pd.get_dummies(X[cat].astype(str).apply(lambda s: s.str.strip()), prefix_sep="=", dtype=float)
              if cat else pd.DataFrame(index=X.index))
        Xa = pd.concat([Xn, Xc], axis=1)
        Xa = Xa.loc[:, Xa.nunique(dropna=True) > 1]
        n_full, n_min_full = len(y), int(y.sum())
        if len(y) > MAX_N:            # stratified random subsample with exact class proportions
            rng = np.random.default_rng(SUBSAMPLE_SEED + did)
            n1 = int(round(MAX_N * y.mean()))
            keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == 1), n1, replace=False),
                                           rng.choice(np.flatnonzero(y == 0), MAX_N - n1, replace=False)]))
            Xa, y = Xa.iloc[keep].reset_index(drop=True), y[keep]
        data[name] = dict(X=Xa.to_numpy(dtype=float), y=y, feature_names=list(Xa.columns), domain=domain, openml_id=did)
        seed = BASE_SEED + 100 + di
        fl = []
        for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
                                     .split(np.zeros((len(y), 1)), y)):
            rep, fold = divmod(k, 5)
            fl.append(dict(repeat=rep, fold=fold, train_idx=tr.astype(np.int32), test_idx=te.astype(np.int32)))
        folds[name] = dict(seed=seed, folds=fl)
        reg.append(dict(name=name, domain=domain, openml_id=did, openml_name=desc["name"], openml_version=desc["version"],
                        md5=desc["md5_checksum"], n_full=n_full, n_min_full=n_min_full, n=len(y), n_min=int(y.sum()),
                        IR=round((len(y) - y.sum()) / y.sum(), 2), d=Xa.shape[1], n_nominal=len(cat),
                        missing_cells=int(np.isnan(Xa.to_numpy(dtype=float)).sum()), cv_seed=seed,
                        subsample_seed=(SUBSAMPLE_SEED + did) if n_full > MAX_N else None))
    joblib.dump(data, os.path.join(DATA_DIR, "operational_datasets.joblib"), compress=3)
    joblib.dump(folds, os.path.join(DATA_DIR, "operational_folds.joblib"), compress=3)
    pd.DataFrame(reg).to_csv(os.path.join(DATA_DIR, "operational_registry.csv"), index=False)
    print(pd.DataFrame(reg).to_string())


# ----------------------------------------------------------------------------- experiment
def run_unit(data, folds, ds, k, sname):
    D, F = data[ds], folds[ds]
    X, y = D["X"], D["y"]
    f = F["folds"][k]
    tr, te = f["train_idx"], f["test_idx"]
    seed = int(F["seed"]) * 100 + k                      # as in bench_runner.run_unit
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    sc = MinMaxScaler()
    X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
    X_te = sc.transform(imp.transform(X[te]))
    y_tr, y_te = y[tr], y[te]
    sampler = make_sampler(sname, seed, MS_PATH)
    t0 = time.perf_counter()
    err = None
    if sampler is None:
        X_res, y_res = X_tr, y_tr
    else:
        try:
            X_res, y_res = sampler.fit_resample(X_tr, y_tr)
        except Exception as e:  # recorded, never silently dropped
            err = f"{type(e).__name__}: {e}"[:300]
            X_res, y_res = X_tr, y_tr
    t_res = time.perf_counter() - t0
    pi_train = float(y_tr.mean())
    pi_fit = 0.5 if sname == "CW" else float(y_res.mean())
    base = dict(tag="operational", dataset=ds, domain=D["domain"], repeat=int(f["repeat"]), fold=int(f["fold"]),
                sampler=sname, n_train=len(y_tr), n_min_train=int(y_tr.sum()), n_min_res=int(y_res.sum()),
                n_maj_res=int((y_res == 0).sum()), t_resample=t_res, sampler_error=err)
    rows, scores = [], {}
    for cname in CLASSIFIERS:
        cw = "balanced" if sname == "CW" else None
        clf = make_lgbm("LGBM", seed, class_weight=cw) if cname == "LGBM" else make_classifier(cname, seed, class_weight=cw)
        if clf is None:                                   # kNN has no class weights
            continue
        r = dict(base, classifier=cname)
        try:
            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_res, y_res)
                r["t_fit"] = time.perf_counter() - t1
                s = scores_of(clf, X_te)
                r.update(compute_metrics(y_te, clf.predict(X_te), s))
            r["emp"] = emp_credit(y_te, s, **EMP_CREDIT) if D["domain"] == "credit" else emp_churn(y_te, s, **EMP_CHURN)
            if hasattr(clf, "predict_proba") and cname != "SVM":
                p = clf.predict_proba(X_te)[:, 1]
                for R in COST_RATIOS:
                    r[f"emc{R}"] = emc_bayes(y_te, p, pi_train, pi_fit, R)
            scores[(ds, int(f["repeat"]), int(f["fold"]), sname, cname)] = np.asarray(s, dtype=np.float32)
        except Exception as e:
            r["clf_error"] = f"{type(e).__name__}: {e}"[:300]
        rows.append(r)
    return rows, scores


def _cost(data, ds, sname):
    n_maj = int((data[ds]["y"] == 0).sum()) * 0.8 / 1000.0
    return {"MUS-CO": 60.0 * n_maj ** 2, "CNN": 3.0 * n_maj, "IHT": 2.0 * n_maj}.get(sname, 1.0 * n_maj)


def cmd_run(a):
    data = joblib.load(os.path.join(DATA_DIR, "operational_datasets.joblib"))
    folds = joblib.load(os.path.join(DATA_DIR, "operational_folds.joblib"))
    U = [(ds, k, s) for ds in sorted(data) for k in range(len(folds[ds]["folds"])) for s in SAMPLERS]
    U.sort(key=lambda u: -_cost(data, u[0], u[2]))
    load, assign = [0.0] * a.nshards, [[] for _ in range(a.nshards)]
    for u in U:                                            # longest-processing-time-first assignment
        j = int(np.argmin(load)); assign[j].append(u); load[j] += _cost(data, u[0], u[2])
    mine = assign[a.shard]
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, scores, t0 = [], {}, time.time()
    for i, (ds, k, s) in enumerate(mine):
        r, sc = run_unit(data, folds, ds, k, s)
        rows.extend(r); scores.update(sc)
        if (i + 1) % 20 == 0 or s == "MUS-CO":
            print(f"shard {a.shard}: {i + 1}/{len(mine)} units ({ds} {k} {s}), {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(os.path.join(OUT_DIR, f"shard_{a.shard:02d}.parquet"), index=False)
    joblib.dump(scores, os.path.join(OUT_DIR, f"scores_{a.shard:02d}.joblib"), compress=3)
    print(f"shard {a.shard}: done, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


def cmd_collect(a):
    parts = sorted(glob.glob(os.path.join(OUT_DIR, "shard_*.parquet")))
    sparts = sorted(glob.glob(os.path.join(OUT_DIR, "scores_*.joblib")))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.sort_values(["dataset", "repeat", "fold", "sampler", "classifier"]).reset_index(drop=True)
    df.to_parquet(os.path.join(OUT_DIR, "results_operational.parquet"), index=False)
    scores = {}
    for p in sparts:
        scores.update(joblib.load(p))
    joblib.dump(scores, os.path.join(OUT_DIR, "scores_operational.joblib"), compress=3)
    for p in parts + sparts:
        os.remove(p)
    print(f"{len(parts)} shards -> {len(df)} rows, {len(scores)} score vectors; "
          f"sampler errors: {int(df['sampler_error'].notna().sum())}; "
          f"classifier errors: {int(df.get('clf_error', pd.Series(dtype=str)).notna().sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    sub.add_parser("collect")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "collect": cmd_collect}[a.cmd](a)
