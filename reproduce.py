#!/usr/bin/env python
"""Driver for the computational study of matching-based undersampling (run from the repository root).

    python reproduce.py check                      Python and package versions, SHA-256 checksums of the files
    python reproduce.py test                       unit tests of the matching undersamplers (289 tests)
    python reproduce.py smoke                      re-runs every fold of two small datasets with NONE, RUS and the four
                                                   matching undersamplers and compares the results and the retained
                                                   majority instances with the stored per-fold results (a few minutes)
    python reproduce.py analysis                   regenerates all analysis tables and figures from the stored
                                                   per-fold results (about 40 minutes; most of it is one
                                                   single-process Bayesian step)
    python reproduce.py experiments --overwrite    re-runs all experiments; replaces the stored per-fold results
    python reproduce.py all --overwrite            experiments, analysis and tests

Options: --jobs N (parallel processes; default: number of logical CPUs minus 2), --only STEP [STEP ...]
(experiments or analysis: run only the named steps), --dry-run (print the commands without running them),
--rebuild-data (experiments: rebuild data/ from imbalanced-databases 0.1.1 before the runs).
Each command is logged to logs/<step>*.log. Steps and their outputs are listed in README.md (section Replicating).
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
PY = sys.executable
LOGS = os.path.join(ROOT, "logs")
CLASSIFIERS = ["CART", "kNN", "SVM", "LR", "RF"]
SMOKE_DATASETS = ["glass1", "new_thyroid1"]
SMOKE_SAMPLERS = ["NONE", "RUS", "MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO"]
METRICS = ["gmean", "bacc", "sens", "spec", "prec", "f1", "mcc", "auc", "prauc"]


# ------------------------------------------------------------------------------------------------ helpers
def _env():
    e = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e.setdefault(v, "1")
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src")] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    return e


def _cmd_str(cmd):
    return " ".join(c if " " not in c else f'"{c}"' for c in cmd)


def run_pool(jobs, cmds, name, dry=False):
    """Run the commands [(label, [args])] with at most `jobs` processes at a time; stop on the first failure."""
    os.makedirs(LOGS, exist_ok=True)
    print(f"== {name}: {len(cmds)} command(s), up to {jobs} at a time", flush=True)
    if dry:
        for label, cmd in cmds:
            print("   ", _cmd_str(cmd))
        return
    t0, queue, running, failed = time.time(), list(cmds), [], []
    while queue or running:
        while queue and len(running) < jobs and not failed:
            label, cmd = queue.pop(0)
            fh = open(os.path.join(LOGS, f"{label}.log"), "w")
            running.append((label, subprocess.Popen(cmd, cwd=ROOT, env=_env(), stdout=fh, stderr=subprocess.STDOUT), fh))
        for item in list(running):
            label, p, fh = item
            if p.poll() is not None:
                fh.close()
                running.remove(item)
                if p.returncode != 0:
                    failed.append(label)
        if failed and not running:
            break
        time.sleep(0.5)
    if failed:
        sys.exit(f"   FAILED: {failed} (see {LOGS}{os.sep}<label>.log)")
    print(f"   done in {(time.time() - t0) / 60:.1f} min", flush=True)


def run1(cmd, name, dry=False):
    run_pool(1, [(name, cmd)], name, dry)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


INTER = os.path.join("results", "additional", "analyses", "intermediate")
INTER_ZIP = INTER + ".zip"


def unpack_intermediate(dry=False):
    """Unpack the stored outputs of the optimality analyses (intermediate.zip) unless they are present."""
    if dry or glob.glob(os.path.join(INTER, "w1", "*.joblib")) or not os.path.exists(INTER_ZIP):
        return
    import zipfile
    with zipfile.ZipFile(INTER_ZIP) as z:
        z.extractall(INTER)
    print(f"   unpacked {INTER_ZIP}", flush=True)


def pack_intermediate(dry=False):
    """Archive the outputs of the optimality analyses as intermediate.zip (sorted entries, fixed time stamps)."""
    if dry:
        return
    import zipfile
    names = sorted(os.path.relpath(os.path.join(d, f), INTER).replace(os.sep, "/")
                   for d, _, fs in os.walk(INTER) for f in fs if f != "A3_bayes_partial.csv")
    with zipfile.ZipFile(INTER_ZIP + ".tmp", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in names:
            zi = zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, open(os.path.join(INTER, n), "rb").read())
    os.replace(INTER_ZIP + ".tmp", INTER_ZIP)
    print(f"   wrote {INTER_ZIP} ({len(names)} files)", flush=True)


# ------------------------------------------------------------------------------------------------ check
def check(a):
    import importlib.metadata as md
    ok = True
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        print("   note: the experiments used Python 3.11")
    for line in open("requirements.txt", encoding="utf-8"):
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        pkg, ver = line.split("==")
        try:
            have = md.version(pkg)
        except md.PackageNotFoundError:
            have = None
        flag = "ok" if have == ver else ("MISSING" if have is None else "differs")
        if have != ver:
            ok = False
        print(f"   {pkg:22s} pinned {ver:10s} installed {have or '-':10s} {flag}")
    try:
        print(f"   {'imbalanced-databases':22s} pinned 0.1.1      installed {md.version('imbalanced-databases'):10s} "
              "(only needed to rebuild data/)")
    except md.PackageNotFoundError:
        print(f"   {'imbalanced-databases':22s} not installed (only needed to rebuild data/)")
    bad, n = [], 0
    for line in open("SHA256SUMS.txt", encoding="utf-8"):
        if not line.strip():
            continue
        digest, path = line.strip().split(None, 1)
        path = path.lstrip("*")
        n += 1
        if not os.path.exists(path) or sha256(path) != digest:
            bad.append(path)
    print(f"Checksums: {n - len(bad)} of {n} files match SHA256SUMS.txt")
    for p in bad[:20]:
        print("   mismatch or missing:", p)
    if not ok or bad:
        print("check finished with warnings (version differences may change numerical results in the last digits)")
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------------ test
def test(a):
    run1([PY, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], "test", a.dry_run)


# ------------------------------------------------------------------------------------------------ smoke
def smoke(a):
    import numpy as np
    import pandas as pd
    import joblib
    out = os.path.join("results", "smoke")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    cfg = dict(data_path="data/benchmark_datasets.joblib", folds_path="data/cv_folds.joblib", out_dir=out,
               samplers=SMOKE_SAMPLERS, classifiers=CLASSIFIERS, tag="smoke", chunk=100000,
               ms_path="src/matchsampling.py", datasets=SMOKE_DATASETS)
    cfg_p = os.path.join(out, "cfg_smoke.json")
    json.dump(cfg, open(cfg_p, "w"), indent=1)
    ns = max(1, min(a.jobs, 6))
    run_pool(ns, [(f"smoke_{i:02d}", [PY, "pipeline/bench_runner.py", cfg_p, str(i), str(ns)]) for i in range(ns)],
             f"smoke: {len(SMOKE_DATASETS)} datasets x 25 folds x {len(SMOKE_SAMPLERS)} samplers x 5 classifiers",
             a.dry_run)
    if a.dry_run:
        return 0
    new = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(out, "smoke_*_part*.parquet")))],
                    ignore_index=True)
    key = ["dataset", "repeat", "fold", "sampler", "classifier"]
    ref = pd.read_parquet("results/results_main_final.parquet",
                          filters=[("dataset", "in", SMOKE_DATASETS), ("sampler", "in", SMOKE_SAMPLERS)])
    m = new.merge(ref, on=key, suffixes=("", "_stored"), how="left", validate="one_to_one")
    missing = int(m["gmean_stored"].isna().sum())
    diffs = {c: float(np.nanmax(np.abs(m[c].astype(float) - m[c + "_stored"].astype(float)))) for c in METRICS}
    sizes_equal = bool(((m.n_min_res == m.n_min_res_stored) & (m.n_maj_res == m.n_maj_res_stored)).all())
    sel_new = [r for f in sorted(glob.glob(os.path.join(out, "smoke_*_sel*.joblib"))) for r in joblib.load(f)]
    sel_ref = {(r["dataset"], r["repeat"], r["fold"], r["sampler"]): r["kept_majority"]
               for r in joblib.load("results/selections_main_final.joblib")
               if r["dataset"] in SMOKE_DATASETS and r["sampler"] in SMOKE_SAMPLERS}
    sel_bad = [k for k in ((r["dataset"], r["repeat"], r["fold"], r["sampler"]) for r in sel_new)
               if k not in sel_ref]
    sel_bad += [(r["dataset"], r["repeat"], r["fold"], r["sampler"]) for r in sel_new
                if (r["dataset"], r["repeat"], r["fold"], r["sampler"]) in sel_ref
                and not np.array_equal(np.sort(r["kept_majority"]),
                                       np.sort(sel_ref[(r["dataset"], r["repeat"], r["fold"], r["sampler"])]))]
    worst = max(diffs.values())
    print(f"smoke: {len(new)} classifier results ({len(new) - missing} matched to stored rows), "
          f"{len(sel_new)} selections compared")
    print("   largest absolute difference per metric:", {k: f"{v:.1e}" for k, v in diffs.items()})
    print(f"   resampled class sizes equal: {sizes_equal}; selections differing: {len(sel_bad)}")
    passed = missing == 0 and worst <= 1e-12 and sizes_equal and not sel_bad
    print("smoke test", "PASSED: the stored per-fold results are reproduced" if passed else "FAILED")
    return 0 if passed else 1


# ------------------------------------------------------------------------------------------------ analysis
def _move_manifest(name, dry):
    src, dst = os.path.join("results", "analysis", "run_manifest.json"), os.path.join("results", f"run_manifest_{name}.json")
    if not dry and os.path.exists(src):
        os.replace(src, dst)


ANALYSIS_STEPS = ["stats", "mechanisms", "additional", "lightgbm", "operational", "timing", "figures",
                  "additional_analyses", "illustration", "lpm"]
# key outputs of every analysis step; the driver checks that each was (re)written by the run
EXPECTED = {
    "stats": ["results/analysis/stats_wilcoxon_holm.csv", "results/analysis/stats_bayes.csv",
              "results/analysis/stats_ranks_friedman.csv", "results/analysis/fig_ablation_ratio.pdf",
              "results/run_manifest_stats.json"],
    "mechanisms": ["results/analysis/diag_by_dataset.csv", "results/analysis/meta_gains_per_dataset.csv",
                   "results/analysis/selection_overlap.csv", "results/run_manifest_mechanisms.json"],
    "additional": [f"results/additional/x{i}_summary.csv" for i in range(1, 7)] + ["results/additional/x1_sanity.json"],
    "lightgbm": ["results/additional/lightgbm/lgbm_ranks.csv", "results/additional/lightgbm/tab_s_lightgbm.tex"],
    "operational": ["results/additional/operational/op_summary.csv", "results/additional/operational/tab_op_summary.tex"],
    "timing": ["results/additional/timing_isolated_summary.csv"],
    "figures": ["figs/figure_numbers.csv", "figs/fig5_cost.pdf", "figs_paper/fig1_hook.pdf",
                "figs_paper/fig3_mechanism_ab.pdf", "figs_paper/fig3_mechanism_cd.pdf", "figs_paper/fig5_cost.pdf"],
    "additional_analyses": ["results/additional/analyses/analyses_numbers.json",
                            "results/additional/analyses/A3_bayes_rope.csv",
                            "results/additional/analyses/A7_wasserstein_folds.csv",
                            "results/additional/analyses/A8_coverage_rounds.csv"],
    "illustration": ["figs/figS_selection_illustration.pdf"],
    "lpm": ["results/additional/lpm_validation.csv"],
}


def check_outputs(steps, t0):
    """Every expected output of the steps that ran must exist and be newer than the start of the run."""
    stale = [f for s in steps for f in EXPECTED[s] if not os.path.exists(f) or os.path.getmtime(f) < t0 - 1]
    if stale:
        sys.exit("analysis FAILED: missing or not rewritten by this run: " + ", ".join(stale))
    print(f"all {sum(len(EXPECTED[s]) for s in steps)} key outputs of the steps {steps} were written by this run")


def analysis(a):
    J, dry = a.jobs, a.dry_run
    steps = a.only or ANALYSIS_STEPS
    unknown = sorted(set(steps) - set(ANALYSIS_STEPS))
    if unknown:
        sys.exit(f"unknown analysis step(s) {unknown}; steps: {ANALYSIS_STEPS}")
    for f in ["results/results_main_final.parquet", "results/selections_main_final.joblib",
              "results/results_ablation.parquet"]:
        if not os.path.exists(f):
            sys.exit(f"{f} is missing: run the experiments first")
    t0 = time.time()
    if "additional_analyses" in steps:
        unpack_intermediate(dry)
    # wave 1: independent steps
    w1 = []
    if "stats" in steps:
        w1.append(("analysis_stats", [PY, "pipeline/stats_pipeline.py", "--main", "results/results_main_final.parquet",
                                      "--ablation", "results/results_ablation.parquet",
                                      "--registry", "data/dataset_registry.csv",
                                      "--complexity", "data/dataset_complexity.csv", "--out", "results/analysis"]))
    if "additional" in steps:
        w1.append(("analysis_additional", [PY, "pipeline/additional_analysis.py", "configs/cfg_additional.json"]))
    if "lightgbm" in steps:
        w1.append(("analysis_lightgbm", [PY, "pipeline/lightgbm_analysis.py"]))
    if "operational" in steps:
        w1.append(("analysis_operational", [PY, "pipeline/operational_analysis.py"]))
    if "timing" in steps:
        w1.append(("analysis_timing", [PY, "pipeline/summarize_timing_isolated.py"]))
    if "additional_analyses" in steps:
        w1.append(("analysis_extra_bayes", [PY, "pipeline/additional_analyses/extra_bayes.py"]))
    if "illustration" in steps:
        w1.append(("analysis_illustration", [PY, "pipeline/selection_illustration.py", "--out", "figs"]))
    if "lpm" in steps:
        w1.append(("analysis_lpm", [PY, "pipeline/lpm_validation.py"]))
    if w1:
        run_pool(J, w1, "analysis, independent steps", dry)
        if "stats" in steps:
            _move_manifest("stats", dry)
    # wave 2: selection diagnostics (writes its own run_manifest.json into results/analysis)
    if "mechanisms" in steps:
        run1([PY, "pipeline/mechanisms_pipeline.py", "--results", "results/results_main_final.parquet",
              "--selections", "results/selections_main_final.joblib", "--data", "data/benchmark_datasets.joblib",
              "--folds", "data/cv_folds.joblib", "--registry", "data/dataset_registry.csv",
              "--complexity", "data/dataset_complexity.csv", "--out", "results/analysis",
              "--ms-path", "src/matchsampling.py", "--workers", str(max(1, J))], "analysis_mechanisms", dry)
        _move_manifest("mechanisms", dry)
    # wave 3: steps that read the outputs of waves 1 and 2
    w3 = []
    if "figures" in steps:
        w3 += [("analysis_figures", [PY, "pipeline/figures_pipeline.py", "--inputs", "configs/figures_inputs.json",
                                     "--out", "figs"]),
               ("analysis_figures_paper", [PY, "pipeline/figures_paper.py", "configs/figures_inputs.json", "figs_paper"])]
    if "additional_analyses" in steps:
        if not dry and not glob.glob(os.path.join(INTER, "w1", "*.joblib")):
            sys.exit(f"{INTER} is missing: run 'python reproduce.py experiments --only heavy --overwrite' first")
        w3.append(("analysis_extra_analyses", [PY, "pipeline/additional_analyses/extra_analyses.py"]))
    if w3:
        run_pool(J, w3, "analysis, figures and additional analyses", dry)
    if "figures" in steps:
        run_pool(J, [("analysis_figure_split", [PY, "pipeline/split_mechanism_figure.py"]),
                     ("analysis_figure_cost", [PY, "pipeline/fig5_isolated.py", "configs/figures_inputs.json", "figs"])],
                 "analysis, figure variants", dry)
    if not dry:
        check_outputs(steps, t0)
    print(f"analysis finished in {(time.time() - t0) / 60:.1f} min")
    return 0


# ------------------------------------------------------------------------------------------------ experiments
EXPERIMENT_STEPS = ["data", "main", "ksweep", "additional", "heavy", "telemetry", "lightgbm", "operational", "timing"]


def experiments(a):
    J, dry = a.jobs, a.dry_run
    steps = a.only or EXPERIMENT_STEPS
    unknown = sorted(set(steps) - set(EXPERIMENT_STEPS))
    if unknown:
        sys.exit(f"unknown experiment step(s) {unknown}; steps: {EXPERIMENT_STEPS}")
    if not a.overwrite and not dry:
        sys.exit("The experiments replace the stored per-fold results in results/. Re-run with --overwrite "
                 "(ideally in a copy of the repository), or use --dry-run to list the commands.")

    def clear(*patterns):
        for pat in patterns:
            for p in glob.glob(pat):
                if not dry:
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

    t0 = time.time()
    if "data" in steps:
        if a.rebuild_data:
            run1([PY, "pipeline/curate_keel_benchmark.py", "--out", "data"], "exp_data_curate", dry)
        run1([PY, "pipeline/make_dedup_inputs.py"], "exp_data_dedup", dry)
    if "main" in steps:
        clear("results/main", "results/ablation")
        cfgs = ["cfg_main_baselines", "cfg_main_proposed_bsc", "cfg_main_musco", "cfg_ablation_baselines",
                "cfg_ablation_bsc"]
        run_pool(J, [(f"exp_{c}_{i:02d}", [PY, "pipeline/bench_runner.py", f"configs/{c}.json", str(i), str(J)])
                     for c in cfgs for i in range(J)], "main experiment and ablations (about 31 CPU-hours)", dry)
        run1([PY, "pipeline/merge_runs.py"], "exp_merge", dry)
    if "ksweep" in steps:
        run1([PY, "pipeline/mus_co_k_sweep.py"], "exp_ksweep", dry)
    if "additional" in steps:
        clear("results/additional/runs")
        run1([PY, "pipeline/make_sel_small.py", "results/selections_main_final.joblib",
              "results/additional/sel_small.joblib"], "exp_sel_small", dry)
        run_pool(J, [(f"exp_additional_{i:02d}", [PY, "pipeline/additional_runner.py", "configs/cfg_additional.json",
                                                  str(i)]) for i in range(J)], "additional experiments X1-X6", dry)
    if "heavy" in steps:
        clear("results/additional/analyses/intermediate")
        run1([PY, "pipeline/additional_analyses/extra_heavy.py", "plan"], "exp_heavy_plan", dry)
        n_w1, n_rounds = max(1, J * 3 // 7), max(1, J * 5 // 14)
        n_complete = max(1, J - n_w1 - n_rounds)
        cmds = [(f"exp_heavy_{t}_{i:02d}", [PY, "pipeline/additional_analyses/extra_heavy.py", "run", t, str(i), str(n)])
                for t, n in [("w1", n_w1), ("rounds", n_rounds), ("complete", n_complete)] for i in range(n)]
        run_pool(len(cmds), cmds, "optimality analyses: Wasserstein distances, matching rounds, complete graph", dry)
        pack_intermediate(dry)
    if "telemetry" in steps:
        run1([PY, "pipeline/solver_telemetry.py", "--jobs", str(J)], "exp_telemetry", dry)
    if "lightgbm" in steps:
        clear("results/additional/lightgbm/shard_*.parquet")
        run_pool(J, [(f"exp_lightgbm_{i:02d}", [PY, "pipeline/lightgbm_check.py", "run", "--shard", str(i),
                                                "--nshards", str(J)]) for i in range(J)], "LightGBM refits", dry)
        run1([PY, "pipeline/lightgbm_check.py", "collect"], "exp_lightgbm_collect", dry)
    if "operational" in steps:
        clear("results/additional/operational/shard_*.parquet", "results/additional/operational/scores_*.joblib")
        run1([PY, "pipeline/operational_check.py", "prepare"], "exp_operational_prepare", dry)
        run_pool(J, [(f"exp_operational_{i:02d}", [PY, "pipeline/operational_check.py", "run", "--shard", str(i),
                                                   "--nshards", str(J)]) for i in range(J)],
                 "credit-scoring and churn datasets", dry)
        run1([PY, "pipeline/operational_check.py", "collect"], "exp_operational_collect", dry)
    if "timing" in steps:
        clear("results/additional/timing_isolated_benchmark.csv", "results/additional/timing_isolated_scaling.csv")
        run1([PY, "pipeline/timing_isolated.py", "AB"], "exp_timing_isolated", dry)   # alone: isolated timings
    print(f"experiments finished in {(time.time() - t0) / 3600:.1f} h")
    return 0


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "test", "smoke", "analysis", "experiments", "all"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true")
    a = ap.parse_args()
    if a.command == "all":
        a.only = None
        rc = experiments(a) or analysis(a)
        test(a)
        return rc
    return {"check": check, "test": test, "smoke": smoke, "analysis": analysis, "experiments": experiments}[a.command](a) or 0


if __name__ == "__main__":
    sys.exit(main())
