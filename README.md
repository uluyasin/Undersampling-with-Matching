# Matching-theory undersampling for imbalanced classification: code, data and results

Supplementary material for the manuscript "Boundary or coverage, stable or optimal? Matching-based undersampling for imbalanced classification".

## Contents

| Folder | File | Purpose |
|---|---|---|
| `src/` | `matchsampling.py` | The four matching undersamplers as one imbalanced-learn compatible estimator, `MatchingUnderSampler(arm, concept, ...)`, with the aliases `MUS_BS`, `MUS_BO`, `MUS_CS` and `MUS_CO`. |
| `tests/` | `test_matchsampling.py`, `pytest_log.txt`, `pytest_log_release.txt` | Test suite (stability, uniqueness, rural-hospitals invariance, ball characterisation, Wasserstein optimality against brute force, agreement with reference solvers, exact output sizes) and the logs of the passing runs (289 tests) with the module used for the experiments and with the released module. |
| `pipeline/` | `curate_keel_benchmark.py` | Builds the 55-dataset KEEL benchmark, the dataset registry, the complexity measures and the 5x5 cross-validation folds. |
| | `bench_runner.py` | Leakage-safe experiment runner (imputation and scaling fitted on the training fold; one resampling per dataset, fold and sampler). |
| | `stats_pipeline.py` | Friedman/Iman-Davenport, Nemenyi, Wilcoxon-Holm, Bayesian signed-rank, 2x2 factorial, robustness and ablation analyses. |
| | `mechanisms_pipeline.py` | Selection diagnostics (boundary proximity, coverage error, energy distances, unsafe-instance enrichment, overlaps), dataset-level gain analysis and run-time benchmark. |
| | `figures_pipeline.py` | Main and supplementary figures of the manuscript; every plotted number is recomputed and checked against the analysis tables, and listed in `figure_numbers.csv`. |
| `configs/` | `cfg_*.json`, `figures_inputs.json` | Run configurations for `bench_runner.py`; input map for `figures_pipeline.py`. |
| `data/` | `benchmark_datasets.joblib`, `cv_folds.joblib`, `dataset_registry.csv`, `dataset_complexity.csv` | Curated datasets, folds, registry and complexity measures. |
| `results/` | `results_main_final.parquet` | Per-fold results of the main experiment: 55 datasets x 25 folds x 18 configurations x 5 classifiers (class weighting is undefined for k-NN), 122,375 rows, no errors. |
| | `results_ablation.parquet` | Per-fold results of the ablations (14 variants; CART, k-NN, SVM), 57,750 rows. |
| | `selections_main_final.joblib` | Retained majority indices of the 15 undersamplers for every training fold (20,625 records). |
| | `mus_co_k_sweep.csv`, `runtime_scaling.csv` | Candidate-graph size study of MUS-CO and synthetic run-time scaling. |
| | `run_manifest_stats.json`, `run_manifest_mechanisms.json` | Inputs, versions and checksums recorded by the analysis pipelines. |
| `results/analysis/` | `stats_*.csv`, `diag_*.csv`, `meta_*.csv`, `runtime_*.csv`, `selection_overlap.csv`, `figure_numbers.csv` | The analysis tables behind every number in the manuscript (outputs of the statistics, mechanisms and figures pipelines). |
| `docs/` | `data_curation_notes.md`, `theory_notes.md`, `references.bib`, `environment.txt` | Curation decisions, proofs and numerical checks of the theoretical results (citation keys resolve in `references.bib`), package versions. |
| `pipeline/` | `extra_samplers.py` | Samplers added in revision: local pivotal method (LPM2), k-means-stratified random undersampling, row-permutation wrapper, and the two intervention variants of MUS-BS (safecap, nounsafe). |
| | `referee_runner.py`, `referee_analysis.py`, `make_sel_small.py`, `lpm_validation.py` | Runner and analysis of the additional experiments (threshold adjustment and tuning, row order, intervention, spatially balanced baselines, ensembles, duplicates); synthetic validation of LPM2. |
| | `revision_analyses/` (`rev_*.py`, `paths.json`) | Additional analyses: family-clustered bootstrap, pooled confusion matrices, ROPE sensitivity and Bayesian tests against ClusterCentroids, primary family of 40 tests, mechanism correlations without near-duplicates, per-dataset corrected standard errors, exact Wasserstein distortions and coverage bounds, greedy versus optimal matching costs, candidate-graph gap. |
| | `timing_isolated.py`, `fig5_isolated.py` | Isolated re-timing (single process, one thread) on one fold per dataset and synthetic scaling up to 100,000 majority instances; Figure 5 of the revised manuscript from the isolated timings. |
| `data/` | `dedup_datasets.joblib`, `dedup_folds.joblib` | Datasets without exact duplicate rows and their regenerated folds (duplicates experiment). |
| `results/revision/` | `x1_*` ... `x6_*`, `lpm_validation.csv`, `sel_small.joblib`, `timing_isolated_*.csv` | Per-fold results and summaries of the additional experiments and of the isolated timing. |
| `results/revision/analyses/` | `A1_*.csv` ... `A9_*.csv`, `analyses_numbers.json` | Outputs of the additional analyses (every number of `docs/revision_analyses_report.md`). |
| `docs/` | `study_plan.json`, `study_plan.md` | The study plan, created before the benchmark was run (timestamp and SHA-256 in `study_plan.md`). |
| | `revision_experiments_report.md`, `revision_analyses_report.md` | Reports of the additional experiments and analyses. |
| | `SHA256SUMS.txt` (package root) | Checksums of all files in this package. |

## Environment

Python 3.11 with numpy 2.4, scipy 1.17, pandas 3.1, scikit-learn 1.9, imbalanced-learn 0.14.2, networkx 3.6, statsmodels 0.15, baycomp 1.0.2, scikit-posthocs 0.18, problexity 0.5.11, matching 1.4.3, matplotlib and imbalanced-databases 0.1.1 (installed with `--no-deps`); exact versions are listed in `docs/environment.txt`.

## Using the undersamplers

```python
import sys; sys.path.insert(0, "src")
from matchsampling import MatchingUnderSampler, MUS_CS

sampler = MatchingUnderSampler(arm="coverage", concept="stable", random_state=0)  # same as MUS_CS(random_state=0)
X_res, y_res = sampler.fit_resample(X_train, y_train)

# inside an imbalanced-learn pipeline
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
model = make_pipeline(MUS_CS(random_state=0), RandomForestClassifier(random_state=0))
```

Features should be scaled before resampling; the experiments use min-max scaling fitted on the training fold. The boundary arm (`arm="boundary"`) matches minority to majority instances and keeps the matched majority instances; the coverage arm (`arm="coverage"`) pairs majority instances and keeps one member of each pair, round after round, until the target size is reached. `concept="stable"` uses deferred acceptance or stable roommates (under distance preferences both reduce to greedy nearest-available matching); `concept="optimal"` uses a minimum-cost assignment (boundary arm) or a minimum-weight perfect matching that is exact on a candidate graph of `n_candidates=10` nearest neighbours plus the stable matching (coverage arm). Other options: `sampling_strategy` (imbalanced-learn semantics), `keep_rule` (`"random"` or `"boundary"`, coverage arm) and `preferences` (`"symmetric"` or `"asymmetric"` Mahalanobis preferences, boundary-stable method).

## Reproducing the study

Run all commands from the root of this folder.

1. Data: `python pipeline/curate_keel_benchmark.py --out data`
2. Experiments: `python pipeline/bench_runner.py configs/<cfg>.json <shard> <n_shards>` for every shard `0 ... n_shards-1` of each configuration. Shards are independent processes; finished units are skipped on restart. Main experiment: `cfg_main_baselines.json`, `cfg_main_proposed_bsc.json`, `cfg_main_musco.json` (output in `results/main`); ablations: `cfg_ablation_baselines.json`, `cfg_ablation_bsc.json` (output in `results/ablation`). Merge the shards with `bench_runner.collect(out_dir, tag)` and `bench_runner.collect_selections(out_dir, tag)` (tags `main` and `abl`).
3. Statistics: `python pipeline/stats_pipeline.py --main results/results_main_final.parquet --ablation results/results_ablation.parquet --registry data/dataset_registry.csv --complexity data/dataset_complexity.csv --out stats_out`
4. Selection diagnostics: `python pipeline/mechanisms_pipeline.py --results results/results_main_final.parquet --selections results/selections_main_final.joblib --data data/benchmark_datasets.joblib --folds data/cv_folds.joblib --registry data/dataset_registry.csv --complexity data/dataset_complexity.csv --out mech_out --ms-path src/matchsampling.py`
5. Figures: `python pipeline/figures_pipeline.py --inputs configs/figures_inputs.json --out figs` (reads the analysis tables in `results/analysis/`; stops if a recomputed number differs from them).
6. Tests: `python -m pytest tests -q` with `src` on the Python path.
7. Additional experiments: `python pipeline/make_sel_small.py results/selections_main_final.joblib results/revision/sel_small.joblib`, then `python pipeline/referee_runner.py configs/cfg_referee.json <shard_id>` for as many shard processes as desired (tasks are claimed through files, finished tasks are skipped), then `python pipeline/referee_analysis.py configs/cfg_referee.json`. The threshold-adjustment and tuning experiment uses the first three repetitions (15 folds per dataset); MUS-CO is excluded from all additional experiments.
8. Additional analyses: run from the package root with `pipeline/revision_analyses/paths.json` (paths relative to the root): `python pipeline/revision_analyses/rev_heavy.py plan`, `python pipeline/revision_analyses/rev_heavy.py run <task> <shard> <n_shards>` for the tasks `w1`, `rounds` and `complete`, `python pipeline/revision_analyses/rev_bayes.py`, `python pipeline/revision_analyses/rev_analyses.py` and `python pipeline/revision_analyses/rev_report.py`.
9. Isolated timing: `python pipeline/timing_isolated.py AB` (about 1.5 hours on the machine described below); Figure 5 from these timings: `python pipeline/fig5_isolated.py configs/figures_inputs.json figs` (requires `results/revision/timing_isolated_summary.csv`).

## Provenance notes

- The MUS-BS, MUS-BO and MUS-CS results (main experiment and ablations) were produced with an earlier revision of `matchsampling.py` whose code for these three samplers is identical to the released version (verified by diff); the MUS-CO results were produced with the released version. MUS-CO results of the earlier revision, which used a different exact solver, were discarded. The released file differs from the file used for the runs only in one corrected docstring (the description of `n_candidates`); the executable code is identical.
- The MUS-CO ablations were not run because of their cost; the effect of the candidate-graph size was studied instead (`results/mus_co_k_sweep.csv`).
- Run times in `results/analysis/runtime_*.csv` were measured while several benchmark processes ran in parallel; `results/revision/timing_isolated_*.csv` repeats the measurement in isolation (single process, one thread) on an Intel Core i9-13900HX (32 logical processors, 32 GB, Windows).
- ClusterCentroids with hard voting is not bit-reproducible on some tie-heavy discrete datasets (car_good, car_vgood, kr_vs_k_three_vs_eleven, kr_vs_k_zero_one_vs_draw): a rerun reproduced the stored per-fold results in all but 14 of the 825 rerun ClusterCentroids units (first three repetitions).
- The seeded keep coin of the coverage arm is attached to the pair members in row order, so permuting the training rows acts like a change of seed for MUS-CS; the boundary-arm selections depend on the row order only through ties.
- MUS-CO is optimal on its candidate graph (10 nearest neighbours plus the stable matching), not on the complete graph; the gap was a median 0.03% (at most 1.6%) on the folds that could be checked.
- The exact Wasserstein distances of the additional analyses were computed with a HiGHS transportation LP (POT was not available); 17 of them were cross-checked with network simplex.
- Two KEEL loaders of imbalanced-databases 0.1.1 need repairs, which `curate_keel_benchmark.py` applies: `ecoli_0_vs_1` keeps the original class column as a feature and labels the majority class as positive, and `abalone19` fails to parse; see `docs/data_curation_notes.md`.

## Data

The datasets come from the KEEL imbalanced data repository (Alcala-Fdez et al., 2011), obtained through the imbalanced-databases package; please cite the original sources when using them.
