# Referee-requested analyses A1-A9: matching-theory undersampling

All numbers below are produced by `rev_analyses.py` (light analyses and collection), `rev_heavy.py` (exact Wasserstein distances, coverage rounds, complete-graph matchings) and `rev_bayes.py` (Bayesian tests), and are read from `analyses_numbers.json`. Conventions follow the original pipelines: per-dataset means over the 25 folds (5x5 CV) rounded to 1e-12; Wilcoxon signed-rank two-sided with zero_method='zsplit'; W/T/L tie |diff| < 0.001; Holm adjustment. Differences are MUS minus comparator.

Inputs (artifact versions): results_main_final.parquet `f618787a`; selections_main_final.joblib `accd5e68`; benchmark_datasets.joblib `88da164c`; cv_folds.joblib `3cccdd5f`; matchsampling.py `b6786b16`; bench_runner.py `f7e251c3`; stats_per_dataset_means.csv `6e4ee05d`; stats_wilcoxon_holm.csv `403fe887`; stats_bayes.csv `709653dd`; stats_ablation.csv `78d86e19`; dataset_registry.csv `f0e2065b`; dataset_complexity.csv `3badeaff`; diag_by_dataset.csv `8101a7f7`; diag_summary.csv `3ab14c76`; diag_performance_link.csv `c3d44e4a`; meta_gains_per_dataset.csv `4be00e23`; meta_gain_correlations.csv `0f19fc68`; meta_gain_trees.txt `c4748c94`; mechanisms_pipeline.py `233f10a3`; mus_co_k_sweep.csv `2ecc9d39`.

Data check: the per-dataset means recomputed from the per-fold results equal `stats_per_dataset_means.csv` (max abs difference 0.0e+00).

**Deviations (declared):**

- A7 exact W1 used scipy's HiGHS transportation LP instead of POT ot.emd2: creating the 'ot' environment required an approval that expired unanswered (6 h) and the sandbox was offline. It is the same LP. Problems up to 50,000 arcs were solved densely; larger ones by hot-started column generation with pricing of all arcs, all 749 certified. Cross-check: networkx network simplex on 17 units agrees to a max relative difference of 6.4e-16. The independent solver of the boundary-optimal check is therefore HiGHS, not POT.
- A7 MUS-CO bound covers 249 of 275 first-repeat folds (51 datasets). The 120-s rule excluded 26 folds from 7 datasets; it was applied to the stored benchmark t_resample, not to a re-timed run (all 249 included folds re-ran in at most 77 s). abalone19, abalone_20_vs_8_9_10, page_blocks0 and shuttle_2_vs_5 have no MUS-CO bound; segment0 (3 folds), shuttle_c0_vs_c4 (2) and kr_vs_k_three_vs_eleven (1) are partial. W1 itself and the MUS-CS bound cover all 275 folds.
- A7 bound operationalisation: diam(S) = exact diameter of the current round set S_t; cost(M_t) = total length of the r pairs used in round t. CC's retained set is treated as a multiset (hard-voting duplicates weighted by multiplicity), as in mechanisms_pipeline.py.
- A1 operational choices: the family statistic is the pooled mean over all datasets of the drawn families; the dataset-level bootstrap continues the same numpy default_rng(20261120) stream after the family draws; intervals are percentile intervals.
- A3 'fixed seed' = np.random.seed(20261115) before every test (the stats_pipeline seed), which reproduces stats_bayes.csv exactly at ROPE 0.01.
- A8 'optimal' = optimal on the module's k=10 candidate graph (the complete-graph comparison is reported separately for the 39 folds with at most 1200 majority instances). The per-round greedy/optimal ratio compares full perfect matchings on each round's set, also in partial rounds; the ratio of the r pairs actually used is reported additionally.
- A5: iris0 has undefined G-mean correlations (all six methods at G-mean 1.0), so the two G-mean correlations use 54 datasets.
- A9(vi) skipped as instructed. Complete-graph timings (A8) were measured on a machine shared with other heavy jobs.

## A1 Family dependence (family-clustered bootstrap)

Method: for each MUS method, comparator (RUS, CC), classifier and metric (G-mean, ROC-AUC) the mean paired difference over the 55 datasets; 95% percentile intervals from B = 5000 resamples (numpy default_rng seed 20261120) of (a) the 24 base-data families with replacement (statistic = pooled mean over all datasets of the drawn families) and (b) the 55 datasets with replacement. Output: `A1_family_bootstrap.csv`, `A1_family_bootstrap.tex`.

| comparator | metric | dataset CI excludes 0 | family CI excludes 0 | conclusion changes | median SE ratio (family/dataset) |
|---|---|---|---|---|---|
| CC | auc | 11 | 10 | 5 | 1.23 |
| CC | gmean | 11 | 12 | 1 | 1.30 |
| RUS | auc | 14 | 12 | 2 | 1.19 |
| RUS | gmean | 11 | 12 | 1 | 1.21 |

- Family-bootstrap SE / dataset-bootstrap SE: median 1.22 (range 0.64-1.51) over the 80 comparisons.
- The two schemes disagree about whether the 95% interval excludes 0 in 9 of 80 comparisons:
  - G-mean, LR, MUS-CO vs RUS: mean +0.0049, dataset CI [-0.0002, +0.0104], family CI [+0.0007, +0.0095] (SE ratio 0.82).
  - G-mean, LR, MUS-CO vs CC: mean +0.0043, dataset CI [-0.0016, +0.0116], family CI [+0.0003, +0.0086] (SE ratio 0.64).
  - ROC-AUC, CART, MUS-CO vs CC: mean +0.0053, dataset CI [-0.0002, +0.0112], family CI [+0.0001, +0.0111] (SE ratio 0.95).
  - ROC-AUC, LR, MUS-BS vs RUS: mean -0.0176, dataset CI [-0.0356, -0.0007], family CI [-0.0390, +0.0038] (SE ratio 1.22).
  - ROC-AUC, LR, MUS-BS vs CC: mean -0.0179, dataset CI [-0.0363, -0.0007], family CI [-0.0412, +0.0037] (SE ratio 1.25).
  - ROC-AUC, LR, MUS-BO vs RUS: mean -0.0169, dataset CI [-0.0348, -0.0003], family CI [-0.0381, +0.0044] (SE ratio 1.22).
  - ROC-AUC, LR, MUS-BO vs CC: mean -0.0172, dataset CI [-0.0354, -0.0002], family CI [-0.0401, +0.0041] (SE ratio 1.25).
  - ROC-AUC, LR, MUS-CS vs CC: mean +0.0022, dataset CI [-0.0004, +0.0053], family CI [+0.0002, +0.0051] (SE ratio 0.86).
  - ROC-AUC, RF, MUS-CO vs CC: mean +0.0052, dataset CI [+0.0002, +0.0117], family CI [-0.0005, +0.0142] (SE ratio 1.30).
- Boundary arm, G-mean: all 20 family intervals lie below 0 (upper limits from -0.0623 to -0.0114; mean differences -0.0930 to -0.0418).

**Interpretation.** Clustering by base-data family widens the bootstrap standard error in 64 of 80 comparisons (median factor 1.22), so for most comparisons datasets of the same family are positively dependent and dataset-level intervals overstate precision; where the ratio falls below 1 (down to 0.64) within-family differences partly cancel. The boundary arm's G-mean loss against RUS and CC stays bounded away from zero under the family bootstrap for every classifier. All coverage-arm mean differences are within 0.0075 of zero (family-interval limits within 0.0321). The two schemes disagree only where an interval touches zero: the boundary arm's ROC-AUC loss for LR (4 comparisons, mean -0.018 to -0.017) moves from excluding to including 0; 4 small coverage-arm differences (+0.0022 to +0.0053) move from including to excluding 0 and 1 (auc RF MUS-CO vs CC) the other way. Under the family bootstrap the coverage arm has 10 of 40 intervals excluding 0, all positive with mean differences between +0.0022 and +0.0064; these are statistically detectable but practically negligible effects, and the boundary-arm conclusion is unchanged.

## A2 Pooled confusion matrices

Method: per fold, TP = sens x P_test and TN = spec x N_test with the test-fold class counts taken from the stored folds (41250 fold rows of the 6 methods; max deviation from an integer 7.1e-15 for TP and 5.7e-14 for TN; the reconstructed precision and G-mean reproduce the stored values with max abs error 0.0e+00 and 0.0e+00). Confusion matrices are summed over the 5 folds of each repeat; G-mean, F1 and MCC (0 when undefined) are computed per repeat and averaged over the 5 repeats. Each MUS method is compared with RUS and CC (Wilcoxon zsplit), Holm over the 8 comparisons per classifier x metric, and the same 8-comparison family is run on the fold-averaged metrics. Output: `A2_pooled_confusion.csv`, `A2_pooled_confusion.tex`.

| metric | mus | comparator | pooled (worse/better of 5) | fold-avg (worse/better of 5) |
|---|---|---|---|---|
| f1 | MUS-BO | CC | 1/0 | 1/0 |
| f1 | MUS-BO | RUS | 0/0 | 0/0 |
| f1 | MUS-BS | CC | 1/0 | 1/0 |
| f1 | MUS-BS | RUS | 0/0 | 0/0 |
| f1 | MUS-CO | CC | 0/0 | 0/0 |
| f1 | MUS-CO | RUS | 0/4 | 0/4 |
| f1 | MUS-CS | CC | 0/0 | 0/0 |
| f1 | MUS-CS | RUS | 0/4 | 0/4 |
| gmean | MUS-BO | CC | 5/0 | 5/0 |
| gmean | MUS-BO | RUS | 5/0 | 5/0 |
| gmean | MUS-BS | CC | 5/0 | 5/0 |
| gmean | MUS-BS | RUS | 5/0 | 5/0 |
| gmean | MUS-CO | CC | 0/0 | 0/0 |
| gmean | MUS-CO | RUS | 0/0 | 0/0 |
| gmean | MUS-CS | CC | 0/0 | 0/0 |
| gmean | MUS-CS | RUS | 0/0 | 0/0 |
| mcc | MUS-BO | CC | 1/0 | 1/0 |
| mcc | MUS-BO | RUS | 1/0 | 1/0 |
| mcc | MUS-BS | CC | 1/0 | 1/0 |
| mcc | MUS-BS | RUS | 1/0 | 1/0 |
| mcc | MUS-CO | CC | 0/0 | 0/0 |
| mcc | MUS-CO | RUS | 0/4 | 0/4 |
| mcc | MUS-CS | CC | 0/0 | 0/0 |
| mcc | MUS-CS | RUS | 0/4 | 0/4 |

- Verdicts differing between pooled and fold-averaged metrics: 0 of 120.
- Relative to the original 48-comparison Holm family (fold-averaged), the smaller 8-comparison family adds these significant results: F1 kNN MUS-BO vs CC (n.s. -> MUS worse); MCC kNN MUS-BO vs RUS (n.s. -> MUS worse); MCC kNN MUS-BS vs RUS (n.s. -> MUS worse).

**Interpretation.** Pooling the confusion matrices does not change any conclusion: the boundary arm is significantly worse than RUS and CC in G-mean for all five classifiers under both aggregations. The coverage arm is never significantly different from RUS or CC in G-mean. It is significantly better than RUS (not CC) in F1 and MCC for four of five classifiers, consistent with its documented specificity gain (fewer false positives raise precision, F1 and MCC). Fold-averaging small test folds therefore does not drive the results.

## A3 ROPE sensitivity and Bayesian comparison with ClusterCentroids

Method: baycomp Bayesian signed-rank test on the per-dataset means (prior 0.5, 50,000 posterior samples, np.random.seed(20261115) before each test, as in stats_pipeline.py) of each MUS method vs RUS and vs CC, for all five classifiers, G-mean and ROC-AUC, and ROPE half-widths 0.0025, 0.005, 0.01 and 0.02 (320 tests). At ROPE 0.01 vs RUS the 40 posterior probabilities reproduce `stats_bayes.csv` exactly (max abs difference 0.0e+00). Decision threshold 0.95. Output: `A3_bayes_rope.csv`, `A3_bayes_rope.tex`.

| metric | comparator | rope | coverage: P(rope)>=0.95 (of 10) | coverage P(rope) min | coverage P(rope) median | coverage P(rope) max | boundary: P(worse)>=0.95 (of 10) | boundary P(worse) min |
|---|---|---|---|---|---|---|---|---|
| auc | CC | 0.0025 | 0 | 0.000 | 0.774 | 0.928 | 10 | 0.973 |
| auc | CC | 0.005 | 7 | 0.092 | 0.996 | 0.999 | 10 | 0.973 |
| auc | CC | 0.01 | 9 | 0.936 | 1.000 | 1.000 | 6 | 0.783 |
| auc | CC | 0.02 | 10 | 1.000 | 1.000 | 1.000 | 4 | 0.209 |
| auc | RUS | 0.0025 | 0 | 0.000 | 0.422 | 0.719 | 10 | 0.970 |
| auc | RUS | 0.005 | 6 | 0.316 | 0.967 | 0.995 | 8 | 0.929 |
| auc | RUS | 0.01 | 10 | 0.985 | 1.000 | 1.000 | 6 | 0.784 |
| auc | RUS | 0.02 | 10 | 1.000 | 1.000 | 1.000 | 3 | 0.114 |
| gmean | CC | 0.0025 | 0 | 0.000 | 0.015 | 0.204 | 10 | 1.000 |
| gmean | CC | 0.005 | 0 | 0.020 | 0.485 | 0.887 | 10 | 1.000 |
| gmean | CC | 0.01 | 6 | 0.841 | 0.998 | 1.000 | 10 | 0.999 |
| gmean | CC | 0.02 | 10 | 0.998 | 1.000 | 1.000 | 10 | 0.986 |
| gmean | RUS | 0.0025 | 0 | 0.000 | 0.029 | 0.385 | 10 | 1.000 |
| gmean | RUS | 0.005 | 2 | 0.193 | 0.754 | 0.997 | 10 | 1.000 |
| gmean | RUS | 0.01 | 10 | 0.977 | 0.999 | 1.000 | 10 | 1.000 |
| gmean | RUS | 0.02 | 10 | 1.000 | 1.000 | 1.000 | 10 | 0.981 |

Cells with P(MUS better) >= 0.95 (all at ROPE 0.0025, all kNN):
- G-mean, MUS-CS vs RUS, ROPE 0.0025, kNN: P(better) 0.958, P(rope) 0.000, P(worse) 0.042; mean difference -0.0056.
- G-mean, MUS-CS vs CC, ROPE 0.0025, kNN: P(better) 0.988, P(rope) 0.002, P(worse) 0.010; mean difference -0.0075.
- G-mean, MUS-CO vs CC, ROPE 0.0025, kNN: P(better) 0.956, P(rope) 0.001, P(worse) 0.043; mean difference -0.0068.
- ROC-AUC, MUS-CS vs RUS, ROPE 0.0025, kNN: P(better) 0.996, P(rope) 0.001, P(worse) 0.003; mean difference +0.0027.
- ROC-AUC, MUS-CO vs RUS, ROPE 0.0025, kNN: P(better) 0.989, P(rope) 0.009, P(worse) 0.002; mean difference +0.0042.

Boundary-arm ROC-AUC cells that are not decisive 'worse': MUS-BS vs RUS CART ROPE 0.02 (P(worse) 0.946, P(rope) 0.054); MUS-BS vs RUS SVM ROPE 0.005 (P(worse) 0.929, P(rope) 0.071); MUS-BS vs RUS SVM ROPE 0.01 (P(worse) 0.791, P(rope) 0.209); MUS-BS vs RUS SVM ROPE 0.02 (P(worse) 0.351, P(rope) 0.649); MUS-BS vs CC SVM ROPE 0.01 (P(worse) 0.783, P(rope) 0.217); MUS-BS vs CC SVM ROPE 0.02 (P(worse) 0.356, P(rope) 0.644); MUS-BO vs RUS SVM ROPE 0.005 (P(worse) 0.948, P(rope) 0.052); MUS-BO vs RUS SVM ROPE 0.01 (P(worse) 0.784, P(rope) 0.216); MUS-BO vs RUS SVM ROPE 0.02 (P(worse) 0.383, P(rope) 0.617); MUS-BO vs CC SVM ROPE 0.01 (P(worse) 0.845, P(rope) 0.155); MUS-BO vs CC SVM ROPE 0.02 (P(worse) 0.613, P(rope) 0.387); MUS-BS vs RUS LR ROPE 0.01 (P(worse) 0.855, P(rope) 0.139); MUS-BS vs RUS LR ROPE 0.02 (P(worse) 0.134, P(rope) 0.866); MUS-BS vs CC LR ROPE 0.01 (P(worse) 0.911, P(rope) 0.070); MUS-BS vs CC LR ROPE 0.02 (P(worse) 0.260, P(rope) 0.739); MUS-BO vs RUS LR ROPE 0.01 (P(worse) 0.816, P(rope) 0.177); MUS-BO vs RUS LR ROPE 0.02 (P(worse) 0.114, P(rope) 0.886); MUS-BO vs CC LR ROPE 0.01 (P(worse) 0.892, P(rope) 0.086); MUS-BO vs CC LR ROPE 0.02 (P(worse) 0.209, P(rope) 0.790); MUS-BS vs RUS RF ROPE 0.02 (P(worse) 0.903, P(rope) 0.097); MUS-BS vs CC RF ROPE 0.02 (P(worse) 0.902, P(rope) 0.098); MUS-BO vs RUS RF ROPE 0.02 (P(worse) 0.891, P(rope) 0.109); MUS-BO vs CC RF ROPE 0.02 (P(worse) 0.870, P(rope) 0.131).

**Interpretation.** The boundary arm's G-mean deficit is decisive (P(worse) >= 0.95) against both RUS and CC for every classifier and every ROPE from 0.0025 to 0.02. Its ROC-AUC deficit is decisive at every ROPE only for kNN; it becomes inconclusive for CART from ROPE 0.02, SVM from ROPE 0.005, LR from ROPE 0.01, RF from ROPE 0.02 (smallest ROPE at which any of the four boundary-arm comparisons for that classifier falls below 0.95), consistent with the reading that much of the boundary arm's G-mean loss for SVM and LR is threshold placement. For the coverage arm the number of decisive equivalence verdicts (of 2 methods x 5 classifiers) is: ROPE 0.0025: G-mean vs RUS 0/10, vs CC 0/10, ROC-AUC vs RUS 0/10, vs CC 0/10; ROPE 0.005: G-mean vs RUS 2/10, vs CC 0/10, ROC-AUC vs RUS 6/10, vs CC 7/10; ROPE 0.01: G-mean vs RUS 10/10, vs CC 6/10, ROC-AUC vs RUS 10/10, vs CC 9/10; ROPE 0.02: G-mean vs RUS 10/10, vs CC 10/10, ROC-AUC vs RUS 10/10, vs CC 10/10. In G-mean, practical equivalence with RUS is established at a ROPE of 0.01 or wider and with CC only at 0.02; at 0.005 it is decisive in few G-mean cells (but in a majority of ROC-AUC cells), and at 0.0025 it is never established, so the data cannot certify G-mean equivalence at the 0.25-0.5-percentage-point scale. Of the 5 'MUS better' cells (all ROPE 0.0025, kNN), the 3 G-mean cells disagree in sign with the mean difference (negative, driven by a few large losses), because the signed-rank posterior is rank-based; the 2 ROC-AUC cells are consistent with small positive mean differences (+0.0027, +0.0042). The manuscript should state the ROPE next to every equivalence claim.

## A4 Confirmatory family: each MUS method vs RUS (40 tests)

Method: raw Wilcoxon (zsplit) p-values of the 40 tests 'MUS method vs RUS x 5 classifiers x {G-mean, ROC-AUC}' from `stats_wilcoxon_holm.csv` (recomputed: max abs difference 0.0e+00); Holm over these 40. Output: `A4_confirmatory_holm40.csv`.

- Significant at familywise alpha 0.05: 25 of 40 (original 48-comparison families: 23).
  - G-mean, MUS-BO: CART (median -0.0266, p_raw 4.75e-05, p_Holm40 0.001, MUS worse); LR (median -0.0251, p_raw 2.16e-05, p_Holm40 6.25e-04, MUS worse); RF (median -0.0288, p_raw 1.82e-05, p_Holm40 5.65e-04, MUS worse); SVM (median -0.0521, p_raw 4.96e-09, p_Holm40 1.98e-07, MUS worse); kNN (median -0.0594, p_raw 1.39e-07, p_Holm40 5.16e-06, MUS worse)
  - G-mean, MUS-BS: CART (median -0.0201, p_raw 3.68e-05, p_Holm40 0.001, MUS worse); LR (median -0.0344, p_raw 4.66e-05, p_Holm40 0.001, MUS worse); RF (median -0.0190, p_raw 1.89e-05, p_Holm40 5.68e-04, MUS worse); SVM (median -0.0522, p_raw 7.41e-09, p_Holm40 2.89e-07, MUS worse); kNN (median -0.0583, p_raw 1.39e-07, p_Holm40 5.16e-06, MUS worse)
  - ROC-AUC, MUS-BO: CART (median -0.0284, p_raw 4.92e-05, p_Holm40 0.001, MUS worse); RF (median -0.0083, p_raw 3.63e-06, p_Holm40 1.23e-04, MUS worse); SVM (median -0.0032, p_raw 1.00e-05, p_Holm40 3.20e-04, MUS worse); kNN (median -0.0556, p_raw 8.01e-08, p_Holm40 3.04e-06, MUS worse)
  - ROC-AUC, MUS-BS: CART (median -0.0165, p_raw 3.68e-05, p_Holm40 0.001, MUS worse); RF (median -0.0188, p_raw 3.78e-06, p_Holm40 1.25e-04, MUS worse); SVM (median -0.0013, p_raw 5.74e-05, p_Holm40 0.001, MUS worse); kNN (median -0.0556, p_raw 1.59e-07, p_Holm40 5.58e-06, MUS worse)
  - ROC-AUC, MUS-CO: LR (median +0.0011, p_raw 0.002, p_Holm40 0.042, MUS better); RF (median +0.0004, p_raw 3.84e-04, p_Holm40 0.008, MUS better); kNN (median +0.0022, p_raw 0.001, p_Holm40 0.028, MUS better)
  - ROC-AUC, MUS-CS: LR (median +0.0010, p_raw 1.60e-04, p_Holm40 0.004, MUS better); RF (median +0.0002, p_raw 0.003, p_Holm40 0.049, MUS better); SVM (median +0.0003, p_raw 0.002, p_Holm40 0.037, MUS better); kNN (median +0.0022, p_raw 0.001, p_Holm40 0.023, MUS better)
- Not significant: G-mean MUS-CO CART (median +0.0014, p_Holm40 1.000); G-mean MUS-CO LR (median +0.0000, p_Holm40 1.000); G-mean MUS-CO RF (median +0.0007, p_Holm40 0.772); G-mean MUS-CO SVM (median +0.0006, p_Holm40 1.000); G-mean MUS-CO kNN (median +0.0021, p_Holm40 1.000); G-mean MUS-CS CART (median +0.0009, p_Holm40 1.000); G-mean MUS-CS LR (median +0.0005, p_Holm40 0.889); G-mean MUS-CS RF (median +0.0016, p_Holm40 0.652); G-mean MUS-CS SVM (median +0.0009, p_Holm40 1.000); G-mean MUS-CS kNN (median +0.0025, p_Holm40 0.772); ROC-AUC MUS-BO LR (median -0.0003, p_Holm40 0.772); ROC-AUC MUS-BS LR (median -0.0001, p_Holm40 0.806); ROC-AUC MUS-CO CART (median +0.0023, p_Holm40 1.000); ROC-AUC MUS-CO SVM (median +0.0002, p_Holm40 0.347); ROC-AUC MUS-CS CART (median +0.0024, p_Holm40 1.000).
- Verdicts that differ from the original per-classifier 48-comparison Holm families: ROC-AUC MUS-CO LR (n.s., p_Holm48 0.064 -> MUS better, p_Holm40 0.042); ROC-AUC MUS-CS RF (n.s., p_Holm48 0.058 -> MUS better, p_Holm40 0.049).

**Interpretation.** Under a single confirmatory family the boundary arm remains significantly worse than RUS in G-mean for all 10 method-classifier pairs and in ROC-AUC for CART, kNN, SVM and RF (not LR). The coverage arm is never significantly different from RUS in G-mean. In ROC-AUC it is significantly better for most classifiers, but the median gains are at most 0.0022 (well inside any reasonable ROPE). The smaller family is less conservative than the original 48-comparison families, so it can only add significant results; the additions are coverage-arm ROC-AUC gains of negligible size.

## A5 Mechanism correlations without near-duplicates

Method: within each dataset, Spearman correlation across the methods {RUS, NM1, NM2, CC, MUS-BS, MUS-CS} (one method per arm; NM3, MUS-BO and MUS-CO excluded) between the classifier-averaged G-mean and the fold-averaged boundary proximity (BP) and coverage error (CE) from `diag_by_dataset.csv`, and between BP and CE; one-sample Wilcoxon signed-rank test of the per-dataset correlations against 0 (scipy defaults, as in mechanisms_pipeline.py), Holm over the three correlations. The 9-method size-balanced set is rerun as a reference. Output: `A5_mechanism_correlations.csv`.

| set | correlation | n_datasets | rho_median | rho_q1 | rho_q3 | frac_pos | wilcoxon_p | wilcoxon_p_holm3 | original_link_rho_median |
|---|---|---|---|---|---|---|---|---|---|
| A5_six_methods | gmean vs BP | 54 | +0.714 | +0.400 | +0.814 | +0.907 | 1.94e-09 | 1.94e-09 |  |
| A5_six_methods | gmean vs CE | 54 | -0.800 | -0.886 | -0.671 | +0.056 | 4.82e-10 | 9.63e-10 |  |
| A5_six_methods | BP vs CE | 55 | -0.829 | -0.935 | -0.714 | +0.018 | 1.11e-10 | 3.34e-10 |  |
| reference_size_balanced9 | gmean vs BP | 55 | +0.650 | +0.483 | +0.817 | +0.927 | 3.66e-10 | 3.66e-10 | +0.650 |
| reference_size_balanced9 | gmean vs CE | 55 | -0.817 | -0.883 | -0.617 | +0.018 | 1.23e-10 | 3.47e-10 | -0.817 |
| reference_size_balanced9 | BP vs CE | 55 | -0.800 | -0.917 | -0.725 | +0.018 | 1.16e-10 | 3.47e-10 |  |

- Undefined correlations: iris0 (all six methods reach G-mean 1.0, so the G-mean ranks are constant).
- The reference 9-method medians reproduce `diag_performance_link.csv` (size_balanced, classifier mean) exactly.

**Interpretation.** Removing the near-duplicate members (MUS-BO, MUS-CO) and the size-deficient NM3 leaves the picture unchanged. G-mean rises with BP (median rho +0.71) and falls with CE (median -0.80), both Holm p < 1e-8. BP and CE remain strongly collinear across methods (median -0.83, negative in 98% of datasets). With six methods per dataset the two diagnostics still cannot be separated, so the manuscript's 'coverage, not boundary proximity' reading remains weakly identified: these correlations are compatible with either diagnostic driving performance.

## A6 Per-dataset differences with corrected resampled-t standard errors

Method: for every dataset and MUS method, the 25 fold-level differences of the classifier-averaged G-mean (MUS minus RUS, same fold); diff = their mean; SE = sqrt((1/25 + 1/4) s^2) (Nadeau and Bengio 2003, test/train ratio 1/4); flag |diff| > 2 SE; the corrected t and its two-sided p (24 df) are also given. Output: `A6_per_dataset_nadeau_bengio.csv`, `A6_per_dataset_nadeau_bengio.tex`.

| mus | flagged | better | worse | median_diff | median_se |
|---|---|---|---|---|---|
| MUS-BO | 25 | 1 | 24 | -0.0554 | 0.0207 |
| MUS-BS | 25 | 1 | 24 | -0.0518 | 0.0209 |
| MUS-CO | 2 | 0 | 2 | +0.0008 | 0.0114 |
| MUS-CS | 2 | 0 | 2 | +0.0002 | 0.0118 |

- Coverage-arm datasets with |diff| > 2 SE: kr_vs_k_zero_one_vs_draw MUS-CS -0.0304 (SE 0.0031, safe share 1.00); kr_vs_k_zero_vs_eight MUS-CS -0.0384 (SE 0.0133, safe share 1.00); kr_vs_k_zero_one_vs_draw MUS-CO -0.0306 (SE 0.0032, safe share 1.00); kr_vs_k_zero_vs_eight MUS-CO -0.0382 (SE 0.0113, safe share 1.00).
- Boundary-arm datasets flagged as better than RUS: vehicle2 MUS-BS +0.0176 (SE 0.0068, safe share 0.84); vehicle2 MUS-BO +0.0185 (SE 0.0061, safe share 0.84).
- Median safe-minority share of the boundary-arm datasets that are not flagged: MUS-BO 0.71, MUS-BS 0.71.

**Interpretation.** At the level of individual datasets the boundary arm differs from RUS by more than 2 SE on 25 (MUS-BS) and 25 (MUS-BO) of 55 datasets, worse in 24 and 24 of them; the unflagged datasets have a higher median safe-minority share (MUS-BO 0.71 vs 0.31 for flagged, MUS-BS 0.71 vs 0.31 for flagged). The coverage arm differs from RUS by more than 2 SE on 2 (MUS-CS) and 2 (MUS-CO) datasets, all losses on the kr-vs-k chess sets with a perfectly safe minority. The 2-SE rule is not multiplicity-adjusted: with a nominal two-sided rate of 0.057 (t, 24 df) about 3.1 of 55 datasets would be flagged with no true difference. The coverage-arm flags are therefore compatible with chance, whereas the boundary-arm losses are not.

## A7 Wasserstein distortion

Method: first CV repeat (5 folds x 55 datasets = 275 training folds), benchmark preprocessing (median imputation + MinMax fitted on the training fold). Exact W1 between the uniform measure on the full training majority N and the uniform measure on the retained majority S (multiset for CC) for 9 methods. W1 depends only on mu_N - mu_S (Kantorovich-Rubinstein), so the common mass 1/n stays at every retained point and the transportation LP between the positive and negative parts is solved exactly with HiGHS: dense LP up to 50,000 arcs, otherwise column generation with hot-started HiGHS and pricing of ALL arcs until no reduced cost is below -1e-9 x max cost (certified optimum). POT could not be used (see deviations). Output: `A7_wasserstein_folds.csv` (fold level, incl. bounds and the boundary-optimal check), `A7_wasserstein_by_dataset.csv` (dataset means and ratios to RUS), `A7_A8_wasserstein_matching.tex`.

- Solvers: {'dense-highs': 1726, 'cg-hot-highs': 749}; all column-generation solves certified: True.
- Independent spot check: 17 completed W1 problems from 15 datasets (including the tie-heavy kr_vs_k_zero_vs_fifteen fold) re-solved with networkx network simplex (integer-scaled costs, objective re-evaluated with the exact costs) agree with the HiGHS values to max relative difference 6.4e-16 (`A7_spotcheck_network_simplex.csv`).

| sampler | W1 median [IQR] | ratio to RUS median [IQR] | datasets with ratio < 1 |
|---|---|---|---|
| RUS | 0.2872 [0.1716, 0.5128] | 1.000 [1.000, 1.000] | 0/55 |
| NM1 | 0.5289 [0.3059, 1.2327] | 1.749 [1.310, 2.539] | 1/55 |
| NM2 | 0.5315 [0.3242, 1.1581] | 1.812 [1.295, 2.794] | 2/55 |
| NM3 | 0.5469 [0.3154, 1.0875] | 1.626 [1.278, 2.495] | 0/55 |
| CC | 0.2929 [0.2307, 0.7406] | 1.002 [0.865, 1.399] | 26/55 |
| MUS-BS | 0.5242 [0.2976, 1.1257] | 1.659 [1.195, 2.263] | 3/55 |
| MUS-BO | 0.5220 [0.2980, 1.1168] | 1.603 [1.200, 2.267] | 3/55 |
| MUS-CS | 0.2406 [0.1478, 0.4591] | 0.910 [0.846, 0.976] | 50/55 |
| MUS-CO | 0.2394 [0.1486, 0.4623] | 0.931 [0.858, 0.976] | 48/55 |

Coverage-arm bound (Lemma: B_t = cost(M_t)/s + diam(S_t) r (s - 2r) / (s (s - r)), summed over the rounds t; S_t = set before round t, r = matched pairs used, diam = exact diameter of S_t). The rounds were re-run with the module (same preprocessing, seed rule and code path); the re-run selections equal the stored benchmark selections in every fold.
- MUS-CS: 275 folds (55 datasets); bound >= realised W1 in all folds: True; bound / realised W1 median 2.59 (min 1.06, max 4.75); median bound 0.6932 vs median realised W1 0.2467; share of the partial-round (second) term in the bound: median 0.35; second term larger than the matching-cost term in 83 of 275 folds; the matching-cost term alone exceeds W1 in 233 of 275 folds (median term1/W1 1.57).
- MUS-CO: 249 folds (51 datasets); bound >= realised W1 in all folds: True; bound / realised W1 median 2.50 (min 1.00, max 4.36); median bound 0.6996 vs median realised W1 0.2752; share of the partial-round (second) term in the bound: median 0.37; second term larger than the matching-cost term in 78 of 249 folds; the matching-cost term alone exceeds W1 in 194 of 249 folds (median term1/W1 1.47).
- Bound equal to the realised W1 up to floating-point rounding (|ratio - 1| < 1e-9) in 5 folds.
- MUS-CO bound computed only on folds whose benchmark MUS-CO resampling took < 120 s: 26 folds excluded from 7 datasets (abalone19 5, abalone_20_vs_8_9_10 5, kr_vs_k_three_vs_eleven 1, page_blocks0 5, segment0 3, shuttle_2_vs_5 5, shuttle_c0_vs_c4 2).
- Boundary-optimal check (independent solver): W1 between the capacity-weighted minority measure (capacities as drawn by the sampler; here m = p, so all capacities are 1: True) and the MUS-BO subset vs the minimum over all m-subsets, computed by the HiGHS transportation LP with majority capacities 1 and a zero-cost dummy source: max |relative difference| 6.3e-13 over 275 folds (module's Jonker-Volgenant objective vs LP optimum: 6.3e-13; module re-run reproduces the stored MUS-BO selection in 275 of 275 folds). MUS-BS (stable) exceeds the optimum by a median 0.12% (max 3.23%), attains it in 102 folds and is never below it (0 folds).

**Interpretation.** The coverage arm distorts the majority distribution least: its W1 to the full training majority is 9% (MUS-CS) and 7% (MUS-CO) below that of RUS on the median dataset and lower than RUS on 50 and 48 of 55 datasets; ClusterCentroids is on par with RUS (median ratio 1.002, lower on 26 of 55); NearMiss and the boundary arm distort it most (median ratios 1.60-1.81). Better distributional fidelity does not translate into better G-mean (A2-A4), so the W1 argument explains why the coverage arm is not harmful, not why it would help. The Lemma's bound holds in every fold but is loose: summed over the rounds it exceeds the realised W1 by a median factor of 2.59 (MUS-CS) and 2.50 (MUS-CO), range 1.00-4.75. The looseness has two sources. The partial-round term diam(S) r(s-2r)/(s(s-r)) contributes a median 0.35 and 0.37 of the bound and exceeds the matching-cost term in 83/275 and 78/249 folds, so it is substantial but not dominant. The summed matching-cost term alone already exceeds the realised W1 in 233/275 and 194/249 folds (median 1.57x and 1.47x): chaining the per-round couplings by the triangle inequality overcounts transport across rounds. MUS-BO is confirmed to be exactly W1-optimal among all m-subsets by an independent LP solver (max relative difference 6.3e-13), and MUS-BS stays within a median 0.12% of that optimum.

## A8 Greedy versus optimal matching cost

Method: repeat 0, fold 0 of each dataset (55 folds). The MUS-CO rounds are re-run with the module; in every round the greedy (stable roommates = repeated globally closest free pair) perfect matching is computed on the SAME set and its cost is divided by the MUS-CO (candidate-graph optimal) perfect-matching cost. Round 1 (S_1 = full training majority) is additionally solved on the complete graph (n_candidates = s - 1, the module's exact solver) for the 39 folds with at most 1200 majority instances. Output: `A8_coverage_rounds.csv` (all re-run rounds; A8 uses repeat 0 / fold 0 of MUS-CO), `A8_complete_graph.csv`, `A7_A8_wasserstein_matching.tex`.

- 243 rounds (191 full, 52 partial). Greedy/optimal perfect-matching cost: min 1.0000, median 1.0650, max 1.2718 (at shuttle_c0_vs_c4, round 2, s = 682). Per dataset: median of the per-round medians 1.0709; median of the per-dataset maxima 1.0834.

| round | n | median | max | min |
|---|---|---|---|---|
| 1 | 55 | 1.0717 | 1.2635 | 1.0006 |
| 2 | 50 | 1.0683 | 1.2718 | 1.0000 |
| 3 | 42 | 1.0707 | 1.2136 | 1.0147 |
| 4 | 39 | 1.0546 | 1.1852 | 1.0000 |
| 5 | 29 | 1.0541 | 1.2168 | 1.0109 |
| 6 | 19 | 1.0512 | 1.2618 | 1.0000 |
| 7 | 9 | 1.0308 | 1.1826 | 1.0000 |

- Partial rounds, cost of the r pairs actually used (greedy first r pairs / r cheapest pairs of the optimal matching): min 0.667, median 1.000, max 1.067; the greedy prefix can be cheaper because the optimal perfect matching is not optimal for its own r cheapest pairs.
- All 1096 re-run MUS-CO rounds (A7 folds plus fold 0): median ratio 1.0618, max 1.4597; solver per round: {'lp-cuts': 950, 'edmonds': 146} ('edmonds' = exact networkx fallback after 50 LP solves).
- Complete graph (round 1, s from 80 to 1168): all 39 solves finished (status {'ok': 39}; solver {'lp-cuts': 34, 'edmonds': 5}; median 2.3 s, max 534 s). Relative gap of the k = 10 candidate graph: median 0.0305%, third quartile 0.2952%, max 1.5613% (vowel0); exactly 0 on 14 of 39; never negative (0). The k = 10 cost equals the round-1 MUS-CO cost in every fold: True.
- `mus_co_k_sweep.csv`: 15 point sets, 44 rows; k = 20 is present for 14 sets and missing only for uniform n=5000 d=40 rep=0. Of the 14 uniform sets, 13 have a k = 20 result, which is the '13 sets' count; the clustered set (n = 500) has all three k. The file records no reason for the missing run. Its timings show that k = 20 multiplied the MILP time on the n = 5000, d = 10 set from 25.6 s (k = 10) to 384.9 s, so the d = 40 run at n = 5000 was presumably skipped for cost (inference, not recorded).

**Interpretation.** The stable (greedy) matching is a good but not optimal matching: on the same point sets it costs a median 6.5% more than the MUS-CO optimum, and up to 27% more. Since the two concepts give indistinguishable classification results, a matching-cost advantage of this size does not matter for the classifier. Restricting the optimal matching to the 10-NN candidate graph costs very little: the median relative gap to the complete-graph optimum is 0.030% and the maximum is 1.56%. The manuscript should still call MUS-CO 'optimal on the candidate graph' rather than optimal.

## A9 Checks

**(i) Ablation, ROC-AUC change at target ratios 1.5 and 2** (`stats_ablation.csv`, variant - default, Holm within family x classifier x metric over 2-3 variants): 36 family x classifier x ratio cells; mean changes from -0.0006 to +0.0343; negative in 2 (MUS-CS CART r1.5 -0.0001, p_Holm 1.000; MUS-CS CART r2 -0.0006, p_Holm 1.000), none of them significant; Holm-significant in 26 cells, all positive (n.s.: RUS CART r1.5 (+0.0067); RUS CART r2 (+0.0061); CC CART r1.5 (+0.0040); CC CART r2 (+0.0022); MUS-CS CART r1.5 (-0.0001); MUS-CS CART r2 (-0.0006); CC kNN r1.5 (+0.0015); CC kNN r2 (+0.0035); MUS-CS kNN r1.5 (+0.0027); MUS-CS kNN r2 (+0.0048)). Full list in `A9_checks.csv` (check = i_ablation_auc).

**(ii) Depth-two tree for MUS-BS** (recomputed with the pipeline settings; thresholds, leaf values and in-sample R^2 = 0.632 reproduce `meta_gain_trees.txt`):
- [outlier <= 0.213 and safe <= 0.688]: n = 16, mean gain -0.0652
- [outlier <= 0.213 and safe > 0.688]: n = 22, mean gain -0.0134
- [outlier > 0.213 and maj_overlap_share <= 0.001]: n = 12, mean gain -0.0940
- [outlier > 0.213 and maj_overlap_share > 0.001]: n = 5, mean gain -0.2028
The 22-dataset leaf has mean -0.01342; the 19 datasets with safe share >= 0.8 have mean -0.01324 (max +0.0184). The 19 datasets are a subset of the leaf: True. The leaf adds ecoli4 (gain -0.0292, safe 0.700), glass6 (gain -0.0049, safe 0.690), vehicle0 (gain -0.0096, safe 0.714), whose mean gain (-0.0146) is close to the 19-dataset mean. The two values therefore agree to three decimals by near-coincidence of nested sets; they differ in the fourth decimal and are not the same quantity.

**(iii) Coverage-arm gains vs data characteristics** (`meta_gain_correlations.csv`, Spearman, Holm over the 14 characteristics within each subset x metric x reference x method): 4 of 224 coverage-arm tests are Holm-significant (36 at unadjusted p < 0.05), none of them for the gain over RUS (0):
- MUS-CS, G-mean gain over the best non-matching method (all, n = 55) vs rare: rho +0.477, p 2.28e-04, p_Holm 0.003
- MUS-CO, ROC-AUC gain over the best non-matching method (all, n = 55) vs F1: rho -0.400, p 0.002, p_Holm 0.035
- MUS-CS, G-mean gain over the best non-matching method (family_representative, n = 24) vs rare: rho +0.581, p 0.003, p_Holm 0.041
- MUS-CO, G-mean gain over the best non-matching method (family_representative, n = 24) vs borderline: rho +0.624, p 0.001, p_Holm 0.016
Datasets with classifier-averaged G-mean gain over RUS > 0.02 for MUS-CS or MUS-CO: abalone19 (MUS-CS +0.0177, MUS-CO +0.0299, safe 0.00); shuttle_6_vs_2_3 (MUS-CS +0.0025, MUS-CO +0.0234, safe 0.50); winequality_red_8_vs_6 (MUS-CS +0.0212, MUS-CO +0.0170, safe 0.00); winequality_red_8_vs_6_7 (MUS-CS +0.0131, MUS-CO +0.0214, safe 0.00); winequality_white_3_9_vs_5 (MUS-CS +0.0332, MUS-CO +0.0360, safe 0.00); yeast_1_vs_7 (MUS-CS +0.0208, MUS-CO +0.0207, safe 0.07).
Losses < -0.02: kr_vs_k_zero_one_vs_draw (MUS-CS -0.0304, MUS-CO -0.0306, safe 1.00); kr_vs_k_zero_vs_eight (MUS-CS -0.0384, MUS-CO -0.0382, safe 1.00); poker_8_9_vs_6 (MUS-CS -0.0200, MUS-CO -0.0306, safe 0.32); poker_8_vs_6 (MUS-CS -0.0290, MUS-CO -0.0232, safe 0.12).
The largest gains occur on datasets with almost no safe minority (safe share 0-0.07, except shuttle_6_vs_2_3 at 0.50), the largest losses on the perfectly safe kr-vs-k sets and on the poker sets (safe 0.12 and 0.32). No characteristic is Holm-significant for the gain over RUS.

**(iv) W1(S,P)/W1* for NearMiss-3 and the enrichment base.** In `mechanisms_pipeline.py` W1(S,P) is set to NaN in every fold with |S| != |P|, the fold values are averaged per dataset with NaNs skipped (pandas mean), and the summary takes the median over datasets with a defined value. NM3 has |S| < |P| in 520 of 1375 folds (never |S| > |P|) on 26 datasets: 18 datasets are short in all 25 folds and drop out of the NM3 entry, and 8 are short in some folds (dermatology_6 1, ecoli3 4, ecoli4 12, glass1 19, glass6 24, kddcup_rootkit_imap_vs_back 7, pima 1, yeast3 2 short folds) and enter with the mean over their |S| = |P| folds only. So the NM3 cell of diag_summary (median 1.358) rests on 37 datasets, a selected subset (NaN exactly when all folds are short: True). Unsafe-majority enrichment is defined on 40 of 55 datasets for every method; 15 datasets have no unsafe majority instance in any fold; of the 40, 21 have it defined in all 25 folds and 19 in only 1-24 folds (minimum 1).

**(v) Test behind the diag_performance_link p-values** (read from `mechanisms_pipeline.py`, function diag_performance_link): per dataset, the Spearman correlation across the selection methods of the set between the fold-averaged diagnostic and the mean G-mean (computed only if at least 5 methods (sets all_selections, size_balanced) or 3 methods (cluster sets) have values and both variables vary). The p-value is a one-sample, two-sided Wilcoxon signed-rank test of these per-dataset correlations against 0, `scipy.stats.wilcoxon(v)` with defaults (zero_method='wilcox', so exact zeros are dropped), computed only with >= 6 correlations. Holm is applied across the 7 diagnostics within each method set x classifier block (24 families = 4 sets x 6 classifier levels including the classifier mean; 168 rows). Diagnostics: BP, CE, ED_SN, ED_SP, enrich, iso_enrich, size_ratio for all_selections; BP, CE, ED_SN, ED_SP, W1_SP, enrich, iso_enrich for the other sets. The correlations are not adjusted across sets or classifiers, and the per-dataset correlations are treated as independent although datasets share families.

**(vi)** Skipped as instructed.


## Files

- `A1_family_bootstrap.csv`
- `A1_family_bootstrap.tex`
- `A2_pooled_confusion.csv`
- `A2_pooled_confusion.tex`
- `A3_bayes_rope.csv`
- `A3_bayes_rope.tex`
- `A4_confirmatory_holm40.csv`
- `A5_mechanism_correlations.csv`
- `A6_per_dataset_nadeau_bengio.csv`
- `A6_per_dataset_nadeau_bengio.tex`
- `A7_wasserstein_folds.csv`
- `A7_wasserstein_by_dataset.csv`
- `A7_spotcheck_network_simplex.csv`
- `A7_A8_wasserstein_matching.tex`
- `A8_complete_graph.csv`
- `A8_coverage_rounds.csv`
- `A9_checks.csv`
- `analyses_numbers.json`
- `rev_analyses.py`
- `rev_report.py`
- `rev_common.py`
- `rev_heavy.py`
- `rev_bayes.py`
