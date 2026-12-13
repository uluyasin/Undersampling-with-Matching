# Referee experiments X1–X6: results report

Matching-theory undersampling study, revision experiments. Benchmark: 55 KEEL datasets, 5x5 repeated stratified CV (25 folds; X1: first 3 repeats = 15 folds), classifiers CART, kNN (k=5), SVM (RBF, C=1, gamma=scale), LR, RF (100 trees) at defaults, preprocessing = median imputation + MinMax fitted on the training fold, unit seed = folds[ds][seed]*100 + k, exactly as bench_runner. Statistics: per-dataset means over the folds; two-sided Wilcoxon signed-rank on per-dataset differences (zero_method=zsplit); Holm within the stated family; median difference; W/T/L = datasets with difference > 0.001 / |difference| <= 0.001 / < -0.001. Notation below: median difference (Holm p, W/T/L). MUS-CO is excluded from every experiment because of its cost.

## Summary

- **X1 (threshold adjustment and tuning; 15 folds).** Threshold adjustment on inner out-of-fold scores removes the boundary arm's G-mean deficit to RUS for LR (MUS-BS +0.0000, Holm p = 0.22). It shrinks the deficit for SVM (-0.042 -> -0.006) and RF (-0.017 -> -0.008), where it stays significant, and leaves it unchanged for CART (0/1 scores) and kNN (-0.067). Tuning does not remove the deficit for any classifier. For LR and SVM the boundary arm's AUC is close to RUS's (median -0.0002 to -0.0016), so their G-mean loss is mainly threshold placement. For kNN, CART and RF it is also a ranking loss (AUC -0.054, -0.021, -0.018 for MUS-BS). MUS-CS equals RUS in every variant (one exception: kNN-tuned +0.003) and has the best average G-mean rank in all variants. The default variant reproduces the main run exactly, except ClusterCentroids on 14 units (tie-heavy discrete data).
- **X2 (row order / ties).** The boundary-arm selections change with row order on 26-27 datasets (mostly datasets with exact duplicates; median Jaccard 1.0, 70% of folds identical). Performance does not change: no permuted-vs-original test is significant. MUS-CS selections overlap only at chance level (median Jaccard 0.036 vs chance 0.032) because the keep coin is attached to position-ordered pair members; the round-1 pair structure is unchanged in the median fold. Conclusions vs RUS are unchanged.
- **X3 (intervention).** Removing unsafe majority instances from the matching (nounsafe) improves G-mean over standard MUS-BS significantly but by little (mean +0.006 to +0.010). Restricting capacities to safe/borderline minority instances (safecap) does not help (mean -0.015 to -0.036). Both variants stay significantly worse than RUS in G-mean and sensitivity for every classifier, so neither mechanism accounts for most of the sensitivity loss.
- **X4 (spatially balanced baselines).** LPM (validated: exact size, inclusion probabilities m/n, lower CE than RUS) is indistinguishable from MUS-CS in performance and marginally better than RUS (largest median +0.0023). KSRUS is indistinguishable from RUS. In coverage error MUS-CS < LPM < KSRUS < RUS; LPM has the best spatial balance. The coverage arm behaves like a spatially balanced design.
- **X5 (ensembles of 10 subsets).** Ensembles beat single subsets for RUS, MUS-CS and LPM (largest for CART). MUS-CS and LPM ensembles are not better than RUS ensembles (only significant cell: kNN MUS-CS -0.002, in favour of RUS). A single MUS-CS or LPM subset has a significantly lower across-seed SD than a single RUS subset (e.g. SVM G-mean 0.011 vs 0.015, LR 0.011 vs 0.017).
- **X6 (duplicates).** 29 datasets contain 6622 exact duplicate rows in total; 4 contain cross-class duplicates. After deduplication the boundary arm is still significantly worse than RUS in G-mean for all 5 classifiers. MUS-CS's G-mean gain over RUS becomes Holm-significant for SVM, LR and RF (median at most +0.003; originally RF only).

## Deviations and caveats

- **X1 ran on the first 3 CV repeats (15 of 25 folds)**: about 11-15 s per unit (14 random-forest fits per unit dominate), so all 25 folds would have exceeded the ~2.5 h wall-time limit on the shared machine. X1 numbers rest on 15 folds per dataset; the X1 "default" variant equals the main run on those folds.
- X5 seeds: `unit_seed*10 + t` exceeds numpy's 32-bit seed range (about 2.0e10), so `(unit_seed*10 + t) mod 2^32` was used (no collisions). The classifier seed of every ensemble member is the unit seed (as in bench_runner), so the across-seed SD measures subset variability only.
- X1 reproduction check: the 'default' variant reproduces results_main_final exactly (max |diff| = 0 over all 8 metrics) for RUS, NM1-3, MUS-BS, MUS-BO and MUS-CS. ClusterCentroids differs in 14 of 825 CC units (46 of 33000 rows) on car_good, car_vgood, kr_vs_k_three_vs_eleven, kr_vs_k_zero_one_vs_draw (max |diff| 0.162 in PR-AUC, see x1_sanity.json). On these tie-heavy discrete datasets the CC selection itself is not bit-reproducible: a fresh recomputation in the analysis kernel also differs from the stored selection (Jaccard 0.976 on the checked unit).
- Convention check: `kept_majority` in selections_main_final.joblib holds ORIGINAL dataset row indices (tr[idx[y_tr[idx]==0]]), not training-fold positions. X2 recomputed every main-run MUS selection and found it identical to the stored one in 100% of folds.
- Threshold rule: predictions are `score > t`; default t = 0.5 for predict_proba and 0 for the SVM decision function (SVC without probability), consistent with `predict`.
- X1 grid details: the kNN grid is capped at (smallest inner resampled training size - 1); the SVM gamma grid is a multiplier (0.1, 1, 10) of the scale value computed on the training data the model is fitted on (inner or outer); tuned ties prefer the default, then grid order. Inner split: StratifiedKFold(3, shuffle, seed derived from the unit seed), identical across samplers; inner sampler seeds derived from the unit seed with SeedSequence.

## X1 - nested threshold adjustment and tuning (15 folds)

Units: 55 datasets x 15 folds x 8 balancing samplers = 6600; 99,000 per-fold rows (3 variants x 5 classifiers); no inner-fold failures. The threshold moved away from the default in the following share of folds (CART scores are 0/1 leaf frequencies, so its threshold almost never moves): CART 0.01-0.04; kNN 0.28-0.53; SVM 0.86-0.94; LR 0.85-0.91; RF 0.83-0.89. Share of folds where tuning kept the default hyperparameters: CART 0.37-0.54; kNN 0.23-0.26; SVM 0.10-0.23; LR 0.19-0.28; RF 0.30-0.50.

**G-mean, MUS method minus RUS under the same variant** (Holm over the 3 MUS methods per classifier x metric x variant):

| Classifier | Method | default | threshold-adjusted | tuned |
|---|---|---|---|---|
| CART | MUS-BS | -0.0233 (p_H=0.000164, W/T/L 13/3/39) | -0.0233 (p_H=0.00017, W/T/L 13/3/39) | -0.0253 (p_H=0.000481, W/T/L 15/3/37) |
| CART | MUS-BO | -0.0312 (p_H=0.000164, W/T/L 13/4/38) | -0.0293 (p_H=0.00017, W/T/L 13/4/38) | -0.0254 (p_H=0.0011, W/T/L 17/5/33) |
| CART | MUS-CS | +0.0003 (p_H=0.792, W/T/L 27/7/21) | +0.0010 (p_H=0.538, W/T/L 28/7/20) | +0.0002 (p_H=0.903, W/T/L 27/3/25) |
| kNN | MUS-BS | -0.0612 (p_H=5.49e-07, W/T/L 8/3/44) | -0.0672 (p_H=4.12e-08, W/T/L 7/3/45) | -0.0426 (p_H=2.32e-07, W/T/L 8/4/43) |
| kNN | MUS-BO | -0.0623 (p_H=5.49e-07, W/T/L 7/4/44) | -0.0663 (p_H=4.12e-08, W/T/L 7/3/45) | -0.0444 (p_H=1.08e-07, W/T/L 8/4/43) |
| kNN | MUS-CS | +0.0033 (p_H=0.0851, W/T/L 32/9/14) | +0.0013 (p_H=0.278, W/T/L 29/11/15) | +0.0034 (p_H=0.0148, W/T/L 34/7/14) |
| SVM | MUS-BS | -0.0425 (p_H=1.82e-08, W/T/L 5/5/45) | -0.0064 (p_H=0.0023, W/T/L 15/7/33) | -0.0295 (p_H=4.39e-05, W/T/L 11/8/36) |
| SVM | MUS-BO | -0.0494 (p_H=1.82e-08, W/T/L 5/5/45) | -0.0079 (p_H=0.00107, W/T/L 14/5/36) | -0.0308 (p_H=2.85e-05, W/T/L 12/7/36) |
| SVM | MUS-CS | +0.0004 (p_H=0.319, W/T/L 24/13/18) | +0.0012 (p_H=0.125, W/T/L 29/7/19) | +0.0023 (p_H=0.102, W/T/L 29/9/17) |
| LR | MUS-BS | -0.0255 (p_H=0.000117, W/T/L 13/7/35) | +0.0000 (p_H=0.217, W/T/L 20/9/26) | -0.0231 (p_H=8.98e-07, W/T/L 8/8/39) |
| LR | MUS-BO | -0.0366 (p_H=4.43e-05, W/T/L 11/6/38) | -0.0027 (p_H=0.205, W/T/L 17/9/29) | -0.0227 (p_H=1.67e-06, W/T/L 10/6/39) |
| LR | MUS-CS | +0.0002 (p_H=0.424, W/T/L 23/14/18) | +0.0000 (p_H=0.864, W/T/L 21/13/21) | +0.0000 (p_H=0.943, W/T/L 21/13/21) |
| RF | MUS-BS | -0.0169 (p_H=5.68e-05, W/T/L 13/8/34) | -0.0081 (p_H=0.000137, W/T/L 11/9/35) | -0.0124 (p_H=6.12e-05, W/T/L 13/7/35) |
| RF | MUS-BO | -0.0255 (p_H=5.68e-05, W/T/L 13/7/35) | -0.0094 (p_H=0.000167, W/T/L 11/11/33) | -0.0211 (p_H=6.12e-05, W/T/L 14/5/36) |
| RF | MUS-CS | +0.0010 (p_H=0.466, W/T/L 27/10/18) | +0.0007 (p_H=0.075, W/T/L 27/13/15) | +0.0014 (p_H=0.125, W/T/L 28/9/18) |


**ROC-AUC, MUS minus RUS** (threshold adjustment leaves AUC unchanged, so thr-adjusted = default):

| Classifier | Method | default | tuned |
|---|---|---|---|
| CART | MUS-BS | -0.0210 (p_H=0.000119, W/T/L 12/4/39) | -0.0156 (p_H=0.000843, W/T/L 15/4/36) |
| CART | MUS-BO | -0.0292 (p_H=0.000119, W/T/L 12/3/40) | -0.0158 (p_H=0.00106, W/T/L 14/4/37) |
| CART | MUS-CS | +0.0007 (p_H=0.624, W/T/L 27/9/19) | +0.0029 (p_H=0.0851, W/T/L 31/6/18) |
| kNN | MUS-BS | -0.0539 (p_H=5.47e-07, W/T/L 8/10/37) | -0.0397 (p_H=7.65e-07, W/T/L 11/5/39) |
| kNN | MUS-BO | -0.0549 (p_H=4.57e-07, W/T/L 7/10/38) | -0.0341 (p_H=5.13e-07, W/T/L 10/5/40) |
| kNN | MUS-CS | +0.0020 (p_H=0.00492, W/T/L 33/12/10) | +0.0039 (p_H=0.00341, W/T/L 32/9/14) |
| SVM | MUS-BS | -0.0012 (p_H=0.000293, W/T/L 11/16/28) | -0.0023 (p_H=0.00038, W/T/L 8/18/29) |
| SVM | MUS-BO | -0.0016 (p_H=0.000282, W/T/L 10/16/29) | -0.0049 (p_H=5.68e-05, W/T/L 5/21/29) |
| SVM | MUS-CS | +0.0002 (p_H=0.026, W/T/L 23/22/10) | +0.0000 (p_H=0.0474, W/T/L 21/24/10) |
| LR | MUS-BS | -0.0002 (p_H=0.0659, W/T/L 19/10/26) | -0.0076 (p_H=9.64e-06, W/T/L 8/12/35) |
| LR | MUS-BO | -0.0012 (p_H=0.0659, W/T/L 18/9/28) | -0.0089 (p_H=1.59e-05, W/T/L 10/11/34) |
| LR | MUS-CS | +0.0008 (p_H=0.0325, W/T/L 26/19/10) | +0.0002 (p_H=0.0571, W/T/L 23/22/10) |
| RF | MUS-BS | -0.0182 (p_H=4.31e-07, W/T/L 5/14/36) | -0.0137 (p_H=6.58e-06, W/T/L 7/15/33) |
| RF | MUS-BO | -0.0191 (p_H=4.31e-07, W/T/L 5/15/35) | -0.0151 (p_H=2.38e-06, W/T/L 6/15/34) |
| RF | MUS-CS | +0.0001 (p_H=0.0364, W/T/L 22/24/9) | +0.0000 (p_H=0.163, W/T/L 18/23/14) |


**Boundary arm minus RUS in sensitivity and specificity** (median differences):

| Classifier | Method | Sens default | Sens thr-adj | Sens tuned | Spec default | Spec thr-adj | Spec tuned |
|---|---|---|---|---|---|---|---|
| CART | MUS-BS | -0.0363 | -0.0363 | -0.0300 | +0.0000 | +0.0000 | +0.0050 |
| CART | MUS-BO | -0.0444 | -0.0444 | -0.0333 | +0.0000 | +0.0000 | +0.0092 |
| kNN | MUS-BS | -0.1143 | -0.1044 | -0.0778 | +0.0336 | +0.0001 | +0.0353 |
| kNN | MUS-BO | -0.1156 | -0.1111 | -0.0897 | +0.0338 | +0.0022 | +0.0199 |
| SVM | MUS-BS | -0.1424 | -0.0126 | -0.0752 | +0.0467 | +0.0030 | +0.0203 |
| SVM | MUS-BO | -0.1416 | -0.0148 | -0.0722 | +0.0568 | +0.0005 | +0.0188 |
| LR | MUS-BS | -0.0833 | -0.0133 | -0.0721 | +0.0479 | +0.0002 | +0.0263 |
| LR | MUS-BO | -0.0933 | -0.0162 | -0.0721 | +0.0391 | +0.0002 | +0.0226 |
| RF | MUS-BS | -0.0402 | -0.0148 | -0.0400 | +0.0063 | +0.0000 | +0.0099 |
| RF | MUS-BO | -0.0419 | -0.0089 | -0.0508 | +0.0094 | +0.0000 | +0.0080 |


**Average ranks of the 8 balancing samplers** (1 = best; per classifier in x1_ranks.csv; here the mean over the 5 classifiers):

| Metric | Variant | RUS | NM1 | NM2 | NM3 | CC | MUS-BS | MUS-BO | MUS-CS |
|---|---|---|---|---|---|---|---|---|---|
| gmean | default | 3.10 | 5.72 | 6.27 | 4.93 | 3.05 | 4.99 | 5.13 | 2.82 |
| gmean | thr_adjusted | 3.32 | 6.06 | 6.11 | 5.06 | 3.23 | 4.56 | 4.74 | 2.92 |
| gmean | tuned | 3.31 | 5.54 | 6.11 | 4.91 | 3.09 | 5.02 | 5.10 | 2.92 |
| auc | default | 3.39 | 5.98 | 6.23 | 4.95 | 3.05 | 4.67 | 4.77 | 2.95 |
| auc | thr_adjusted | 3.39 | 5.98 | 6.23 | 4.95 | 3.05 | 4.67 | 4.77 | 2.95 |
| auc | tuned | 3.47 | 5.65 | 6.17 | 4.81 | 3.05 | 4.88 | 4.91 | 3.07 |


**Reading.** At the default threshold the boundary arm (MUS-BS/BO) is significantly worse than RUS in G-mean for all 5 classifiers. With the threshold chosen on inner out-of-fold scores, its deficit is no longer significant for LR (LR: MUS-BS +0.0000, MUS-BO -0.0027). It shrinks but stays significant for SVM (-0.0425 -> -0.0064 for MUS-BS) and RF (-0.0169 -> -0.0081). It is unchanged for CART, whose 0/1 scores leave nothing to adjust, and for kNN (-0.0672). For kNN the loss is also a ranking loss (AUC -0.0539). So for LR, SVM and RF the sensitivity loss is largely a threshold-placement effect, while for kNN and CART it is not. Tuning at the default threshold does not remove the deficit for any classifier. The coverage arm (MUS-CS) shows no significant G-mean difference from RUS in any variant except kNN-tuned (+0.0034 (p_H=0.0148, W/T/L 34/7/14)). Its AUC differences are at most +0.004 in median, though several are Holm-significant. MUS-CS has the best average G-mean rank under all three variants.

## X2 - tie-breaking / row order (25 folds)

| Method | median Jaccard | mean | Q1 | share identical | median chance Jaccard | datasets with mean J<1 | of which with exact duplicates |
|---|---|---|---|---|---|---|---|
| MUS-BS | 1.0000 | 0.8781 | 0.9545 | 0.696 | 0.0318 | 27 | 20 |
| MUS-BO | 1.0000 | 0.8800 | 0.9596 | 0.702 | 0.0318 | 26 | 19 |
| MUS-CS | 0.0357 | 0.0914 | 0.0000 | 0.000 | 0.0318 | 55 | 29 |


MUS-CS round-1 pair structure: median pair-set Jaccard 1.000, identical pair sets in 51.3% of folds. For MUS-CS the low selection Jaccard does not come from ties. Its seeded keep coin is attached to the position-ordered members of each pair, so a permutation re-randomises which member is kept, as a new seed would. The pair structure itself changes only through ties.

| Classifier | Method | G-mean permuted-original | AUC permuted-original | G-mean permuted-RUS | AUC permuted-RUS |
|---|---|---|---|---|---|
| CART | MUS-BS | +0.0000 (p_H=1, W/T/L 6/44/5) | +0.0000 (p_H=1, W/T/L 6/44/5) | -0.0137 (p_H=0.000435, W/T/L 17/4/34) | -0.0140 (p_H=0.000693, W/T/L 18/4/33) |
| CART | MUS-BO | +0.0000 (p_H=0.551, W/T/L 8/44/3) | +0.0000 (p_H=1, W/T/L 7/44/4) | -0.0253 (p_H=0.000562, W/T/L 17/5/33) | -0.0234 (p_H=0.000693, W/T/L 18/5/32) |
| CART | MUS-CS | +0.0000 (p_H=1, W/T/L 25/8/22) | +0.0000 (p_H=1, W/T/L 25/8/22) | +0.0025 (p_H=0.201, W/T/L 31/4/20) | +0.0031 (p_H=0.0836, W/T/L 31/6/18) |
| kNN | MUS-BS | +0.0000 (p_H=0.364, W/T/L 8/44/3) | +0.0000 (p_H=0.974, W/T/L 6/47/2) | -0.0574 (p_H=7.87e-07, W/T/L 7/4/44) | -0.0499 (p_H=5.46e-07, W/T/L 9/9/37) |
| kNN | MUS-BO | +0.0000 (p_H=0.364, W/T/L 8/43/4) | +0.0000 (p_H=0.663, W/T/L 6/45/4) | -0.0593 (p_H=7.87e-07, W/T/L 7/4/44) | -0.0505 (p_H=3.81e-07, W/T/L 8/9/38) |
| kNN | MUS-CS | +0.0000 (p_H=0.757, W/T/L 21/13/21) | +0.0000 (p_H=0.974, W/T/L 19/21/15) | +0.0013 (p_H=0.191, W/T/L 29/9/17) | +0.0028 (p_H=0.00115, W/T/L 34/12/9) |
| SVM | MUS-BS | +0.0000 (p_H=1, W/T/L 4/47/4) | +0.0000 (p_H=1, W/T/L 1/49/5) | -0.0405 (p_H=1.24e-07, W/T/L 7/5/43) | -0.0013 (p_H=0.000128, W/T/L 9/14/32) |
| SVM | MUS-BO | +0.0000 (p_H=1, W/T/L 6/47/2) | +0.0000 (p_H=1, W/T/L 1/51/3) | -0.0467 (p_H=1.16e-07, W/T/L 6/6/43) | -0.0023 (p_H=4.58e-05, W/T/L 9/14/32) |
| SVM | MUS-CS | +0.0000 (p_H=1, W/T/L 21/16/18) | +0.0000 (p_H=1, W/T/L 12/29/14) | +0.0004 (p_H=0.357, W/T/L 21/16/18) | +0.0003 (p_H=0.00788, W/T/L 22/25/8) |
| LR | MUS-BS | +0.0000 (p_H=0.926, W/T/L 6/45/4) | +0.0000 (p_H=1, W/T/L 5/46/4) | -0.0158 (p_H=0.00044, W/T/L 11/10/34) | +0.0000 (p_H=0.306, W/T/L 18/13/24) |
| LR | MUS-BO | +0.0000 (p_H=0.926, W/T/L 6/45/4) | +0.0000 (p_H=1, W/T/L 5/48/2) | -0.0133 (p_H=0.000283, W/T/L 12/7/36) | -0.0001 (p_H=0.306, W/T/L 18/13/24) |
| LR | MUS-CS | +0.0000 (p_H=0.926, W/T/L 21/18/16) | +0.0000 (p_H=1, W/T/L 15/31/9) | +0.0006 (p_H=0.0355, W/T/L 25/15/15) | +0.0005 (p_H=0.0207, W/T/L 24/22/9) |
| RF | MUS-BS | +0.0000 (p_H=0.146, W/T/L 12/40/3) | +0.0000 (p_H=0.896, W/T/L 9/44/2) | -0.0081 (p_H=0.000354, W/T/L 18/4/33) | -0.0072 (p_H=5.02e-05, W/T/L 8/16/31) |
| RF | MUS-BO | +0.0000 (p_H=0.713, W/T/L 8/42/5) | +0.0000 (p_H=0.896, W/T/L 7/45/3) | -0.0172 (p_H=0.000354, W/T/L 16/5/34) | -0.0061 (p_H=5.02e-05, W/T/L 8/16/31) |
| RF | MUS-CS | +0.0000 (p_H=0.713, W/T/L 22/17/16) | +0.0000 (p_H=0.896, W/T/L 15/30/10) | +0.0028 (p_H=0.000354, W/T/L 34/12/9) | +0.0002 (p_H=0.00123, W/T/L 22/29/4) |


**Reading.** No permuted-vs-original comparison is significant (smallest Holm p = 0.146 over 3 methods x 5 classifiers x 4 metrics). Under permutation the boundary arm remains significantly worse than RUS in G-mean for all 5 classifiers. MUS-CS is significantly better than RUS in G-mean for LR (+0.0006 (p_H=0.0355, W/T/L 25/15/15)) and RF (+0.0028 (p_H=0.000354, W/T/L 34/12/9)). In the original run only RF was significant (+0.0016 (p_H=0.0466, W/T/L 32/8/15)), so the significance of MUS-CS's very small advantage depends on the realisation. Row order changes the boundary-arm selections on 26-27 datasets, mostly datasets with exact duplicates, but not the conclusions.

## X3 - causal intervention on the boundary arm (25 folds)

safecap: fallback to standard MUS-BS in 124 of 1375 folds on 10 datasets (winequality_red_3_vs_5, poker_8_9_vs_5, abalone19, winequality_red_8_vs_6, winequality_red_8_vs_6_7, winequality_white_3_vs_7, winequality_red_4, abalone_20_vs_8_9_10, winequality_white_3_9_vs_5, led7digit_0_2_4_5_6_7_8_9_vs_1); mean number of capacity-holding minority instances 54.2; median Jaccard to the MUS-BS selection 0.882. nounsafe: never topped up (0 of 1375 folds); mean 9.4 unacceptable majority instances per fold; median Jaccard to MUS-BS 1.000.

| Classifier | Variant | Reference | G-mean | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|---|---|
| CART | safecap | MUS-BS | -0.0029 (p_H=0.0019, W/T/L 10/17/28) | +0.0000 (p_H=0.0131, W/T/L 25/23/7) | -0.0162 (p_H=3.93e-05, W/T/L 7/16/32) | -0.0029 (p_H=0.0012, W/T/L 9/17/29) |
| CART | safecap | RUS | -0.0372 (p_H=1e-06, W/T/L 10/5/40) | -0.0180 (p_H=0.00503, W/T/L 15/5/35) | -0.0291 (p_H=0.000279, W/T/L 18/3/34) | -0.0407 (p_H=1.87e-06, W/T/L 11/4/40) |
| CART | nounsafe | MUS-BS | +0.0000 (p_H=0.0146, W/T/L 22/23/10) | +0.0000 (p_H=0.0227, W/T/L 20/26/9) | +0.0000 (p_H=0.84, W/T/L 16/23/16) | +0.0000 (p_H=0.0323, W/T/L 22/23/10) |
| CART | nounsafe | RUS | -0.0156 (p_H=0.00145, W/T/L 17/4/34) | -0.0180 (p_H=0.00232, W/T/L 17/7/31) | +0.0009 (p_H=0.513, W/T/L 27/3/25) | -0.0129 (p_H=0.00136, W/T/L 18/3/34) |
| kNN | safecap | MUS-BS | +0.0000 (p_H=0.141, W/T/L 13/22/20) | +0.0018 (p_H=0.000539, W/T/L 30/17/8) | -0.0043 (p_H=8.22e-05, W/T/L 5/19/31) | +0.0000 (p_H=0.045, W/T/L 10/22/23) |
| kNN | safecap | RUS | -0.0689 (p_H=4.65e-07, W/T/L 7/5/43) | -0.0741 (p_H=2.95e-07, W/T/L 6/7/42) | +0.0015 (p_H=0.406, W/T/L 28/5/22) | -0.0688 (p_H=3.32e-07, W/T/L 9/9/37) |
| kNN | nounsafe | MUS-BS | +0.0000 (p_H=0.0159, W/T/L 21/27/7) | +0.0000 (p_H=0.000812, W/T/L 22/29/4) | +0.0000 (p_H=0.406, W/T/L 15/28/12) | +0.0000 (p_H=0.045, W/T/L 22/24/9) |
| kNN | nounsafe | RUS | -0.0410 (p_H=7.87e-07, W/T/L 6/6/43) | -0.0907 (p_H=4.21e-09, W/T/L 1/8/46) | +0.0436 (p_H=0.015, W/T/L 39/5/11) | -0.0393 (p_H=2.66e-07, W/T/L 7/9/39) |
| SVM | safecap | MUS-BS | +0.0000 (p_H=0.284, W/T/L 15/19/21) | +0.0009 (p_H=0.000268, W/T/L 27/23/5) | -0.0119 (p_H=7.34e-06, W/T/L 3/21/31) | -0.0021 (p_H=2.83e-05, W/T/L 2/25/28) |
| SVM | safecap | RUS | -0.0638 (p_H=1.71e-08, W/T/L 5/5/45) | -0.0440 (p_H=1.56e-06, W/T/L 6/10/39) | +0.0001 (p_H=0.366, W/T/L 26/7/22) | -0.0125 (p_H=2.41e-08, W/T/L 3/16/36) |
| SVM | nounsafe | MUS-BS | +0.0000 (p_H=0.045, W/T/L 20/28/7) | +0.0000 (p_H=0.00212, W/T/L 20/30/5) | +0.0000 (p_H=0.0958, W/T/L 9/28/18) | +0.0000 (p_H=0.0107, W/T/L 16/35/4) |
| SVM | nounsafe | RUS | -0.0400 (p_H=3.4e-07, W/T/L 9/6/40) | -0.0960 (p_H=1.16e-08, W/T/L 1/13/41) | +0.0557 (p_H=2.39e-05, W/T/L 40/7/8) | -0.0013 (p_H=0.000647, W/T/L 11/15/29) |
| LR | safecap | MUS-BS | +0.0000 (p_H=0.0816, W/T/L 13/18/24) | +0.0000 (p_H=0.00778, W/T/L 23/22/10) | -0.0031 (p_H=1.74e-05, W/T/L 4/21/30) | +0.0000 (p_H=0.0637, W/T/L 7/27/21) |
| LR | safecap | RUS | -0.0412 (p_H=1.13e-05, W/T/L 9/8/38) | -0.0517 (p_H=2.36e-05, W/T/L 7/10/38) | +0.0001 (p_H=0.621, W/T/L 25/8/22) | -0.0110 (p_H=0.000892, W/T/L 11/12/32) |
| LR | nounsafe | MUS-BS | +0.0003 (p_H=0.000227, W/T/L 26/25/4) | +0.0000 (p_H=5.69e-05, W/T/L 27/24/4) | +0.0000 (p_H=0.0376, W/T/L 9/25/21) | +0.0000 (p_H=0.535, W/T/L 13/32/10) |
| LR | nounsafe | RUS | -0.0258 (p_H=0.000425, W/T/L 12/10/33) | -0.0498 (p_H=1.88e-07, W/T/L 5/10/40) | +0.0409 (p_H=0.00109, W/T/L 38/8/9) | +0.0000 (p_H=0.321, W/T/L 18/14/23) |
| RF | safecap | MUS-BS | -0.0012 (p_H=0.00507, W/T/L 10/17/28) | +0.0022 (p_H=0.000505, W/T/L 29/17/9) | -0.0029 (p_H=0.000413, W/T/L 7/19/29) | -0.0002 (p_H=0.000346, W/T/L 5/25/25) |
| RF | safecap | RUS | -0.0465 (p_H=2.13e-06, W/T/L 11/5/39) | -0.0240 (p_H=5.26e-05, W/T/L 7/12/36) | -0.0029 (p_H=0.0187, W/T/L 24/3/28) | -0.0282 (p_H=1.18e-06, W/T/L 6/14/35) |
| RF | nounsafe | MUS-BS | +0.0000 (p_H=0.00698, W/T/L 21/24/10) | +0.0000 (p_H=0.00556, W/T/L 22/26/7) | +0.0000 (p_H=0.588, W/T/L 13/26/16) | +0.0000 (p_H=0.0219, W/T/L 17/33/5) |
| RF | nounsafe | RUS | -0.0067 (p_H=0.000393, W/T/L 15/7/33) | -0.0351 (p_H=2.23e-08, W/T/L 0/16/39) | +0.0062 (p_H=0.132, W/T/L 35/4/16) | -0.0083 (p_H=2.71e-05, W/T/L 8/14/33) |


Context: standard MUS-BS minus RUS (main run; unadjusted p, not part of the Holm family):

| Classifier | G-mean | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| CART | -0.0201 (p=3.68e-05, W/T/L 15/5/35) | -0.0267 (p=1.24e-05, W/T/L 12/7/36) | -0.0048 (p=0.118, W/T/L 24/3/28) | -0.0165 (p=3.68e-05, W/T/L 17/3/35) |
| kNN | -0.0583 (p=1.39e-07, W/T/L 6/5/44) | -0.1215 (p=8.1e-10, W/T/L 1/8/46) | +0.0372 (p=0.00831, W/T/L 38/5/12) | -0.0556 (p=1.59e-07, W/T/L 9/9/37) |
| SVM | -0.0522 (p=7.41e-09, W/T/L 5/5/45) | -0.1444 (p=1.89e-09, W/T/L 1/12/42) | +0.0557 (p=3.9e-06, W/T/L 41/7/7) | -0.0013 (p=5.74e-05, W/T/L 10/14/31) |
| LR | -0.0344 (p=4.66e-05, W/T/L 11/9/35) | -0.0800 (p=1.34e-08, W/T/L 4/10/41) | +0.0477 (p=0.000251, W/T/L 38/7/10) | -0.0001 (p=0.0806, W/T/L 17/12/26) |
| RF | -0.0190 (p=1.89e-05, W/T/L 14/5/36) | -0.0367 (p=1.17e-08, W/T/L 1/15/39) | +0.0051 (p=0.233, W/T/L 32/4/19) | -0.0188 (p=3.78e-06, W/T/L 8/14/33) |

**Reading.** In about half of the folds (49.9%) no majority instance is unsafe (median 1 per fold), so nounsafe changes nothing there. Where it does change the selection it helps. nounsafe is significantly better than standard MUS-BS in G-mean for all 5 classifiers: mean per-dataset differences CART +0.0089 (p_H=0.0146), kNN +0.0085 (p_H=0.0159), SVM +0.0062 (p_H=0.045), LR +0.0101 (p_H=0.000227), RF +0.0083 (p_H=0.00698). Yet it remains significantly worse than RUS in G-mean and sensitivity for every classifier. Its mean G-mean gap to RUS CART -0.0360, kNN -0.0823, SVM -0.0698, LR -0.0373, RF -0.0489 compares with CART -0.0450, kNN -0.0908, SVM -0.0760, LR -0.0474, RF -0.0572 for standard MUS-BS. safecap (capacities only for safe/borderline minority instances) raises sensitivity slightly against MUS-BS (Holm-significant for all 5 classifiers, median at most +0.0022) but lowers specificity. Its mean G-mean change is negative for every classifier (CART -0.0308, kNN -0.0149, SVM -0.0249, LR -0.0277, RF -0.0355), Holm-significant for CART and RF. It remains significantly worse than RUS for every classifier. **Conclusion:** anchoring rare/outlier minority instances is not what causes the sensitivity loss; removing their anchors does not help. Matching to unsafe majority instances causes a small, significant part of it, but most of the deficit remains after both interventions. This fits X1, where most of the loss for LR, SVM and RF disappears once the threshold is re-placed.

## X4 - spatially balanced baselines LPM and KSRUS (25 folds)

Validation of the LPM2 implementation on synthetic data (lpm_validation.csv): exact sample size in 720/720 runs (including heavily duplicated points). Empirical inclusion probabilities over 4000 seeds (n=60, m=12, target 0.2000) lie within 0.1827-0.2137 (uniform, chi-square p = 0.396) and 0.1867-0.2110 (clustered, p = 0.996). Coverage error is lower than RUS in 94-100% of 100 synthetic populations for every setting (uniform/clustered, d = 2/8), and the Voronoi spatial-balance index is lower than RUS in 90-100%. MUS-CS has an even lower CE than LPM2 in 2-D (LPM2 lower in only 19-21%), but a worse spatial balance (LPM2 lower in 66-84%).

| Classifier | Method | G-mean vs RUS | G-mean vs MUS-CS | AUC vs RUS | AUC vs MUS-CS |
|---|---|---|---|---|---|
| CART | LPM | +0.0013 (p_H=1, W/T/L 28/6/21) | +0.0000 (p_H=1, W/T/L 22/9/24) | +0.0013 (p_H=1, W/T/L 28/6/21) | +0.0000 (p_H=1, W/T/L 22/10/23) |
| CART | KSRUS | +0.0001 (p_H=1, W/T/L 24/8/23) | +0.0002 (p_H=1, W/T/L 23/10/22) | +0.0000 (p_H=1, W/T/L 24/8/23) | +0.0000 (p_H=1, W/T/L 24/7/24) |
| kNN | LPM | +0.0020 (p_H=0.664, W/T/L 28/8/19) | +0.0000 (p_H=1, W/T/L 25/10/20) | +0.0023 (p_H=0.000636, W/T/L 31/18/6) | +0.0000 (p_H=1, W/T/L 14/24/17) |
| kNN | KSRUS | +0.0000 (p_H=1, W/T/L 21/14/20) | +0.0000 (p_H=0.612, W/T/L 22/10/23) | +0.0000 (p_H=1, W/T/L 19/17/19) | -0.0023 (p_H=0.000432, W/T/L 8/13/34) |
| SVM | LPM | +0.0001 (p_H=0.518, W/T/L 23/16/16) | +0.0000 (p_H=1, W/T/L 23/11/21) | +0.0005 (p_H=0.000606, W/T/L 24/28/3) | +0.0000 (p_H=0.737, W/T/L 15/26/14) |
| SVM | KSRUS | +0.0000 (p_H=1, W/T/L 22/13/20) | -0.0001 (p_H=1, W/T/L 23/9/23) | +0.0001 (p_H=0.32, W/T/L 19/25/11) | -0.0002 (p_H=0.32, W/T/L 11/23/21) |
| LR | LPM | +0.0013 (p_H=0.032, W/T/L 29/11/15) | +0.0000 (p_H=0.292, W/T/L 25/13/17) | +0.0008 (p_H=0.0129, W/T/L 23/26/6) | -0.0001 (p_H=0.153, W/T/L 11/26/18) |
| LR | KSRUS | +0.0005 (p_H=0.115, W/T/L 26/14/15) | +0.0000 (p_H=0.583, W/T/L 23/13/19) | +0.0003 (p_H=0.153, W/T/L 21/23/11) | -0.0005 (p_H=0.0129, W/T/L 8/24/23) |
| RF | LPM | +0.0013 (p_H=0.152, W/T/L 31/10/14) | -0.0003 (p_H=1, W/T/L 18/15/22) | +0.0005 (p_H=0.00897, W/T/L 23/25/7) | +0.0000 (p_H=0.399, W/T/L 13/30/12) |
| RF | KSRUS | +0.0007 (p_H=0.194, W/T/L 26/13/16) | -0.0003 (p_H=1, W/T/L 19/13/23) | +0.0000 (p_H=0.291, W/T/L 19/27/9) | -0.0003 (p_H=0.0245, W/T/L 7/30/18) |


Selection diagnostics on the benchmark (per-dataset means over 25 folds; CE = coverage error, BP = boundary proximity, both as in the mechanisms pipeline; SB = Voronoi spatial balance, lower = more balanced; Holm over the 5 comparisons per diagnostic):

| Diagnostic | Method | Reference | median method | median reference | datasets method lower | p_Holm |
|---|---|---|---|---|---|---|
| CE | LPM | RUS | 1.6096 | 1.8142 | 55/55 | 5.54e-10 |
| CE | LPM | MUS-CS | 1.6096 | 1.5637 | 8/55 | 2.05e-07 |
| CE | KSRUS | RUS | 1.7389 | 1.8142 | 55/55 | 5.54e-10 |
| CE | MUS-CS | RUS | 1.5637 | 1.8142 | 55/55 | 5.54e-10 |
| CE | LPM | KSRUS | 1.6096 | 1.7389 | 54/55 | 5.54e-10 |
| BP | LPM | RUS | 1.0004 | 0.9987 | 27/55 | 0.524 |
| BP | LPM | MUS-CS | 1.0004 | 1.0172 | 39/55 | 3.03e-05 |
| BP | KSRUS | RUS | 0.9984 | 0.9987 | 33/55 | 0.194 |
| BP | MUS-CS | RUS | 1.0172 | 0.9987 | 17/55 | 5.48e-05 |
| BP | LPM | KSRUS | 1.0004 | 0.9984 | 19/55 | 0.0199 |
| SB | LPM | RUS | 0.2326 | 0.4561 | 55/55 | 5.54e-10 |
| SB | LPM | MUS-CS | 0.2326 | 0.2879 | 47/55 | 8.73e-07 |
| SB | KSRUS | RUS | 0.3200 | 0.4561 | 55/55 | 5.54e-10 |
| SB | MUS-CS | RUS | 0.2879 | 0.4561 | 52/55 | 5.54e-10 |
| SB | LPM | KSRUS | 0.2326 | 0.3200 | 51/55 | 3.97e-09 |


**Reading.** LPM is indistinguishable from MUS-CS (significant cells: none; largest |median difference| 0.0003). It is marginally better than RUS (significant: kNN auc, SVM auc, LR gmean, LR auc, RF auc; largest |median| 0.0023). KSRUS is indistinguishable from RUS (significant: none). It differs from MUS-CS only slightly, in AUC (kNN auc, LR auc, RF auc; largest |median| 0.0023). Coverage ordering on the benchmark: MUS-CS has the lowest CE (LPM lower than MUS-CS on only 8/55 datasets), then LPM, KSRUS and RUS (each of LPM, KSRUS and MUS-CS is lower than RUS on 55/55 datasets). LPM has the best spatial balance. So the coverage arm behaves like an established spatially balanced design: it matches LPM in classification performance and is slightly ahead of it in coverage error.

## X5 - ensembles of T = 10 subsets (25 folds)

| Classifier | Sampler | Ens-single G-mean | Ens-single AUC | Ens-RUS ens G-mean | Ens-RUS ens AUC | median SD single G-mean | median SD single AUC |
|---|---|---|---|---|---|---|---|
| CART | RUS | +0.0232 (p_H=1.15e-08, W/T/L 46/5/4) | +0.0635 (p_H=3.42e-10, W/T/L 53/2/0) | - | - | 0.0393 | 0.0393 |
| CART | MUS-CS | +0.0221 (p_H=1.04e-09, W/T/L 49/4/2) | +0.0669 (p_H=3.42e-10, W/T/L 52/3/0) | +0.0000 (p_H=0.907, W/T/L 20/11/24) | -0.0006 (p_H=0.117, W/T/L 13/16/26) | 0.0365 | 0.0348 |
| CART | LPM | +0.0214 (p_H=1.15e-08, W/T/L 46/4/5) | +0.0623 (p_H=3.42e-10, W/T/L 52/3/0) | +0.0000 (p_H=0.907, W/T/L 23/9/23) | -0.0000 (p_H=0.53, W/T/L 15/21/19) | 0.0357 | 0.0353 |
| kNN | RUS | +0.0079 (p_H=0.000442, W/T/L 37/8/10) | +0.0173 (p_H=7.09e-10, W/T/L 46/9/0) | - | - | 0.0235 | 0.0149 |
| kNN | MUS-CS | +0.0001 (p_H=0.37, W/T/L 25/11/19) | +0.0093 (p_H=1.45e-09, W/T/L 40/14/1) | -0.0020 (p_H=0.00299, W/T/L 12/12/31) | -0.0001 (p_H=0.246, W/T/L 13/23/19) | 0.0187 | 0.0112 |
| kNN | LPM | +0.0019 (p_H=0.0904, W/T/L 29/9/17) | +0.0102 (p_H=1.45e-09, W/T/L 44/10/1) | +0.0000 (p_H=0.741, W/T/L 18/19/18) | +0.0000 (p_H=0.272, W/T/L 13/23/19) | 0.0197 | 0.0114 |
| SVM | RUS | +0.0016 (p_H=0.00201, W/T/L 31/14/10) | +0.0022 (p_H=2.32e-06, W/T/L 31/22/2) | - | - | 0.0153 | 0.0068 |
| SVM | MUS-CS | +0.0013 (p_H=0.00201, W/T/L 29/16/10) | +0.0006 (p_H=1.58e-05, W/T/L 21/30/4) | -0.0002 (p_H=0.509, W/T/L 19/13/23) | +0.0000 (p_H=1, W/T/L 12/29/14) | 0.0109 | 0.0035 |
| SVM | LPM | +0.0015 (p_H=0.0081, W/T/L 31/12/12) | +0.0004 (p_H=1.49e-05, W/T/L 22/29/4) | +0.0000 (p_H=0.595, W/T/L 17/20/18) | +0.0000 (p_H=1, W/T/L 9/36/10) | 0.0114 | 0.0041 |
| LR | RUS | +0.0008 (p_H=0.0316, W/T/L 27/15/13) | +0.0015 (p_H=7.92e-05, W/T/L 33/18/4) | - | - | 0.0170 | 0.0070 |
| LR | MUS-CS | +0.0007 (p_H=0.0268, W/T/L 25/19/11) | +0.0001 (p_H=0.0202, W/T/L 18/29/8) | +0.0008 (p_H=0.0817, W/T/L 27/14/14) | +0.0000 (p_H=0.436, W/T/L 16/27/12) | 0.0111 | 0.0044 |
| LR | LPM | +0.0003 (p_H=0.0316, W/T/L 24/20/11) | +0.0004 (p_H=0.000468, W/T/L 20/31/4) | +0.0005 (p_H=0.0817, W/T/L 24/16/15) | +0.0000 (p_H=0.208, W/T/L 10/37/8) | 0.0108 | 0.0040 |
| RF | RUS | +0.0071 (p_H=4.92e-08, W/T/L 43/8/4) | +0.0038 (p_H=1.11e-09, W/T/L 37/18/0) | - | - | 0.0226 | 0.0096 |
| RF | MUS-CS | +0.0050 (p_H=1.82e-09, W/T/L 40/15/0) | +0.0038 (p_H=1.11e-09, W/T/L 36/19/0) | +0.0007 (p_H=0.118, W/T/L 25/17/13) | +0.0000 (p_H=0.23, W/T/L 12/32/11) | 0.0182 | 0.0089 |
| RF | LPM | +0.0044 (p_H=2.34e-07, W/T/L 38/13/4) | +0.0030 (p_H=1.11e-09, W/T/L 35/20/0) | +0.0004 (p_H=0.118, W/T/L 24/19/12) | +0.0000 (p_H=0.18, W/T/L 15/32/8) | 0.0173 | 0.0078 |


Across-seed SD of a single subset (SD over the 10 members per fold, averaged per dataset; lower = more stable; W = method has the larger SD; Holm over the 3 pairs per classifier x metric):

| Classifier | Metric | Pair | median SD method | median SD reference | median diff | W/T/L | p_Holm |
|---|---|---|---|---|---|---|---|
| CART | gmean | MUS-CS vs RUS | 0.0365 | 0.0393 | -0.0013 | 13/14/28 | 0.11 |
| CART | gmean | LPM vs RUS | 0.0357 | 0.0393 | -0.0006 | 18/12/25 | 0.439 |
| CART | gmean | MUS-CS vs LPM | 0.0365 | 0.0357 | -0.0002 | 15/17/23 | 0.439 |
| CART | auc | MUS-CS vs RUS | 0.0348 | 0.0393 | -0.0023 | 8/15/32 | 0.00032 |
| CART | auc | LPM vs RUS | 0.0353 | 0.0393 | -0.0015 | 13/11/31 | 0.0036 |
| CART | auc | MUS-CS vs LPM | 0.0348 | 0.0353 | -0.0004 | 13/18/24 | 0.0697 |
| kNN | gmean | MUS-CS vs RUS | 0.0187 | 0.0235 | -0.0044 | 3/7/45 | 3.93e-08 |
| kNN | gmean | LPM vs RUS | 0.0197 | 0.0235 | -0.0041 | 4/8/43 | 9.15e-08 |
| kNN | gmean | MUS-CS vs LPM | 0.0187 | 0.0197 | -0.0002 | 8/24/23 | 0.00962 |
| kNN | auc | MUS-CS vs RUS | 0.0112 | 0.0149 | -0.0030 | 2/14/39 | 1.49e-08 |
| kNN | auc | LPM vs RUS | 0.0114 | 0.0149 | -0.0024 | 2/15/38 | 2e-08 |
| kNN | auc | MUS-CS vs LPM | 0.0112 | 0.0114 | -0.0000 | 7/37/11 | 0.546 |
| SVM | gmean | MUS-CS vs RUS | 0.0109 | 0.0153 | -0.0045 | 1/11/43 | 2.65e-09 |
| SVM | gmean | LPM vs RUS | 0.0114 | 0.0153 | -0.0042 | 1/9/45 | 2.65e-09 |
| SVM | gmean | MUS-CS vs LPM | 0.0109 | 0.0114 | -0.0002 | 12/25/18 | 0.577 |
| SVM | auc | MUS-CS vs RUS | 0.0035 | 0.0068 | -0.0028 | 0/22/33 | 1.01e-09 |
| SVM | auc | LPM vs RUS | 0.0041 | 0.0068 | -0.0025 | 0/23/32 | 9.89e-10 |
| SVM | auc | MUS-CS vs LPM | 0.0035 | 0.0041 | -0.0000 | 8/38/9 | 0.451 |
| LR | gmean | MUS-CS vs RUS | 0.0111 | 0.0170 | -0.0047 | 2/9/44 | 1.38e-08 |
| LR | gmean | LPM vs RUS | 0.0108 | 0.0170 | -0.0054 | 2/9/44 | 5.51e-09 |
| LR | gmean | MUS-CS vs LPM | 0.0111 | 0.0108 | +0.0004 | 21/25/9 | 0.0141 |
| LR | auc | MUS-CS vs RUS | 0.0044 | 0.0070 | -0.0027 | 2/15/38 | 7.33e-09 |
| LR | auc | LPM vs RUS | 0.0040 | 0.0070 | -0.0028 | 0/13/42 | 4.88e-10 |
| LR | auc | MUS-CS vs LPM | 0.0044 | 0.0040 | +0.0001 | 15/35/5 | 0.00302 |
| RF | gmean | MUS-CS vs RUS | 0.0182 | 0.0226 | -0.0011 | 7/18/30 | 8.24e-05 |
| RF | gmean | LPM vs RUS | 0.0173 | 0.0226 | -0.0018 | 8/15/32 | 0.000271 |
| RF | gmean | MUS-CS vs LPM | 0.0182 | 0.0173 | +0.0002 | 20/25/10 | 0.12 |
| RF | auc | MUS-CS vs RUS | 0.0089 | 0.0096 | -0.0012 | 0/27/28 | 1.38e-08 |
| RF | auc | LPM vs RUS | 0.0078 | 0.0096 | -0.0019 | 0/25/30 | 1.38e-08 |
| RF | auc | MUS-CS vs LPM | 0.0089 | 0.0078 | +0.0000 | 9/37/9 | 0.883 |


**Reading.** Ensembling improves on a single subset for all three samplers and all classifiers in AUC and, except kNN MUS-CS, kNN LPM, in G-mean. The largest gains are for CART (G-mean about +0.02, AUC about +0.06). MUS-CS and LPM ensembles are not better than RUS ensembles: the only significant difference is kNN MUS-CS gmean (-0.0020), which favours RUS. A single MUS-CS or LPM subset is more stable across seeds than a single RUS subset: their SD is significantly lower for kNN, SVM, LR and RF in both metrics and for CART in AUC (CART G-mean n.s.). MUS-CS and LPM differ by at most 0.0004 in median SD (Holm-significant in 3 of 10 cells, in both directions: kNN gmean -0.0002, LR gmean +0.0004, LR auc +0.0001). The coverage arm's practical benefit over RUS is therefore lower seed variance of a single subset, and it disappears once subsets are averaged.

## X6 - exact duplicates (25 folds)

29 of 55 datasets contain exact duplicate rows (identical raw feature vector and label; NaN treated as equal): 6622 duplicate rows in total, median 69 per affected dataset (max 1235, kddcup_rootkit_imap_vs_back); 122 of them are minority rows. 4 datasets contain cross-class duplicates (same feature vector with both labels): flare_f, haberman, led7digit_0_2_4_5_6_7_8_9_vs_1, page_blocks0 (42 groups, 214 rows); these were kept. After deduplication (first occurrence kept), 5x5 stratified folds were regenerated with the same seeds and NONE plus the 8 balancing samplers were rerun on these datasets. The 26 duplicate-free datasets are taken from the main results. Per-dataset counts: x6_duplicate_counts.csv.

| Classifier | Method | G-mean original | G-mean dedup | AUC original | AUC dedup |
|---|---|---|---|---|---|
| CART | MUS-BS | -0.0201 (p_H=0.000111, W/T/L 15/5/35) | -0.0354 (p_H=4.56e-05, W/T/L 13/5/37) | -0.0165 (p_H=0.000111, W/T/L 17/3/35) | -0.0333 (p_H=6.12e-05, W/T/L 14/4/37) |
| CART | MUS-BO | -0.0266 (p_H=0.000111, W/T/L 14/6/35) | -0.0382 (p_H=3.6e-05, W/T/L 13/4/38) | -0.0284 (p_H=0.000111, W/T/L 16/5/34) | -0.0355 (p_H=6.12e-05, W/T/L 13/4/38) |
| CART | MUS-CS | +0.0009 (p_H=0.583, W/T/L 27/9/19) | +0.0001 (p_H=0.697, W/T/L 26/8/21) | +0.0024 (p_H=0.305, W/T/L 28/9/18) | +0.0010 (p_H=0.428, W/T/L 28/8/19) |
| kNN | MUS-BS | -0.0583 (p_H=4.18e-07, W/T/L 6/5/44) | -0.0604 (p_H=8.05e-07, W/T/L 8/6/41) | -0.0556 (p_H=3.19e-07, W/T/L 9/9/37) | -0.0531 (p_H=3.34e-07, W/T/L 8/10/37) |
| kNN | MUS-BO | -0.0594 (p_H=4.18e-07, W/T/L 6/5/44) | -0.0594 (p_H=8.05e-07, W/T/L 7/7/41) | -0.0556 (p_H=2.4e-07, W/T/L 8/9/38) | -0.0543 (p_H=2.4e-07, W/T/L 7/10/38) |
| kNN | MUS-CS | +0.0025 (p_H=0.0594, W/T/L 30/10/15) | +0.0009 (p_H=0.207, W/T/L 27/11/17) | +0.0022 (p_H=0.00115, W/T/L 32/14/9) | +0.0013 (p_H=0.0096, W/T/L 29/14/12) |
| SVM | MUS-BS | -0.0522 (p_H=1.49e-08, W/T/L 5/5/45) | -0.0406 (p_H=3.14e-08, W/T/L 6/6/43) | -0.0013 (p_H=0.000115, W/T/L 10/14/31) | -0.0016 (p_H=0.000152, W/T/L 10/14/31) |
| SVM | MUS-BO | -0.0521 (p_H=1.49e-08, W/T/L 4/6/45) | -0.0467 (p_H=3.14e-08, W/T/L 6/5/44) | -0.0032 (p_H=3e-05, W/T/L 9/15/31) | -0.0021 (p_H=0.000152, W/T/L 10/13/32) |
| SVM | MUS-CS | +0.0009 (p_H=0.446, W/T/L 27/9/19) | +0.0016 (p_H=0.0117, W/T/L 32/11/12) | +0.0003 (p_H=0.00206, W/T/L 24/23/8) | +0.0002 (p_H=0.00258, W/T/L 23/24/8) |
| LR | MUS-BS | -0.0344 (p_H=9.32e-05, W/T/L 11/9/35) | -0.0322 (p_H=0.000173, W/T/L 12/9/34) | -0.0001 (p_H=0.129, W/T/L 17/12/26) | +0.0000 (p_H=0.15, W/T/L 18/12/25) |
| LR | MUS-BO | -0.0251 (p_H=6.47e-05, W/T/L 11/8/36) | -0.0384 (p_H=0.000173, W/T/L 12/8/35) | -0.0003 (p_H=0.129, W/T/L 17/12/26) | -0.0001 (p_H=0.15, W/T/L 18/13/24) |
| LR | MUS-CS | +0.0005 (p_H=0.0988, W/T/L 23/17/15) | +0.0013 (p_H=0.00507, W/T/L 28/14/13) | +0.0010 (p_H=0.00048, W/T/L 27/21/7) | +0.0010 (p_H=0.000496, W/T/L 28/20/7) |
| RF | MUS-BS | -0.0190 (p_H=5.47e-05, W/T/L 14/5/36) | -0.0255 (p_H=1.85e-05, W/T/L 13/5/37) | -0.0188 (p_H=1.09e-05, W/T/L 8/14/33) | -0.0072 (p_H=1.11e-05, W/T/L 8/15/32) |
| RF | MUS-BO | -0.0288 (p_H=5.47e-05, W/T/L 13/5/37) | -0.0236 (p_H=2.14e-05, W/T/L 14/5/36) | -0.0083 (p_H=1.09e-05, W/T/L 8/14/33) | -0.0074 (p_H=8.05e-06, W/T/L 7/15/33) |
| RF | MUS-CS | +0.0016 (p_H=0.0466, W/T/L 32/8/15) | +0.0027 (p_H=0.00663, W/T/L 33/9/13) | +0.0002 (p_H=0.00304, W/T/L 20/29/6) | +0.0003 (p_H=0.000201, W/T/L 24/27/4) |


**Reading.** The boundary-arm conclusions are unchanged: MUS-BS and MUS-BO are significantly worse than RUS in G-mean for all 5 classifiers on the deduplicated data, as on the original data. In AUC they are significantly worse for CART, kNN, SVM, RF (MUS-BS) and CART, kNN, SVM, RF (MUS-BO); LR stays non-significant. For the coverage arm the significance pattern moves. On the original data MUS-CS vs RUS is Holm-significant in G-mean only for RF. On the deduplicated data it is significant for SVM, LR, RF. All of these median gains are at most +0.003, far inside the 0.01 ROPE used in the paper. The equivalence reading of the coverage arm stands, but "no significant difference" should be stated as "a very small, sometimes significant advantage".

## Artifacts

- experiments_report.md - this report
- `extra_samplers.py` - LPM2, KSRUS, PermutedSampler, SafeCapMUSBS, NoUnsafeMUSBS (imbalanced-learn compatible, sample_indices_) + CE/BP/SB helpers
- `referee_runner.py` - runner for X1-X6 (reuses bench_runner; file-claim work queue, 20 shards)
- `referee_analysis.py` - analysis: per-dataset means, Wilcoxon zsplit + Holm, W/T/L, ranks, LaTeX
- `cfg_referee.json` - run configuration (X1 n_folds = 15, chunk sizes, input paths)
- `lpm_validation.py` - synthetic validation of LPM2/KSRUS
- `lpm_validation.csv` - validation results
- `x1_perfold.parquet` - X1 per-fold results (99,000 rows: 55 x 15 folds x 8 samplers x 5 classifiers x 3 variants; chosen threshold/params, inner G-means)
- `x1_inner_grid.parquet` - X1 inner-CV G-mean of every grid point
- `x1_summary.csv` - X1 MUS vs RUS tests per variant x classifier x metric
- `x1_ranks.csv` - X1 average ranks of the 8 balancing samplers
- `x1_variant_effects.csv` - X1 thr-adjusted/tuned minus default per sampler
- `x1_choices.csv` - X1 share of moved thresholds / default kept by tuning
- `x1_sanity.json` - X1 default-vs-main reproduction check
- `x1_table.tex` - LaTeX table X1
- `x2_perfold.parquet` - X2 per-fold results incl. Jaccard, chance Jaccard, round-1 pair Jaccard
- `x2_summary.csv` - X2 tests + Jaccard summary
- `x3_perfold.parquet` - X3 per-fold results incl. fallback/top-up flags, NS typology counts
- `x3_summary.csv` - X3 tests + flags
- `x3_table.tex` - LaTeX table X3
- `x4_perfold.parquet` - X4 per-fold results incl. CE/BP/SB of LPM, KSRUS, RUS, MUS-CS
- `x4_summary.csv` - X4 tests + coverage diagnostics tests
- `x5_perfold.parquet` - X5 per-fold ensemble results + member G-mean/AUC (gm_m0..9, auc_m0..9)
- `x5_summary.csv` - X5 tests + median single-subset SDs
- `x4x5_tables.tex` - LaTeX tables X4 and X5
- `x6_duplicate_counts.csv` - per-dataset exact and cross-class duplicate counts
- `x6_perfold.parquet` - X6 per-fold results on the 29 deduplicated datasets
- `x6_summary.csv` - X6 tests (original vs deduplicated) + ranks
- `x6_table.tex` - LaTeX table X6
- `dedup_datasets.joblib` - deduplicated datasets (with orig_rows)
- `dedup_folds.joblib` - regenerated 5x5 folds of the deduplicated datasets

## Runtime

2942 tasks (26,875 units) on 20 shard processes, about 145 min wall time; mean time per unit X1 13.3 s, X5 14.2 s (under load).
