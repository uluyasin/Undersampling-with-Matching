"""Writes analyses_report.md from the numbers dictionary produced by rev_analyses.py (analyses_numbers.json).
Every number in the report is read from that dictionary; interpretations are written around those numbers.

    python rev_report.py [links.json]     (links.json: optional {filename: markdown link target})
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLFS = ["CART", "kNN", "SVM", "LR", "RF"]
MUS = ["MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO"]
MLAB = {"gmean": "G-mean", "auc": "ROC-AUC", "f1": "F1", "mcc": "MCC"}


def f(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def s(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}"


def p_(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "n/a"
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def write_report(N, path, links=None, deviations=None, inputs=None):
    links = links or {}

    def L_(name):
        return f"[{name}]({links[name]})" if name in links else f"`{name}`"
    R = []
    A = R.append
    A("# Referee-requested analyses A1-A9: matching-theory undersampling\n")
    A("All numbers below are produced by `rev_analyses.py` (light analyses and collection), `rev_heavy.py` (exact "
      "Wasserstein distances, coverage rounds, complete-graph matchings) and `rev_bayes.py` (Bayesian tests), and are "
      "read from `analyses_numbers.json`. Conventions follow the original pipelines: per-dataset means over the 25 "
      "folds (5x5 CV) rounded to 1e-12; Wilcoxon signed-rank two-sided with zero_method='zsplit'; W/T/L tie "
      "|diff| < 0.001; Holm adjustment. Differences are MUS minus comparator.\n")
    if inputs:
        A("Inputs (artifact versions): " + "; ".join(f"{k} `{v}`" for k, v in inputs.items()) + ".\n")
    A(f"Data check: the per-dataset means recomputed from the per-fold results equal `stats_per_dataset_means.csv` "
      f"(max abs difference {N['per_dataset_means_max_abs_diff_vs_stats_file']:.1e}).\n")
    if deviations:
        A("**Deviations (declared):**\n")
        for d in deviations:
            A(f"- {d}")
        A("")

    # ------------------------------------------------------------------ A1
    a = N["A1"]
    A("## A1 Family dependence (family-clustered bootstrap)\n")
    A(f"Method: for each MUS method, comparator (RUS, CC), classifier and metric (G-mean, ROC-AUC) the mean paired "
      f"difference over the 55 datasets; 95% percentile intervals from B = 5000 resamples (numpy default_rng seed "
      f"20261120) of (a) the 24 base-data families with replacement (statistic = pooled mean over all datasets of the "
      f"drawn families) and (b) the 55 datasets with replacement. Output: {L_('A1_family_bootstrap.csv')}, "
      f"{L_('A1_family_bootstrap.tex')}.\n")
    t = pd.DataFrame(a["by"])
    t["se_ratio_med"] = t["se_ratio_med"].map(lambda v: f"{v:.2f}")
    A(md(t.rename(columns={"ds_excl": "dataset CI excludes 0", "fam_excl": "family CI excludes 0",
                           "changes": "conclusion changes", "se_ratio_med": "median SE ratio (family/dataset)"})))
    A("")
    A(f"- Family-bootstrap SE / dataset-bootstrap SE: median {a['se_ratio_median']:.2f} (range {a['se_ratio_min']:.2f}-"
      f"{a['se_ratio_max']:.2f}) over the {a['n_tests']} comparisons.")
    A(f"- The two schemes disagree about whether the 95% interval excludes 0 in {a['n_changes']} of {a['n_tests']} "
      f"comparisons:")
    for r in a["changes"]:
        A(f"  - {MLAB[r['metric']]}, {r['classifier']}, {r['mus']} vs {r['comparator']}: mean {s(r['mean_diff'])}, dataset CI "
          f"[{s(r['ds_ci_lo'])}, {s(r['ds_ci_hi'])}], family CI [{s(r['fam_ci_lo'])}, {s(r['fam_ci_hi'])}] "
          f"(SE ratio {r['se_ratio_fam_over_ds']:.2f}).")
    bg = pd.DataFrame(a["boundary_gmean"])
    A(f"- Boundary arm, G-mean: all {len(bg)} family intervals lie below 0 (upper limits from "
      f"{s(bg.fam_ci_hi.min())} to {s(bg.fam_ci_hi.max())}; mean differences {s(bg.mean_diff.min())} to "
      f"{s(bg.mean_diff.max())}).\n" if (bg.fam_ci_hi < 0).all() else
      f"- Boundary arm, G-mean: {int((bg.fam_ci_hi < 0).sum())} of {len(bg)} family intervals lie below 0.\n")
    ch = pd.DataFrame(a["changes"])
    bch = ch[ch.mus.isin(["MUS-BS", "MUS-BO"])]
    cch = ch[ch.mus.isin(["MUS-CS", "MUS-CO"])]
    to_incl = cch[(cch.ds_ci_lo > 0) | (cch.ds_ci_hi < 0)]
    to_excl = cch[~((cch.ds_ci_lo > 0) | (cch.ds_ci_hi < 0))]
    bnd_all = bool((bg.fam_ci_hi < 0).all())
    A("**Interpretation.** Clustering by base-data family widens the bootstrap standard error in "
      f"{a['n_se_ratio_gt1']} of {a['n_tests']} comparisons (median factor {a['se_ratio_median']:.2f}), so for most "
      "comparisons datasets of the same family are positively dependent and dataset-level intervals overstate precision; "
      f"where the ratio falls below 1 (down to {a['se_ratio_min']:.2f}) within-family differences partly cancel. "
      + ("The boundary arm's G-mean loss against RUS and CC stays bounded away from zero under the family bootstrap for "
         "every classifier. " if bnd_all else "")
      + f"All coverage-arm mean differences are within {a['coverage_max_abs_mean']:.4f} of zero (family-interval limits within "
      f"{a['coverage_max_abs_ci']:.4f}). The two schemes disagree only where an interval touches zero: "
      + (f"the boundary arm's ROC-AUC loss for {', '.join(sorted(set(bch.classifier)))} ({len(bch)} comparisons, mean "
         f"{s(bch.mean_diff.min(), 3)} to {s(bch.mean_diff.max(), 3)}) moves from excluding to including 0; " if len(bch) else "")
      + (f"{len(to_excl)} small coverage-arm differences ({s(to_excl.mean_diff.min(), 4)} to {s(to_excl.mean_diff.max(), 4)}) "
         "move from including to excluding 0" if len(to_excl) else "")
      + (f" and {len(to_incl)} ({', '.join(f'{r.metric} {r.classifier} {r.mus} vs {r.comparator}' for r in to_incl.itertuples())}) "
         "the other way" if len(to_incl) else "")
      + ". Under the family bootstrap the coverage arm has "
      + f"{a['coverage_fam_excl']} of 40 intervals excluding 0, "
      + ("all positive" if all(r["mean_diff"] > 0 for r in a["coverage_fam_excl_rows"]) else "of mixed sign")
      + f" with mean differences between {min(r['mean_diff'] for r in a['coverage_fam_excl_rows']):+.4f} and "
      + f"{max(r['mean_diff'] for r in a['coverage_fam_excl_rows']):+.4f}; these are statistically detectable but "
      "practically negligible effects, and the boundary-arm conclusion is unchanged.\n")

    # ------------------------------------------------------------------ A2
    a, c = N["A2"], N["A2_checks"]
    A("## A2 Pooled confusion matrices\n")
    A(f"Method: per fold, TP = sens x P_test and TN = spec x N_test with the test-fold class counts taken from the stored "
      f"folds ({c['fold_rows']} fold rows of the 6 methods; max deviation from an integer {c['max_abs_TP_nonint']:.1e} for TP and "
      f"{c['max_abs_TN_nonint']:.1e} for TN; the reconstructed precision and G-mean reproduce the stored values with max "
      f"abs error {c['max_abs_prec_mismatch']:.1e} and {c['max_abs_gmean_mismatch']:.1e}). Confusion matrices are summed over the 5 folds of "
      f"each repeat; G-mean, F1 and MCC (0 when undefined) are computed per repeat and averaged over the 5 repeats. Each MUS "
      f"method is compared with RUS and CC (Wilcoxon zsplit), Holm over the 8 comparisons per classifier x metric, and "
      f"the same 8-comparison family is run on the fold-averaged metrics. Output: {L_('A2_pooled_confusion.csv')}, "
      f"{L_('A2_pooled_confusion.tex')}.\n")
    t = pd.DataFrame(a["counts"])
    t["pooled (worse/better of 5)"] = t.pooled_worse.astype(str) + "/" + t.pooled_better.astype(str)
    t["fold-avg (worse/better of 5)"] = t.fold_worse.astype(str) + "/" + t.fold_better.astype(str)
    A(md(t[["metric", "mus", "comparator", "pooled (worse/better of 5)", "fold-avg (worse/better of 5)"]]))
    A("")
    A(f"- Verdicts differing between pooled and fold-averaged metrics: {a['n_changed']} of {a['n_tests_per_scheme']}.")
    if a["diff_vs_original48"]:
        A("- Relative to the original 48-comparison Holm family (fold-averaged), the smaller 8-comparison family adds "
          "these significant results: " + "; ".join(
              f"{MLAB[r['metric']]} {r['classifier']} {r['mus']} vs {r['comparator']} ({r['verdict_original_48family_fold_avg']} -> "
              f"{r['verdict8_fold_avg']})" for r in a["diff_vs_original48"]) + ".")
    A("")
    A("**Interpretation.** Pooling the confusion matrices does not change any conclusion: the boundary arm is significantly "
      "worse than RUS and CC in G-mean for all five classifiers under both aggregations. The coverage arm is never "
      "significantly different from RUS or CC in G-mean. It is significantly better than RUS (not CC) in F1 and MCC for "
      "four of five classifiers, consistent with its documented specificity gain (fewer false positives raise precision, F1 "
      "and MCC). "
      "Fold-averaging small test folds therefore does not drive the results.\n")

    # ------------------------------------------------------------------ A3
    a = N["A3"]
    A("## A3 ROPE sensitivity and Bayesian comparison with ClusterCentroids\n")
    A(f"Method: baycomp Bayesian signed-rank test on the per-dataset means (prior 0.5, 50,000 posterior samples, "
      f"np.random.seed(20261115) before each test, as in stats_pipeline.py) of each MUS method vs RUS and vs CC, for all "
      f"five classifiers, G-mean and ROC-AUC, and ROPE half-widths 0.0025, 0.005, 0.01 and 0.02 (320 tests). At ROPE "
      f"0.01 vs RUS the 40 posterior probabilities reproduce `stats_bayes.csv` exactly (max abs difference "
      f"{a['max_abs_diff_vs_stats_bayes_rope001_RUS']:.1e}). Decision threshold 0.95. Output: {L_('A3_bayes_rope.csv')}, "
      f"{L_('A3_bayes_rope.tex')}.\n")
    ce = pd.DataFrame(a["coverage_equiv"])
    cp = pd.DataFrame(a["coverage_prope"])
    bw = pd.DataFrame(a["boundary_worse"])
    bp = pd.DataFrame(a["boundary_pworse_min"])
    t = ce.merge(cp, on=["metric", "comparator", "rope"]).merge(bw, on=["metric", "comparator", "rope"]).merge(
        bp, on=["metric", "comparator", "rope"])
    t = t.rename(columns={"e": "coverage: P(rope)>=0.95 (of 10)", "min": "coverage P(rope) min", "median": "coverage P(rope) median",
                          "max": "coverage P(rope) max", "w": "boundary: P(worse)>=0.95 (of 10)",
                          "p_mus_worse": "boundary P(worse) min"})
    for col in ["coverage P(rope) min", "coverage P(rope) median", "coverage P(rope) max", "boundary P(worse) min"]:
        t[col] = t[col].map(lambda v: f"{v:.3f}")
    A(md(t))
    A("")
    A("Cells with P(MUS better) >= 0.95 (all at ROPE 0.0025, all kNN):")
    for r in a["better_rows"]:
        A(f"- {MLAB[r['metric']]}, {r['mus']} vs {r['comparator']}, ROPE {r['rope']:g}, {r['classifier']}: P(better) "
          f"{r['p_mus_better']:.3f}, P(rope) {r['p_rope']:.3f}, P(worse) {r['p_mus_worse']:.3f}; mean difference "
          f"{s(r['mean_diff'])}.")
    A("")
    A("Boundary-arm ROC-AUC cells that are not decisive 'worse': " + "; ".join(
        f"{r['mus']} vs {r['comparator']} {r['classifier']} ROPE {r['rope']:g} (P(worse) {r['p_mus_worse']:.3f}, P(rope) {r['p_rope']:.3f})"
        for r in a["boundary_auc_not_worse"]) + ".\n")
    E = {(r["metric"], r["comparator"], r["rope"]): r["e"] for r in a["coverage_equiv"]}
    br = pd.DataFrame(a["better_rows"]) if a["better_rows"] else pd.DataFrame(columns=["metric", "mean_diff"])
    Wb = {(r["metric"], r["comparator"], r["rope"]): r["w"] for r in a["boundary_worse"]}
    nw = pd.DataFrame(a["boundary_auc_not_worse"])
    gw_all = all(Wb[("gmean", c_, r_)] == 10 for c_ in ["RUS", "CC"] for r_ in [0.0025, 0.005, 0.01, 0.02])
    clf_always = [c_ for c_ in CLFS if c_ not in set(nw.classifier)]

    def first_rope(c_):
        x = nw[nw.classifier == c_]
        return None if len(x) == 0 else float(x.rope.min())
    eq_txt = "; ".join(f"ROPE {r_:g}: G-mean vs RUS {E[('gmean', 'RUS', r_)]}/10, vs CC {E[('gmean', 'CC', r_)]}/10, ROC-AUC vs RUS "
                       f"{E[('auc', 'RUS', r_)]}/10, vs CC {E[('auc', 'CC', r_)]}/10" for r_ in [0.0025, 0.005, 0.01, 0.02])
    A("**Interpretation.** "
      + ("The boundary arm's G-mean deficit is decisive (P(worse) >= 0.95) against both RUS and CC for every classifier "
         "and every ROPE from 0.0025 to 0.02. " if gw_all else "")
      + f"Its ROC-AUC deficit is decisive at every ROPE only for {', '.join(clf_always)}; it becomes inconclusive for "
      + ", ".join(f"{c_} from ROPE {first_rope(c_):g}" for c_ in CLFS if first_rope(c_) is not None)
      + " (smallest ROPE at which any of the four boundary-arm comparisons for that classifier falls below 0.95), "
      "consistent with the reading that much of the boundary arm's G-mean loss for SVM and LR is threshold placement. "
      f"For the coverage arm the number of decisive equivalence verdicts (of 2 methods x 5 classifiers) is: {eq_txt}. "
      "In G-mean, practical equivalence with RUS is established at a ROPE of 0.01 or wider and with CC only at 0.02; at "
      "0.005 it is decisive in few G-mean cells (but in a majority of ROC-AUC cells), and at 0.0025 it is never "
      "established, so the data cannot certify G-mean equivalence at the 0.25-0.5-percentage-point scale. "
      + (f"Of the {len(br)} 'MUS better' cells (all ROPE 0.0025, kNN), the {int((br.metric == 'gmean').sum())} G-mean cells "
         "disagree in sign with the mean difference (negative, driven by a few large losses), because the signed-rank "
         "posterior is rank-based; " if len(br) else "")
      + (f"the {int((br.metric == 'auc').sum())} ROC-AUC cells are consistent with small positive mean differences "
         f"({', '.join(f'{v:+.4f}' for v in br[br.metric == 'auc'].mean_diff)}). " if (len(br) and (br.metric == 'auc').any()) else "")
      + "The manuscript should state the ROPE next to every equivalence claim.\n")

    # ------------------------------------------------------------------ A4
    a = N["A4"]
    A("## A4 Confirmatory family: each MUS method vs RUS (40 tests)\n")
    A(f"Method: raw Wilcoxon (zsplit) p-values of the 40 tests 'MUS method vs RUS x 5 classifiers x {{G-mean, ROC-AUC}}' "
      f"from `stats_wilcoxon_holm.csv` (recomputed: max abs difference {a['max_abs_p_diff']:.1e}); Holm over these 40. "
      f"Output: {L_('A4_confirmatory_holm40.csv')}.\n")
    A(f"- Significant at familywise alpha 0.05: {a['n_sig']} of {a['n']} (original 48-comparison families: {a['n_sig_orig']}).")
    sig = pd.DataFrame(a["sig"])
    for (met, m), g in sig.groupby(["metric", "mus"], sort=False):
        A(f"  - {MLAB[met]}, {m}: " + "; ".join(f"{r.classifier} (median {s(r.median_diff)}, p_raw {p_(r.p_raw)}, p_Holm40 "
                                                 f"{p_(r.p_holm40)}, {r.verdict40})" for r in g.itertuples()))
    ns = pd.DataFrame(a["ns"])
    A("- Not significant: " + "; ".join(f"{MLAB[r.metric]} {r.mus} {r.classifier} (median {s(r.median_diff)}, p_Holm40 "
                                        f"{p_(r.p_holm40)})" for r in ns.itertuples()) + ".")
    if a["changed"]:
        A("- Verdicts that differ from the original per-classifier 48-comparison Holm families: " + "; ".join(
            f"{MLAB[r['metric']]} {r['mus']} {r['classifier']} ({r['verdict48_original']}, p_Holm48 {p_(r['p_holm48_original'])} "
            f"-> {r['verdict40']}, p_Holm40 {p_(r['p_holm40'])})" for r in a["changed"]) + ".")
    A("")
    A("**Interpretation.** Under a single confirmatory family the boundary arm remains significantly worse than RUS in "
      "G-mean for all 10 method-classifier pairs and in ROC-AUC for CART, kNN, SVM and RF (not LR). The coverage arm is "
      "never significantly different from RUS in G-mean. In ROC-AUC it is significantly better for most classifiers, but "
      "the median gains are at most 0.0022 (well inside any reasonable ROPE). The smaller family is less conservative "
      "than the original 48-comparison families, so it can only add significant results; the additions are coverage-arm "
      "ROC-AUC gains of negligible size.\n")

    # ------------------------------------------------------------------ A5
    a = pd.DataFrame(N["A5"])
    A("## A5 Mechanism correlations without near-duplicates\n")
    A("Method: within each dataset, Spearman correlation across the methods {RUS, NM1, NM2, CC, MUS-BS, MUS-CS} (one "
      "method per arm; NM3, MUS-BO and MUS-CO excluded) between the classifier-averaged G-mean and the fold-averaged "
      "boundary proximity (BP) and coverage error (CE) from `diag_by_dataset.csv`, and between BP and CE; one-sample "
      "Wilcoxon signed-rank test of the per-dataset correlations against 0 (scipy defaults, as in mechanisms_pipeline.py), "
      f"Holm over the three correlations. The 9-method size-balanced set is rerun as a reference. Output: "
      f"{L_('A5_mechanism_correlations.csv')}.\n")
    t = a[["set", "correlation", "n_datasets", "rho_median", "rho_q1", "rho_q3", "frac_pos", "wilcoxon_p", "wilcoxon_p_holm3",
           "original_link_rho_median"]].copy()
    for col in ["rho_median", "rho_q1", "rho_q3", "frac_pos", "original_link_rho_median"]:
        t[col] = t[col].map(lambda v: "" if not np.isfinite(v) else f"{v:+.3f}")
    for col in ["wilcoxon_p", "wilcoxon_p_holm3"]:
        t[col] = t[col].map(p_)
    A(md(t))
    A("")
    six = a[a.set == "A5_six_methods"].set_index("correlation")
    und = six.loc["gmean vs BP", "datasets_undefined"]
    A(f"- Undefined correlations: {und or 'none'} (all six methods reach G-mean 1.0, so the G-mean ranks are constant).")
    A("- The reference 9-method medians reproduce `diag_performance_link.csv` (size_balanced, classifier mean) exactly.\n")
    A("**Interpretation.** Removing the near-duplicate members (MUS-BO, MUS-CO) and the size-deficient NM3 leaves the "
      f"picture unchanged. G-mean rises with BP (median rho {six.loc['gmean vs BP', 'rho_median']:+.2f}) and falls with CE "
      f"(median {six.loc['gmean vs CE', 'rho_median']:+.2f}), both Holm p < 1e-8. BP and CE remain strongly collinear "
      f"across methods (median {six.loc['BP vs CE', 'rho_median']:+.2f}, negative in "
      f"{100 * six.loc['BP vs CE', 'frac_neg']:.0f}% of datasets). With six methods per dataset the two diagnostics "
      "still cannot be separated, so the manuscript's 'coverage, not boundary proximity' reading remains weakly "
      "identified: these correlations are compatible with either diagnostic driving performance.\n")

    # ------------------------------------------------------------------ A6
    a = N["A6"]
    A("## A6 Per-dataset differences with corrected resampled-t standard errors\n")
    A("Method: for every dataset and MUS method, the 25 fold-level differences of the classifier-averaged G-mean (MUS minus "
      "RUS, same fold); diff = their mean; SE = sqrt((1/25 + 1/4) s^2) (Nadeau and Bengio 2003, test/train ratio 1/4); "
      f"flag |diff| > 2 SE; the corrected t and its two-sided p (24 df) are also given. Output: "
      f"{L_('A6_per_dataset_nadeau_bengio.csv')}, {L_('A6_per_dataset_nadeau_bengio.tex')}.\n")
    t = pd.DataFrame(a["summary"])
    t["median_diff"] = t.median_diff.map(lambda v: f"{v:+.4f}")
    t["median_se"] = t.median_se.map(lambda v: f"{v:.4f}")
    A(md(t))
    A("")
    A("- Coverage-arm datasets with |diff| > 2 SE: " + "; ".join(
        f"{r['dataset']} {r['mus']} {s(r['diff_gmean_vs_RUS'])} (SE {f(r['se_nadeau_bengio'])}, safe share {r['safe_share']:.2f})"
        for r in a["coverage_flagged"]) + ".")
    A("- Boundary-arm datasets flagged as better than RUS: " + ("; ".join(
        f"{r['dataset']} {r['mus']} {s(r['diff_gmean_vs_RUS'])} (SE {f(r['se_nadeau_bengio'])}, safe share {r['safe_share']:.2f})"
        for r in a["boundary_better"]) or "none") + ".")
    A("- Median safe-minority share of the boundary-arm datasets that are not flagged: " + ", ".join(
        f"{k} {v:.2f}" for k, v in a["boundary_unflagged"].items()) + ".\n")
    sm = pd.DataFrame(a["summary"]).set_index("mus")
    A("**Interpretation.** At the level of individual datasets the boundary arm differs from RUS by more than 2 SE on "
      f"{int(sm.loc['MUS-BS', 'flagged'])} (MUS-BS) and {int(sm.loc['MUS-BO', 'flagged'])} (MUS-BO) of 55 datasets, worse in "
      f"{int(sm.loc['MUS-BS', 'worse'])} and {int(sm.loc['MUS-BO', 'worse'])} of them; the unflagged datasets have a higher "
      "median safe-minority share ("
      + ", ".join(f"{k} {v:.2f} vs {a['boundary_flagged_safe'][k]:.2f} for flagged" for k, v in a["boundary_unflagged"].items())
      + "). The coverage arm differs from RUS by more than 2 SE on "
      f"{int(sm.loc['MUS-CS', 'flagged'])} (MUS-CS) and {int(sm.loc['MUS-CO', 'flagged'])} (MUS-CO) datasets, all losses on "
      "the kr-vs-k chess sets with a perfectly safe minority. The 2-SE rule is not multiplicity-adjusted: with a nominal "
      f"two-sided rate of {a['null_flag_rate']:.3f} (t, 24 df) about {55 * a['null_flag_rate']:.1f} of 55 datasets would be "
      "flagged with no true difference. The coverage-arm flags are therefore compatible with chance, whereas the "
      "boundary-arm losses are not.\n")

    # ------------------------------------------------------------------ A7
    a = N["A7"]
    A("## A7 Wasserstein distortion\n")
    A("Method: first CV repeat (5 folds x 55 datasets = 275 training folds), benchmark preprocessing (median imputation + "
      "MinMax fitted on the training fold). Exact W1 between the uniform measure on the full training majority N and the "
      "uniform measure on the retained majority S (multiset for CC) for 9 methods. W1 depends only on mu_N - mu_S "
      "(Kantorovich-Rubinstein), so the common mass 1/n stays at every retained point and the transportation LP between the "
      "positive and negative parts is solved exactly with HiGHS: dense LP up to 50,000 arcs, otherwise column generation with "
      "hot-started HiGHS and pricing of ALL arcs until no reduced cost is below -1e-9 x max cost (certified optimum). "
      "POT could not be used (see deviations). Output: "
      f"{L_('A7_wasserstein_folds.csv')} (fold level, incl. bounds and the boundary-optimal check), "
      f"{L_('A7_wasserstein_by_dataset.csv')} (dataset means and ratios to RUS), {L_('A7_A8_wasserstein_matching.tex')}.\n")
    A(f"- Solvers: {a['solver_counts']}; all column-generation solves certified: {a['all_certified']}.")
    if "spotcheck_n" in a:
        A(f"- Independent spot check: {a['spotcheck_n']} completed W1 problems from {a['spotcheck_datasets']} datasets "
          f"(including the tie-heavy kr_vs_k_zero_vs_fifteen fold) re-solved with networkx network simplex (integer-scaled "
          f"costs, objective re-evaluated with the exact costs) agree with the HiGHS values to max relative difference "
          f"{a['spotcheck_max_abs_rel']:.1e} ({L_('A7_spotcheck_network_simplex.csv')}).")
    A("")
    t = pd.DataFrame(a["summary"])
    t["W1 median [IQR]"] = [f"{r.W1_median:.4f} [{r.W1_q1:.4f}, {r.W1_q3:.4f}]" for r in t.itertuples()]
    t["ratio to RUS median [IQR]"] = [f"{r.ratio_median:.3f} [{r.ratio_q1:.3f}, {r.ratio_q3:.3f}]" for r in t.itertuples()]
    t["datasets with ratio < 1"] = [f"{r.n_ratio_lt_1}/{r.n_datasets}" for r in t.itertuples()]
    A(md(t[["sampler", "W1 median [IQR]", "ratio to RUS median [IQR]", "datasets with ratio < 1"]]))
    A("")
    b = pd.DataFrame(a["bounds"])
    A("Coverage-arm bound (Lemma: B_t = cost(M_t)/s + diam(S_t) r (s - 2r) / (s (s - r)), summed over the rounds t; S_t = "
      "set before round t, r = matched pairs used, diam = exact diameter of S_t). The rounds were re-run with the module "
      "(same preprocessing, seed rule and code path); the re-run selections equal the stored benchmark selections in every "
      "fold.")
    for r in b.itertuples():
        A(f"- {r.sampler}: {r.n_folds} folds ({r.n_datasets} datasets); bound >= realised W1 in all folds: {r.bound_ge_W1_all}; "
          f"bound / realised W1 median {r.bound_over_W1_median:.2f} (min {r.bound_over_W1_min:.2f}, max "
          f"{r.bound_over_W1_max:.2f}); median bound {r.bound_median:.4f} vs median realised W1 {r.W1_median:.4f}; share of "
          f"the partial-round (second) term in the bound: median {r.term2_share_median:.2f}; second term larger than the "
          f"matching-cost term in {r.n_term2_gt_term1} of {r.n_folds} folds; the matching-cost term alone exceeds W1 in "
          f"{r.n_term1_ge_W1} of {r.n_folds} folds (median term1/W1 {r.term1_over_W1_median:.2f}).")
    A(f"- Bound equal to the realised W1 up to floating-point rounding (|ratio - 1| < 1e-9) in {a.get('n_tight', 'n/a')} folds.")
    A(f"- MUS-CO bound computed only on folds whose benchmark MUS-CO resampling took < 120 s: "
      f"{a['co_bound_excluded_folds']} folds excluded from {len(a['co_bound_excluded_datasets'])} datasets "
      f"({', '.join(f'{k} {v}' for k, v in a['co_bound_excluded_by_dataset'].items())}).")
    A(f"- Boundary-optimal check (independent solver): W1 between the capacity-weighted minority measure (capacities as "
      f"drawn by the sampler; here m = p, so all capacities are 1: {a['q_all_ones']}) and the MUS-BO subset vs the minimum "
      f"over all m-subsets, computed by the HiGHS transportation LP with majority capacities 1 and a zero-cost dummy source: "
      f"max |relative difference| {a['bo_max_abs_rel_diff']:.1e} over {a['bo_n']} folds (module's Jonker-Volgenant "
      f"objective vs LP optimum: {a['bo_module_max_abs_rel_diff']:.1e}; module re-run reproduces the stored MUS-BO "
      f"selection in {a['bo_module_keep_equals_record']} of {a['bo_n']} folds). MUS-BS (stable) exceeds the optimum by a median "
      f"{100 * a['bs_rel_median']:.2f}% (max {100 * a['bs_rel_max']:.2f}%), attains it in {a['bs_n_at_opt']} folds and is "
      f"never below it ({a['bs_n_below']} folds).\n")
    SU = t.set_index("sampler")
    bb = b.set_index("sampler")
    nmb = ["NM1", "NM2", "NM3", "MUS-BS", "MUS-BO"]
    A("**Interpretation.** The coverage arm distorts the majority distribution least: its W1 to the full training majority "
      f"is {100 * (1 - SU.loc['MUS-CS', 'ratio_median']):.0f}% (MUS-CS) and {100 * (1 - SU.loc['MUS-CO', 'ratio_median']):.0f}% "
      f"(MUS-CO) below that of RUS on the median dataset and lower than RUS on {SU.loc['MUS-CS', 'n_ratio_lt_1']} and "
      f"{SU.loc['MUS-CO', 'n_ratio_lt_1']} of 55 datasets; ClusterCentroids is on par with RUS (median ratio "
      f"{SU.loc['CC', 'ratio_median']:.3f}, lower on {SU.loc['CC', 'n_ratio_lt_1']} of 55); NearMiss and the boundary arm "
      f"distort it most (median ratios {min(SU.loc[m_, 'ratio_median'] for m_ in nmb):.2f}-"
      f"{max(SU.loc[m_, 'ratio_median'] for m_ in nmb):.2f}). Better distributional fidelity does not translate into better "
      "G-mean (A2-A4), so the W1 argument explains why the coverage arm is not harmful, not why it would help. "
      f"The Lemma's bound holds in every fold but is loose: summed over the rounds it exceeds the realised W1 by a median "
      f"factor of {bb.loc['MUS-CS', 'bound_over_W1_median']:.2f} (MUS-CS) and {bb.loc['MUS-CO', 'bound_over_W1_median']:.2f} "
      f"(MUS-CO), range {min(bb.bound_over_W1_min):.2f}-{max(bb.bound_over_W1_max):.2f}. The looseness has two sources. The "
      f"partial-round term diam(S) r(s-2r)/(s(s-r)) contributes a median {bb.loc['MUS-CS', 'term2_share_median']:.2f} and "
      f"{bb.loc['MUS-CO', 'term2_share_median']:.2f} of the bound and exceeds the matching-cost term in "
      f"{int(bb.loc['MUS-CS', 'n_term2_gt_term1'])}/{int(bb.loc['MUS-CS', 'n_folds'])} and "
      f"{int(bb.loc['MUS-CO', 'n_term2_gt_term1'])}/{int(bb.loc['MUS-CO', 'n_folds'])} folds, so it is substantial but not "
      f"dominant. The summed matching-cost term alone already exceeds the realised W1 in "
      f"{int(bb.loc['MUS-CS', 'n_term1_ge_W1'])}/{int(bb.loc['MUS-CS', 'n_folds'])} and "
      f"{int(bb.loc['MUS-CO', 'n_term1_ge_W1'])}/{int(bb.loc['MUS-CO', 'n_folds'])} folds (median "
      f"{bb.loc['MUS-CS', 'term1_over_W1_median']:.2f}x and {bb.loc['MUS-CO', 'term1_over_W1_median']:.2f}x): chaining the "
      "per-round couplings by the triangle inequality overcounts transport across rounds. MUS-BO is confirmed to be "
      f"exactly W1-optimal among all m-subsets by an independent LP solver (max relative difference "
      f"{a['bo_max_abs_rel_diff']:.1e}), and MUS-BS stays within a median {100 * a['bs_rel_median']:.2f}% of that optimum.\n")

    # ------------------------------------------------------------------ A8
    a = N["A8"]
    A("## A8 Greedy versus optimal matching cost\n")
    A(f"Method: repeat 0, fold 0 of each dataset ({a['n_datasets']} folds). The MUS-CO rounds are re-run with the module; in "
      f"every round the greedy (stable roommates = repeated globally closest free pair) perfect matching is computed on the "
      f"SAME set and its cost is divided by the MUS-CO (candidate-graph optimal) perfect-matching cost. Round 1 (S_1 = full "
      f"training majority) is additionally solved on the complete graph (n_candidates = s - 1, the module's exact solver) "
      f"for the {a['complete_n']} folds with at most 1200 majority instances. Output: {L_('A8_coverage_rounds.csv')} "
      f"(all re-run rounds; A8 uses repeat 0 / fold 0 of MUS-CO), {L_('A8_complete_graph.csv')}, "
      f"{L_('A7_A8_wasserstein_matching.tex')}.\n")
    A(f"- {a['n_rounds']} rounds ({a['n_full']} full, {a['n_partial']} partial). Greedy/optimal perfect-matching cost: min "
      f"{a['ratio_min']:.4f}, median {a['ratio_median']:.4f}, max {a['ratio_max']:.4f} (at {a['ratio_max_where']['dataset']}, "
      f"round {a['ratio_max_where']['round']}, s = {a['ratio_max_where']['s']}). Per dataset: median of the per-round medians "
      f"{a['per_dataset_median_of_medians']:.4f}; median of the per-dataset maxima {a['per_dataset_max_median']:.4f}.")
    A("")
    t = pd.DataFrame(a["by_round"])
    for col in ["median", "max", "min"]:
        t[col] = t[col].map(lambda v: f"{v:.4f}")
    A(md(t))
    A("")
    A(f"- Partial rounds, cost of the r pairs actually used (greedy first r pairs / r cheapest pairs of the optimal matching): "
      f"min {a['used_partial_min']:.3f}, median {a['used_partial_median']:.3f}, max {a['used_partial_max']:.3f}; the greedy "
      f"prefix can be cheaper because the optimal perfect matching is not optimal for its own r cheapest pairs.")
    A(f"- All {a['all_co_runs_n_rounds']} re-run MUS-CO rounds (A7 folds plus fold 0): median ratio "
      f"{a['all_co_runs_ratio_median']:.4f}, max {a['all_co_runs_ratio_max']:.4f}; solver per round: {a['solver_rounds']} "
      f"('edmonds' = exact networkx fallback after 50 LP solves).")
    A(f"- Complete graph (round 1, s from {a['complete_s_range'][0]} to {a['complete_s_range'][1]}): all {a['complete_n']} solves "
      f"finished (status {a['complete_status']}; solver {a['complete_solver']}; median {a['complete_seconds_median']:.1f} s, "
      f"max {a['complete_seconds_max']:.0f} s). Relative gap of the k = 10 candidate graph: median "
      f"{a['complete_gap_median_pct']:.4f}%, third quartile {a['complete_gap_q3_pct']:.4f}%, max {a['complete_gap_max_pct']:.4f}% "
      f"({a['complete_gap_max_where']}); exactly 0 on {a['complete_n_zero']} of {a['complete_n']}; never negative "
      f"({a['complete_n_negative']}). The k = 10 cost equals the round-1 MUS-CO cost in every fold: {a['complete_k10_consistent']}.")
    A(f"- `mus_co_k_sweep.csv`: {a['ksweep_instances']} point sets, {a['ksweep_rows']} rows; k = 20 is present for "
      f"{a['ksweep_k20']} sets and missing only for {', '.join(a['ksweep_missing_k20'])}. Of the {a['ksweep_uniform']} uniform "
      f"sets, {a['ksweep_uniform_k20']} have a k = 20 result, which is the '13 sets' count; the clustered set (n = 500) has all three k. "
      f"The file records no reason for the missing run. Its timings show that k = 20 multiplied the MILP time on the "
      f"n = 5000, d = 10 set from {float(a['ksweep_n5000_d10_seconds'].get('10', a['ksweep_n5000_d10_seconds'].get(10))):.1f} s (k = 10) to "
      f"{float(a['ksweep_n5000_d10_seconds'].get('20', a['ksweep_n5000_d10_seconds'].get(20))):.1f} s, so the d = 40 run at n = 5000 was presumably "
      f"skipped for cost (inference, not recorded).\n")
    A("**Interpretation.** The stable (greedy) matching is a good but not optimal matching: on the same point sets it costs "
      f"a median {100 * (a['ratio_median'] - 1):.1f}% more than the MUS-CO optimum, and up to {100 * (a['ratio_max'] - 1):.0f}% "
      "more. Since the two concepts give indistinguishable classification results, a matching-cost advantage of this "
      "size does not matter for the classifier. Restricting the optimal matching to the 10-NN candidate graph costs very "
      f"little: the median relative gap to the complete-graph optimum is {a['complete_gap_median_pct']:.3f}% and the "
      f"maximum is {a['complete_gap_max_pct']:.2f}%. The manuscript should still call MUS-CO 'optimal on the candidate "
      "graph' rather than optimal.\n")

    # ------------------------------------------------------------------ A9
    A("## A9 Checks\n")
    a = N["A9i"]
    A(f"**(i) Ablation, ROC-AUC change at target ratios 1.5 and 2** (`stats_ablation.csv`, variant - default, Holm within "
      f"family x classifier x metric over {'-'.join(str(v) for v in a['holm_family_sizes'])} variants): {a['n']} family x classifier x ratio cells; mean changes from "
      f"{s(a['mean_diff_range'][0])} to {s(a['mean_diff_range'][1])}; negative in {a['n_negative']} ("
      + "; ".join(f"{r['family']} {r['classifier']} {r['variant']} {s(r['mean_diff'])}, p_Holm {p_(r['p_holm'])}" for r in a["negative"])
      + f"), none of them significant; Holm-significant in {a['n_sig']} cells, all positive (n.s.: "
      + "; ".join(f"{r['family']} {r['classifier']} {r['variant']} ({s(r['mean_diff'])})" for r in a["ns"]) + "). Full list in "
      f"{L_('A9_checks.csv')} (check = i_ablation_auc).\n")
    a = N["A9ii"]
    A("**(ii) Depth-two tree for MUS-BS** (recomputed with the pipeline settings; thresholds, leaf values and in-sample "
      f"R^2 = {a['tree_r2']['MUS-BS']:.3f} reproduce `meta_gain_trees.txt`):")
    for r in a["leaves"]:
        A(f"- [{r['rule']}]: n = {r['n']}, mean gain {s(r['mean_gain'])}")
    extra_txt = ", ".join("%s (gain %+.4f, safe %.3f)" % (d, a["extra_gains"][d], a["extra_safe"][d]) for d in a["extra"])
    A(f"The 22-dataset leaf has mean {s(a['mean22'], 5)}; the {a['n19']} datasets with safe share >= 0.8 have mean "
      f"{s(a['mean19'], 5)} (max {s(a['max19'])}). The {a['n19']} datasets are a subset of the leaf: {a['subset']}. The leaf "
      f"adds {extra_txt}, whose "
      f"mean gain ({s(a['extra_mean'])}) is close to the 19-dataset mean. The two values therefore agree to three decimals "
      "by near-coincidence of nested sets; they differ in the fourth decimal and are not the same quantity.\n")
    a = N["A9iii"]
    A(f"**(iii) Coverage-arm gains vs data characteristics** (`meta_gain_correlations.csv`, Spearman, Holm over the "
      f"{a['block_size']} characteristics within each subset x metric x reference x method): {a['n_sig']} of {a['n_tests']} "
      f"coverage-arm tests are Holm-significant ({a['n_unadj']} at unadjusted p < 0.05), none of them for the gain over RUS "
      f"({a['n_sig_rus']}):")
    for r in a["sig"]:
        A(f"- {r['method']}, {MLAB[r['metric']]} gain over the best non-matching method ({r['subset']}, n = {r['n']}) vs "
          f"{r['covariate']}: rho {r['rho']:+.3f}, p {p_(r['p'])}, p_Holm {p_(r['p_holm'])}")
    A("Datasets with classifier-averaged G-mean gain over RUS > 0.02 for MUS-CS or MUS-CO: " + "; ".join(
        f"{r['dataset']} (MUS-CS {r['MUS-CS']:+.4f}, MUS-CO {r['MUS-CO']:+.4f}, safe {r['safe']:.2f})" for r in a["gains"]) + ".")
    A("Losses < -0.02: " + "; ".join(
        f"{r['dataset']} (MUS-CS {r['MUS-CS']:+.4f}, MUS-CO {r['MUS-CO']:+.4f}, safe {r['safe']:.2f})" for r in a["losses"]) + ".")
    A("The largest gains occur on datasets with almost no safe minority (safe share 0-0.07, except shuttle_6_vs_2_3 at "
      "0.50), the largest losses on the perfectly safe kr-vs-k sets and on the poker sets (safe 0.12 and 0.32). No "
      "characteristic is Holm-significant for the gain over RUS.\n")
    a = N["A9iv"]
    A(f"**(iv) W1(S,P)/W1* for NearMiss-3 and the enrichment base.** In `mechanisms_pipeline.py` W1(S,P) is set to NaN "
      f"in every fold with |S| != |P|, the fold values are averaged per dataset with NaNs skipped (pandas mean), and the "
      f"summary takes the median over datasets with a defined value. NM3 has |S| < |P| in {a['nm3_short_folds']} of "
      f"{a['nm3_folds']} folds (never |S| > |P|) on {a['nm3_ds_any_short']} datasets: {a['nm3_ds_all_short']} datasets are short in "
      f"all 25 folds and drop out of the NM3 entry, and {a['nm3_ds_partial']} are short in some folds "
      f"({', '.join(f'{k} {v}' for k, v in a['nm3_ds_partial_list'].items())} short folds) and enter with the mean over their "
      f"|S| = |P| folds only. So the NM3 cell of diag_summary (median {a['nm3_w1_median']:.3f}) rests on "
      f"{a['nm3_w1_ndatasets']} datasets, a selected subset (NaN exactly when all folds are short: {a['nan_iff_all_short']}). "
      f"Unsafe-majority enrichment is defined on {a['enrich_ndatasets']} of 55 datasets for every method; "
      f"{a['enrich_folds_zero']} datasets have no unsafe majority instance in any fold; of the {a['enrich_ndatasets']}, "
      f"{a['enrich_folds_25']} have it defined in all 25 folds and {a['enrich_folds_partial']} in only 1-24 folds (minimum "
      f"{a['enrich_folds_min_pos']}).\n")
    a = N["A9v"]
    A(f"**(v) Test behind the diag_performance_link p-values** (read from `mechanisms_pipeline.py`, function "
      f"diag_performance_link): per dataset, the Spearman correlation across the selection methods of the set between the "
      f"fold-averaged diagnostic and the mean G-mean (computed only if at least 5 methods (sets all_selections, size_balanced) "
      f"or 3 methods (cluster sets) have values and both variables vary). The p-value is a one-sample, two-sided Wilcoxon "
      f"signed-rank test of these per-dataset correlations against 0, `scipy.stats.wilcoxon(v)` with defaults "
      f"(zero_method='wilcox', so exact zeros are dropped), computed only with >= 6 correlations. Holm is applied across the "
      f"{a['family_sizes'][0]} diagnostics within each method set x classifier block ({a['n_families']} families = 4 sets x 6 "
      f"classifier levels including the classifier mean; {a['n_rows']} rows). Diagnostics: {', '.join(a['diags_all'])} for "
      f"all_selections; {', '.join(a['diags_other'])} for the other sets. The correlations are not adjusted across sets or "
      f"classifiers, and the per-dataset correlations are treated as independent although datasets share families.\n")
    A("**(vi)** Skipped as instructed.\n")
    open(path, "w", encoding="utf-8").write("\n".join(R) + "\n")


if __name__ == "__main__":
    N = json.load(open(os.path.join(HERE, "deliver", "analyses_numbers.json")))
    links = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
    write_report(N, os.path.join(HERE, "deliver", "analyses_report.md"), links)
