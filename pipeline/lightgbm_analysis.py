"""Statistical analysis of the LightGBM check (lightgbm_check.py) with the main-study code.

The two LightGBM configurations ("LGBM": min_child_samples=5; "LGBM-d": library
defaults) are analysed like the five classifiers of the main study, with the
functions of stats_pipeline.py: average ranks of the 16 methods (Friedman), two-sided
Wilcoxon signed-rank tests of each MUS method against each non-MUS method (Holm over
the 48 comparisons per configuration and measure), the four factorial contrasts,
comparisons with SMOTE and class weighting, and Bayesian signed-rank tests (ROPE 0.01)
against RUS and the best non-MUS method.

Usage (from the repository root):  python pipeline/lightgbm_analysis.py
Input : results/additional/lightgbm/results_lightgbm.parquet
Output: results/additional/lightgbm/lgbm_{ranks,pairwise,factorial,reference,bayes,nosplit}.csv,
        results/additional/lightgbm/tab_s_lightgbm.tex
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_pipeline as stp  # noqa: E402

DIR = "results/additional/lightgbm"
CONFIGS = ["LGBM", "LGBM-d"]
METRICS = ["gmean", "auc", "f1", "mcc", "prauc", "bacc"]


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_d(x):
    return f"$-${abs(x):.4f}" if x < 0 else f"+{x:.4f}"


def main():
    df = pd.read_parquet(os.path.join(DIR, "results_lightgbm.parquet"))
    if df[stp.ALL_METRICS].isna().any().any():
        raise ValueError("NaN metric values")
    stp.CLFS = CONFIGS                       # the configurations play the role of classifiers
    datasets = sorted(df["dataset"].unique())
    comp = stp.NONMUS + stp.MUS
    means = stp.per_dataset_means(df)
    ranks, avg_store = stp.rank_analysis(means, comp, datasets, METRICS, "all")
    pw = stp.pairwise_analysis(means, comp, datasets, METRICS, "all", avg_store)
    fac, _ = stp.factorial_analysis(means, datasets, METRICS, comp)
    ref = stp.reference_analysis(means, comp, datasets, METRICS, comp + stp.REFS)
    bay, _ = stp.bayes_analysis(means, comp, datasets, avg_store, lambda *a: False)
    nosplit = (df.assign(no_split=df["n_trees_with_split"] == 0)
                 .groupby(["classifier", "sampler"])["no_split"].mean().unstack(0))
    for name, t in [("ranks", ranks), ("pairwise", pw), ("factorial", fac), ("reference", ref), ("bayes", bay)]:
        t.to_csv(os.path.join(DIR, f"lgbm_{name}.csv"), index=False)
    nosplit.to_csv(os.path.join(DIR, "lgbm_nosplit.csv"))

    # LaTeX table for the supplementary material
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{LightGBM on the 55 benchmark datasets: average ranks among the 16 methods "
         r"(lower is better), median differences to RUS ($\tilde\Delta$) with Holm-adjusted "
         r"$p$-values of two-sided Wilcoxon signed-rank tests ($p_\mathrm{H}$; 48 comparisons per "
         r"configuration and measure), and posterior probabilities that the method and RUS are "
         r"practically equivalent ($P_\mathrm{ROPE}$) or that RUS is better ($P_\mathrm{RUS}$; Bayesian "
         r"signed-rank test, ROPE $\pm0.01$). LGBM: \texttt{min\_child\_samples}$\,=5$; LGBM-d: library "
         r"defaults ($=20$).}",
         r"\label{tab:s_lightgbm}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{5}{c}{G-mean} & \multicolumn{5}{c}{ROC-AUC} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
         r"Config. & Method & Rank & $\tilde\Delta$ & $p_\mathrm{H}$ & $P_\mathrm{ROPE}$ & $P_\mathrm{RUS}$ "
         r"& Rank & $\tilde\Delta$ & $p_\mathrm{H}$ & $P_\mathrm{ROPE}$ & $P_\mathrm{RUS}$ \\", r"\midrule"]
    macro = {m: m for m in stp.MUS + ["RUS"]}
    for ci, cfg in enumerate(CONFIGS):
        if ci:
            L.append(r"\midrule")
        rk = {met: ranks[(ranks.metric == met) & (ranks.classifier == cfg)].iloc[0] for met in ["gmean", "auc"]}
        cells = []
        for met in ["gmean", "auc"]:
            cells += [f"{rk[met]['rank_RUS']:.2f}", "", "", "", ""]
        L.append(f"{cfg} & {macro['RUS']} & " + " & ".join(cells) + r" \\")
        for m in stp.MUS:
            cells = []
            for met in ["gmean", "auc"]:
                w = pw[(pw.metric == met) & (pw.classifier == cfg) & (pw.mus == m) & (pw.baseline == "RUS")].iloc[0]
                b = bay[(bay.metric == met) & (bay.classifier == cfg) & (bay.mus == m) & (bay.comparator_role == "RUS")].iloc[0]
                p = fmt_p(w["p_holm"])
                cells += [f"{rk[met]['rank_' + m]:.2f}", fmt_d(w['median_diff']),
                          (r"\textbf{" + p + "}") if w["sig_holm"] else p, f"{b['p_rope']:.3f}", f"{b['p_mus_worse']:.3f}"]
            L.append(f" & {macro[m]} & " + " & ".join(cells) + r" \\")
        best = [rk[met]["best_nonmus"] for met in ["gmean", "auc"]]
        L.append(r" & \multicolumn{11}{l}{Best non-MUS method: " + f"{best[0]} (G-mean, rank {rk['gmean']['best_nonmus_avg_rank']:.2f}), "
                 f"{best[1]} (ROC-AUC, rank {rk['auc']['best_nonmus_avg_rank']:.2f})" + r"} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(DIR, "tab_s_lightgbm.tex"), "w", encoding="utf8").write("\n".join(L) + "\n")

    # console summary
    for cfg in CONFIGS:
        f = fac[(fac.classifier == cfg) & fac.metric.isin(["gmean", "auc"])]
        print(cfg, "factorial:", [(r.metric, r.contrast, round(r.p_holm, 3), r.verdict) for r in f.itertuples()])
    print("no-split share (LGBM-d), balanced samplers:", nosplit["LGBM-d"].round(3).to_dict())


if __name__ == "__main__":
    main()
