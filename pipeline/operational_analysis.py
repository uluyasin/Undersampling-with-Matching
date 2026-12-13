"""Analysis of the operational check (operational_check.py).

For every dataset and classifier, each method is compared with random undersampling
(RUS) on the 25 cross-validation folds by the corrected repeated cross-validation
t-test of Nadeau and Bengio (2003) (variance inflated by 1/J + n_test/n_train,
J = 25, n_test/n_train = 1/4, 24 degrees of freedom); p-values are Holm-adjusted per
classifier and measure over the 5 datasets x 4 MUS methods (20 comparisons) and,
separately, over the 5 datasets x 3 reference methods (NONE, SMOTE, CW).  The stable
and optimal methods of each arm are compared in the same way.

Usage (from the repository root):  python pipeline/operational_analysis.py
Input : results/additional/operational/results_operational.parquet,
        data/operational/operational_registry.csv
Output: results/additional/operational/op_{means,tests,summary,ranks}.csv,
        results/additional/operational/tab_op_summary.tex   (summary table)
        results/additional/operational/tab_s_op_{data,emp,emc}.tex   (detailed tables)
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DIR = "results/additional/operational"
REG = "data/operational/operational_registry.csv"
MUS = ["MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO"]
REFS = ["NONE", "SMOTE", "CW"]
STD = ["RUS", "NM1", "NM2", "NM3", "TL", "ENN", "NCR", "OSS", "CNN", "IHT", "CC"]
METHODS = ["NONE"] + STD + MUS + ["SMOTE", "CW"]
CLFS = ["CART", "kNN", "SVM", "LR", "RF", "LGBM"]
MEASURES = {"emp": +1, "emc5": -1, "emc2": -1, "emc10": -1, "auc": +1, "gmean": +1}   # +1: higher is better
DS_ORDER = ["german_credit", "taiwan_default", "give_me_some_credit", "telecom_churn", "telco_churn"]
DS_LABEL = {"german_credit": "German credit", "taiwan_default": "Taiwan default",
            "give_me_some_credit": "Give Me Some Credit", "telecom_churn": "Telecom churn",
            "telco_churn": "Telco churn"}
J, RATIO = 25, 0.25


def corrected_t(d):
    """Nadeau-Bengio corrected repeated k-fold cross-validation t-test (two-sided)."""
    d = np.asarray(d, float)
    m, v = d.mean(), d.var(ddof=1)
    if v == 0:
        return m, (1.0 if m == 0 else 0.0)
    t = m / np.sqrt((1.0 / J + RATIO) * v)
    return m, float(2 * stats.t.sf(abs(t), J - 1))


def tests(df):
    out = []
    key = ["repeat", "fold"]
    for meas, sign in MEASURES.items():
        for clf in CLFS:
            sub = df[(df.classifier == clf) & df[meas].notna()]
            if sub.empty:
                continue
            for family, methods, comparator in [("MUS vs RUS", MUS, None), ("reference vs RUS", REFS, None),
                                                ("stable vs optimal", ["MUS-BS", "MUS-CS"], "pair")]:
                block = []
                for ds in DS_ORDER:
                    s = sub[sub.dataset == ds].set_index(key + ["sampler"])[meas].unstack("sampler")
                    for m in methods:
                        b = {"MUS-BS": "MUS-BO", "MUS-CS": "MUS-CO"}[m] if comparator == "pair" else "RUS"
                        if m not in s or b not in s:
                            continue
                        diff = s[m] - s[b]
                        mean_d, p = corrected_t(diff.values)
                        block.append(dict(measure=meas, classifier=clf, family=family, dataset=ds, method=m,
                                          comparator=b, mean_method=float(s[m].mean()), mean_comparator=float(s[b].mean()),
                                          mean_diff=mean_d, rel_diff=mean_d / abs(s[b].mean()) if s[b].mean() else np.nan,
                                          better=bool(sign * mean_d > 0), p_raw=p))
                if block:
                    padj = multipletests([r["p_raw"] for r in block], method="holm")[1]
                    for r, pa in zip(block, padj):
                        r["p_holm"] = float(pa)
                        r["sig"] = bool(pa < 0.05)
                        r["holm_family_size"] = len(block)
                    out += block
    return pd.DataFrame(out)


def ranks(means):
    """Average ranks of the 16 methods of the main comparison set (SMOTE and CW are references)."""
    rows = []
    comp = ["NONE"] + STD + MUS
    for meas, sign in MEASURES.items():
        X = means[means.measure == meas].pivot_table(index=["dataset", "classifier"], columns="sampler", values="mean")
        X = X[comp]
        if X.isna().any().any():
            raise ValueError(f"missing values in rank matrix ({meas})")
        R = pd.DataFrame(stats.rankdata(-sign * X.values, axis=1), index=X.index, columns=X.columns)
        avg = R.mean()
        best = avg[["NONE"] + STD].idxmin()
        rows.append(dict(measure=meas, n_blocks=len(X), best_nonmus=best, **{m: float(avg[m]) for m in comp}))
    return pd.DataFrame(rows)


def fmt(x, nd=4):
    return f"$-${abs(x):.{nd}f}" if x < 0 else f"{x:.{nd}f}"


def main():
    df = pd.read_parquet(os.path.join(DIR, "results_operational.parquet"))
    if df["sampler_error"].notna().any():
        raise ValueError("sampler errors present")
    long = df.melt(id_vars=["dataset", "classifier", "sampler", "repeat", "fold"], value_vars=list(MEASURES),
                   var_name="measure").dropna(subset=["value"])
    means = (long.groupby(["dataset", "classifier", "sampler", "measure"])["value"]
                 .agg(["mean", "std", "count"]).reset_index())
    T = tests(df)
    RK = ranks(means)
    # summary per method and measure over the dataset-classifier cases
    S = []
    for (meas, fam, m), g in T.groupby(["measure", "family", "method"]):
        S.append(dict(measure=meas, family=fam, method=m, cases=len(g), sig_better=int((g.sig & g.better).sum()),
                      sig_worse=int((g.sig & ~g.better).sum()), median_rel_diff=float(g.rel_diff.median()),
                      median_diff=float(g.mean_diff.median())))
    S = pd.DataFrame(S)
    means.to_csv(os.path.join(DIR, "op_means.csv"), index=False)
    T.to_csv(os.path.join(DIR, "op_tests.csv"), index=False)
    S.to_csv(os.path.join(DIR, "op_summary.csv"), index=False)
    RK.to_csv(os.path.join(DIR, "op_ranks.csv"), index=False)

    # ---------------- main-text summary table
    def cell(meas, fam, m):
        r = S[(S.measure == meas) & (S.family == fam) & (S.method == m)].iloc[0]
        v = round(100 * r.median_rel_diff, 1)
        return f"{r.sig_better}/{r.sig_worse}", ("0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$"))
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Operational check on five credit-scoring and churn datasets with six classifiers. "
         r"For each measure: average rank among the 16 methods of the main comparison (SMOTE and class weighting are "
         r"references), number of dataset--classifier cases in which the method is significantly better/worse than RUS "
         r"(B/W; corrected repeated cross-validation $t$-test, Holm-adjusted, $\alpha=0.05$), and median relative "
         r"difference to RUS ($\tilde\Delta$). EMP: expected maximum profit (30 cases); EMC: expected misclassification "
         r"cost at the cost ratio 5 (25 cases, no SVM; lower is better). CW: class weighting, undefined for $k$-NN.}",
         r"\label{tab:operational}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{EMP} & \multicolumn{3}{c}{EMC ($R=5$)} & \multicolumn{3}{c}{ROC-AUC} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Method & Rank & B/W & $\tilde\Delta$ (\%) & Rank & B/W & $\tilde\Delta$ (\%) & Rank & B/W & $\tilde\Delta$ (\%) \\",
         r"\midrule"]
    for m in ["RUS"] + MUS + REFS:
        cells = []
        for meas in ["emp", "emc5", "auc"]:
            rk = RK[RK.measure == meas].iloc[0].get(m, np.nan)
            rks = "--" if pd.isna(rk) else f"{rk:.2f}"
            if m == "RUS":
                cells += [rks, "", ""]
            else:
                fam = "MUS vs RUS" if m in MUS else "reference vs RUS"
                bw, rd = cell(meas, fam, m)
                cells += [rks, bw, rd]
        if m == "NONE":
            L.append(r"\midrule")
        L.append(f"{'CW' if m == 'CW' else m} & " + " & ".join(cells) + r" \\")
    best = []
    for meas in ["emp", "emc5", "auc"]:
        r = RK[RK.measure == meas].iloc[0]
        best += [f"{r[r.best_nonmus]:.2f}", r"\multicolumn{2}{l}{" + r.best_nonmus + "}"]
    L.append(r"\midrule")
    L.append("Best non-MUS method & " + " & ".join(best) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(DIR, "tab_op_summary.tex"), "w", encoding="utf8").write("\n".join(L) + "\n")

    # ---------------- supplementary tables
    reg = pd.read_csv(REG).set_index("name").loc[DS_ORDER]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Datasets of the operational check (OpenML identifiers and versions; $n$ after stratified subsampling "
         r"to at most 5000 instances, full size in parentheses; $d$ after one-hot encoding). Profit parameters: "
         r"credit scoring, ROI $=0.2644$, $P(\lambda=0)=0.55$, $P(\lambda=1)=0.10$; churn, CLV $=200$, $\delta=10$, "
         r"$\phi=1$, $\gamma\sim\mathrm{Beta}(6,14)$.}",
         r"\label{tab:s_op_data}", r"\scriptsize", r"\begin{tabular}{llrrrrrl}", r"\toprule",
         r"Dataset & Domain & OpenML & $n$ & $n_\mathrm{min}$ & IR & $d$ & Source \\", r"\midrule"]
    src = {"german_credit": r"\citet{hofmann1994statlog}", "taiwan_default": r"\citet{yeh2009comparisons}",
           "give_me_some_credit": r"\citet{creditfusion2011give}", "telecom_churn": "OpenML", "telco_churn": "OpenML (IBM)"}
    for ds in DS_ORDER:
        r = reg.loc[ds]
        n = f"{int(r.n)}" + (f" ({int(r.n_full)})" if int(r.n_full) > int(r.n) else "")
        L.append(f"{DS_LABEL[ds]} & {r.domain} & {int(r.openml_id)} (v{int(r.openml_version)}) & {n} & {int(r.n_min)} & "
                 f"{r.IR:.2f} & {int(r.d)} & {src[ds]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(DIR, "tab_s_op_data.tex"), "w", encoding="utf8").write("\n".join(L) + "\n")

    cols = ["NONE", "RUS", "CC", "MUS-BS", "MUS-BO", "MUS-CS", "MUS-CO", "SMOTE", "CW"]
    for meas, scale, label, clfs in [("emp", 100.0, "EMP", CLFS), ("emc5", 1.0, "EMC ($R=5$)", [c for c in CLFS if c != "SVM"])]:
        unit = (r"per 100 applicants (credit; fraction of the loan amount) or per customer (churn; "
                r"monetary units)") if meas == "emp" else r"per instance, in units of the cost of a false positive"
        L = [r"\begin{table}[!htbp]", r"\centering",
             r"\caption{Operational check: mean %s over the 25 folds, %s. Credit-scoring EMP values are multiplied by 100. "
             r"Superscripts mark significant differences to RUS (corrected repeated cross-validation $t$-test, Holm-adjusted "
             r"per classifier; $^{+}$ better, $^{-}$ worse).}" % (label, unit),
             r"\label{tab:s_op_%s}" % meas, r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{ll" + "r" * len(cols) + "}", r"\toprule",
             r"Dataset & Clf. & " + " & ".join(cols) + r" \\", r"\midrule"]
        for di, ds in enumerate(DS_ORDER):
            if di:
                L.append(r"\midrule")
            for ci, clf in enumerate(clfs):
                row = [DS_LABEL[ds] if ci == 0 else "", clf]
                for m in cols:
                    v = means[(means.dataset == ds) & (means.classifier == clf) & (means.sampler == m) & (means.measure == meas)]
                    if v.empty:
                        row.append("--")
                        continue
                    x = float(v["mean"].iloc[0]) * (scale if (meas == "emp" and reg.loc[ds].domain == "credit") else 1.0)
                    t = T[(T.measure == meas) & (T.classifier == clf) & (T.dataset == ds) & (T.method == m)
                          & (T.comparator == "RUS")]
                    mark = ""
                    if len(t) and bool(t.sig.iloc[0]):
                        mark = "$^{+}$" if bool(t.better.iloc[0]) else "$^{-}$"
                    row.append(f"{x:.3f}{mark}" if meas == "emc5" else f"{x:.2f}{mark}")
                L.append(" & ".join(row) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        open(os.path.join(DIR, f"tab_s_op_{meas}.tex"), "w", encoding="utf8").write("\n".join(L) + "\n")

    print(S[S.measure.isin(["emp", "emc5", "auc", "gmean"])].to_string(index=False))
    print(RK.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
