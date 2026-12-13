# Extended results: LaTeX sources

Extended-results document of the paper on matching-based undersampling for imbalanced classification. It contains
the complete experimental design and all detailed results (Sections E1-E4) and two later experiments, a refit with
gradient-boosted trees and an operational check on credit-scoring and churn data (Section E5).

| File / folder | Content |
|---|---|
| `extended_results.tex` | Main file (article class, 11 pt, 0.65-in margins, so that the 7.2-in figures print at native size) |
| `sections/` | `e1_datasets.tex` (benchmark datasets), `e2_design.tex` (experimental design in full), `e3_results.tex` and `e3_additional.tex` (detailed results, additional tables and figures), `e4_implementation.tex` (implementation details), `e5_gbt_operational.tex` (LightGBM refits and operational check) |
| `tables/` | All result tables (LaTeX, booktabs) |
| `figures/` | Figure files (PDF) |
| `references.bib` | Bibliography (natbib, `plainnat`) |

Compile from this folder:

```
pdflatex extended_results
bibtex extended_results
pdflatex extended_results
pdflatex extended_results
```

or `latexmk -pdf extended_results.tex`. Required LaTeX packages: geometry, fontenc, natbib, amsmath, amssymb,
booktabs, multirow, array, adjustbox, graphicx, xcolor, subcaption, algorithm (algorithms bundle), algpseudocode
(algorithmicx), hyperref.
