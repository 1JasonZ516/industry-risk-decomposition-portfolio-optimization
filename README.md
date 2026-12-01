# Industry Risk Decomposition and Portfolio Optimization

[![Reproduce core results](https://github.com/1JasonZ516/industry-risk-decomposition-portfolio-optimization/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/1JasonZ516/industry-risk-decomposition-portfolio-optimization/actions/workflows/reproduce.yml)

A Linear Algebra course project by Tianle Zi, Yushuo Wang, and Minghao Zhang at Glasgow College, UESTC. We use monthly returns from 10 industry portfolios to study common variation and solve a long-only minimum-variance problem. Held-out and rolling evaluations test how the estimated covariance performs beyond the fitting window.

## Key results

| Result | Value |
|---|---:|
| PC1 explained variance | 60.73% |
| PC1-PC3 explained variance | 88.24% |
| Correlation between PC1 and `Mkt-RF` | 0.9466 |
| In-sample volatility reduction | 4.52% to 3.51%, 22.29% lower |
| Out-of-sample volatility reduction | 2.97% to 2.65%, 10.62% lower |
| Rolling-strategy monthly volatility (84 evaluation months) | 5.02% to 3.96%, 21.06% lower |
| Maximum-Sharpe allocation, secondary comparison | HiTec 74.86%, Utils 25.14% |

The PC1–market-factor correlation and maximum-Sharpe comparison are archived results. Independent reproduction of these results requires the original Fama–French factor inputs. The portable reproduction command verifies the factor-independent PCA and volatility results from the supplied cleaned return matrix.

## Matrix methods

PCA is performed on the sample covariance matrix of monthly industry returns. Its eigenvectors give the principal directions, and the normalized eigenvalues give the explained variance. The project compares the first component with the Fama–French market factor.

Portfolio variance is the quadratic form $w^T\Sigma w$. The minimum-variance fit constrains weights to be nonnegative and sum to one. The out-of-sample run fits on 2016–2023 and evaluates on Jan 2024–Dec 2025.

![Project framework: return-matrix preparation, PCA risk decomposition, portfolio modeling, and evaluation](figures_final/figure_1_framework.svg)

*Project framework, from the 10-industry return matrix to PCA-based risk interpretation and covariance-based portfolio evaluation.*

![Trailing 12-month volatility curves and full-period sample standard deviations for the equal-weight and rolling minimum-variance strategies](figures_final/figure_15_rolling_risk_comparison_corrected.svg)

*Minimum-variance weights use the preceding 36 monthly returns at each rebalance. The curves show trailing 12-month standard deviations of realized monthly returns. The horizontal lines report each strategy’s sample standard deviation across all 84 evaluation months.*

[PCA explained variance](figures_final/figure_3_pca_explained_variance.svg) · [In-sample risk comparison](figures_final/figure_5_risk_comparison.svg) · [Out-of-sample risk comparison, Jan 2024–Dec 2025](figures_final/figure_8_oos_risk_comparison_dated.svg) · [Minimum-variance frontier](figures_final/figure_17_minimum_variance_frontier.svg)

*Figure 17 shows the minimum-variance frontier across target returns. The efficient branch starts at the global minimum-variance portfolio and extends toward higher expected returns.*

## Reproduce the core results

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints.txt
python scripts/reproduce.py --figures
```

The entry point checks PCA and all three volatility comparisons at the paper's displayed precision. It reads the bundled cleaned returns and writes a JSON summary and optional figures to a fresh output directory. Use `--output-dir` to choose another new directory. See [scripts/README.md](scripts/README.md) for the command and the optional factor-dependent plots.

The course workflow used Python for the numerical pipeline and MATLAB for supporting visualization and presentation. The checked Python workflow starts at the cleaned returns. Raw-data cleaning and MATLAB presentation are separate steps.

## Project files

```text
.
├── README.md
├── LICENSE
├── NOTICE.md
├── requirements.txt
├── constraints.txt
├── .gitignore
├── data/
├── scripts/
├── figures_final/
├── notes/
├── paper/
└── presentation/
```

Important files and folders:

- [Final paper](paper/Industry_Risk_Decomposition_and_Portfolio_Optimization.pdf)
- [Final presentation](presentation/industry_risk_decomposition_8min_presentation_final_fixed.pptx)
- [Final figures](figures_final/)
- [Python scripts](scripts/)
- [Data notes](data/README.md)
- [Final figure mapping](notes/final_figure_list.md)

## Data Source

Data are from the Kenneth French Data Library:

- 10 Industry Portfolios
- Fama-French factor data, including `Mkt-RF` and `RF`
- Sample period: 2016.01 to 2025.12

The repository includes the cleaned dataset used in the project. Raw Kenneth French source files are not included. The original data belong to their original source.

## Authors

- Tianle Zi
- Yushuo Wang
- Minghao Zhang

Institution: Glasgow College, UESTC

## License and Disclaimer

Software/code portions authored by the project team are released under the [MIT License](LICENSE). External datasets remain subject to their original source terms. The joint academic-project and external-data boundaries are summarized in [NOTICE.md](NOTICE.md).

This is an educational Linear Algebra course project. It is not investment advice. The results are intended to demonstrate matrix methods and optimization, not to support trading or financial recommendations.
