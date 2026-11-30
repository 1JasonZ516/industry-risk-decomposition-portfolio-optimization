# Industry Risk Decomposition and Portfolio Optimization

A Linear Algebra course project by Tianle Zi, Yushuo Wang, and Minghao Zhang at Glasgow College, UESTC. We use monthly returns from 10 industry portfolios to study common variation and solve a long-only minimum-variance problem. Held-out and rolling evaluations test how the estimated covariance performs beyond the fitting window.

## Key results

| Result | Value |
|---|---:|
| PC1 explained variance | 60.73% |
| PC1-PC3 explained variance | 88.24% |
| Correlation between PC1 and `Mkt-RF` | 0.9466 |
| In-sample volatility reduction | 4.52% to 3.51%, 22.29% lower |
| Out-of-sample volatility reduction | 2.97% to 2.65%, 10.62% lower |
| Rolling-window average volatility reduction | 5.02% to 3.96%, 21.06% lower |
| Maximum-Sharpe allocation, secondary comparison | HiTec 74.86%, Utils 25.14% |

The maximum-Sharpe allocation is a secondary comparison using the monthly risk-free factor.

## Matrix methods

The monthly return matrix defines a sample covariance and a correlation matrix. An eigendecomposition describes orthogonal directions of variation, and the normalized eigenvalues give the PCA explained variance. The project compares the first component with the Fama–French market factor.

Portfolio variance is the quadratic form $w^T\Sigma w$. The minimum-variance fit constrains weights to be nonnegative and sum to one. The out-of-sample run fits on 2016–2023 and evaluates on 2024–2025. The rolling strategy estimates covariance using the preceding 36 months at each rebalance. The rolling plot shows 12-month volatility estimates and levels computed over the full rolling evaluation series.

![Project framework: return-matrix preparation, PCA risk decomposition, portfolio modeling, and evaluation](figures_final/figure_1_framework.svg)

*Project framework, from the 10-industry return matrix to PCA-based risk interpretation and covariance-based portfolio evaluation.*

![Rolling-window volatility for equal-weight and minimum-variance portfolios](figures_final/figure_15_rolling_risk_comparison.svg)

[PCA explained variance](figures_final/figure_3_pca_explained_variance.svg) · [In-sample risk comparison](figures_final/figure_5_risk_comparison.svg) · [Out-of-sample risk comparison](figures_final/figure_8_oos_risk_comparison.svg) · [Efficient frontier](figures_final/figure_17_efficient_frontier.svg)

## Reproduce the core results

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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
