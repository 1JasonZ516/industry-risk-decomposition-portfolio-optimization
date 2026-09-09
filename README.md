# Principal Component Risk Decomposition and Portfolio Optimization Based on a 10-Industry Return Matrix

This repository contains a completed Linear Algebra course project by Tianle Zi, Yushuo Wang, and Minghao Zhang at Glasgow College, UESTC.

The project uses monthly returns from 10 industry portfolios as a realistic matrix-data application. Its main focus is not financial prediction, but the use of linear algebra tools to describe dependence, decompose common variation, and formulate portfolio variance minimization as a quadratic optimization problem.

Core methods include return matrix construction, covariance and correlation matrix estimation, eigendecomposition, principal component analysis (PCA), quadratic forms, and constrained minimum-variance optimization. The empirical study uses a real 10-industry return matrix and evaluates the minimum-variance construction both out of sample and through a rolling-window analysis.

![Project framework: return-matrix preparation, PCA risk decomposition, portfolio modeling, and evaluation](figures_final/figure_1_framework.svg)

*Project framework, from the 10-industry return matrix to PCA-based risk interpretation and covariance-based portfolio evaluation.*

## Research Questions

- How does the covariance matrix describe dependence among the 10 industries?
- Can PCA identify dominant orthogonal directions of common variation?
- Does the covariance matrix exhibit a low-dimensional structure?
- Can covariance-based quadratic optimization reduce portfolio variance compared with equal weighting?

## Linear Algebra Perspective

The project is built around matrix representations and spectral analysis:

- The industry return observations form a return matrix.
- The covariance matrix summarizes joint variation among industry returns.
- The covariance matrix is symmetric positive semidefinite, so its eigenvectors define orthogonal principal directions and its eigenvalues quantify variance along those directions.
- Explained variance ratios are computed from eigenvalues.
- Portfolio variance is written as the quadratic form `w' Sigma w`.
- Minimum-variance portfolio construction is treated as a constrained quadratic-form optimization problem.

## Methodology

- Construct a monthly return matrix for 10 industry portfolios.
- Estimate covariance and correlation matrices.
- Analyze the symmetric positive semidefinite covariance matrix.
- Perform eigendecomposition and PCA.
- Compute explained variance ratios for principal components.
- Interpret PC1 by comparing it with the Fama-French market factor `Mkt-RF`.
- Solve the long-only minimum-variance portfolio problem.
- Compare the optimized portfolio with an equal-weight benchmark.
- Evaluate robustness using an out-of-sample test.
- Extend the analysis with a rolling-window evaluation.
- Include efficient frontier and maximum-Sharpe portfolio analysis as secondary comparisons.

## Key Results

| Result | Value |
|---|---:|
| PC1 explained variance | 60.73% |
| PC1-PC3 explained variance | 88.24% |
| Correlation between PC1 and `Mkt-RF` | 0.9466 |
| In-sample volatility reduction | 4.52% to 3.51%, 22.29% lower |
| Out-of-sample volatility reduction | 2.97% to 2.65%, 10.62% lower |
| Rolling-window average volatility reduction | 5.02% to 3.96%, 21.06% lower |
| Maximum-Sharpe allocation, secondary comparison | HiTec 74.86%, Utils 25.14% |

The maximum-Sharpe portfolio is included as an extension for comparison. The central linear algebra result is the PCA-based risk decomposition and the covariance-based minimum-variance optimization.

![Rolling-window comparison of equal-weight and minimum-variance portfolio volatility](figures_final/figure_15_rolling_risk_comparison.svg)

*Rolling evaluation of 12-month volatility; the figure summarizes the reported average comparison rather than a trading claim.*

## Repository Structure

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

## Reproduction Notes

Install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts are located in [scripts/](scripts/). They use the data files in [data/](data/) and produce figures or intermediate summaries depending on the script. A typical workflow is documented in [scripts/README.md](scripts/README.md).

This release includes the cleaned project dataset used for the main analysis: `data/industry_10_2016_2025_clean.csv`. Raw Kenneth French source files are not redistributed in this GitHub release. To fully reproduce the raw-data cleaning stage, download the original 10 Industry Portfolios and Fama-French factor data from the Kenneth French Data Library.

The final curated figures are already stored in [figures_final/](figures_final/). Exact paths inside individual scripts may need adjustment depending on the local machine and working directory. The repository is therefore intended as a transparent project archive and reproducibility package, not as a guaranteed one-command pipeline.

## Software Workflow

This project used a Python-MATLAB hybrid workflow:

- Python was used for the main numerical computation and data-processing pipeline, including covariance estimation, eigendecomposition/PCA, portfolio optimization, out-of-sample testing, rolling-window evaluation, and efficient-frontier calculations.
- MATLAB was used as a supporting tool for visualization and graphical presentation of the main results.

This repository does not claim that all computations were implemented in MATLAB, and it does not hide the Python-based numerical workflow.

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
