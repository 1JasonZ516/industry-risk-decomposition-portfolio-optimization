# Project Modeling Summary

## 1. Project Title

**基于行业收益矩阵的主成分风险分解与投资组合优化构建**

English title:

**Principal Component Risk Decomposition and Portfolio Optimization Based on Industry Return Matrices**

---

## 2. Project Goal

This project uses monthly returns of 10 industry portfolios to construct an industry return matrix, analyze the common risk structure among industries, and build optimized portfolios based on covariance matrices.

The main goal is to answer three questions:

1. Do the 10 industry portfolios share common risk factors?
2. Can a minimum-variance portfolio reduce overall risk compared with equal weighting?
3. If return is also considered, can a Maximum Sharpe portfolio provide a better risk-return trade-off?

The project is based on linear algebra methods, including:

- Return matrix construction
- Covariance matrix analysis
- Eigenvalue decomposition
- Principal component analysis
- Quadratic forms
- Constrained portfolio optimization

---

## 3. Data

### 3.1 Data Sources

The data come from Kenneth French Data Library.

Main datasets:

1. **10 Industry Portfolios**
   - Used for industry monthly returns
   - File: `industry_10_2016_2025_clean.csv`

2. **Fama-French 3 Factors**
   - Used for `Mkt-RF` and `RF`
   - `Mkt-RF` is used to interpret PC1
   - `RF` is used to compute RF-corrected Sharpe Ratio

### 3.2 Sample Period

```text
2016.01–2025.12
```

### 3.3 Frequency

```text
Monthly
```

### 3.4 Industry Columns

The 10 industry portfolios are:

| Abbreviation | Meaning |
|---|---|
| NoDur | Non-Durables |
| Durbl | Durables |
| Manuf | Manufacturing |
| Enrgy | Energy |
| HiTec | High Technology |
| Telcm | Telecommunications |
| Shops | Shops / Retail |
| Hlth | Healthcare |
| Utils | Utilities |
| Other | Other |

The cleaned data file contains:

```text
Date + 10 industry return columns
```

Kenneth French returns are given in percentage form, so all scripts convert them into decimal returns by dividing by 100.

---

## 4. Folder Structure

Original project structure during analysis:

```text
Project/
├── data/
├── scripts/
├── figures/
├── figures_final/
└── notes/
```

### 4.1 Data Folder

```text
data/
├── 10_Industry_Portfolios.csv
├── industry_10_2016_2025_clean.csv
└── F-F_Research_Data_Factors.csv
```

### 4.2 Scripts Folder

```text
scripts/
├── plot_basic_figures.py
├── plot_pca_figures.py
├── plot_min_variance.py
├── plot_out_of_sample.py
├── plot_performance_summary.py
├── plot_pc1_market_factor.py
├── plot_performance_summary_rf.py
├── plot_rolling_min_variance.py
├── plot_max_sharpe_efficient_frontier.py
├── plot_final_core_figures.py
├── plot_final_7_revision.py
└── plot_framework_figure.py
```

The original plotting scripts generate the modeling-stage figures and outputs. The final revision scripts are used only for publication-style visual refinement and framework-figure generation; they do not change the underlying data or numerical modeling results.

### 4.3 Original Figures Folder

```text
figures/
├── figure_1_cumulative_returns.png
├── figure_2_correlation_heatmap.png
├── figure_3_pca_explained_variance.png
├── figure_4_pc1_loadings.png
├── figure_5_risk_comparison.png
├── figure_6_min_variance_weights.png
├── figure_7_oos_cumulative_returns.png
├── figure_8_oos_risk_comparison.png
├── figure_9_risk_return_scatter.png
├── figure_10_performance_summary_table.png
├── figure_11_pc1_market_factor.png
├── figure_12_rf_corrected_risk_return_scatter.png
├── figure_13_rf_corrected_performance_table.png
├── figure_14_rolling_cumulative_returns.png
├── figure_15_rolling_risk_comparison.png
├── figure_16_rolling_weights.png
├── figure_17_efficient_frontier.png
└── figure_18_max_sharpe_weights.png
```

### 4.4 Final Figures Folder

The `figures_final/` folder contains the final paper-ready figure set. The authoritative mapping between paper figure numbers and these filenames is recorded in `notes/final_figure_list.md`.

```text
figures_final/
├── figure_1_framework.png / figure_1_framework.svg
├── figure_2_correlation_heatmap.png / figure_2_correlation_heatmap.svg
├── figure_3_pca_explained_variance.png / figure_3_pca_explained_variance.svg
├── figure_11_pc1_market_factor.png / figure_11_pc1_market_factor.svg
├── figure_5_risk_comparison.png / figure_5_risk_comparison.svg
├── figure_6_min_variance_weights.png / figure_6_min_variance_weights.svg
├── figure_8_oos_risk_comparison.png / figure_8_oos_risk_comparison.svg
├── figure_13_rf_corrected_performance_table.png / figure_13_rf_corrected_performance_table.svg
├── figure_15_rolling_risk_comparison.png / figure_15_rolling_risk_comparison.svg
├── figure_17_efficient_frontier.png / figure_17_efficient_frontier.svg
└── figure_18_max_sharpe_weights.png / figure_18_max_sharpe_weights.svg
```

### 4.5 Notes Folder

```text
notes/
├── final_figure_list.md
├── min_variance_results.md
├── out_of_sample_results.md
├── performance_summary.md
├── performance_summary.csv
├── pc1_market_factor_results.md
├── pc1_market_factor_results.csv
├── performance_summary_rf.md
├── performance_summary_rf.csv
├── rolling_min_variance_results.md
├── rolling_min_variance_returns.csv
├── rolling_min_variance_weights.csv
├── rolling_min_variance_summary.csv
├── max_sharpe_efficient_frontier_results.md
├── max_sharpe_portfolio_summary.csv
├── max_sharpe_portfolio_weights.csv
└── efficient_frontier_points.csv
```

---

## 5. Mathematical Framework

### 5.1 Return Matrix

Let the return matrix be:

\[
R \in \mathbb{R}^{T \times 10}
\]

where:

- \(T\) is the number of months
- 10 represents the 10 industry portfolios
- each row \(r_t\) is the return vector in month \(t\)

---

### 5.2 Covariance Matrix

The covariance matrix is:

\[
\Sigma=\frac{1}{T-1}\sum_{t=1}^{T}(r_t-\mu)(r_t-\mu)^T
\]

where:

- \(\Sigma\) is the covariance matrix
- \(\mu\) is the mean return vector
- \(r_t\) is the monthly industry return vector

The covariance matrix is the central object in this project. It is used for both PCA and portfolio optimization.

---

### 5.3 PCA Risk Decomposition

PCA is applied to the covariance matrix:

\[
\Sigma=Q\Lambda Q^T
\]

where:

- \(Q\) contains eigenvectors
- \(\Lambda\) contains eigenvalues
- eigenvalues measure how much variance each principal component explains

---

### 5.4 Minimum-Variance Portfolio

Portfolio risk is measured by the quadratic form:

\[
w^T\Sigma w
\]

The minimum-variance portfolio solves:

\[
\min_w w^T\Sigma w
\]

subject to:

\[
\sum_{i=1}^{10} w_i=1
\]

\[
w_i\geq 0
\]

This means the portfolio is fully invested and short-selling is not allowed.

---

### 5.5 Maximum Sharpe Portfolio

The Maximum Sharpe portfolio solves:

\[
\max_w \frac{w^T\mu-r_f}{\sqrt{w^T\Sigma w}}
\]

subject to:

\[
\sum_{i=1}^{10}w_i=1
\]

\[
w_i\geq0
\]

This model considers both return and risk.

---

## 6. Completed Modeling Work

### 6.1 Basic Return and Correlation Analysis

Generated figures:

```text
figure_1_cumulative_returns.png
figure_2_correlation_heatmap.png
```

Purpose:

- Figure 1 shows cumulative wealth paths of the 10 industry portfolios.
- Figure 2 shows the correlation structure among industry returns.

Main idea:

The 10 industries are not independent. Many of them show strong positive correlations, suggesting that covariance-based methods are meaningful.

---

### 6.2 PCA Risk Decomposition

Generated figures:

```text
figure_3_pca_explained_variance.png
figure_4_pc1_loadings.png
```

PCA results:

| Principal Component | Explained Variance Ratio |
|---|---:|
| PC1 | 60.73% |
| PC2 | 19.20% |
| PC3 | 8.31% |

Cumulative explained variance:

| Components | Cumulative Explained Variance |
|---|---:|
| PC1 | 60.73% |
| PC1–PC2 | 79.93% |
| PC1–PC3 | 88.24% |

Main conclusion:

The first principal component explains 60.73% of total variance, and the first three components explain 88.24%. This means that the 10 industry portfolios have a strong low-dimensional common risk structure.

---

### 6.3 PC1 and Market Factor Interpretation

Generated figure:

```text
figure_11_pc1_market_factor.png
```

Main result:

```text
Correlation between PC1 score and Mkt-RF = 0.9466
```

Interpretation:

PC1 is highly correlated with the Fama-French market excess return factor `Mkt-RF`.

This means PC1 is not only a mathematical direction of maximum variance, but also has a clear financial meaning: it represents a market-wide common risk direction.

---

### 6.4 In-Sample Minimum-Variance Portfolio

Generated figures:

```text
figure_5_risk_comparison.png
figure_6_min_variance_weights.png
```

Results:

| Portfolio | Variance | Monthly Volatility |
|---|---:|---:|
| Equal Weight | 0.00204236 | 0.04519250 |
| Minimum Variance | 0.00123342 | 0.03512006 |

Risk reduction:

```text
Volatility reduction = 22.29%
```

Minimum-variance weights:

| Industry | Weight |
|---|---:|
| NoDur | 0.2482 |
| Durbl | 0.0000 |
| Manuf | 0.0000 |
| Enrgy | 0.0000 |
| HiTec | 0.0515 |
| Telcm | 0.1215 |
| Shops | 0.0739 |
| Hlth | 0.2197 |
| Utils | 0.2852 |
| Other | 0.0000 |

Main conclusion:

The minimum-variance portfolio reduces monthly volatility by 22.29% compared with the equal-weight portfolio. It assigns higher weights to defensive sectors such as Utilities, Non-Durables, and Healthcare.

---

### 6.5 Out-of-Sample Test

Generated figures:

```text
figure_7_oos_cumulative_returns.png
figure_8_oos_risk_comparison.png
```

Train-test split:

```text
Training period: 2016.01–2023.12
Testing period: 2024.01–2025.12
```

Results:

| Portfolio | Variance | Monthly Volatility | Final Cumulative Wealth |
|---|---:|---:|---:|
| OOS Equal Weight | 0.00088128 | 0.02968632 | 1.378274 |
| OOS Minimum Variance | 0.00070399 | 0.02653278 | 1.318732 |

Risk reduction:

```text
Volatility reduction = 10.62%
```

Main conclusion:

The minimum-variance portfolio still reduces volatility in the out-of-sample test period. However, its final cumulative wealth is lower than the equal-weight portfolio. This confirms that minimum variance is effective for risk control, but not necessarily for return maximization.

---

### 6.6 Performance Summary

Generated figures:

```text
figure_9_risk_return_scatter.png
figure_10_performance_summary_table.png
```

Performance results:

| Portfolio | Annualized Return | Annualized Volatility | Sharpe Ratio | Max Drawdown | Final Wealth |
|---|---:|---:|---:|---:|---:|
| Full Sample Equal Weight | 13.70% | 15.66% | 0.875 | -22.93% | 3.462 |
| Full Sample Min Variance | 10.29% | 12.17% | 0.846 | -17.22% | 2.589 |
| OOS Equal Weight | 16.65% | 10.28% | 1.619 | -7.12% | 1.378 |
| OOS Min Variance | 14.32% | 9.19% | 1.558 | -5.89% | 1.319 |

Main conclusion:

The minimum-variance portfolio reduces volatility and maximum drawdown, but equal weighting has slightly higher return and simplified Sharpe Ratio.

---

### 6.7 RF-Corrected Performance Summary

Generated figures:

```text
figure_12_rf_corrected_risk_return_scatter.png
figure_13_rf_corrected_performance_table.png
```

RF-corrected results:

| Portfolio | Annualized Return | Annualized Excess Return | Annualized Volatility | RF-Corrected Sharpe | Max Drawdown | Final Wealth |
|---|---:|---:|---:|---:|---:|---:|
| Full Sample Equal Weight | 13.70% | 11.61% | 15.66% | 0.740 | -22.93% | 3.462 |
| Full Sample Min Variance | 10.29% | 8.20% | 12.17% | 0.673 | -17.22% | 2.589 |
| OOS Equal Weight | 16.65% | 12.00% | 10.28% | 1.169 | -7.12% | 1.378 |
| OOS Min Variance | 14.32% | 9.67% | 9.19% | 1.055 | -5.89% | 1.319 |

Main conclusion:

After incorporating the risk-free rate, the conclusion remains unchanged. Minimum-variance portfolios reduce risk and drawdown, but equal-weight portfolios still have slightly higher RF-corrected Sharpe Ratios.

---

### 6.8 Rolling-Window Minimum-Variance Portfolio

Generated figures:

```text
figure_14_rolling_cumulative_returns.png
figure_15_rolling_risk_comparison.png
figure_16_rolling_weights.png
```

Rolling setting:

```text
Rolling window length: 36 months
Evaluation period: 2019.01–2025.12
Number of evaluation months: 84
```

Performance summary:

| Portfolio | Annualized Return | Annualized Volatility | Sharpe Ratio | Max Drawdown | Final Wealth |
|---|---:|---:|---:|---:|---:|
| Rolling Period Equal Weight | 16.08% | 17.38% | 0.926 | -22.93% | 2.761 |
| Rolling Window Min Variance | 10.40% | 13.72% | 0.758 | -18.31% | 1.935 |

Monthly risk comparison:

| Portfolio | Monthly Volatility |
|---|---:|
| Equal Weight | 0.05016149 |
| Rolling Min Variance | 0.03959591 |

Risk reduction:

```text
Monthly volatility reduction = 21.06%
```

Average rolling weights:

| Industry | Average Weight |
|---|---:|
| NoDur | 0.2521 |
| Durbl | 0.0029 |
| Manuf | 0.0023 |
| Enrgy | 0.0076 |
| HiTec | 0.0229 |
| Telcm | 0.0908 |
| Shops | 0.0289 |
| Hlth | 0.2669 |
| Utils | 0.3227 |
| Other | 0.0029 |

Main conclusion:

The rolling-window strategy confirms that dynamically updated minimum-variance portfolios also reduce risk. However, the rolling minimum-variance strategy still has lower return and lower Sharpe Ratio than equal weighting.

---

### 6.9 Maximum Sharpe Portfolio and Efficient Frontier

Generated figures:

```text
figure_17_efficient_frontier.png
figure_18_max_sharpe_weights.png
```

Performance comparison:

| Portfolio | Annualized Return | Annualized Excess Return | Annualized Volatility | RF-Corrected Sharpe | Max Drawdown | Final Wealth |
|---|---:|---:|---:|---:|---:|---:|
| Equal Weight | 13.70% | 11.61% | 15.66% | 0.740 | -22.93% | 3.462 |
| Minimum Variance | 10.29% | 8.20% | 12.17% | 0.673 | -17.22% | 2.589 |
| Maximum Sharpe | 19.44% | 17.35% | 16.25% | 1.068 | -27.30% | 6.044 |

Maximum Sharpe weights:

| Industry | Weight |
|---|---:|
| NoDur | 0.0000 |
| Durbl | 0.0000 |
| Manuf | 0.0000 |
| Enrgy | 0.0000 |
| HiTec | 0.7486 |
| Telcm | 0.0000 |
| Shops | 0.0000 |
| Hlth | 0.0000 |
| Utils | 0.2514 |
| Other | 0.0000 |

Main conclusion:

The Maximum Sharpe portfolio achieves the highest return, highest RF-corrected Sharpe Ratio, and highest final cumulative wealth. However, it is highly concentrated in HiTec and Utils, and it also has the largest maximum drawdown.

This shows that Maximum Sharpe optimization improves risk-adjusted return but introduces concentration risk and larger downside risk.

---

## 7. Overall Modeling Conclusion

The project finds that industry returns share a strong common risk structure.

PCA shows that PC1 explains 60.73% of total variance, and PC1 is highly correlated with the market factor Mkt-RF. This indicates that the dominant source of industry return variation is closely related to market-wide common risk.

Minimum-variance optimization successfully reduces volatility and maximum drawdown, both in-sample and out-of-sample. Rolling-window analysis further confirms the risk-control value of dynamic covariance-based optimization.

However, minimum-variance portfolios sacrifice return and do not achieve the highest Sharpe Ratio.

When expected returns are included through Maximum Sharpe optimization, the model achieves higher return and higher risk-adjusted performance, but at the cost of higher concentration and larger drawdown.

Therefore, the final conclusion is:

> Covariance-matrix-based optimization is effective for risk control, while Maximum Sharpe optimization provides a stronger risk-return trade-off. PCA helps reveal the common market-related risk structure behind industry co-movement.

---

## 8. Recommended Paper Structure

The final paper can be structured as:

1. Introduction
2. Data Description
3. Methodology
   - Return Matrix and Covariance Matrix
   - PCA Risk Decomposition
   - Minimum-Variance Portfolio
   - Out-of-Sample Test
   - Rolling-Window Extension
   - Maximum Sharpe Portfolio and Efficient Frontier
4. Results
   - Correlation and PCA Results
   - PC1 and Market Factor Interpretation
   - Minimum-Variance Portfolio Results
   - Out-of-Sample and Rolling-Window Results
   - RF-Corrected Performance Summary
   - Efficient Frontier and Maximum Sharpe Results
5. Discussion
6. Limitations and Future Work
7. Conclusion
8. References

---

## 9. Recommended Presentation Structure

For an 8-minute presentation, do not include all 18 figures.

Suggested slide structure:

1. Title and Research Question
2. Data and Return Matrix
3. Correlation Structure
4. PCA Risk Decomposition
5. PC1 and Market Factor
6. Minimum-Variance Portfolio
7. Out-of-Sample and Performance Comparison
8. Efficient Frontier and Maximum Sharpe Portfolio
9. Limitations
10. Conclusion

Recommended core figures for presentation:

```text
figure_2_correlation_heatmap.png
figure_3_pca_explained_variance.png
figure_11_pc1_market_factor.png
figure_6_min_variance_weights.png
figure_8_oos_risk_comparison.png
figure_13_rf_corrected_performance_table.png
figure_17_efficient_frontier.png
figure_18_max_sharpe_weights.png
```

Rolling-window figures were used as supporting evidence for robustness.

---

## 10. Limitations

Important limitations:

1. Historical average returns may not represent future expected returns.
2. Maximum Sharpe results depend heavily on the estimated mean return vector.
3. The no-short-selling constraint simplifies real-world portfolio construction.
4. Transaction costs are not considered.
5. Rolling-window optimization does not include turnover or rebalancing cost.
6. The analysis uses industry portfolios rather than individual stocks.
7. The sample period is limited to 2016.01–2025.12.
8. Minimum-variance optimization focuses on risk reduction, not return maximization.

---

## 11. Final Release Status

The project release contains the finalized course-project materials:

- Data cleaning
- Basic return visualization
- Correlation heatmap
- PCA analysis
- PC1 and Mkt-RF interpretation
- Minimum-variance portfolio
- Out-of-sample test
- Performance summary
- RF-corrected Sharpe Ratio
- Rolling-window minimum-variance portfolio
- Maximum Sharpe portfolio
- Efficient frontier
- Notes for each major result
- Final paper-ready figures
- Final paper PDF
- Final presentation PPTX

---

## 12. Release Notes

This summary is included as supporting documentation for the modeling workflow. For the authoritative public-facing overview, repository structure, software workflow, and reproduction notes, see the root `README.md`. For the authoritative paper figure mapping, see `notes/final_figure_list.md`.
