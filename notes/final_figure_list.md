# Final Figure List

This file is the authoritative mapping between paper figure numbers and the final figure files used for paper writing and presentation preparation.

All final figure files are stored in `figures_final/`. Each final figure in the release has a PNG version and an editable SVG version.

| Paper figure | Figure title | PNG file | Editable SVG file | Purpose | Intended use |
|---|---|---|---|---|---|
| Paper Figure 1 | Framework | `figures_final/figure_1_framework.png` | `figures_final/figure_1_framework.svg` | Shows the overall project pipeline from data input to PCA risk decomposition and portfolio optimization. | Paper and PPT |
| Paper Figure 2 | Correlation heatmap | `figures_final/figure_2_correlation_heatmap.png` | `figures_final/figure_2_correlation_heatmap.svg` | Shows the correlation structure among the 10 industry portfolios. | Paper and PPT |
| Paper Figure 3 | PCA explained variance | `figures_final/figure_3_pca_explained_variance.png` | `figures_final/figure_3_pca_explained_variance.svg` | Shows that PC1 and the first few principal components explain most of the return variance. | Paper and PPT |
| Paper Figure 4 | PC1 and market factor | `figures_final/figure_11_pc1_market_factor.png` | `figures_final/figure_11_pc1_market_factor.svg` | Shows that PC1 strongly tracks the market factor, giving PC1 a market-risk interpretation. | Paper and PPT |
| Paper Figure 5 | In-sample risk reduction | `figures_final/figure_5_risk_comparison.png` | `figures_final/figure_5_risk_comparison.svg` | Shows that the minimum-variance portfolio reduces monthly volatility in the full sample. | Paper and PPT |
| Paper Figure 6 | Minimum-variance weights | `figures_final/figure_6_min_variance_weights.png` | `figures_final/figure_6_min_variance_weights.svg` | Shows that the minimum-variance portfolio concentrates in defensive industries. | Paper and PPT |
| Paper Figure 7 | Out-of-sample risk reduction | `figures_final/figure_8_oos_risk_comparison.png` | `figures_final/figure_8_oos_risk_comparison.svg` | Shows that the minimum-variance portfolio still reduces volatility out of sample. | Paper and PPT |
| Paper Figure 8 | RF-corrected performance summary | `figures_final/figure_13_rf_corrected_performance_table.png` | `figures_final/figure_13_rf_corrected_performance_table.svg` | Compares return, volatility, RF-corrected Sharpe, drawdown, and final wealth for equal weight and minimum variance. | Paper and PPT |
| Paper Figure 9 | Rolling-window risk reduction | `figures_final/figure_15_rolling_risk_comparison.png` | `figures_final/figure_15_rolling_risk_comparison.svg` | Shows that rolling-window minimum variance dynamically reduces risk over time. | Paper and PPT |
| Paper Figure 10 | Efficient frontier | `figures_final/figure_17_efficient_frontier.png` | `figures_final/figure_17_efficient_frontier.svg` | Shows the risk-return positions of equal weight, minimum variance, and maximum Sharpe portfolios. | Paper and PPT |
| Paper Figure 11 | Maximum-Sharpe weights | `figures_final/figure_18_max_sharpe_weights.png` | `figures_final/figure_18_max_sharpe_weights.svg` | Shows that the maximum-Sharpe portfolio is highly concentrated in HiTec and Utils. | Paper and PPT |

## Notes

- The paper figure number does not always match the legacy script figure number in the filename.
- Use the paper figure number in the manuscript and slides.
- Use the `figures_final/` file path when inserting or exporting final figures.
- This list supersedes draft and legacy figures in other folders.
