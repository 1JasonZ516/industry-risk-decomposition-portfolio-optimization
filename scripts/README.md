# Scripts

These scripts reproduce the main Python numerical workflow used in the project.

Recommended workflow order:

```bash
python3 scripts/plot_basic_figures.py
python3 scripts/plot_pca_figures.py
python3 scripts/plot_min_variance.py
python3 scripts/plot_out_of_sample.py
python3 scripts/plot_pc1_market_factor.py
python3 scripts/plot_performance_summary_rf.py
python3 scripts/plot_rolling_min_variance.py
python3 scripts/plot_max_sharpe_efficient_frontier.py
python3 scripts/plot_final_core_figures.py
python3 scripts/plot_final_7_revision.py
python3 scripts/plot_framework_figure.py
```

The workflow covers data visualization, covariance and PCA analysis, minimum-variance optimization, out-of-sample evaluation, rolling-window evaluation, and efficient-frontier analysis.

The modeling scripts can be run using the cleaned dataset in `data/` where applicable and write derived summaries to `notes/` and figures to `figures/` or `figures_final/`, depending on the script. Some scripts were originally run in the course-project folder structure, so local paths may need adjustment before rerunning them on another machine.

Raw Kenneth French source files are not included in this GitHub release. Reproducing the raw-data cleaning stage requires downloading the original 10 Industry Portfolios and Fama-French factor data separately from the Kenneth French Data Library.

The final curated figures included in this release are already stored in `figures_final/`. Running the scripts may overwrite generated outputs, so keep a separate copy if exact archived figures are needed.

Python was used for the main numerical computation and data-processing pipeline. MATLAB was used separately as a supporting tool for visualization and graphical presentation of the main results.
