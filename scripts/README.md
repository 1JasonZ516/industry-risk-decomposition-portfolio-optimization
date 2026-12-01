
# Reproduction

From the repository root, install the Python dependencies and run the core analysis.

```bash
python -m pip install -r requirements.txt -c constraints.txt
python scripts/reproduce.py --figures
```

The constraints record the direct dependency versions tested with Python 3.11. The default run uses `data/industry_10_2016_2025_clean.csv` and writes `outputs/reproduction/summary.json`. With `--figures` it also regenerates figures 3, 5, 8, and 15 in the run directory. The command checks eleven values at the paper's displayed precision and verifies the full, held-out, and rolling sample counts. Use `--output-dir` for subsequent runs. The destination must be new and separate from the tracked research and source directories.

The rolling strategy uses a trailing 36-month estimation window. The archived plot displays 12-month rolling standard deviations. The two reported volatility levels are sample standard deviations of the complete 84-month realized return series. The corrected Figure 15 labels identify these as full-period statistics. The original course figure and computed results are preserved.

## Other figures and factor inputs

Each individual plot script uses paths relative to its location and writes to `outputs/<script-name>/`. These scripts retain the course-era figures and intermediate outputs by analysis. The core entry point calls the original numerical functions in `plot_final_7_revision.py`. Its default path uses the NumPy/SciPy calculations used for the archived results.

The PC1–market factor comparison, RF-corrected performance summary, and maximum-Sharpe figures require a monthly Kenneth French factor CSV. Supply a locally obtained copy explicitly.

```bash
PORTFOLIO_FACTORS_CSV=/path/to/monthly_factors.csv python scripts/plot_pc1_market_factor.py
PORTFOLIO_FACTORS_CSV=/path/to/monthly_factors.csv python scripts/plot_performance_summary_rf.py
PORTFOLIO_FACTORS_CSV=/path/to/monthly_factors.csv python scripts/plot_final_7_revision.py
```

The expected input has a monthly section and the `Mkt-RF, SMB, HML, RF` header used by the original parser. `data/F-F_Research_Data_Factors.csv` is the default local path when the variable is unset. The original raw files and the MATLAB presentation workflow remain outside this portable run. See the [data notes](../data/README.md) for provenance and scope.
