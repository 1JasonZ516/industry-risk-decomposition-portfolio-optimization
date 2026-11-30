"""Recompute the factor-independent results from the archived monthly returns."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_final_7_revision import (
    compute_strategy_returns,
    plot_in_sample_risk,
    plot_oos_risk,
    plot_pca_explained_variance,
    plot_rolling_risk,
    read_returns,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_PERCENTAGES = {
    "pc1": "60.73%",
    "pc1_to_pc3": "88.24%",
    "full": ("4.52%", "3.51%", "22.29%"),
    "oos": ("2.97%", "2.65%", "10.62%"),
    "rolling": ("5.02%", "3.96%", "21.06%"),
}


def compute():
    returns = read_returns()
    expected_dates = pd.date_range("2016-01-01", "2025-12-01", freq="MS", name="Date")
    if not returns.index.equals(expected_dates) or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Expected the complete archived sequence of finite monthly returns.")
    spectrum = np.linalg.eigvalsh(returns.cov().to_numpy())[::-1]
    fractions = spectrum / spectrum.sum()
    metrics = compute_strategy_returns(returns)
    result = {"pc1": float(fractions[0]), "pc1_to_pc3": float(fractions[:3].sum())}
    for key in ("full", "oos", "rolling"):
        benchmark, minimum = metrics[f"{key}_equal"], metrics[f"{key}_minvar"]
        before, after = benchmark.std(ddof=1), minimum.std(ddof=1)
        result[key] = {
            "months": len(benchmark),
            "equal_weight_monthly_volatility": float(before),
            "minimum_variance_monthly_volatility": float(after),
            "relative_reduction": float((before - after) / before),
        }
    return returns, metrics, result


def check_archived(result):
    actual = {key: f"{result[key]:.2%}" for key in ("pc1", "pc1_to_pc3")}
    for key in ("full", "oos", "rolling"):
        actual[key] = tuple(f"{result[key][metric]:.2%}" for metric in (
            "equal_weight_monthly_volatility", "minimum_variance_monthly_volatility", "relative_reduction",
        ))
    differences = {key: (value, ARCHIVED_PERCENTAGES[key])
                   for key, value in actual.items() if value != ARCHIVED_PERCENTAGES[key]}
    if differences:
        raise ArithmeticError(f"Computed and archived results differ at published precision: {differences}")
    if [result[key]["months"] for key in ("full", "oos", "rolling")] != [120, 24, 84]:
        raise ArithmeticError("Full, held-out, or rolling evaluation counts changed.")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "reproduction",
                        help="New run directory. The command fails if this directory already exists.")
    parser.add_argument("--figures", action="store_true", help="Also regenerate four factor-independent plots.")
    args = parser.parse_args()

    output = args.output_dir.expanduser().resolve()
    protected = ("data", "figures_final", "notes", "paper", "presentation", "scripts", ".git")
    if output == ROOT or any(output.is_relative_to(ROOT / name) for name in protected):
        parser.error("Choose a new output directory outside the tracked research and source directories.")
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    returns, metrics, result = compute()
    result["published_precision"] = check_archived(result)
    result["estimation_window_months"] = 36
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.figures:
        figures = output / "figures"
        plot_pca_explained_variance(returns, output_dir=figures)
        plot_in_sample_risk(metrics, output_dir=figures)
        plot_oos_risk(metrics, output_dir=figures)
        plot_rolling_risk(metrics, output_dir=figures)
    print(json.dumps(result["published_precision"], indent=2))
    print(f"Verified 11 published quantities and 3 sample counts. Output: {output}")


if __name__ == "__main__":
    main()
