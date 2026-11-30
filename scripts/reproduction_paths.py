"""Locate a locally supplied factor file for optional archived plots."""

import os
from pathlib import Path


def factor_input():
    default = Path(__file__).resolve().parents[1] / "data" / "F-F_Research_Data_Factors.csv"
    candidate = Path(os.environ.get("PORTFOLIO_FACTORS_CSV", str(default))).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(
            "Supply the original monthly Fama–French factor CSV using PORTFOLIO_FACTORS_CSV. "
            "Run scripts/reproduce.py for the factor-independent checks."
        )
    return candidate
