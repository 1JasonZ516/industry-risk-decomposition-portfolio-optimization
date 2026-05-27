# Data

Data source: Kenneth French Data Library.

This project uses:

- Monthly returns for 10 industry portfolios.
- Fama-French factor data, including `Mkt-RF` and `RF`.
- Sample period: 2016.01 to 2025.12.

Raw Kenneth French source files are not redistributed in this GitHub release. Users who want to reproduce the raw-data cleaning stage should download the original 10 Industry Portfolios and Fama-French Research Data Factors monthly files directly from the Kenneth French Data Library.

The 10 industry portfolios are:

- NoDur: Non-Durables
- Durbl: Durables
- Manuf: Manufacturing
- Enrgy: Energy
- HiTec: High Technology
- Telcm: Telecommunications
- Shops: Shops / Retail
- Hlth: Healthcare
- Utils: Utilities
- Other: Other

Included files:

- `industry_10_2016_2025_clean.csv`: processed 10-industry return data filtered to the project sample period.
- `README.md`: this data policy and provenance note.

The cleaned dataset is retained only to support educational reproducibility of this Linear Algebra course project. It contains the industry return matrix used by the project scripts and report.

Kenneth French returns are provided in percentage form. The Python scripts convert return columns to decimal returns by dividing by 100 before computing covariance matrices, PCA statistics, and portfolio returns where applicable.

The data belong to their original source. This repository does not provide investment advice or trading recommendations.
