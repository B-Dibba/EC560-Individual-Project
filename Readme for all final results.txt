# EC560 Final Project: BLP Airline Demand

**Author:** Baboucarr Dibba  
**Date:** December 12, 2026  
**Data:** BTS DB1B Q1 2025 — download from https://transtats.bts.gov/DatabaseInfo.asp?QO_VQ=EFI

## Replication Steps
1. Download DB1B Market, Coupon, Ticket CSV files for Q1 2025 to `data/raw/`. Only Readme files for these datasets are included in the raw folder because datasets are very large to commit to GitHub.
2. Run `Code/build_data.R` to produce `blp_airline_data.csv` in the `data/processed/`
3. Run `Code/build_data_final.R` to produce `blp_airline_data_pyblp.csv` in the `data/processed/`
4. Run `python Code/blp_estimation.py` to produce all the "blp_..." files in the output folder

## Software
- R 4.x with packages: tidyverse, fixest, data.table
- Python 3.9+ with: pyblp, pandas, numpy, scipy