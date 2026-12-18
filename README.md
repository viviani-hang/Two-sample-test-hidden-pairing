# Two-sample testing with hidden pairing

## Quick start

On Windows, double-click **run.cmd** to run all the experiments. The full study includes large Monte Carlo experiments and can take a substantial amount of time. Progress is printed by group of settings.

```sh
python simulation.py --workers 4 --output rerun/results.xlsx
```

On other systems, run `python simulation.py` in the project folder. Use `--workers 1` to reduce memory use, or `--no-plots` to build the workbook without R. The Windows launcher looks first for a local .venv, then Anaconda under the user profile, then Python on PATH.

### Install once

Tested with Python 3.12.7, R 4.4.2 and readxl 1.4.5. In a Python 3.12 environment, run

```sh
python -m pip install -r requirements.txt
```

## Redraw figures without simulating

The supplied workbook contains all the statistics, limits and intervals used by the plots. Set the R working directory to the project folder and run

```r
source("plots.R")
save_hidden_pairing("figures", workbook = "results.xlsx")
```

## Files and outputs

| File | Role |
|---|---|
| `transport.py` | Full-sample tests, Gaussian calibration, transport plans, certificates, population examples and glucose alternatives |
| `block.py` | Split, Block, Block-SV, Block-adj, binary comparators, sensitivity scores and numerical checks |
| `simulation.py` | Designs, sample sizes, random draws, simulation loops, aggregation, paper tables and workbook export |
| `real_data.py` | NHANES selection, glucose analysis, threshold crossings and 500 random orderings |
| `plots.R` | All nine figures from Excel |

Open **Index** in the workbook to navigate to Table 1, Tables S1–S13 and the data sheets. The workbook stores the results needed for the paper by scenario and method, including counts, denominators, cutoffs, interval endpoints and paired differences. 

| Figure | PDF basename | Excel data |
|---|---|---|
| 1 | moderate-shape-native | moderate_shape_summary |
| 2 | binary-growing-paths | binary_growing_power |
| 3 | nhanes-cdf-band | nhanes_cdf_band |
| S1 | kernel-native | kernel_followup_summary |
| S2 | kernel-matched | kernel_followup_summary |
| S3 | continuous | continuous |
| S4 | binary-size | binary |
| S5 | binary-power | binary |
| S6 | nhanes-distributions | nhanes_cdf_band and nhanes_quantiles |

For Supplement S8.17, the simulation entry points are consolidated in `simulation.py`. The workbook replaces the separate result directories. Use `population` and `three_categories` for the population examples, `glucose_contrasts` for S8.5, `nhanes_overview` for the cost certificate, and `formula_checks` for numerical identities. The two block-count sheets and `kernel-sensitivity-results` contain the sensitivity analyses.

### Survey sources

National Center for Health Statistics, NHANES 2015–2016. The two included public data files are [fasting glucose](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/GLU_I.xpt) and [oral glucose tolerance](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/OGTT_I.xpt). The analysis links records by SEQN, retains complete glucose pairs with GTXDRANK equal to 1 and GTDDR2MN between 105 and 135 minutes, and uses the resulting 2,081 participants.

