# Uccle research workflow

Run commands from the project root. On Skiddo use [the Slurm controller](../SKIDDO.md). On a workstation with Python 3.10 or later, install dependencies and check the complete pipeline.

```bash
python3 -m pip install -e '.[research]'
bash run_paper.sh plan
bash run_paper.sh check
bash run_paper.sh all --profile smoke
```

The smoke profile uses the complete calendar and very short chains. Its diagnostic warnings are expected. It tests code only. For the full study on a workstation, use the following command. Each fit runs four chains and fits are processed in sequence.

```bash
bash run_paper.sh all --profile paper
```

For individual stages, use the following sequence. A completed fit with a matching 1.1.0 record is skipped. An inconsistent saved fit is rejected.

```bash
bash run_paper.sh main --profile paper
bash run_paper.sh sensitivity --profile paper
bash run_paper.sh forecasts --profile paper
bash run_paper.sh report --profile paper
```

Use `bash run_paper.sh status --profile paper` to see which runs are missing. To run a particular row from the plan, use `bash run_paper.sh fit --profile paper --task 1`. Change the base directory with `--out PATH` for each step if a separate replication is needed. The profile is appended to that path.

## Model

The six summaries refer to 539 complete seasons from MAM 1892 through SON 2026. Data provenance and access are documented in [data/SOURCES.md](data/SOURCES.md). Supply the authorised file at `research/data/Uccle_summaries.csv` when working from the public source tree. The private project includes the file.

The structural model has an integrated random walk with a stochastic slope and a deterministic level update given the previous state. The initial slope and initial level are estimated. A stochastic seasonal component completes the location. Seasonal observation scales are estimated separately. TXm and TNm use Gaussian observations. TXx and TNx use upper GEV observations. TXn and TNn use lower GEV observations in the original units. The six channels share the slope and seasonal innovation scales.

## Prior experiment

| Scale | Quarter | Half | Reference | Double | Fourfold |
|---|---:|---:|---:|---:|---:|
| A_beta | 0.000625 | 0.00125 | 0.0025 | 0.005 | 0.010 |
| A_gamma | 0.025 | 0.050 | 0.100 | 0.200 | 0.400 |

The 25 combinations are full fits. The centre is fitted once. The middle nine combinations examine sensitivity near the reference. The outer ring tests wider departures. The hyperparameters are half-normal scales, measured per seasonal step. They govern the spread of the signed innovation amplitudes. Keep the 1980 reference year and the observation priors fixed when comparing these fits.

The reference integrated slope contribution has prior SD 1.886 °C over 30 years. Across the row of slope settings this SD goes from 0.471 to 7.542 °C. For the seasonal contribution the corresponding 30-year SDs go from 0.194 to 3.098 °C. These exclude observation variation and the initial rate. The widest settings are deliberate stress tests. See `comparison/prior_horizons.csv` for all 10-year and 30-year calibrations.

The two grids are specified by `smooth_multipliers` and `seasonal_multipliers` in `research/config/trends.json`. The reference scales are `slope_sd` and `seasonal_sd` in `research/config/main.json`. The latter file also specifies the sampler, priors, event thresholds and forecast origins. Change settings before submitting. Use a separate output directory after a design change.

## The 31 jobs

| Tasks | What is estimated |
|---|---|
| 1 | Full-record reference fit |
| 2–25 | Remaining 24 combinations of the two prior scales |
| 26–30 | Refits through SON 1956, 1976, 1996, 2015 and 2020 |
| 31 | Fit through MAM 2019 for the JJA 2019 case |

Each paper fit uses four chains of 2,000 warm-up and 4,000 retained iterations. The model uses the joint slope update with a Laplace reference. The paper profile uses 50,000 predictive simulations. The 2019 case includes the previous record of 36.8 °C in 1947 and the subsequent 39.7 °C observation. Only observations through the forecast origin enter the training likelihood. The separate shape-prior check reweights the four joint GEV shapes at prior SDs 0.15, 0.30 and 0.60 and reports weight concentration.

The supplementary local linear experiment is isolated in `research/llt.py`. Run `bash run_paper.sh llt --profile paper` separately to fit its nine level and slope settings. It writes under `exploratory/` and never enters the main study, its report or the Slurm array. It has its own `config/llt.json`.

## Outputs

Results use `results_110/paper/` or the corresponding profile folder.

| File or directory | Purpose |
|---|---|
| `full/smooth/fit.bucex` | Complete reference draws |
| `comparison/diagnostics.csv` and `comparison/flags.csv` | Review convergence before interpreting results |
| `sensitivity/grid.csv` | All 25 settings and six channels with estimates and intervals |
| `sensitivity/contrasts.csv` | Full ranges, central 3 × 3 ranges, one-scale changes and the corner interaction |
| `comparison/history_spreads.csv` | Ranges of level and rate estimates at each date |
| `comparison/scores.csv` | Forecast errors, CRPS, coverage, width and Brier scores |
| `comparison/threshold_counts.csv` | Observed and predicted event counts |
| `comparison/summer_2019.csv` | Three pre-summer exceedance probabilities |
| `plots/diagnostics/review.txt` | Checks to review alongside the diagnostic tables |
| `plots/diagnostics/shape_sensitivity.csv` | Shape-prior importance weights and probability summaries |
| `plots/figures/` and `plots/png/` | 20 Matplotlib figures in both formats |
| `bucex110_trends_paper.zip` | Numerical exports without posterior archives |
| `plots/uccle_110_figures.zip` | Figures, figure index and diagnostics |

The four additional grids report historical warming, the endpoint rate, seasonal variation and projected risk. Each panel uses a separate colour range. Numbers give the estimates and a box marks the reference. Daytime TX is red and nighttime TN is blue. For the Q–Q panels the script averages fitted CDFs over all 16,000 draws before the inverse-normal transform. It checks fitted dates, observations, parameter summaries and simulated predictions.

The report records potential convergence problems at R-hat of 1.01 or higher, bulk or tail ESS below 400, or non-finite diagnostics. The deterministic level innovation is excluded. Grid spreads describe variation between fits. They are distinct from the posterior intervals within each fit. Check the Monte Carlo diagnostics before comparing small differences.

To redraw locally from full results, keep the fit archives and comparison folder together.

```bash
python3 -m research.figures --input results_110/paper --out results_110/paper/plots
```

To generate the data figure, diagrams and prior calibration before any fits, run `python3 -m research.figures --design`.

