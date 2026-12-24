# Seasonal Uccle experiments with BUCEX 1.0.1

The private project is ready for a fresh run. The data cover 539 consecutive meteorological seasons from MAM 1892 to SON 2026. All six responses use the joint initial slope update. The two means have Gaussian observations and the four extremes have GEV observations.

## BIOBOT

Copy the ZIP to your home directory. To keep the job running when you disconnect, start a new session with `tmux new -s bucex101` before the following commands.

```bash
cd ~
unzip bucex-1.0.1.zip
cd ~/bucex-1.0.1
conda activate bastiaan
bash run_paper.sh smoke
bash run_paper.sh paper
```

The launcher imports this project's own source code and limits numerical-library threads to one per worker. The existing environment needs NumPy, pandas, SciPy, threadpoolctl and Matplotlib. For a new environment, install dependencies from the project root with `python -m pip install -e '.[research]'`.

The smoke command checks the main analysis with 36 blocks and reopens its archive. The paper command runs the entire suite from the seasonal data and builds the manuscript. These commands use separate output directories. Detach from tmux with Ctrl+B, then D. Reattach with `tmux attach -t bucex101`.

| Command in the extracted directory | Action |
|---|---|
| `bash run_paper.sh plan` | Print all 39 paper commands without launching them |
| `bash run_paper.sh pilot` | Run the main model with four short chains on the complete record |
| `bash run_paper.sh paper` | Run 39 tasks and build 18 external manuscript PDFs |
| `JOBS=2 WORKERS=4 bash run_paper.sh paper` | Run two jobs simultaneously, using up to eight chain workers |
| `bash run_paper.sh figures` | Rebuild the manuscript PDFs and tables using saved paper outputs |
| `bash run_paper.sh final` | Optional longer version of the entire suite with its own outputs |
| `bash run_paper.sh figures-final` | Rebuild from the longer suite |

The default is one job with four chain workers. Select the number of simultaneous jobs according to available CPUs and memory. One full-length paper fit stores roughly 2.1 GB of uncompressed state arrays. Plan for tens of GB across the suite and extra space for compressed archives and temporary files. `OUTPUT` sets the output root, for example `OUTPUT=/path/to/scratch/bucex101 bash run_paper.sh paper`. Use the same root when rebuilding figures.

## Monitor progress and check results

From a second terminal in the project directory, use

```bash
tail -f results/logs/paper/main.log
cat results/logs/paper/status.json
cat results/main/paper/slope_diagnostics.csv
```

The JSON file lists tasks completed in the current invocation. Each log records the command, iterations and any errors. The suite returns a failure if an experiment fails. A rerun with the same options verifies and reuses compatible completed archives. A chain interrupted before the archive was written restarts. Changed settings require a fresh output directory.

`results/main/paper/slope_diagnostics.csv` reports the initial slope, rates after 1, 5 and 10 years, final rate, response-specific slope innovation SDs and the shared slope scale. The table includes rank-normalized split R-hat, bulk and tail ESS, lag-one correlation and bulk ESS divided by total chain seconds including warmup. The very short smoke run omits mixing metrics. `sampler.json` includes the mean number of joint-slope proposals for each series.

Inspect `results/manuscript/paper/tables/diagnostic_flags.csv` for individual parameters or dates with R-hat at least 1.01 or a bulk or tail ESS below 400. Review the initial rates, innovation scales and scientific contrasts separately. Completing the suite alone cannot establish convergence.

The 39 tasks comprise three analyses, 23 pooled sensitivity settings, nine private sensitivity settings, two validation tasks spanning five forecast origins, one pre-2019 refit and one prior calibration. This gives 41 fitted models in the full plan. The optional constant-linear benchmark has no dynamic slope and runs separately.

## Direct Python commands

The rest of this guide shows the Python entry points. Activate the environment and run the following in the project root when working without the shell launcher.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.paper --profile paper --dry-run
python -m research.check_fit results/main/paper
python -m research.regenerate_paper --run results/main/paper --out results/manuscript/paper --require-all
```

Use the last two commands only after the relevant fits have completed. The manuscript builder places figure PDFs in `figures/`, numerical results in `tables/` and an inventory in `index.csv` inside the chosen destination. Without `--require-all`, it reports any missing sibling fits and builds the available panels. Paper figures defined directly in the manuscript require no separate PDF.

The Python suite writes to `results/` by default. Select individual task groups with `--groups` and any combination of `analyses`, `sensitivity`, `private_sensitivity`, `validation`, `pre2019` and `priors`. The paper model, prior scales and simulation sizes live in `research/config/main.json`.

## Three seasonal analyses

| JSON configuration | Blocks | Observation dispersion | Innovation priors |
|---|---|---|---|
| `main.json` | seasons | repeats by season | shared half-normal scales |
| `private.json` | seasons | repeats by season | private fixed Normal SDs |
| `constant_dispersion.json` | seasons | constant per response | shared half-normal scales |

Run them independently:

```bash
python -m research.main --profile screen --workers 2
python -m research.private --profile screen --workers 2
python -m research.constant_dispersion --profile screen --workers 2
```

The three seasonal analyses compare shared versus private innovation priors
and seasonal versus constant observation dispersion. All use the same
precomputed series and current Normal priors and corrected sampler.

`main.json` is the reference; other files use `extends` plus nested overrides.
Configurations are validated and their resolved values saved. Unknown keys
and circular inheritance fail. A result directory cannot silently be reused
with a different configuration, input data or sampling profile.

## Reference settings

The joint slope update changes the sampling step and keeps the initial-rate prior at 0.01 °C per season (0.4 °C per decade). The seasonal calibration is `(A_level, A_slope, A_seasonal)=(.1,.002,.1)`.
Initial level and seasonal-contrast SDs are 10°C; initial-rate SD is .01°C per
season. The squared geometric-mean observation scale has an IG(2,2) prior;
seasonal log-scale contrast SD is .3 and GEV shape SD is .3. Private fits use
Normal amplitude priors with the same fixed SDs, without private hyperpriors.

| Profile | Chains | Retained per chain | Warmup per chain | Record |
|---|---:|---:|---:|---|
| smoke | 2 | 4 | 2 | First 36 blocks; workflow check only |
| pilot | 4 | 1,200 | 400 | Full specified record |
| screen | 2 | 1,000 | 1,000 | Full specified record |
| paper | 4 | 4,000 | 2,000 | Full specified record |
| final | 4 | 8,000 | 4,000 | Full specified record |

All these values are editable in JSON. They are run settings, not convergence
claims or a guarantee of a particular wall-clock time. The pre-2019 and
optional linear-benchmark smoke commands retain their actual training dates
while reducing iterations. Validation smoke uses an early artificial origin.

## Sensitivity settings

```bash
python -m research.sensitivity --list
python -m research.sensitivity --profile screen --variant 0 --workers 2
python -m research.sensitivity --profile screen --compare
```

`config/sensitivity.json` has **23 settings**, including the reference:

| Calibration or specification | Values |
|---|---|
| Shared level × slope grid | `{.05,.1,.2}` × `{.001,.002,.004}`: nine combinations |
| Seasonal innovation hyperprior SD | `.05`, `.2`, around reference `.1` |
| Initial-rate prior SD | `.005`, `.02`, around `.01` |
| Shape prior SD | `.15`, `.6`, around `.3` |
| Initial level and seasonal-contrast SDs, varied jointly | `5`, `20`, around `10` |
| IG observation-variance scale b, with shape a=2 | `.5`, `8`, around `2` |
| Seasonal log-scale contrast SD | `.15`, `.6`, around `.3` |
| Static seasonal cycle | No seasonal innovations |
| Tight innovation calibration | `(.01,.0001,.01)` |

Indices are zero-based, **0–22**, for a scheduler array. Each setting may run
independently. The comparison command generates separate figure sets by
question, so unrelated prior changes are not overlaid as 23 indistinguishable
curves. It includes levels, rates, seasonal evolution and fixed-threshold
risk. `path_comparison.csv` reports maximum differences between posterior
mean curves with explicit units; rate differences are per decade.
`completion.json` identifies missing settings in a partial comparison.

For the private fixed-Normal comparison, use the same nine level–slope pairs:

```bash
python -m research.sensitivity --config research/config/private_sensitivity.json \
  --profile screen --output results/private_sensitivity --workers 2
python -m research.sensitivity --config research/config/private_sensitivity.json \
  --profile screen --output results/private_sensitivity --compare
```

Here the grid changes the fixed Normal prior SDs directly. It does not change
private hyperpriors. No automatic “optimal” calibration is selected.

## Figures and tables

```bash
# Rebuild figures from stored draws, without rerunning MCMC.
python -m research.figures results/main/screen

# Compare the three independently completed seasonal analyses.
python -m research.compare results/main/screen results/private/screen \
  results/constant_dispersion/screen --output results/comparisons
```

To create the extra comparisons for the completed paper profile, run

```bash
python -m research.compare results/main/paper results/private/paper results/constant_dispersion/paper --output results/comparisons/paper
python -m research.sensitivity --profile paper --compare
python -m research.sensitivity --profile paper --config research/config/private_sensitivity.json --output results/private_sensitivity --compare
```

| Paper material | Output / entry point |
|---|---|
| Seasonal records and centred descriptive LOESS | `seasonal_records_six`, `seasonal_loess_overlay` |
| Levels and warming rates | Native `level`, `slope` figures |
| Initial/final cycle and seasonal histories | `cycle`, `seasonal_evolution` |
| Main QQ; appendix PIT/serial checks | `normal_qq`, `pit`, `acf` |
| Innovation/initial-rate/observation priors and posteriors | `prior_posterior_*`, `shared_scales` |
| Seasonal observation scales | Native `observation_scale` panels |
| Risk above/below fixed thresholds | `threshold_risk`, `risk_probabilities.csv` |
| Conditional seasonal return levels | `return_levels_<r>_year` |
| Thirty-year temperatures, with evolving location | `forecasts_30_year`, `forecasts_relevant_seasons` |
| Analytical calibration illustrated by prior draws | `research.prior_calibration` |
| 2019 forecast and TXx threshold-probability curve | `research.pre2019`: `summer_2019` |
| Historical and recent validation | `research.validation` |
| Calibration comparisons | `research.sensitivity --compare` |

Each fit directory contains `run.json`, `observations.csv`, `fit.bucex`,
`posterior_summary.csv`, `sampler.json`, `posterior_checks.csv` and
`residual_association.csv`. Figure-enabled runs also export risk and forecast
CSVs. The sampler metrics record actual acceptance and proposal diagnostics;
posterior summaries use actual saved draws.

Figures have no automatic titles. They use posterior/predictive means,
pointwise central 95% bands, consistent typography and TX-blue/TN-red styling.
LOESS is purely descriptive. Native `bx.plot` draws model-derived panels;
research code arranges panels and adds application labels. Set `plot.format`
to `pdf` for vector output. The JSON `return_years` list controls return-level
figures, and `risk_thresholds` controls response/season/tail selections.

## Prior calibration and 2019

```bash
python -m research.prior_calibration --profile paper
python -m research.pre2019 --profile screen --workers 2
```

The prior-calibration figure uses 50,000 joint parameter replications in the
paper profile, with seed 19830. Shared scales and response amplitudes are drawn
through `bx.prior_samples`; exact Gaussian horizon covariances give the level,
integrated-slope, seasonal, initial-rate and combined displacements at 10 and
30 years. These are prior implications for latent changes, excluding
observation variability. The exported SDs are not assumed to be 68% intervals:
the marginal distributions are scale mixtures. All six responses are exported;
the figure illustrates their common marginal calibration.

The pre-2019 fit ends at MAM 2019. It forecasts JJA 2019 and exports TXx risks
at 35, 36.6 and 39.7°C. Posterior means and intervals for conditional risks
remain distinct from prediction intervals for future observations.

## Validation

```bash
python -m research.validation --profile screen --workers 2
python -m research.validation --profile screen --recent --workers 2
# One separately scheduled origin, with a distinct output root:
python -m research.validation --profile screen --origin 1996-11-30 \
  --output results/validation_1996 --workers 2
```

Main origins are SON 1956, 1976 and 1996, with 30-year forecasts and no updates
using held-out observations. With the updated record through SON 2026 the
three windows each contain 120 observed seasonal blocks. Recent origins are SON 2015 and SON 2020.
Outputs include:

- Coverage at 90%, 95% and 99%, interval widths and counts of misses in each direction.
- A main LaTeX coverage/width table, with coverage expressed as percentages.
- Coverage, widths and signed forecast errors by forecast decade.
- Expected and observed seasonal threshold counts and predictive count-tail probabilities.
- Recent summer-TXx/winter-TNn paths, with predictive means, location and 95% intervals.

There are no default held-out CRPS or predictive-PIT plots. General diagnostic
functions remain available in the package. An optional constant-linear-trend
benchmark is provided by `research.linear_benchmark`, configured separately
in `config/linear_benchmark.json`: private priors, fixed seasonal location,
seasonal dispersion, and a 1970–SON-2015 training period. It exports coverage
and summer threshold counts. This is an explicitly specified reproducible
comparison; old numerical results are not copied into its outputs.

## Independent chains and portability

```bash
python -m research.main --profile paper --chain-id 0 --no-figures
python -m research.main --profile paper --chain-id 1 --no-figures
python -m research.main --profile paper --chain-id 2 --no-figures
python -m research.main --profile paper --chain-id 3 --no-figures
python -m research.combine results/main/paper/chains/chain_0 \
  results/main/paper/chains/chain_1 results/main/paper/chains/chain_2 \
  results/main/paper/chains/chain_3 --output results/main/paper_combined
```

The combined result retains each chain. Duplicate random streams and
incompatible fits are rejected. Private fits can additionally be split by
`--channel TXm` etc.; six responses with two chains each can use twelve cores
across six jobs. Pooling requires every participating channel inside each
chain. See `docs/parallel.md` for CPU budgets and scheduler-independent usage.
Machine-specific job files belong in the ignored `local/` or `job_scripts/`
directories. The project launcher is separate from the installed Python package.

## Data and publication provenance

All observations are stored in the single precomputed `data/Uccle_summaries.csv`
(539 complete seasons, MAM 1892–SON 2026). The loader
validates the block-end calendar and rejects missing
or incomplete interior blocks. It does not derive summaries from daily data.
See `data/README.md` and `data/SOURCES.md` for provenance and access terms.
The software license does not relicense the observations; do not commit or
redistribute the private CSV without permission.

Assess the full production fits before updating scientific results. Release smoke tests are execution checks only. Keep the saved fits,
resolved JSON, logs and hashes with the publication archive; generated
research results are intentionally excluded from the software release.
