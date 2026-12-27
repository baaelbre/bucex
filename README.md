# BUCEX 1.1.0

BUCEX fits Bayesian structural time series to means and block extremes. A model combines a latent trend, seasonal effects and an observation distribution. Named responses can share prior scales for innovations while retaining their own trajectories. Gaussian observations and upper or lower generalized extreme value (GEV) observations can be fitted together.

## Installation

Use Python 3.10 or later. From a source checkout, install the package with plotting support and run the synthetic example.

```bash
python -m pip install -e '.[plot]'
python examples/integrated_random_walk.py
```

The example simulates observations, fits three channels, verifies the trend recursion and simulates a forecast. It uses short chains for demonstration. The package requires NumPy, pandas, SciPy and threadpoolctl. Matplotlib is optional.

## Specify a model

```python
import bucex as bx

scale = bx.SeasonalScale(period=4)
model = bx.structural_model(
    {"TXm": bx.Gaussian(scale),
     "TXx": bx.GEV("upper", scale),
     "TNn": bx.GEV("lower", scale)},
    period=4,
    trend=bx.integrated_random_walk(),
    pooling=bx.Pooling(slope=bx.HalfNormal(0.0025),
                       seasonal=bx.HalfNormal(0.10)),
)
```

The integrated random walk has a free initial level and slope. The level advances by the preceding slope. Only the slope receives a trend innovation. In block units,

```text
alpha[t] = alpha[t-1] + beta[t-1]
beta[t]  = beta[t-1] + s_beta * epsilon[t]
```

There are four seasonal transitions per year in this example. The local rate per decade is therefore 40 times the slope. A separate stochastic dummy seasonal component describes departures from the level. Lower extremes enter in the original measurement units. The lower GEV observation law handles the sign convention.

The new structural_model constructor defaults to the integrated random walk. The lower-level Model, LocalLinearTrend, LocalLevel, Regression, Cycle and DummySeasonal interfaces remain available. A mapping creates a MultiSeriesModel. A single law creates a Model. Set the period explicitly for seasonal effects. Set the pooling scales in the units of the application.

## Fit and forecast

Supply a data frame named data with the three named columns, in temporal order, and a regular DatetimeIndex. Put multiprocessing code under the usual Python main guard in a script.

```python
if __name__ == "__main__":
    fit = bx.fit(data, model=model, steps_per_year=4,
                 mcmc=bx.MCMC(chains=4, workers=4, warmup=2000,
                              draws=4000, seed=110001, slope_update="joint_laplace"))
    print(fit.summary())
    rates = 40 * fit["TXx"].path("slope")
    pits = bx.smoothed_pit(fit["TXx"])
    forecast = fit.predict(12, draws=5000, seed=2026)
    risk = forecast.risk(35, channel="TXx")
    fit.save("fit.bucex")
    restored = bx.load("fit.bucex")
    bx.plot(restored, "normal_qq", channel="TXx", path="qq.pdf")
```

Posterior paths preserve chain, retained draw and time as separate dimensions. The fitted PIT averages conditional CDFs over chains and draws. The normal Q–Q plot applies the inverse normal CDF to those averages. This is an in-sample diagnostic. Time-ordered validation uses forecasts based exclusively on observations up to the forecast origin.

## Calibrate prior scales

```python
print(bx.prior_change_sd(30, period=4, slope=.0025, seasonal=.10,
                         initial_slope=.01))
```

This gives prior standard deviations of the separate contributions to a same-season change, including the initial slope. Observation error is excluded. For shared scales, the inputs are the scale parameters of the half-normal distributions.

## Inference and limitations

Gaussian paths use forward filtering and backward sampling. For GEV paths a Laplace approximation gives a Gaussian proposal and a Metropolis–Hastings correction uses the exact likelihood. The hierarchical model shares innovation scales. Conditional independence of responses still applies. A fitted GEV shape is constant through time. Forecasts propagate fitted dynamics, without assumptions about future external forcing.

Read [inference](docs/inference.md), [extending the model](docs/extending.md), [plotting](docs/plotting.md) and [parallel computation](docs/parallel.md) for details.

## Uccle study

The [research guide](research/README.md) documents the 25 prior calibrations, five historical forecasts, 2019 case, diagnostic tables and figures. The [Skiddo guide](SKIDDO.md) gives cluster commands. The research scripts use the public BUCEX API. RMI observations are excluded from the public source distribution and wheel. The synthetic examples work independently of the Uccle data.

## Development

```bash
python -m pip install -e '.[dev,research]'
python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

The MIT licence covers the software. See LICENSE and CITATION.cff. The Uccle data have separate access conditions.

