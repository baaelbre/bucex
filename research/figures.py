#!/usr/bin/env python3
"""Make all figures for the Uccle study from its saved posterior draws.

Run at the project root with python -m research.figures --input results_110/paper
Use --design for the data, diagrams and prior calibration before fitting.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Watermarked software test only.")
    parser.add_argument("--project", type=Path, help="BUCEX project root (default: auto).")
    parser.add_argument("--input", type=Path, help="BUCEX 1.1.0 result directory with fits and comparison tables.")
    parser.add_argument("--data", type=Path, help="Seasonal Uccle_summaries.csv (default: project data).")
    parser.add_argument("--design",action="store_true",help="Render the data, diagrams and prior calibration.")
    parser.add_argument("--out", type=Path, help="Output folder (default: PROJECT/uccle_110_figures).")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution. PDFs are vector graphics.")
    return parser.parse_args(argv)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import halfnorm, kstest, norm

# Preserve the order of the manuscript panels.
CHANNELS = ("TXm", "TXx", "TXn", "TNm", "TNx", "TNn")
BLUE, RED, TEAL, GOLD = "#2065a2", "#bf302a", "#3e7c78", "#bf8c32"
INK, GRAY, PLUM = "#253441", "#707b85", "#76517a"
SEASONS = {2: ("DJF", "--"), 5: ("MAM", "-."), 8: ("JJA", "-"), 11: ("SON", ":")}
SHADES = {"TX": {2:"#87251f", 5:"#c83630", 8:"#a01818", 11:"#df6354"},
          "TN": {2:"#103973", 5:"#3674af", 8:"#125d97", 11:"#5194ba"}}
FILENAMES = {
    "1": "data_exploration", "2": "state_space_model_structural", "3": "mcmc_sweep",
    "4": "structural_evolution", "5": "seasonal_evolution", "6": "normal_score_qq",
    "7": "levels", "8": "rates", "9": "historical_risks", "10": "summer_2019",
    "11": "validation_recent_paths", "12": "forecast_30y",
    "S1": "prior_calibration", "S2": "sensitivity_levels",
    "S3": "sensitivity_rates", "S4": "sensitivity_seasonal",
    "G1": "grid_warming", "G2": "grid_current_rate",
    "G3": "grid_seasonal_sd", "G4": "grid_future_risk",
}
RUNS = {"full": "full/smooth", "2019": "record/2019-05-31/smooth",
        "2015": "hindcast/2015-11-30/smooth", "2020": "hindcast/2020-11-30/smooth"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
    "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#637582", "text.color": INK, "axes.labelcolor": INK,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.alpha": .5,
    "grid.color": "#dce3e7", "axes.axisbelow": True, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": "white",
    "savefig.facecolor": "white", "lines.solid_capstyle": "round",
})


def require(test, message):
    if not test:
        raise ValueError(message)


def project_root(opts):
    if opts.project:
        return opts.project.expanduser().resolve()
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for p in (base, base.parent):
            if (p / "research/data/Uccle_summaries.csv").is_file():
                return p
    return Path.cwd()


class Study:
    """Load a single verified 1.1.0 study. No mixing across versions or profiles."""
    def __init__(self, opts):
        self.project=project_root(opts)
        self.smoke=opts.smoke
        profile='smoke' if self.smoke else 'paper'
        self.source=(opts.input or self.project/'results_110'/profile).resolve()
        require(self.source.is_dir(),'Specify the result folder for a completed 1.1.0 study.')
        print("Input",self.source,flush=True)
        meta=self.study=json.loads(self.read("comparison/study.json"))
        require(meta['version']=='1.1.0' and meta['profile']==profile,'Wrong fit release or profile.')
        self.spec, self.base = meta["spec"], meta["base"]
        self.settings = self.base["profiles"][meta["profile"]]
        self.priors = self.base["priors"]
        self.scales = {"slope": self.priors["slope_sd"], "seasonal": self.priors["seasonal_sd"]}
        self.diagnostics = self.table("diagnostics")
        require(len(self.diagnostics)==len(meta["jobs"]) and set(self.diagnostics.run)=={j["path"] for j in meta["jobs"]}
                and set(self.diagnostics.model)=={"smooth"} and set(self.diagnostics.fitted_version)=={"1.1.0"},
                "Use only the integrated random walk paper tasks.")
        from research.trends.plan import settings,jobs,grid
        from research.trends.storage import signature,complete
        spec,base=settings()
        require(spec==self.spec and base==self.base,"The study differs from the current configuration.")
        require({j.path for j in jobs(spec,base)}==set(self.diagnostics.run),"Study registry mismatch.")
        for job in jobs(spec,base):
            require(complete(self.source/job.path,job,signature(job,base,spec,profile),verify=True),
                    "Incomplete or stale run "+job.path)
        flags=self.diagnostics.flagged
        print(f"Diagnostics: {flags.sum()} flags in {flags.gt(0).sum()} of {len(flags)} reported fits.")
        self.h = self.table("reference_history")
        self.hist = self.table("history")
        self.proj = self.table("reference_projection")
        self.periods = self.table("reference_historical_risks")
        self.change = self.table("reference_changes")
        self.cal = self.table("calibrations")
        self.smooth = self.cal.loc[self.cal.model == 'smooth'].copy()
        slopes=grid(self.scales['slope'],spec['smooth_multipliers'])
        gamma=grid(self.scales['seasonal'],spec['seasonal_multipliers'])
        expect={(u,v) for u in slopes for v in gamma}
        for c in CHANNELS:
            fit = self.smooth.loc[self.smooth.channel==c]
            require(len(fit)==len(expect) and np.allclose(sorted(zip(fit.slope_sd,fit.seasonal_sd)),sorted(expect),atol=1e-14,rtol=1e-11),
                    'Incomplete structural prior experiment.')
        effects=self.table("changes")[["run","channel","seasonal_effect_30y","slope_effect_30y"]]
        self.grid=self.smooth.merge(effects,on=["run","channel"],validate="one_to_one")
        self.grid_paths = self.hist.loc[self.hist.run.isin(self.grid.run)].copy()
        self.seasonal_changes = (self.grid_paths.sort_values("date")
            .groupby(["channel","run","season"])["seasonal"]
            .agg(lambda z: z.iloc[-1]-z.iloc[0]).reset_index(name="change"))

        self.held = self.table("held_out").query("model == 'smooth'").copy()
        self.event = self.table("summer_2019").query("model == 'smooth'").set_index("threshold")
        self.post = pd.read_csv(io.BytesIO(self.read("full/smooth/posterior_summary.csv")),
                                index_col="parameter")
        self.obs = self.observations(opts.data)
        require(self.smoke or (self.settings["chains"] == 4 and self.settings["draws"] == 4000),
                "This manuscript uses four chains of 4,000 retained draws.")
        self.check()
        self.fits = {k:self.source/run/"fit.bucex" for k,run in RUNS.items()}
        for p in self.fits.values():
            require(p.is_file(),f"Missing posterior for the fitted diagnostics: {p}")

    def read(self, rel):
        return (self.source / rel).read_bytes()

    def table(self, name):
        df = pd.read_csv(io.BytesIO(self.read("comparison/" + name + ".csv")))
        if "date" in df:
            df["date"] = pd.to_datetime(df.date)
        return df

    def observations(self, supplied):
        parent = self.source if self.source.is_dir() else self.source.parent
        paths = [supplied] if supplied else [
            self.project / "research/data/Uccle_summaries.csv",
            parent / "full/smooth/observations.csv",
            self.project / "Uccle_summaries.csv", parent / "Uccle_summaries.csv",
            Path.cwd() / "Uccle_summaries.csv"]
        path = next((p for p in paths if p.is_file()), None)
        if path is None:
            raise FileNotFoundError("Figures 1 and 9 need the seasonal records. Use --data /path/to/Uccle_summaries.csv from the private project.")
        print(f"Observations: {path}")
        df = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
        require(set(df) == set(CHANNELS), "Expecting all six seasonal summaries.")
        df = df[self.base["data"]["series"]]
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        digests = {hashlib.sha256(v).hexdigest() for v in (raw, raw.replace(b"\n", b"\r\n"))}
        if self.study["data_sha256"] not in digests:
            run = json.loads(self.read("full/smooth/run.json"))
            hashes = {hashlib.sha256(df.to_csv(lineterminator=e).encode()).hexdigest() for e in ("\n", "\r\n")}
            require(run["data_sha256"] in hashes, "Observations differ from the fitted study. Check --data.")
        return df

    def check(self):
        dates = pd.date_range("1892-05-31", periods=539, freq=pd.offsets.QuarterEnd(startingMonth=11))
        require(self.obs.index.equals(dates) and np.isfinite(self.obs.values).all(),
                "Expected 539 complete seasons from MAM 1892 to SON 2026.")
        for model in ("smooth",):
            for c in CHANNELS:
                v = self.path(c, model)
                require(pd.DatetimeIndex(v.date).equals(dates), f"Invalid {model} dates for {c}")
        require(not self.hist.duplicated(["run", "channel", "date"]).any(), "Duplicate calibration rows.")
        for c in CHANNELS:
            v = self.held.loc[self.held.channel == c]
            np.testing.assert_allclose(self.obs.loc[v.date, c], v.observed, rtol=0, atol=1e-10)
        summers = self.obs.loc[self.obs.index.month == 8, "TXx"]
        old = summers.loc[:"2018"]
        self.previous, self.observed = old.max(), summers.loc["2019"].iloc[0]
        self.record_year = old.idxmax().year
        self.thresholds = [35., self.previous, self.observed]
        require(self.record_year == 1947 and np.allclose(self.thresholds, [35., 36.8, 39.7])
                and np.allclose(self.event.previous_summer_max, self.previous)
                and np.allclose(self.event.observed, self.observed), "Check the 2019 event data.")
        self.event = self.event.loc[self.thresholds]

    def path(self, c, model="smooth"):
        return self.h.loc[(self.h.model == model) & (self.h.channel == c)].sort_values("date")

    def future(self, c, model="smooth"):
        return self.proj.loc[(self.proj.model == model) & (self.proj.channel == c)].sort_values("date")

    def validation(self, c, year):
        return self.held.loc[(self.held.channel == c) &
                             (self.held.origin == f"{year}-11-30")].sort_values("date")


    # Draw-dependent quantities cannot be reconstructed from pointwise quantiles.
    def extras(self):
        extra = {}
        for tag, path in self.fits.items():
            import bucex as bx
            print(f"Reading {path}", flush=True)
            record = json.loads((path.parent / "run.json").read_text())
            exported = json.loads(self.read(RUNS[tag] + "/run.json"))
            for k in ("data_sha256", "bucex_version", "profile", "config"):
                require(record[k] == exported[k], f"Different {k} for {path}")
            require(record["profile"] == self.study["profile"] and record["bucex_version"] == "1.1.0"
                    and record["config"]["model"]["level"] == "static"
                    and record["config"]["model"]["slope"] == "dynamic", f"Wrong fit: {path}")
            from research.check_fit import verify_run
            fit = bx.load(path)
            verify_run(path.parent,fit)
            require((fit.chains, fit.draws) == (self.settings["chains"], self.settings["draws"]),
                    f"Unexpected chain length in {path}")
            origin = pd.Timestamp(fit["TXx"].index[-1])
            expected = self.obs.loc[:origin]
            for c in CHANNELS:
                require(fit[c].index.equals(expected.index), f"Wrong calendar in {path}")
                np.testing.assert_allclose(fit[c].y, expected[c].values, atol=1e-10, rtol=0)
            if tag == "full":
                require(origin == self.obs.index[-1], "Wrong end of full fit.")
                extra["scales"] = {k: np.array(fit.shared_scales[k]).ravel() for k in self.scales}
                for k, values in extra["scales"].items():
                    np.testing.assert_allclose(values.mean(), self.post.loc["tau." + k, "mean"],
                                               rtol=1e-6, atol=1e-10)
                extra["bands"] = seasonal_intervals(fit, self)
                extra["pits"] = posterior_pits(fit)
                extra["shapes"] = shape_draws(fit)
                extra["endpoint"] = endpoint_check(fit)
                gc.collect()
            # Same seeds, forecast horizons and training dates as research/trends/metrics.py.
            opts = dict(draws=self.settings["predictive_draws"],
                        seed=self.spec["predictive_seed"] + int(origin.strftime("%Y%m%d")))
            if tag == "full":
                pred = fit.predict(int(self.base["forecast_years"] * 4), **opts)
                ix = pred.index.month == 8
                for c in ("TXm", "TXx"):
                    y = pred.y[c][:, ix]
                    np.testing.assert_allclose(y.mean(0), self.future(c).prediction, atol=1e-6)
                    extra["quantiles", c] = np.quantile(y, [.95, .99], axis=0)
                del y
            else:
                n = 1 if tag == "2019" else 4 * self.base["validation"]["years"]
                dates = self.obs.index[self.obs.index > origin][:n]
                pred = fit.predict(len(dates), dates=dates, **opts)
                if tag == "2019":
                    require(dates[0] == pd.Timestamp("2019-08-31"), "Wrong 2019 forecast window.")
                    extra["record"] = summer_distribution(pred, self)
                    extra["shape_check"] = shape_sensitivity(extra["shapes"], fit, pred, self)
                else:
                    for c in ("TXx", "TNn"):
                        tab = self.validation(c, tag)
                        np.testing.assert_allclose(pred.y[c].mean(0), tab.forecast, atol=1e-6)
                        extra[tag, c] = stats(pred.location[c], axis=0)
            del pred, fit
            gc.collect()
        return extra


def stats(x, axis=None):
    lo, hi = np.quantile(x, [.025, .975], axis=axis)
    return np.mean(x, axis=axis), lo, hi


def seasonal_intervals(fit, d):
    bands = {}
    for c in CHANNELS:
        v = fit[c].path("seasonal")
        np.testing.assert_allclose(v.mean((0, 1)), d.path(c).seasonal, atol=1e-7)
        for month in SEASONS:
            ids = np.flatnonzero(fit[c].index.month == month)
            change = v[:, :, ids] - v[:, :, ids[0], None]
            bands[c, month] = stats(change, axis=(0, 1))
    return bands


def summer_distribution(pred, d):
    y = np.array([stats(pred.y[c][:, 0]) for c in CHANNELS])
    grid = np.unique(np.r_[np.linspace(30, 41, 221).round(2), d.thresholds])
    curves = np.array([stats(pred.risk(x, channel="TXx")[:, 0]) for x in grid])
    np.testing.assert_allclose(curves[np.searchsorted(grid, d.thresholds), 0],
                               d.event.probability, rtol=1e-6, atol=1e-10)
    return y, grid, curves


# Shared plotting conventions
def colour(c):
    return RED if c.startswith("TX") else BLUE


def year(t):
    return t.dt.year.to_numpy() + (t.dt.month.to_numpy() - 2) / 12


def history_axis(ax):
    ax.set_xlim(1892, 2027)
    ax.set_xticks([1900, 1940, 1980, 2020])
    ax.tick_params(axis="x", labelrotation=45)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def six(ylabel, same_y=False, height=4.8):
    fig, grid = plt.subplots(2, 3, figsize=(7, height), constrained_layout=True,
                             sharex=True, sharey=same_y)
    for c, ax in zip(CHANNELS, grid.flat):
        ax.set_title(c, loc="left", weight="bold")
        history_axis(ax)
    for ax in grid[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in grid[-1]:
        ax.set_xlabel("Year")
    return fig, grid


def legend(fig, ax, cols, size=8):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.015),
               ncol=cols, fontsize=size, columnspacing=1.5)


def band(ax, x, table, key, color, scale=1, ls="-", label=None, alpha=.18):
    mid, lo, hi = (table[key + tail].to_numpy() * scale for tail in ("", "_lower", "_upper"))
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)
    ax.plot(x, mid, color=color, lw=1.4, ls=ls, label=label)


def interval(ax, row, pos, color, weight=1.6):
    mid, lo, hi = row
    ax.hlines(pos, lo, hi, color=color, lw=weight)
    ax.plot(mid, pos, "o", ms=4, color=color, zorder=4)


def loess(x, y, span=.18):
    """Tricube local linear smoother from the original manuscript."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = max(3, int(np.ceil(span * len(x))))
    curve = np.empty_like(x)
    for i, t in enumerate(x):
        dist = np.abs(x - t)
        radius = np.partition(dist, k - 1)[k - 1]
        w = np.sqrt((1 - np.minimum(dist / radius, 1)**3)**3)
        design = np.column_stack((np.ones(len(x)), x - t))
        curve[i] = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)[0][0]
    return curve


def season_legend(fig):
    from matplotlib.lines import Line2D
    handles = [Line2D([],[],color=INK,ls=style,lw=1.4,label=name) for name,style in SEASONS.values()]
    fig.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.5,-.015))


def exploration(obs):
    fig = plt.figure(figsize=(10, 6.4), constrained_layout=True)
    layout = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.15])
    axes = [fig.add_subplot(layout[i, j]) for i in range(3) for j in range(2)]
    right = fig.add_subplot(layout[:, 2])
    month, years = obs.index.month, obs.index.year
    order = ("TXm", "TNm", "TXx", "TNx", "TXn", "TNn")
    for c, ax in zip(order, axes):
        col = colour(c)
        for m, (_, style) in SEASONS.items():
            color = SHADES[c[:2]][m]
            use = month == m
            ax.plot(years[use], obs.loc[use, c], color=color, lw=.82, ls=style, label=SEASONS[m][0])
        ax.set_title(c, loc="left", weight="bold")
        ax.set_ylabel("Temperature / °C")
        history_axis(ax)
        x = years + (month - 2) / 12
        z = obs[c] - obs[c].groupby(month).transform("mean")
        right.plot(x, loess(x, z), lw=1.4, ls={"m": "-", "x": "--", "n": ":"}[c[-1]],
                   color=col, label=c)
    for ax in axes[-2:]:
        ax.set_xlabel("Meteorological year")
    history_axis(right)
    right.axhline(0, color=GRAY, lw=.7)
    right.set(xlabel="Year", ylabel="Within-season anomaly / °C")
    right.legend(loc="upper left")
    season_legend(fig)
    return fig


# Standalone Matplotlib equivalents of the two in-text diagrams.
def diagram(number):
    h = 4.65 if number == "2" else 2.85
    fig, ax = plt.subplots(figsize=(7, h))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 7), ylim=(0, h))
    ax.set_axis_off()

    def frame(x, y, w, height, color, fill):
        p = FancyBboxPatch((x - w/2, y - height/2), w, height, lw=1,
                           edgecolor=color, facecolor=fill, boxstyle="round,pad=0.01,rounding_size=0.06")
        ax.add_patch(p)

    def box(x, y, w, color, formula, title=""):
        frame(x, y, w, .66, color, matplotlib.colors.to_rgba(color, .085))
        if title:
            ax.text(x, y + .14, title, weight="bold", ha="center", va="center", fontsize=10)
        ax.text(x, y - (.13 if title else 0), formula, ha="center", va="center", fontsize=12)

    def arrow(*points):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(*zip(a, b), color=INK, lw=1)
        ax.annotate("", points[-1], points[-2], arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=1, mutation_scale=11))

    if number == "2":
        frame(3.5, 1.74, 6.48, 3.32, "#aab9c5", "none")
        ax.text(6.6, .18, r"$j=1,\ldots,6$", ha="right", fontsize=9)
        box(3.5, 4.2, 3.15, PLUM, r"$\tau_c$", "Shared shrinkage scales")
        ax.text(5.3, 4.2, r"$c\in\{\beta,\gamma\}$", va="center", fontsize=10)
        box(3.5, 2.88, 3.36, PLUM, r"$s_{c,j},\ \alpha_{j,0},\ \beta_{j,0},\ \gamma^{(0)}_j$",
            "Structural coefficients")
        arrow((3.5, 3.85), (3.5, 3.23))
        for x, t in zip((1.22, 3.5, 5.78), ("t-1", "t", "t+1")):
            box(x, 1.83, 1.48, BLUE, r"$\mathbf{x}_{j," + t + "}$")
            box(x, .78, 1.48, "#b86932", "$Y_{j," + t + "}$")
            arrow((x, 1.48), (x, 1.13))
        arrow((1.8, 2.88), (1.22, 2.88), (1.22, 2.18))
        arrow((3.5, 2.53), (3.5, 2.18))
        arrow((5.2, 2.88), (5.78, 2.88), (5.78, 2.18))
        arrow((1.98, 1.83), (2.74, 1.83))
        arrow((4.26, 1.83), (5.02, 1.83))
    else:
        frame(3.5, 1.98, 6.82, 1.03, "#aab9c5", "none")
        ax.text(3.5, 2.65, r"$j=1,\ldots,6$", ha="center", fontsize=10)
        box(1.22, 1.98, 1.9, BLUE, r"$\widetilde{\mathbf{x}}_{j,1:T}$", "State paths")
        box(3.5, 1.98, 1.96, TEAL, r"$\alpha_{j,0},\beta_{j,0},\gamma^{(0)}_j,\mathbf{s}_j$", "Structure")
        box(5.78, 1.98, 1.9, "#b86932", r"$\kappa_j,\mathbf{u}_j,\xi_j$", "Observations")
        box(3.5, .52, 1.96, PLUM, r"$\tau_\beta,\tau_\gamma$", "Shared scales")
        arrow((2.19, 1.98), (2.5, 1.98))
        arrow((4.5, 1.98), (4.81, 1.98))
        arrow((5.78, 1.63), (5.78, .52), (4.5, .52))
        arrow((2.5, .52), (1.22, .52), (1.22, 1.63))
    return fig


# Figures 4, 5, 7 and 8. The level innovation is absent in the smooth model.
def learning(d, extra):
    draws = extra.get("scales")
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.9), constrained_layout=True)
    table = d.change.loc[d.change.model == "smooth"].set_index("channel")
    for j, (kind, a) in enumerate(d.scales.items()):
        top, x = axes[:, j]
        z = np.linspace(0, 3.4, 300)
        top.plot(z, halfnorm.pdf(z), color=GRAY, lw=1.3, label="Half-normal prior")
        v = draws[kind] / a
        top.hist(v, bins=45, density=True, color=PLUM, alpha=.6, label="Posterior")
        top.set_xlim(0, max(3.2, v.max()*1.01))
        top.set(xlabel=r"Shared scale $\tau/A$", title=kind.capitalize())
        if j == 0:
            top.set_ylabel("Density")
        key = kind + "_effect_30y"
        for i, c in enumerate(CHANNELS):
            v = table.loc[c, [key, key + "_lower", key + "_upper"]]
            interval(x, v.to_numpy(float), 5-i, colour(c))
        x.set_yticks(range(6), CHANNELS[::-1])
        x.set_ylim(-.5, 5.5)
        x.set_xlabel("30-year SD / °C")
        x.set_xlim(left=0)
    legend(fig, axes[0, 0], 2)
    return fig


def trajectory(d, key):
    fig, grid = six("Latent level / °C" if key == "level" else "Rate / °C per decade")
    for c, ax in zip(CHANNELS, grid.flat):
        v = d.path(c)
        band(ax, year(v.date), v, key, colour(c))
        if key == "rate":
            ax.axhline(0, color=GRAY, ls="--", lw=.7)
    return fig


def seasonality(d, extra):
    fig, axes = six("Seasonal change / °C", same_y=True, height=4.6)
    for c, ax in zip(CHANNELS, axes.flat):
        v = d.path(c)
        for m, (name, style) in SEASONS.items():
            col = SHADES[c[:2]][m]
            w = v.loc[v.date.dt.month == m]
            years = w.date.dt.year.to_numpy()
            change, lo, hi = extra["bands"][c, m]
            ax.fill_between(years, lo, hi, color=col, alpha=.16, lw=0)
            ax.plot(years, change, color=col, ls=style, lw=1.32, label=name)
        ax.axhline(0, ls="--", color=GRAY, lw=.65)
    season_legend(fig)
    return fig


def historical_risks(d):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), constrained_layout=True)
    periods = d.periods.loc[d.periods.model == "smooth"].set_index("channel")
    for ax, c in zip(axes.flat, ("TXx", "TNx", "TXn", "TNn")):
        v = d.path(c).dropna(subset=["risk"])
        r = periods.loc[c]
        require(v.date.dt.month.eq(r.month).all(), "Unexpected event season for " + c)
        xx = v.date.dt.year.to_numpy()
        band(ax, xx, v, "risk", colour(c), 100)
        for k, sel in [("first30", slice(30)), ("last30", slice(-30, None))]:
            x = xx[sel].mean()
            np.testing.assert_allclose(v.risk.iloc[sel].mean(), r[k], atol=1e-10)
            ax.vlines(x, 100*r[k+"_lower"], 100*r[k+"_upper"], color=INK, lw=1, zorder=4)
            ax.scatter([x, x], [100*r[k+"_lower"], 100*r[k+"_upper"]],
                       color=INK, marker="_", s=32, zorder=4)
            ax.scatter(x, 100*r[k], color=colour(c), marker="D", s=21,
                       edgecolor="white", linewidth=.4, zorder=5)
        sign = ">" if r["tail"] == "upper" else "<"
        t = f"{r.threshold:g}".replace("-", "−")
        ax.set_title(f"{SEASONS[r.month][0]} {c} {sign} {t} °C", loc="left")
        history_axis(ax)
        ax.set(xlabel="Year", ylabel="Seasonal probability / %",
               ylim=(max(0, ax.get_ylim()[0]), min(100, ax.get_ylim()[1])))
    return fig


# Figure 10. The 1947 record is the actual maximum in the analysis series.
def record_case(d, extra):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.2), constrained_layout=True,
                              gridspec_kw={"width_ratios": [1, 1.15]})
    y, grid, curve = extra["record"]
    for i, (c, (mu, lo, hi)) in enumerate(zip(CHANNELS, y)):
        a.vlines(i, lo, hi, color=colour(c), lw=1.25)
        a.scatter([i, i], [lo, hi], color=colour(c), marker="_", s=42)
        a.plot(i, mu, "o", ms=4, color=colour(c))
        a.scatter(i, d.obs.at[pd.Timestamp("2019-08-31"), c],
                  marker="D", s=24, color=INK, zorder=4)
    a.set_xticks(range(6), CHANNELS, rotation=45)
    a.set_title("A  JJA 2019 predictions", loc="left")
    a.set_ylabel("Temperature / °C")
    a.plot([], [], "o", color=GRAY, label="Predictive mean and 95% PI")
    a.plot([], [], "D", color=INK, label="Observed")
    legend(fig, a, 2, 7.5)
    p, lo, hi = 100 * curve.T
    # The lower limit may equal zero under a bounded GEV. It is clipped
    # only at the lower edge of the logarithmic plotting window.
    b.fill_between(grid, np.maximum(lo, 1e-4), hi, color=RED, alpha=.18, lw=0)
    b.plot(grid, p, color=RED, lw=1.3)
    for t, col in zip(d.thresholds, (GOLD, TEAL, RED)):
        z = d.event.loc[t, "probability"] * 100
        b.scatter(t, z, s=22, color=col, zorder=3,
                  label=f"{t:g} °C  ({z:.3g}%)")
        b.axvline(t, color=col, lw=.8, ls=":")
    b.set(xlim=(30, 41), yscale="log", ylim=(.0001, 100),
          xlabel="TXx threshold / °C", ylabel="Exceedance probability / %")
    b.set_title("B  Predicted upper tail", loc="left")
    b.legend(fontsize=7, loc="lower left")
    return fig


# Figure 6 uses the original manuscript's posterior-smoothed CDFs.
# The historical forecast PITs and the simulated KS checks are separate diagnostics.
def posterior_pits(fit):
    import bucex as bx
    columns={}
    for c in CHANNELS:
        columns[c]=bx.smoothed_pit(fit[c])
        require(np.isfinite(columns[c]).all(), "Nonfinite fitted CDF for "+c)
    return pd.DataFrame(columns, index=fit["TXx"].index).rename_axis("date")


def marginal_qq(pits):
    fig, grid = plt.subplots(2, 3, figsize=(7, 4.6), constrained_layout=True,
                             sharex=True, sharey=True)
    for c, ax in zip(CHANNELS, grid.flat):
        u = pits[c].to_numpy()
        n = len(u)
        z = np.sort(norm.ppf(np.clip(u, 1e-10, 1-1e-10)))
        q = norm.ppf((np.arange(n) + .5)/n)
        ax.scatter(q, z, s=6, color=colour(c), alpha=.7, linewidths=0)
        ax.plot([-3.6, 3.6], [-3.6, 3.6], ls="--", color=GRAY, lw=.8)
        ax.set_title(c, loc="left", weight="bold")
        ax.set(xlim=(-3.5, 3.5), ylim=(-3.8, 3.8))
    for ax in grid[:, 0]:
        ax.set_ylabel("Smoothed normal score")
    for ax in grid[-1]:
        ax.set_xlabel("Standard-normal quantile")
    return fig


def endpoint_check(fit):
    """Check exact GEV support for the record in *every* retained full-fit draw."""
    c = fit["TXx"]
    t = c.index.get_loc(pd.Timestamp("2019-08-31"))
    y = float(c.y[t])
    require(np.isclose(y, 39.7), "Unexpected 2019 value.")
    xi = c.parameters["xi"]
    mu, sigma = c.path()[:, :, t], c.sigma()[:, :, t]
    support = 1 + xi*(y-mu)/sigma
    require(np.isfinite(support).all() and support.min() > 0,
            "At least one draw violates the support at the 2019 record.")
    bounded = xi < 0
    gap = mu[bounded] - sigma[bounded]/xi[bounded] - y
    return dict(n=support.size, n_bounded=int(bounded.sum()),
                min_support=float(support.min()),
                median_gap_C=float(np.median(gap)) if gap.size else np.nan)


GEV_CHANNELS = ("TXx", "TNx", "TXn", "TNn")


def shape_draws(fit):
    # Keep one four-dimensional row per JOINT posterior draw. No independent shuffling.
    return np.column_stack([fit[c].parameters["xi"].ravel().copy() for c in GEV_CHANNELS])


def prior_ratio(xi, target, reference):
    # Weight is proportional to the product of four Normal prior density ratios.
    logw = -.5*(target**-2 - reference**-2)*np.sum(xi**2, axis=1)
    w = np.exp(logw-logw.max())
    return w/w.sum()


def shape_sensitivity(full_xi, fit, pred, d):
    """Reweight existing joint draws, never refit and never use the 2019 outcome for training.

    Full data provide the posterior summaries of shape. The independent pre-summer
    fit gives one-step risks. The same posterior index can occur more than once in
    the predictive simulation, so weight each path by its own parent draw.
    """
    base = float(d.priors["xi_sd"])
    require(np.isclose(base, .30), "Shape sensitivity expects the reference SD of 0.30.")
    record_xi = shape_draws(fit)
    ids = np.asarray(pred.draw_indices, dtype=int)
    require(fit["TXx"].index[-1] == pd.Timestamp("2019-05-31"), "Wrong 2019 forecast origin.")
    for j, c in enumerate(GEV_CHANNELS):
        np.testing.assert_allclose(pred.xi[c].reshape(-1), record_xi[ids, j], atol=1e-12)
    risk = np.column_stack([pred.risk(t, channel="TXx")[:, 0] for t in d.thresholds])
    np.testing.assert_allclose(risk.mean(0), d.event.probability, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(full_xi.mean(axis=0),
                               [d.post.at[c+".xi", "mean"] for c in GEV_CHANNELS],
                               atol=1e-8, rtol=1e-6)
    # Approximate MCSE from contiguous blocks of retained draws, nested in chains.
    # Group repeated predictive indices before computing the batch variability.
    blocksize = 200 if fit.draws % 200 == 0 else fit.draws
    blocks = ids//blocksize
    nblock = fit.chains*(fit.draws//blocksize)
    rows = []
    for sd in (.15, .30, .60):
        wf = prior_ratio(full_xi, sd, base)
        wr = prior_ratio(record_xi, sd, base)
        w = wr[ids]/wr[ids].sum()
        probs = w @ risk
        pieces = np.zeros((nblock, risk.shape[1]))
        np.add.at(pieces, blocks, w[:, None]*(risk-probs))
        se = np.sqrt(nblock/(nblock-1)*np.sum(pieces**2, axis=0))
        out = dict(sd=sd, ess_weights_full=1/(wf@wf), ess_weights_record=1/(wr@wr),
                   max_weight_full=wf.max(), max_weight_record=wr.max(),
                   record_draws=len(wr), full_draws=len(wf), batch_size=blocksize)
        for c, value in zip(GEV_CHANNELS, wf @ full_xi):
            out[c+"_xi"] = value
        for key, value, error in zip(("35", "36_8", "39_7"), probs, se):
            out["pct_"+key], out["mcse_pct_"+key] = 100*value, 100*error
        rows.append(out)
    result = pd.DataFrame(rows)
    require(np.isfinite(result.to_numpy()).all(), "Nonfinite sensitivity results.")
    np.testing.assert_allclose(result.loc[1, ["pct_35", "pct_36_8", "pct_39_7"]].to_numpy(float),
                               100*d.event.probability, atol=1e-7)
    return result


def write_diagnostics(folder, d, pits, extra):
    output = folder / "diagnostics"
    output.mkdir()
    tag = "smoothed"
    pits.to_csv(output / (tag+"_pits.csv"))
    checks = pd.read_csv(io.BytesIO(d.read("full/smooth/posterior_checks.csv")))
    checks.to_csv(output/"replicated_ks.csv", index=False)
    tail = d.held.loc[d.held.channel == "TXx", ["origin", "pit"]].copy()
    tail["above_95"] = tail.pit > .95
    tail["above_99"] = tail.pit > .99
    counts = tail.groupby("origin").agg(n=("pit", "size"), above_95=("above_95", "sum"),
                                        above_99=("above_99", "sum"))
    counts.to_csv(output/"TXx_held_out_tails.csv")
    ks = []
    for c in CHANNELS:
        u = pits[c].to_numpy()
        pd.DataFrame({"time":pits.index, "pit":u}).to_csv(output/(c+"_smoothed_pit.csv"), index=False)
        test = kstest(u, "uniform")
        ks.append(dict(channel=c, D=test.statistic, nominal_p_descriptive_only=test.pvalue))
    pd.DataFrame(ks).to_csv(output/"smoothed_pit_ks.csv", index=False)
    endpoint = extra["endpoint"]
    pd.DataFrame([endpoint]).to_csv(output/"record_support.csv", index=False)
    macros = [r"\UccleDrawstrue", r"\UccleRecordtrue", r"\UccleRecenttrue", rf"\def\RecordDraws{{{endpoint['n']:,}}}"]
    table = extra["shape_check"]
    table.to_csv(output/"shape_sensitivity.csv", index=False)
    for row, name in zip(table.itertuples(), ["Narrow", "Reference", "Wide"]):
        def define(key, value):
            macros.append("\\def\\"+name+key+"{"+value+"}")
        define("Shape", f"{row.TXx_xi:.3f}")
        define("Common", f"{row.pct_35:.2f}")
        define("Previous", f"{row.pct_36_8:.2f}")
        define("Record", f"{row.pct_39_7:.4f}")
        define("Error", f"{row.mcse_pct_39_7:.4f}")
        define("FullESS", f"{row.ess_weights_full:,.0f}")
        define("RecordESS", f"{row.ess_weights_record:,.0f}")
    # Weak overlap warrants a separate refit. Never describe a reweighting as a refit.
    if (table.ess_weights_full.min() < 400 or table.ess_weights_record.min() < 400
            or table.max_weight_record.max() > .01 or table.max_weight_full.max() > .01):
        macros.append(r"\UccleCautiontrue")
        print("Review the shape weights before interpreting the sensitivity table.")
    if not d.smoke:
        (folder/"fit_panels.tex").write_text("\n".join(macros)+"\n", encoding="utf-8")
    if d.smoke:
        return
    print("2019 shape-prior sensitivity using joint reweighting, percentages:")
    print(table[["sd","pct_35","pct_36_8","pct_39_7","mcse_pct_39_7","ess_weights_record"]]
          .to_string(index=False))



def recent(d, extra):
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.73), sharex="col", sharey="row",
                            constrained_layout=True)
    for j, origin in enumerate(("2015", "2020")):
        for i, (c, sn, t) in enumerate([("TXx", "JJA", 35.), ("TNn", "DJF", -10.)]):
            a = axes[i, j]
            frame = d.validation(c, origin)
            ids = frame.season.eq(sn).to_numpy()
            v = frame.loc[ids]
            x = v.date.dt.year.to_numpy()
            a.fill_between(x, v.lower95.to_numpy(), v.upper95.to_numpy(), color=colour(c), alpha=.17, lw=0)
            a.plot(x, v.forecast, color=colour(c), lw=1.3, label="Predictive mean")
            if (origin, c) in extra:
                mu, lo, hi = (z[ids] for z in extra[origin, c])
                a.fill_between(x, lo, hi, color=colour(c), alpha=.25, lw=0)
                a.plot(x, mu, color=colour(c), lw=1.05, ls="--", label="Location mean")
            a.scatter(x, v.observed, color=INK, s=15, label="Held-out observation", zorder=3)
            a.axhline(t, color=GRAY, lw=1.05, ls=":")
            a.set_title(f"{origin} origin, {sn} {c}", loc="left")
            a.set_ylabel("Temperature / °C")
            a.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            if i:
                a.set_xlabel("Meteorological year")
    legend(fig, axes[0, 0], 3)
    return fig


def projection(d, extra):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.9), constrained_layout=True)
    for ax, c in zip(axes[0], ("TXm", "TXx")):
        v = d.future(c)
        x = v.date.dt.year.to_numpy()
        ax.fill_between(x, v.location_lower.to_numpy(), v.location_upper.to_numpy(),
                        color="#751916", alpha=.22, lw=0, label="Location 95% interval")
        ax.fill_between(x, v.prediction_lower.to_numpy(), v.prediction_upper.to_numpy(),
                        color=colour(c), alpha=.16, lw=0, label="Observation 95% PI")
        ax.plot(x, v.prediction, color=colour(c), lw=1.4, label="Predictive mean")
        ax.plot(x, v.location, color="#751916", lw=1.35, ls="-.", label="Location mean")
        if ("quantiles", c) in extra:
            for z, ls, pct in zip(extra["quantiles", c], ("--", ":"), (95, 99)):
                ax.plot(x, z, ls=ls, color=colour(c), lw=.95, label=f"{pct}th percentile")
        obs = d.obs.loc[d.obs.index.month == 8, c].tail(11)
        ax.scatter(obs.index.year, obs, s=11, color=INK, label="Observed", zorder=4)
        ax.set_title(f"{c} summer forecasts", loc="left")
        ax.set_ylabel("Temperature / °C")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    for ax, t, key in zip(axes[1], (35., 39.7), ("risk", "risk_39_7")):
        v = d.future("TXx")
        band(ax, v.date.dt.year.to_numpy(), v, key, colour("TXx"), 100)
        ax.set_title(f"TXx > {t:g} °C", loc="left")
        ax.set(xlabel="Year", ylabel="Summer probability / %", ylim=(0, 101))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    legend(fig, axes[0, 0], 3, 7.6)
    return fig


# S1. Each pair of horizons uses the same initial rate and the same early shocks.
def prior_calibration(d):
    rng = np.random.default_rng(19830)
    n = d.settings["prior_draws"]
    steps = np.array([40, 120])
    tau = np.abs(rng.normal(size=(n, 2))) * [d.scales["slope"], d.scales["seasonal"]]
    s = rng.normal(size=(n, 2)) * tau
    beta_cov = [[sum((a-k)*(b-k) for k in range(1, min(a, b))) for b in steps] for a in steps]
    gamma_cov = 2*np.minimum.outer(steps//4, steps//4)
    slope = rng.multivariate_normal([0, 0], beta_cov, n) * s[:, :1]
    seasonal = rng.multivariate_normal([0, 0], gamma_cov, n) * s[:, 1:]
    initial = rng.normal(0, d.priors["initial_slope_sd"], (n, 1)) * steps
    parts = [slope, seasonal, initial, slope+seasonal+initial]
    labels = ["Integrated slope", "Seasonal", "Initial rate", "Combined"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.38), constrained_layout=True)
    for i, ax in enumerate(axes):
        ax.axvline(0, color=GRAY, lw=.7)
        for j, component in enumerate(parts):
            interval(ax, stats(component[:, i]), 3-j, PLUM)
        ax.set_yticks(range(4), labels[::-1])
        ax.set_ylim(-.5, 3.5)
        ax.set_title(("10 years", "30 years")[i], weight="bold", loc="left")
        ax.set_xlabel("Prior temperature contribution / °C")
    return fig


def sensitivity(d, key):
    """Only smooth fits enter these contrasts. Bands are ranges of means."""
    label = "Level difference / °C" if key=="level" else "Rate difference / °C per decade"
    fig,axes = six(label,height=4.8)
    for c,ax in zip(CHANNELS,axes.flat):
        v = d.grid_paths.loc[d.grid_paths.channel==c]
        frame = v.pivot(index="date", columns="run", values=key).sort_index()
        require(frame.shape==(539,d.grid.run.nunique()) and frame.notna().all().all(),"Incomplete history")
        delta = frame.subtract(frame["full/smooth"],axis="index").to_numpy()
        t = year(pd.Series(frame.index))
        col = colour(c)
        ax.fill_between(t,delta.min(1),delta.max(1),color=col,alpha=.2,lw=0)
        for curve in delta.T:
            ax.plot(t,curve,color=col,ls=":",lw=.42,alpha=.65)
        ax.plot(t,delta.max(1),color=col,lw=.8)
        ax.plot(t,delta.min(1),color=col,lw=.8)
        ax.axhline(0,color=GRAY,lw=.75,ls="--")
    return fig


def seasonal_sensitivity(d):
    fig,grid=plt.subplots(2,3,figsize=(7,4.4),sharex=True,sharey=True,constrained_layout=True)
    for c,ax in zip(CHANNELS,grid.flat):
        ax.set_title(c,loc="left",weight="bold")
        ax.axvline(0,lw=.7,ls="--",color=GRAY)
        for i,(sn,_) in enumerate(SEASONS.values()):
            q=d.seasonal_changes.query("channel==@c and season==@sn").set_index("run").change
            ax.hlines(3-i,q.min(),q.max(),color=colour(c),lw=2)
            ax.scatter([q.min(),q.max()],[3-i]*2,marker="|",color=colour(c),s=40)
            ax.plot(q.at["full/smooth"],3-i,"o",ms=4.5,mec="white",mew=.55,color=colour(c))
        ax.set_yticks(range(4),["SON","JJA","MAM","DJF"])
        ax.set_ylim(-.55,3.55)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.supxlabel("Change in seasonal effect / °C",size=10)
    return fig


def write_sensitivity(folder,d):
    """Keep empirical statements synchronized with the fitted grid."""
    out=folder/"diagnostics"
    d.grid.to_csv(out/"irw_calibrations.csv",index=False)
    d.seasonal_changes.to_csv(out/"irw_seasonal_changes.csv",index=False)
    d.diagnostics.to_csv(out/"study_diagnostics.csv",index=False)
    d.table("flags").to_csv(out/"flags.csv",index=False)
    stats=[]
    for c in CHANNELS:
        h=d.grid_paths.loc[d.grid_paths.channel==c]
        for k in ("level","rate","seasonal","level_lower","level_upper","rate_lower","rate_upper"):
            w=h.pivot(index="date",columns="run",values=k)
            span=w.max(axis=1)-w.min(axis=1)
            t=span.idxmax()
            stats.append(dict(channel=c,quantity=k,spread=span.at[t],date=t,
                              minimum_run=w.loc[t].idxmin(),maximum_run=w.loc[t].idxmax()))
    spans=pd.DataFrame(stats)
    spans.to_csv(out/"irw_maximum_spreads.csv",index=False)

    flagged=d.diagnostics.loc[d.diagnostics.flagged.gt(0),"run"].to_list()
    message=["SOFTWARE TEST ONLY" if d.smoke else "BUCEX 1.1.0 paper",
             f"{len(flagged)} of {len(d.diagnostics)} fits flagged. See flags.csv.",
             "G1–G4 show the crossed prior grid. The outlined cell is the reference.",
             "Axis labels give A_beta and A_gamma in seasonal-step units.",
             "Shading is scaled separately within each series. Values are printed in the cells.",
             "The 2056 events follow config/main.json. Mean and extreme thresholds differ.",
             "The 2019 shape check uses importance reweighting, without additional fits."]
    table=pd.read_csv(out/"shape_sensitivity.csv")
    if (table.ess_weights_full.min()<400 or table.ess_weights_record.min()<400
            or table.max_weight_full.max()>.01 or table.max_weight_record.max()>.01):
        message.append("Low overlap for a shape prior. Inspect weights before interpreting these results.")
    (out/"review.txt").write_text("\n".join(message)+"\n",encoding="utf-8")


def grid_plot(d,key,label):
    """Report each posterior summary at every combination of prior scales."""
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(2,3,figsize=(10.7,6.35),constrained_layout=True)
    for i,(ax,c) in enumerate(zip(axes.flat,CHANNELS)):
        data=d.grid.loc[d.grid.channel==c]
        tab=data.pivot(index="seasonal_sd",columns="slope_sd",values=key).sort_index()
        mat=tab.to_numpy()*(100 if key=="projection_risk" else 1)
        require(np.isfinite(mat).all(),"Nonfinite sensitivity values.")
        a,b=float(mat.min()),float(mat.max())
        spread=max(b-a,1e-9)
        ax.grid(False)
        ax.imshow(mat,origin="lower",aspect="auto",cmap=("Reds" if c.startswith("TX") else "Blues"),
                  vmin=a-.11*spread,vmax=b+.22*spread,interpolation="nearest")
        for (row,col),value in np.ndenumerate(mat):
            precision=2 if key=="projection_risk" else 3
            ax.text(col,row,f"{value:.{precision}f}",ha="center",va="center",size=8,
                    color="white" if (value-a)/spread>.59 else "#1b2024")
            if (np.isclose(tab.columns[col],d.scales['slope']) and
                    np.isclose(tab.index[row],d.scales['seasonal'])):
                ax.add_patch(Rectangle((col-.48,row-.48),.96,.96,ec=INK,lw=1.6,fill=False))
        ax.set_xticks(np.arange(len(tab.columns)),[f"{u:g}" for u in tab.columns],
                      rotation=27,ha="right",fontsize=8)
        ax.set_yticks(np.arange(len(tab.index)),[f"{u:g}" for u in tab.index],fontsize=8)
        title=c
        if key=="projection_risk":
            rule=d.base['risk_thresholds'][c]
            title+=(" > " if rule["tail"]=="upper" else " < ")+f"{rule['threshold']:g} °C"
        ax.set_title(title,loc="left",color=colour(c),weight="bold")
    fig.supxlabel(r"Slope prior scale $A_\beta$",size=10)
    fig.supylabel(r"Seasonal prior scale $A_\gamma$",size=10)
    fig.suptitle(label,size=12)
    return fig


def build(opts):
    project=project_root(opts)
    for folder in ("hpc/vendor","src","."):
        sys.path.insert(0,str(project/folder))
    import bucex as bx
    require(bx.__version__=="1.1.0","Use this release of BUCEX.")
    require(opts.dpi>0,"Use a positive resolution.")
    require(not(opts.design and opts.smoke),"Choose a single mode.")
    tag="smoke" if opts.smoke else "design" if opts.design else "paper"
    rootname={"design":"uccle_110_design","smoke":"uccle_smoke_only","paper":"uccle_110_figures"}[tag]
    directory=(opts.out or (project/rootname)).resolve()
    directory.mkdir(exist_ok=True,parents=True)
    require(directory!=project,"Select a separate output directory.")
    previous=directory/".mode"
    require(not previous.exists() or previous.read_text()==tag, "Use a separate folder for each mode.")
    require(previous.exists() or not (directory/"figure_index.txt").exists(), "Choose a fresh output directory.")
    if opts.design:
        from types import SimpleNamespace
        from research.trends.plan import settings
        from research.data import load_summaries
        spec,base=settings()
        d=SimpleNamespace(obs=load_summaries(opts.data or base["data"]["source"]),priors=base["priors"],
                          settings=base["profiles"]["paper"],scales={"slope":base["priors"]["slope_sd"],
                          "seasonal":base["priors"]["seasonal_sd"]})
    else:
        d=Study(opts)
        extra=d.extras()
        pits=extra["pits"]
        require(pits.shape==(539,6) and pits.index.equals(d.obs.index),"Check the PIT calendar.")
    figures = {
        "1": lambda: exploration(d.obs),
        "2": lambda: diagram("2"),
        "3": lambda: diagram("3"),
        "4": lambda: learning(d, extra),
        "5": lambda: seasonality(d, extra),
        "6": lambda: marginal_qq(pits),
        "7": lambda: trajectory(d, "level"),
        "8": lambda: trajectory(d, "rate"),
        "9": lambda: historical_risks(d),
        "10": lambda: record_case(d, extra),
        "11": lambda: recent(d, extra),
        "12": lambda: projection(d, extra),
        "S1": lambda: prior_calibration(d),
        "S2": lambda: sensitivity(d, "level"),
        "S3": lambda: sensitivity(d, "rate"),
        "S4": lambda: seasonal_sensitivity(d),
        "G1": lambda: grid_plot(d,"level_change","Change in level since MAM 1892 (°C)"),
        "G2": lambda: grid_plot(d,"final_rate","Warming rate in SON 2026 (°C per decade)"),
        "G3": lambda: grid_plot(d,"seasonal_effect_30y","30-year seasonal contribution, posterior mean SD (°C)"),
        "G4": lambda: grid_plot(d,"projection_risk","Projected event probabilities in 2056 (%)"),
    }
    assert list(figures)==list(FILENAMES)
    if opts.design:
        figures={k:figures[k] for k in ("1","2","3","S1")}
    with tempfile.TemporaryDirectory(dir=directory, prefix=".render-") as tmp:
        folder = Path(tmp)
        for sub in ("figures", "png"):
            (folder/sub).mkdir()
        if not opts.design:
            write_diagnostics(folder,d,pits,extra)
            write_sensitivity(folder,d)

        for number, render in figures.items():
            name = FILENAMES[number]
            print(f"Figure {number:>2}  {name}", flush=True)
            fig = render()
            if opts.smoke:
                fig.text(.5,.53,"SOFTWARE TEST ONLY", color=INK,alpha=.43,ha="center",
                         va="center",size=22,rotation=20,weight="bold")
            for sub, ext in (("figures", "pdf"), ("png", "png")):
                fig.savefig(folder/sub/(name+"."+ext), dpi=opts.dpi,
                            bbox_inches="tight", pad_inches=.06)
            plt.close(fig)
        if opts.design:
            caption="Design figures from observations and priors. No fits used."
        elif opts.smoke:
            caption="SOFTWARE TEST ONLY. No scientific inference."
        else:
            caption="The six fitted PIT panels use the average conditional CDF over 16,000 joint posterior draws."
        info=["BUCEX 1.1.0 • Integrated random walk • 539 seasons from MAM 1892 through SON 2026",
              "Red represents TX and blue represents TN.",caption,
              "G1–G4 show the sensitivity surfaces. Outlined cells are the reference.",""]
        info += [f"{i:>2}    figures/{FILENAMES[i]}.pdf" for i in figures]
        (folder/"figure_index.txt").write_text("\n".join(info)+"\n", encoding="utf-8")
        files = sorted(p.relative_to(folder) for p in folder.rglob("*") if p.is_file())
        bundle = folder / (rootname+".zip")
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in files:
                z.write(folder / rel, rel.as_posix())
        with zipfile.ZipFile(bundle) as z:
            require(z.testzip() is None, "Could not verify the output ZIP.")
        for rel in files+[Path(bundle.name)]:
            (directory/rel).parent.mkdir(exist_ok=True)
            (folder/rel).replace(directory/rel)
    previous.write_text(tag)
    print(caption)
    print(f"Wrote {len(figures)} vector PDFs and {len(figures)} PNGs to {directory}")
    print("Download:", directory / bundle.name)


if __name__ == "__main__":
    try:
        build(arguments())
    except (OSError, ValueError, ImportError, KeyError) as exc:
        raise SystemExit(f"Figure generation stopped: {exc}") from exc

