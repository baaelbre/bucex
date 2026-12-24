"""Build the manuscript PDFs from the completed seasonal paper suite.

Run python -m research.regenerate_paper --run results/main/paper from the project root.
The command reads saved fits and never starts MCMC.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm, halfnorm, invgamma, kstest
from scipy.optimize import brentq
from scipy.special import gammaln

CH = ["TXm", "TXx", "TXn", "TNm", "TNx", "TNn"]
BLUE, RED, TEAL, GOLD, GRAY = "#24658a", "#a44839", "#3e7c78", "#bf8c32", "#707b85"
SEASONS = {2: "DJF", 5: "MAM", 8: "JJA", 11: "SON"}
EXTREMES = {"TXx": (8, 35, "upper"), "TNx": (8, 25, "upper"),
            "TXn": (2, 0, "lower"), "TNn": (2, -10, "lower")}
NAMES = {
    "1": "data_exploration", "4": "structural_evolution", "5": "seasonal_evolution",
    "6": "normal_score_qq", "7": "levels", "8": "rates", "9": "historical_risks",
    "10": "summer_2019", "11": "validation_recent_paths", "12": "forecast_30y",
    "S1": "prior_calibration", "S2": "sensitivity_levels", "S3": "sensitivity_rates",
    "S4": "seasonal_sensitivity", "S5": "structural_coefficients_prior_posterior",
    "S6": "initial_seasonal_prior_posterior", "S7": "observation_coefficients_prior_posterior",
    "S8": "observation_seasonal_prior_posterior",
}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
    "axes.titlesize":11, "axes.labelsize":9, "axes.spines.top":False,
    "axes.spines.right":False, "axes.edgecolor":"#637582", "text.color":"#253441",
    "axes.labelcolor":"#253441", "axes.grid":True, "grid.alpha":.5,
    "grid.color":"#dce3e7", "axes.axisbelow":True, "pdf.fonttype":42,
    "savefig.facecolor":"white", "figure.facecolor":"white", "legend.frameon":False})


class MissingInput(Exception):
    """Report a missing figure input and continue with independent figures."""


def need(p):
    if not p.is_file():
        raise MissingInput(str(p))
    return p


def read_run(folder):
    record = json.loads(need(folder/'run.json').read_text(encoding="utf-8"))
    cfg = record['config']
    if (cfg['model']['period'] != 4
            or cfg['pooling'] != 'shared' or record['profile'] not in ('paper', 'final')
            or cfg['model']['steps_per_year'] != 4 or cfg['plot']['interval'] != .95):
        raise ValueError(f"{folder} must be a pooled seasonal paper run with 95% intervals.")
    source = need(folder/'observations.csv')
    raw = source.read_bytes().replace(b'\r\n', b'\n')
    digests = {hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b'\n', b'\r\n'))}
    if record.get('data_sha256') and record['data_sha256'] not in digests:
        raise ValueError(f"{source} differs from the data fingerprint in run.json")
    data = pd.read_csv(source, index_col="date", parse_dates=True)
    time = data.index
    if not (set(data) == set(CH) and np.isfinite(data.values).all() and
            time.month.isin(SEASONS).all() and time.is_month_end.all() and
            np.all(np.diff(time.year * 12 + time.month) == 3)):
        raise ValueError(f"Invalid seasonal data in {source}")
    return record, data


def summaries(folder):
    s = pd.read_csv(need(folder/'posterior_summary.csv'), index_col="parameter")
    if s.index.has_duplicates:
        raise ValueError(f"Duplicate parameters in {folder}")
    return s


def series(s, time, c, component, multiplier=1.):
    # The LocalLinearTrend exports the level twice, and the CSV keeps "trend".
    key = [f'{c}.{component}[t={i}]' for i in range(1,len(time)+1)]
    if not set(key).issubset(s.index):
        raise MissingInput(f"Complete {c}.{component} path summaries")
    d = (s.loc[key, ['mean','lower','upper']] * multiplier).reset_index(drop=True)
    d.insert(0, "time", time)
    return d


def quantiles(x, axis=None):
    a = np.asarray(x)
    lo, hi = np.quantile(a, [.025,.975], axis=axis)
    return dict(mean=a.mean(axis=axis), lower=lo, upper=hi)


def load_fit(folder, record, observations):
    import bucex as bx
    f = bx.load(need(folder/'fit.bucex'))
    if (f.chains, f.draws) != (record['mcmc']['chains'],record['mcmc']['draws']):
        raise ValueError(f"Unexpected chain shape in {folder}")
    for c in CH:
        if not (np.array_equal(f[c].index.to_numpy(), observations.index.to_numpy()) and
                np.allclose(f[c].y, observations[c], rtol=0, atol=1e-10)):
            raise ValueError(f"Saved fit differs from {c} in {folder}/observations.csv")
    if (folder/'posterior_summary.csv').is_file():
        tab = summaries(folder)
        for c in CH:
            k = f"{c}.trend[t={len(observations)}]"
            if k in tab.index and not np.isclose(f[c].path("level")[:,:,-1].mean(),
                                                 tab.loc[k,'mean'],atol=1e-7,rtol=1e-7):
                raise ValueError(f"{k} differs between fit and summary in {folder}")
    return f


class Study:
    def __init__(self, path, output, root, csv_only):
        self.run = path
        self.record, self.obs = read_run(path)
        self.time = self.obs.index
        self.config = self.record["config"]
        self.settings = self.record["settings"]
        self.root = root
        self.out, self.output = output, output/'tables'
        self.output.mkdir(exist_ok=True, parents=True)
        self.native = not csv_only and (path/'fit.bucex').is_file()
        self.csv_only = csv_only
        self.ready, self.skips, self.prior_comparisons = [], {}, []
        self.s = summaries(path)
        self.cases = {}
        self.sds = {}
        self.tables = {}
        for c in CH:
            self.tables[c+'_level.csv'] = series(self.s,self.time,c,'trend')
            self.tables[c+'_slope_C_per_decade.csv'] = series(self.s,self.time,c,'slope',40)
        print(f'{len(self.obs)} seasons, {self.time[0].date()} to {self.time[-1].date()}')
        if not self.native:
            print("Using exported summaries. Draw-dependent panels are skipped.")

    def anchors(self):
        return {k:self.config['priors'][k+'_sd'] for k in ('level','slope','seasonal')}

    def seasonal_data(self):
        return self.obs

    def read(self, name):
        return self.tables[name]

    def save(self, fig, name, preview=False):
        folder = self.out / ('previews' if preview else 'figures')
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / (name+'.pdf')
        fig.savefig(dest, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
        self.ready.append(name)
        print('Saved', dest, flush=True)

    def try_plot(self, ids, func):
        try:
            func(self)
        except MissingInput as e:
            for i in ids.split():
                if NAMES[i] not in self.ready:
                    self.skips[i] = str(e)
            print('Skipped', ids, 'due to missing input', e, flush=True)
            plt.close('all')

    def variant(self, name):
        if name == 'reference':
            return self.config, self.s, self.run
        if name not in self.cases:
            path = self.root/'sensitivity'/self.record['profile']/name
            rec, obs = read_run(path)
            if not (obs.index.equals(self.time) and np.allclose(obs[CH],self.obs[CH],atol=1e-10,rtol=0)):
                raise ValueError(f"{path} differs from main observations")
            if rec['config']['name'] != name:
                raise ValueError(f"Unexpected configuration in {path}")
            self.cases[name] = rec['config'], summaries(path), path
        return self.cases[name]

    def finish(self):
        rows = [dict(figure=i,file='figures/'+name+'.pdf',created=name in self.ready,
                     missing=self.skips.get(i,'')) for i,name in NAMES.items()]
        pd.DataFrame(rows).to_csv(self.out/'index.csv', index=False)
        if self.prior_comparisons:
            pd.DataFrame(self.prior_comparisons).to_csv(self.output/'prior_comparisons.csv',index=False)
        print(f"Generated {sum(r['created'] for r in rows)} of {len(rows)} external figure PDFs. See {self.out/'index.csv'}.")


def yr(d):
    t = pd.to_datetime(d.time)
    return t.dt.year + (t.dt.month-2)/12


def required(d, cols, name):
    if not set(cols).issubset(d):
        raise ValueError(f'Missing columns in {name}')


def panel(size=(7, 4.8), samey=False):
    return plt.subplots(2, 3, figsize=size, layout="constrained", sharex=True, sharey=samey)


def historyaxis(ax):
    ax.set_xlim(1892, 2027)
    ax.set_xticks([1900, 1940, 1980, 2020])
    ax.tick_params(axis="x", labelrotation=45)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def bands(ax, d, col, scale=1, label=None):
    required(d, ["time", "mean", "lower", "upper"], "trajectory table")
    x = yr(d)
    ax.fill_between(x, scale*d.lower, scale*d.upper, color=col, alpha=.18, lw=0)
    ax.plot(x, scale*d["mean"], color=col, lw=1.4, label=label)


def legend(fig, ax, ncol=2, fontsize=8):
    # 'outside lower center' requires Matplotlib >=3.7. Use a 3.6-compatible layout.
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, -.015), ncol=ncol, fontsize=fontsize)


def loess_linear(x, y, fraction=.18):
    """Local linear LOESS, tricube weights, no robustness reweighting."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not 0 < fraction <= 1 or len(x) < 3:
        raise ValueError("LOESS needs at least three observations and a span in (0,1]")
    neighbours = max(3, int(np.ceil(fraction * len(x))))
    result = np.empty_like(y)
    for i, xi in enumerate(x):
        distance = np.abs(x - xi)
        radius = np.partition(distance, neighbours-1)[neighbours-1]
        w = (1 - np.minimum(distance / radius, 1)**3)**3
        design = np.column_stack([np.ones(len(x)), x - xi])
        result[i] = np.linalg.lstsq(design * np.sqrt(w[:, None]),
                                    y * np.sqrt(w), rcond=None)[0][0]
    return result


def plot_exploration(ctx):
    data = ctx.seasonal_data()
    fig = plt.figure(figsize=(10, 6.4), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.15])
    axes = [fig.add_subplot(grid[i, j]) for i in range(3) for j in range(2)]
    overlay = fig.add_subplot(grid[:, 2])
    order = ["TXm", "TNm", "TXx", "TNx", "TXn", "TNn"]
    months = data.index.month
    # A winter's label is the year in which it ends.
    season_year = data.index.year
    colors = [BLUE, RED, GOLD, TEAL, "#78618c", GRAY]
    smooths = []
    for c, ax, color in zip(order, axes, colors):
        for month, col in [(2, BLUE), (5, TEAL), (8, RED), (11, GOLD)]:
            selected = months == month
            ax.plot(season_year[selected], data.loc[selected, c],
                    color=col, lw=.55, label=SEASONS[month])
        ax.set_title(c, loc="left", weight="bold")
        ax.set_ylabel("Temperature / °C")
        historyaxis(ax)
        anomaly = data[c] - data[c].groupby(months).transform("mean")
        x = data.index.year + (months-2)/12
        smooth = loess_linear(x, anomaly, ctx.settings.get("loess_span", .18))
        style = "-" if c.endswith("m") else "--" if c.endswith("x") else ":"
        overlay.plot(x, smooth, color=color, ls=style, lw=1.4, label=c)
        smooths.append(pd.DataFrame({"time": data.index, "channel": c,
                                    "anomaly": anomaly.to_numpy(), "smooth": smooth}))
    for ax in axes[-2:]:
        ax.set_xlabel("Meteorological year")
    historyaxis(overlay)
    overlay.axhline(0, color=GRAY, lw=.7)
    overlay.set(xlabel="Year", ylabel="Within-season anomaly / °C")
    overlay.legend(fontsize=8)
    legend(fig, axes[0], ncol=4)
    ctx.save(fig, "data_exploration")
    pd.concat(smooths, ignore_index=True).to_csv(ctx.output / "exploratory_smoothers.csv", index=False)


def plot_prior(ctx):
    """Exact Gaussian horizon contributions mixed over the declared priors."""
    anchors = ctx.anchors()
    sd0 = float(ctx.config["priors"]["initial_slope_sd"])
    count = int(ctx.settings.get("prior_draws", 50000))
    rng = np.random.default_rng(ctx.settings.get("prior_seed", 19830))
    horizons = np.array([40, 120])
    # Shared scales are drawn ONCE per replication, then six signed amplitudes.
    amplitudes = {}
    for c, A in anchors.items():
        tau = A * np.abs(rng.normal(size=(count, 1)))
        amplitudes[c] = tau * rng.normal(size=(count, 6))
    initial = sd0 * rng.normal(size=(count, 6))
    components = {}
    # Covariances preserve the joint 10/30-year construction, not only its marginals.
    for c in anchors:
        covariance = np.empty((2, 2))
        for i, h in enumerate(horizons):
            for j, k in enumerate(horizons):
                if c == "level":
                    covariance[i, j] = min(h, k)
                elif c == "slope":
                    r = np.arange(1, min(h, k))
                    covariance[i, j] = np.sum((h-r)*(k-r))
                else:
                    covariance[i, j] = 2 * min(h, k) / 4
        z = rng.normal(size=(count, 6, 2)) @ np.linalg.cholesky(covariance).T
        components[c] = amplitudes[c][:, :, None] * z
    components["initial_rate"] = initial[:, :, None] * horizons
    components["combined"] = sum(components.values())
    labels = ["Level", "Integrated slope", "Seasonal", "Initial rate", "Combined"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
    rows = []
    for i, (h, ax) in enumerate(zip(horizons, axes)):
        for j, (component, label) in enumerate(zip(components, labels)):
            a = components[component][:, :, i]
            low, high = np.quantile(a, [.025, .975])
            mean = a.mean()
            ax.hlines(4-j, low, high, color=BLUE, lw=1.3)
            ax.scatter(mean, 4-j, color=BLUE, s=20)
            rows.append(dict(years=int(h/4), component=component, mean=mean,
                             lower=low, upper=high, sd=float(a.std())))
        ax.axvline(0, color=GRAY, lw=.7)
        ax.set_yticks(range(5), labels[::-1])
        ax.set(xlabel="Prior temperature contribution / °C", ylim=(-.5, 4.5))
        ax.set_title(f"{int(h/4)} years", loc="left", weight="bold")
    ctx.save(fig, "prior_calibration")
    pd.DataFrame(rows).to_csv(ctx.output / "prior_calibration_summary.csv", index=False)


def plot_trajectories(ctx):
    read, save = (ctx.read, ctx.save)
    for suffix, name, ylabel in [('level', 'levels', 'Latent level / °C'), ('slope_C_per_decade', 'rates', 'Rate / °C per decade')]:
        fig, axes = panel()
        for c, ax in zip(CH, axes.flat):
            bands(ax, read(c + '_' + suffix + '.csv'), BLUE if c.startswith('TX') else RED)
            ax.set_title(c, loc='left', weight='bold')
            historyaxis(ax)
            if suffix != 'level':
                ax.axhline(0, color=GRAY, ls='--', lw=0.7)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        for ax in axes[1]:
            ax.set_xlabel('Year')
        save(fig, name)

def plot_marginal(ctx):
    read, save = (ctx.read, ctx.save)
    fig, axes = panel((7, 4.6), True)
    for c, ax in zip(CH, axes.flat):
        u = read(c + '_smoothed_pit.csv').pit.values
        n = len(u)
        z = np.sort(norm.ppf(np.clip(u, 1e-10, 1 - 1e-10)))
        q = norm.ppf((np.arange(n) + 0.5) / n)
        ax.scatter(q, z, s=6, color=BLUE if c.startswith('TX') else RED, alpha=0.7, linewidths=0)
        ax.plot([-3.6, 3.6], [-3.6, 3.6], ls='--', color=GRAY, lw=0.8)
        ax.set_title(c, loc='left', weight='bold')
        ax.set(xlim=(-3.5, 3.5), ylim=(-3.8, 3.8))
    for ax in axes[:, 0]:
        ax.set_ylabel('Smoothed normal score')
    for ax in axes[1]:
        ax.set_xlabel('Standard-normal quantile')
    save(fig, 'normal_score_qq')

def plot_record2019(ctx):
    read, save = (ctx.read, ctx.save)
    p = read('pre2019_observed_predictions.csv').set_index('channel').loc[CH]
    q = read('pre2019_TXx_risk_curve.csv')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 3.2), layout='constrained', gridspec_kw={'width_ratios': [1, 1.15]})
    for i, (c, row) in enumerate(p.iterrows()):
        col = BLUE if c.startswith('TX') else RED
        ax.errorbar(i, row['mean'], yerr=[[row['mean'] - row.lower], [row.upper - row['mean']]], fmt='o', ms=4, capsize=3, color=col)
        ax.scatter(i, row.observed, marker='D', s=26, color='#252c32', zorder=4)
    ax.set_xticks(range(6), CH, rotation=45)
    ax.set_ylabel('Temperature / °C')
    ax.set_title('A  JJA 2019 predictions', loc='left')
    ax.plot([], [], 'o', color=BLUE, label='Predictive mean and 95% PI')
    ax.plot([], [], 'D', color='#252c32', label='Observed')
    legend(fig, ax, ncol=2, fontsize=7)
    bx.fill_between(q.threshold, 100 * q.lower, 100 * q.upper, color=BLUE, alpha=0.18, lw=0)
    bx.plot(q.threshold, 100 * q['mean'], color=BLUE, lw=1.3)
    for threshold, col in [(35, GOLD), (36.6, TEAL), (39.7, RED)]:
        row = q[np.isclose(q.threshold, threshold)].iloc[0]
        bx.scatter(threshold, 100 * row['mean'], color=col, s=26, zorder=3, label=f"{threshold:g} °C  ({100 * row['mean']:.3g}%)")
        bx.axvline(threshold, color=col, lw=0.8, ls=':')
    bx.set(yscale='log', ylim=(0.0001, 100), xlim=(30, 41), xlabel='TXx threshold / °C', ylabel='Exceedance probability / %')
    bx.set_title('B  Predicted upper tail', loc='left')
    bx.legend(fontsize=7, loc='lower left')
    save(fig, 'summer_2019')


def baseline(ctx):
    """Report marginal estimates directly. Joint intervals need path draws."""
    s = ctx.s
    flags = (s.rhat>=1.01) | (s.ess_bulk < 400) | (s.ess_tail < 400)
    q = s.loc[flags].copy()
    ids = q.index.to_series().str.extract(r'\[t=(\d+)\]$')[0]
    q.insert(0,'date',ids.map(lambda i: ctx.time[int(i)-1].date() if pd.notna(i) else 'initial or static'))
    q.sort_values('rhat',ascending=False).to_csv(ctx.output/'diagnostic_flags.csv')
    rows, scales = [], []
    def cell(x, n):
        return f"{x['mean']:.{n}f} [{x.lower:.{n}f}, {x.upper:.{n}f}]"
    for c in ctx.obs.columns:
        level = ctx.read(c+'_level.csv')
        rate = ctx.read(c+'_slope_C_per_decade.csv')
        final = s.loc[f'{c}.slope[t={len(ctx.time)}]']
        rows.append(dict(channel=c, level_change_C=level['mean'].iloc[-1]-level['mean'].iloc[0],
                         rate_1980_C_decade=rate.loc[rate.time.dt.year==1980,'mean'].mean(),
                         **{'final_rate_'+k:rate.iloc[-1][k] for k in ('mean','lower','upper')},
                         final_rate_rhat=final.rhat,final_rate_bulk_ess=final.ess_bulk))
        scale = {SEASONS[t.month]:cell(s.loc[f"{c}.sigma[{i}]"],2)
                 for i,t in enumerate(ctx.time[:4])}
        scales.append(dict(Summary=c, **scale, xi=cell(s.loc[c+'.xi'],3) if c+'.xi' in s.index else '--'))
    pd.DataFrame(rows).to_csv(ctx.output/'warming.csv',index=False)
    obs_table = pd.DataFrame(scales)[['Summary',*SEASONS.values(),'xi']]
    obs_table.to_csv(ctx.output/'table2.csv',index=False)
    tex = [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
           r'Summary & DJF & MAM & JJA & SON & $\xi$ \\', r'\midrule']
    for c,*xx in obs_table.values:
        tex.append(c+' & '+' & '.join(('$'+x.replace(' [',r'\;[')+'$') if x!='--' else '--' for x in xx)+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}'])
    (ctx.output/'table2.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')


def risk_plot(ctx, fit=None):
    """Compute each 30-season mean within a draw before taking quantiles."""
    path = ctx.run/'risk_probabilities.csv'
    exported = pd.read_csv(need(path),parse_dates=['date']) if path.is_file() or fit is None else None
    fig, axes = plt.subplots(2,2,figsize=(7,5),layout='constrained')
    periods = []
    for ax,(c,(month,threshold,tail)) in zip(axes.flat, EXTREMES.items()):
        ix = np.flatnonzero(ctx.time.month==month)
        if fit is not None:
            prob = fit[c].risk(threshold,tail=tail)[:,:,ix]
        if exported is None:
            d = pd.DataFrame(dict(date=ctx.time[ix],tail=tail,threshold=threshold,
                                 **quantiles(prob,axis=(0,1))))
        else:
            d = exported[exported.channel==c].sort_values('date').copy()
        if not (pd.DatetimeIndex(d.date).equals(ctx.time[ix]) and (d['tail']==tail).all()
                and (d.threshold==threshold).all() and len(d)>=60):
            raise ValueError(f'Check the dates, tail and threshold for {c}.')
        col = BLUE if c.startswith('TX') else RED
        bands(ax,d.rename(columns={'date':'time'}),col,100)
        if fit is not None:
            np.testing.assert_allclose(prob.mean(axis=(0,1)),d['mean'],atol=1e-10,rtol=1e-6)
        for label,sl in [('earliest',slice(None,30)),('latest',slice(-30,None))]:
            block = d.iloc[sl]
            y = ctx.obs.loc[block.date,c]
            count = (y>threshold).sum() if tail=='upper' else (y<threshold).sum()
            avg = dict(mean=block['mean'].mean(),lower=np.nan,upper=np.nan)
            year = block.date.dt.year.mean()
            if fit is not None:
                avg = quantiles(prob[:,:,sl].mean(axis=-1))
                ax.vlines(year,100*avg['lower'],100*avg['upper'],color='#253441',lw=1.2,zorder=4)
                ax.scatter([year]*2,100*np.array([avg['lower'],avg['upper']]),marker='_',
                           color='#253441',s=30,zorder=4)
            ax.scatter(year,100*avg['mean'],marker='D',s=21,facecolor=col,
                       edgecolor='white',linewidth=.45,zorder=5)
            periods.append(dict(channel=c,season=SEASONS[month],threshold_C=threshold,
                                tail=tail,period=label,first=block.date.iloc[0].year,
                                last=block.date.iloc[-1].year,observed_events=count,**avg))
        symbol = '>' if tail=='upper' else '<'
        temp = str(threshold).replace('-', '−')
        ax.set_title(f'{SEASONS[month]} {c} {symbol} {temp} °C',loc='left')
        historyaxis(ax)
        ax.set(xlabel='Year',ylabel='Seasonal probability / %',ylim=(max(0,ax.get_ylim()[0]),min(100,ax.get_ylim()[1])))
    pd.DataFrame(periods).to_csv(ctx.output/'risk_periods.csv',index=False)
    if fit is None:
        fig.text(.5,-.035,'Bands show pointwise 95% credible intervals. Diamonds show 30-season means without interval bars.',
                 ha='center',fontsize=8)
        ctx.save(fig,'historical_risks_pointwise',preview=True)
    else:
        ctx.save(fig,'historical_risks')


def seasonal_plot(ctx, fit=None):
    fig, axes = panel((7,4.6),True)
    rows = []
    for c,ax in zip(CH,axes.flat):
        if fit is not None:
            v = fit[c].path('seasonal')
        else:
            d = series(ctx.s,ctx.time,c,'seasonal')
        for (m,season),color in zip(SEASONS.items(),[BLUE,RED,GOLD,TEAL]):
            ix = np.flatnonzero(ctx.time.month==m)
            x = ctx.time[ix].year
            if fit is not None:
                z = v[:,:,ix]-v[:,:,ix[0],None]
                info = quantiles(z,axis=(0,1))
                ax.fill_between(x,info['lower'],info['upper'],color=color,alpha=.16,lw=0)
                change = info['mean']
                final = {k:a[-1] for k,a in info.items()}
            else:
                change = d['mean'].to_numpy()[ix]-d['mean'].iloc[ix[0]]
                final = dict(mean=change[-1],lower=np.nan,upper=np.nan)
            rows.append(dict(channel=c,season=season,first=x[0],last=x[-1],**final))
            ax.plot(x,change,color=color,lw=1.15,label=season)
        ax.set_title(c,loc='left',weight='bold')
        historyaxis(ax)
        ax.axhline(0,color=GRAY,ls='--',lw=.7)
    for ax in axes[:,0]:
        ax.set_ylabel('Seasonal change / °C')
    for ax in axes[-1]:
        ax.set_xlabel('Year')
    legend(fig,axes[0,0],ncol=4)
    if fit is None:
        fig.text(.5,-.087,'Posterior means relative to each season’s first occurrence. Joint draws are needed for change intervals.',
                 ha='center',fontsize=8)
        ctx.save(fig,'seasonal_evolution_means',preview=True)
    else:
        ctx.save(fig,'seasonal_evolution')
    pd.DataFrame(rows).to_csv(ctx.output/'seasonal_changes.csv',index=False)


def forecast_plot(ctx, fit=None):
    """Use exactly the main run's temporal horizon, simulation count and seed."""
    if fit is None:
        fc = pd.read_csv(need(ctx.run/'forecasts.csv'),parse_dates=['date'])
    else:
        pred = fit.predict(4*ctx.config['forecast_years'],draws=ctx.settings['predictive_draws'],
                           seed=ctx.config['seed']+1)
        ix = pred.index.month==8
    rows = 1 if fit is None else 2
    fig,axes = plt.subplots(rows,2,figsize=(7,2.95*rows),squeeze=False,layout='constrained')
    for c,ax in zip(['TXm','TXx'],axes[0]):
        if fit is None:
            b = fc.loc[(fc.channel==c)&(fc.date.dt.month==8)]
            x,obs,loc = b.date.dt.year,b,b.location_mean
        else:
            x = pred.index[ix].year
            y = pred.y[c][:,ix]
            obs = quantiles(y,axis=0)
            loc = quantiles(pred.location[c][:,ix],axis=0)
            ax.fill_between(x,loc['lower'],loc['upper'],color=RED,alpha=.20,label='Location 95% interval')
            loc = loc['mean']
            for p,ls in [(.95,'--'),(.99,':')]:
                ax.plot(x,np.quantile(y,p,axis=0),color=BLUE,ls=ls,lw=.95,label=f'{100*p:.0f}th percentile')
        ax.fill_between(x,obs['lower'],obs['upper'],color=BLUE,alpha=.16,label='Observation 95% PI')
        ax.plot(x,obs['mean'],color=BLUE,lw=1.45,label='Predictive mean')
        ax.plot(x,loc,color=RED,lw=1.1,label='Location mean')
        h = ctx.obs.loc[ctx.time.month==8,c].tail(11)
        ax.scatter(h.index.year,h.values,color='#253441',s=10,zorder=3,label='Observed')
        ax.set_title(f'{c} summer forecasts',loc='left')
        ax.set_ylabel('Temperature / °C')
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    if fit is not None:
        table = []
        for ax,thr in zip(axes[1],[35,39.7]):
            info = quantiles(pred.risk(thr,channel='TXx')[:,ix],axis=0)
            ax.fill_between(x,info['lower']*100,info['upper']*100,color=BLUE,alpha=.18,lw=0)
            ax.plot(x,info['mean']*100,color=BLUE,lw=1.35)
            ax.set_title(f'TXx > {thr:g} °C',loc='left')
            ax.set(xlabel='Year',ylabel='Summer probability / %',ylim=(0,100))
            ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
            table.append(pd.DataFrame(dict(year=x,threshold=thr,**info)))
        pd.concat(table).to_csv(ctx.output/'future_TXx_risks.csv',index=False)
    legend(fig,axes[0,0],ncol=4 if fit is None else 3,fontsize=7.6)
    if fit is None:
        ctx.save(fig,'forecast_30y_observations',preview=True)
    else:
        ctx.save(fig,'forecast_30y')


def sd_table(fit):
    rows = []
    for c in CH:
        for component in ('level','slope','seasonal'):
            sd = np.sqrt(fit[c].parameters['variance.'+component])
            rows.append(dict(channel=c,component=component,**quantiles(sd)))
    return pd.DataFrame(rows)


def learning(ctx,fit):
    fig,axes = plt.subplots(2,3,figsize=(7,4.9),layout='constrained')
    gains = {'level':np.sqrt(120),'slope':np.sqrt(120*119*239/6),'seasonal':np.sqrt(60)}
    sd = sd_table(fit)
    ctx.sds['reference'] = sd
    sd.to_csv(ctx.output/'innovation_sds.csv',index=False)
    for j,(component,A) in enumerate(ctx.anchors().items()):
        x = np.linspace(0,3.4,200)
        ax = axes[0,j]
        ax.plot(x,halfnorm.pdf(x),color=GRAY,label='Half-normal prior')
        ax.hist(fit.shared_scales[component].ravel()/A,bins=45,density=True,
                color=BLUE,alpha=.6,label='Posterior')
        ax.set(xlim=(0,3.2),xlabel=r'Shared scale $\tau/A$',title=component.capitalize())
        ax = axes[1,j]
        for i,c in enumerate(CH):
            row = sd[(sd.channel==c)&(sd.component==component)].iloc[0]
            interval_mark(ax,transformed_summary(row,gains[component]),5-i,BLUE if c[1]=='X' else RED)
        ax.set_yticks(range(6),CH[::-1])
        ax.set_xlabel('30-year SD / °C')
        ax.set_xlim(left=0)
    axes[0,0].set_ylabel('Density')
    legend(fig,axes[0,0],ncol=2)
    ctx.save(fig,'structural_evolution')


def joint_checks(ctx,fit):
    """Match the paper's order of operations. The native Q-Q plot instead averages z."""
    from bucex.diagnostics import pit,rhat,ess_bulk,ess_tail
    rows, diagnostics = [], []
    def add(c, label, v):
        rows.append(dict(channel=c,estimand=label,**quantiles(v),p_positive=(v>0).mean(),
                         rhat=rhat(v),ess_bulk=ess_bulk(v),ess_tail=ess_tail(v)))
    for c in CH:
        u = pit(fit[c]).mean(axis=(0,1))
        ctx.tables[c+'_smoothed_pit.csv'] = pd.DataFrame(dict(time=ctx.time,pit=u))
        ks = kstest(u,'uniform')
        # The nominal KS p-value is descriptive for in-sample, smoothed PITs.
        diagnostics.append(dict(channel=c,ks_D=ks.statistic,nominal_ks_p=ks.pvalue))
        for key,factor in [('level',1.),('slope',40.)]:
            a = fit[c].path(key)
            add(c,key+'_last_minus_first',factor*(a[:,:,-1]-a[:,:,0]))
            ix = ctx.time.year==1980
            if ix.any():
                add(c,key+'_last_minus_1980',factor*(a[:,:,-1]-a[:,:,ix].mean(axis=-1)))
            del a
        if c in EXTREMES:
            month,thr,tail = EXTREMES[c]
            v = fit[c].risk(thr,tail=tail)[:,:,ctx.time.month==month]
            add(c,'risk_30_last_minus_first',v[:,:,-30:].mean(-1)-v[:,:,:30].mean(-1))
            del v
        if c in ('TXx','TNx'):
            a = fit[c].path('seasonal')
            def change(month):
                ix = np.flatnonzero(ctx.time.month==month)
                return a[:,:,ix[-1]] - a[:,:,ix[0]]
            add(c,'seasonal_change_JJA_minus_MAM', change(8)-change(5))
            del a
    pd.DataFrame(rows).to_csv(ctx.output/'paired_changes.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(ctx.output/'smoothed_pit_ks.csv',index=False)
    plot_marginal(ctx)


def previous_fit(ctx,path,origin,horizon,seed_offset):
    need(path/'fit.bucex')
    record,obs = read_run(path)
    if (str(obs.index[-1].date())!=origin or not obs.index.equals(ctx.obs.loc[:origin].index)
            or not np.allclose(obs[CH],ctx.obs.loc[:origin,CH],atol=1e-10,rtol=0)):
        raise ValueError(f'Unmatched training window in {path}')
    for key in ('model','pooling','priors'):
        if record['config'][key]!=ctx.config[key]:
            raise ValueError(f'Unmatched {key} in {path}')
    f = load_fit(path,record,obs)
    return f.predict(horizon,draws=record['settings']['predictive_draws'],
                     seed=record['config']['seed']+seed_offset)


def summer_2019(ctx):
    p = previous_fit(ctx,ctx.root/'pre2019'/ctx.record['profile'],'2019-05-31',4,31)
    day = p.index[0]
    rows = [dict(channel=c,observed=ctx.obs.at[day,c],**quantiles(p.y[c][:,0])) for c in CH]
    grid = np.unique(np.r_[np.linspace(30,41,221),35.,36.6,39.7])
    tail = [dict(threshold=x,**quantiles(p.risk(x,channel='TXx')[:,0])) for x in grid]
    ctx.tables['pre2019_observed_predictions.csv'] = pd.DataFrame(rows)
    ctx.tables['pre2019_TXx_risk_curve.csv'] = pd.DataFrame(tail)
    for name in ['pre2019_observed_predictions.csv','pre2019_TXx_risk_curve.csv']:
        ctx.tables[name].to_csv(ctx.output/name,index=False)
    plot_record2019(ctx)


def recent_validation(ctx):
    fig,axes = plt.subplots(2,2,figsize=(7,4.7),layout='constrained',sharex='col',sharey='row')
    frames = []
    for j,origin in enumerate(['2015-11-30','2020-11-30']):
        path = ctx.root/'validation_recent'/ctx.record['profile']/origin
        p = previous_fit(ctx,path,origin,120,11)
        for i,(c,m,thr) in enumerate([('TXx',8,35),('TNn',2,-10)]):
            ax = axes[i,j]
            ids = p.index.isin(ctx.time)&(p.index.month==m)
            x = p.index[ids].year
            observed = ctx.obs.loc[p.index[ids],c]
            y,mu = [quantiles(a[c][:,ids],axis=0) for a in (p.y,p.location)]
            frames.append(pd.DataFrame(dict(origin=origin,channel=c,date=p.index[ids],
                         observed=observed.to_numpy(),**y,**{'mu_'+k:v for k,v in mu.items()})))
            ax.fill_between(x,y['lower'],y['upper'],color=BLUE,alpha=.17)
            ax.fill_between(x,mu['lower'],mu['upper'],color=BLUE,alpha=.27)
            ax.plot(x,y['mean'],color=BLUE,lw=1.35,label='Predictive mean')
            ax.plot(x,mu['mean'],color=BLUE,lw=1,ls='--',label='Location mean')
            ax.scatter(x,observed,color='#253441',s=14,label='Held-out observation',zorder=3)
            ax.axhline(thr,color=RED,ls=':',lw=1)
            ax.set_title(f'{origin[:4]} origin, {SEASONS[m]} {c}',loc='left')
            ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
            ax.set_ylabel('Temperature / °C')
        del p
        gc.collect()
    for ax in axes[1]:
        ax.set_xlabel('Meteorological year')
    legend(fig,axes[0,0],ncol=3)
    pd.concat(frames).to_csv(ctx.output/'recent_forecasts.csv',index=False)
    ctx.save(fig,'validation_recent_paths')


def differences(ctx,c,suffix):
    ref = ctx.read(f"{c}_{suffix}.csv")
    values = [np.zeros(len(ref))]
    for a in (.05,.1,.2):
        for b in (.001,.002,.004):
            if (a,b)==(.1,.002):
                continue
            cfg,s,_ = ctx.variant(f'level_{a:g}_slope_{b:g}')
            if (cfg['priors']['level_sd'],cfg['priors']['slope_sd']) != (a,b):
                raise ValueError('Incorrect calibration in sensitivity grid')
            d = series(s,ctx.time,c,'trend' if suffix=='level' else 'slope',1 if suffix=='level' else 40)
            values.append(d['mean'].to_numpy()-ref['mean'].to_numpy())
    return ref,np.asarray(values)


def seasonal_sensitivity(ctx):
    if 'reference' not in ctx.sds:
        raise MissingInput('the main fit and two seasonal sensitivity fit archives')
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.4,3.4),layout='constrained',
                              gridspec_kw={'width_ratios':[1,1.14]})
    for i,(name,A,col) in enumerate([('seasonal_0.05',.05,TEAL),('reference',.1,BLUE),('seasonal_0.2',.2,RED)]):
        cfg,s,path = ctx.variant(name)
        if cfg['priors']['seasonal_sd']!=A:
            raise ValueError(f'Wrong prior in {path}')
        if name not in ctx.sds:
            need(path/'fit.bucex')
            rec,data = read_run(path)
            ctx.sds[name] = sd_table(load_fit(path,rec,data))
        tab = ctx.sds[name].query("component=='seasonal'").set_index("channel")
        interval_mark(ax,dict(mean=halfnorm.mean(scale=A),lower=halfnorm.ppf(.025,scale=A),
                              upper=halfnorm.ppf(.975,scale=A)),i-.1,GRAY)
        interval_mark(ax,s.loc['tau.seasonal'],i+.1,col)
        for j,c in enumerate(CH):
            interval_mark(bx,tab.loc[c],5-j+(i-1)*.19,col)
        bx.plot([],[],'o',color=col,label=fr'$A_\gamma={A:g}$',ms=4)
    ax.set_yticks([0,1,2],['0.05','0.10','0.20'])
    ax.set_ylabel(r'Calibration $A_\gamma$')
    ax.set_xlabel(r'Shared seasonal scale $\tau_\gamma$')
    ax.set_title('A  Prior and posterior',loc='left')
    bx.set_yticks(range(6),CH[::-1])
    bx.set_xlabel('Seasonal innovation SD / °C')
    bx.set_title('B  Response-specific posteriors',loc='left')
    for axis in (ax,bx):
        axis.set_xlim(left=0)
    bx.legend(fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.20))
    ax.plot([],[],'o',color=GRAY,label='Prior',ms=4)
    ax.plot([],[],'o',color=BLUE,label='Posterior',ms=4)
    ax.legend(fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.20))
    ctx.save(fig,'seasonal_sensitivity')


PRIOR_COLORS = [TEAL, BLUE, RED]
SEASON_ORDER = ["DJF","MAM","JJA","SON"]


def prior_cases(ctx,variants):
    cases = []
    for v,color in zip(variants,PRIOR_COLORS):
        cfg,s,path = ctx.variant(v)
        cases.append(dict(variant=v,color=color,directory=path,config=cfg,
                          parameters=s,diagnostics=s))
    return cases


def plot_sensitivity(ctx):
    read, save = (ctx.read, ctx.save)
    for suffix, name, ylabel in [('level', 'sensitivity_levels', 'Level difference / °C'), ('slope_C_per_decade', 'sensitivity_rates', 'Rate difference / °C per decade')]:
        fig, axes = panel((7, 4.8), True)
        for c, ax in zip(CH, axes.flat):
            ref, a = differences(ctx, c, suffix)
            x = yr(ref)
            col = BLUE if c.startswith('TX') else RED
            ax.fill_between(x, a.min(axis=0), a.max(axis=0), color=col, alpha=0.24, lw=0)
            for curve in a[1:]:
                ax.plot(x, curve, color=col, alpha=0.34, lw=0.55)
            ax.axhline(0, color=GRAY, lw=0.7, ls='--')
            ax.set_title(c, loc='left', weight='bold')
            historyaxis(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        for ax in axes[1]:
            ax.set_xlabel('Year')
        save(fig, name)


def transformed_summary(row, multiplier=1.):
    bounds = sorted([multiplier * float(row["lower"]), multiplier * float(row["upper"])])
    result = dict(mean=multiplier * float(row["mean"]), lower=bounds[0], upper=bounds[1])
    if not np.isfinite(list(result.values())).all():
        raise ValueError("A prior-sensitivity summary is not finite")
    return result


def interval_mark(ax, summary, y, color):
    # hlines also works if the posterior mean lies outside a central interval.
    ax.hlines(y, summary["lower"], summary["upper"], color=color, lw=1.6)
    ax.plot(summary["mean"], y, "o", color=color, ms=3.8)


def comparison_row(ctx, case, quantity, channel, summary, prior, unit,
                   parameter=None, season=None):
    row = dict(variant=case["variant"], quantity=quantity, channel=channel,
               season=season, unit=unit, prior_mean=prior["mean"],
               prior_lower=prior["lower"], prior_upper=prior["upper"],
               posterior_mean=summary["mean"], posterior_lower=summary["lower"],
               posterior_upper=summary["upper"], credible_interval=.95)
    if parameter in case["diagnostics"].index:
        d = case["diagnostics"].loc[parameter]
        for name in ("rhat", "ess_bulk", "ess_tail"):
            row[name] = float(d[name])
    ctx.prior_comparisons.append(row)


def normal_prior(sd, mean=0.):
    return dict(mean=mean, lower=norm.ppf(.025, loc=mean, scale=sd),
                upper=norm.ppf(.975, loc=mean, scale=sd))


def scalar_posterior_panel(ctx, ax, cases, channels, parameter, priors,
                           quantity, unit, multiplier=None):
    for i, case in enumerate(cases):
        for j, channel in enumerate(channels):
            key = parameter(channel)
            scale = 1. if multiplier is None else multiplier(channel, case)
            s = transformed_summary(case["parameters"].loc[key], scale)
            interval_mark(ax, s, len(channels)-1-j + (.19 * (1-i)), case["color"])
            comparison_row(ctx, case, quantity, channel, s, priors[i], unit, key)
    ax.set_yticks(range(len(channels)), channels[::-1])
    ax.set_ylim(-.55, len(channels)-.45)
    ax.set_xlabel(unit)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", visible=False)
    ax.set_title("Posterior means and 95% intervals", loc="left", fontsize=10)


def initial_seasonal_prior(cfg, step):
    """Marginal density at an observed step, including new seasonal innovations.

    gamma_t = gamma_initial[k(t)] + s_gamma * W_t. For the HN--normal
    hierarchy, s_gamma = A * |Z1| * Z2. Conditional on Z1,Z2, gamma_t is
    normal with variance a^2(1-1/p) + Var(W_t)*A^2*Z1^2*Z2^2.
    Gaussian quadrature integrates the two independent standard normals.
    """
    p, pr = cfg["model"]["period"], cfg["priors"]
    impulse = [1.]
    for k in range(1, step):
        impulse.append(-sum(impulse[max(0, k-p+1):k]))
    gain = np.sum(np.square(impulse))
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    z = np.sqrt(2.) * nodes
    w = (weights[:, None] * weights[None, :] / np.pi).ravel()
    s = (pr["seasonal_sd"] * z[:, None] * z[None, :]).ravel()
    sd = np.sqrt(pr["initial_seasonal_sd"]**2 * (1-1/p) + gain*s*s)
    def pdf(x):
        return norm.pdf(np.asarray(x)[..., None], scale=sd) @ w
    def cdf(x):
        return float(norm.cdf(x, scale=sd) @ w)
    hi = brentq(lambda x: cdf(x)-.975, 0., 10*max(sd))
    return pdf, dict(mean=0., lower=-hi, upper=hi)


def seasonal_scale_prior(cfg):
    """Prior on sigma_k = sqrt(V)*exp(d_k), V~IG(a,b).

    The marginal d_k SD is coordinate_sd*sqrt(1-1/p), not coordinate_sd.
    Integrate this normal log-scale contrast by Gaussian quadrature.
    """
    a, b = cfg["priors"]["variance_shape"], cfg["priors"]["variance_scale"]
    p = cfg["model"]["period"]
    sd = cfg["model"]["scale_prior_sd"] * np.sqrt(1-1/p)
    nodes, weights = np.polynomial.hermite.hermgauss(48)
    d, w = np.sqrt(2.) * sd * nodes, weights / np.sqrt(np.pi)
    def pdf(x):
        x = np.asarray(x)[..., None]
        return (2*x*np.exp(-2*d) * invgamma.pdf(x*x*np.exp(-2*d), a=a, scale=b)) @ w
    def cdf(x):
        return float(invgamma.cdf(x*x*np.exp(-2*d), a=a, scale=b) @ w)
    hi = max(1., np.sqrt(invgamma.ppf(.999, a=a, scale=b))*np.exp(3*sd))
    while cdf(hi) < .975:
        hi *= 2
    limits = [brentq(lambda x: cdf(x)-u, 1e-10, hi) for u in (.025, .975)]
    mean = np.sqrt(b)*np.exp(gammaln(a-.5)-gammaln(a)+.5*sd*sd)
    return pdf, dict(mean=mean, lower=limits[0], upper=limits[1])


def seasonal_comparison(ctx, cases, name, initial_cycle):
    fig = plt.figure(figsize=(8.3, 6.6), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[.9, 1., 1.])
    prior_ax = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1+i//3, i%3]) for i in range(6)]
    all_priors = []
    for case in cases:
        if initial_cycle:
            distributions = [initial_seasonal_prior(case["config"], t) for t in range(1, 5)]
        else:
            distributions = [seasonal_scale_prior(case["config"])] * 4
        all_priors.append(distributions)
    if initial_cycle:
        bound = max(pr["upper"] for distributions in all_priors for _, pr in distributions)*1.15
        x = np.linspace(-bound, bound, 500)
        xlabel, quantity = "Starting seasonal contribution / °C", "starting_seasonal_component"
    else:
        bound = max(pr["upper"] for distributions in all_priors for _, pr in distributions)*1.15
        x = np.linspace(.001, bound, 500)
        xlabel, quantity = "Seasonal observation scale / °C", "seasonal_observation_scale"
    for case, distributions in zip(cases, all_priors):
        for t, (density, _) in enumerate(distributions if initial_cycle else distributions[:1]):
            prior_ax.plot(x, density(x), color=case["color"], lw=1.5,
                          label=case["label"] if t == 0 else None, alpha=1 if t == 0 else .5)
    prior_ax.set(xlabel=xlabel, ylabel="Prior density", xlim=(x[0], x[-1]), ylim=(0, None))
    prior_ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.02))
    for channel, ax in zip(CH, axes):
        for i, case in enumerate(cases):
            if initial_cycle:
                d = series(case["parameters"],ctx.time[:4],channel,"seasonal")
                dates = pd.to_datetime(d.time)
                if len(d) != 4 or not np.all(np.diff(dates.dt.year*12+dates.dt.month) == 3):
                    raise ValueError("First four seasonal states must be consecutive")
                d["season"] = dates.dt.month.map(SEASONS)
                d["step"] = np.arange(4)
            else:
                d = pd.DataFrame([dict(season=SEASONS[t.month],
                    **transformed_summary(case["parameters"].loc[f"{channel}.sigma[{j}]"]))
                    for j,t in enumerate(ctx.time[:4])])
            if set(d.season) != set(SEASON_ORDER):
                raise ValueError(f"{channel}: seasonal report does not contain all four seasons")
            for j, season in enumerate(SEASON_ORDER):
                r = d[d.season == season].iloc[0]
                s = transformed_summary(r)
                interval_mark(ax, s, 3-j+.17*(1-i), case["color"])
                step = int(r["step"]) if initial_cycle else 0
                comparison_row(ctx, case, quantity, channel, s, all_priors[i][step][1], "°C", season=season)
        ax.set_yticks(range(4), SEASON_ORDER[::-1])
        ax.set_ylim(-.55, 3.55)
        ax.set_title(channel + " posterior", loc="left", weight="bold", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(xlabel)
        if initial_cycle:
            ax.axvline(0, color=GRAY, lw=.65, ls="--")
    ctx.save(fig, name)


def plot_structural_priors(ctx):
    states = prior_cases(ctx, ["initial_state_5", "reference", "initial_state_20"])
    slopes = prior_cases(ctx, ["initial_slope_0.005", "reference", "initial_slope_0.02"])
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1., 1.4]})
    for row, (cases, key, quantity, title, unit) in enumerate([
        (states, "initial_level_sd", "initial_level", "A  Initial level", "Initial level / °C"),
        (slopes, "initial_slope_sd", "initial_rate", "B  Initial rate", "Initial rate / °C per decade")]):
        priors, sds = [], []
        for case in cases:
            cfg = case["config"]
            gain = 10*cfg["model"]["steps_per_year"] if row else 1.
            sd = cfg["priors"][key]*gain
            mean = 0. if row else cfg["priors"].get("initial_level_mean", 0.)
            priors.append(normal_prior(sd, mean))
            sds.append(sd)
            case["label"] = f'Prior SD = {sd:g}'
        x = np.linspace(min(pr["lower"] for pr in priors)*1.25,
                        max(pr["upper"] for pr in priors)*1.25, 500)
        for case, sd, pr in zip(cases, sds, priors):
            axes[row, 0].plot(x, norm.pdf(x, loc=pr["mean"], scale=sd), color=case["color"], label=case["label"])
        axes[row, 0].set(xlabel=unit, ylabel="Prior density", ylim=(0, None))
        axes[row, 0].set_title(title, loc="left", weight="bold", fontsize=10)
        axes[row, 0].legend(fontsize=8)
        # BUCEX stores coefficients on the original scale for minima.
        def multiplier(c, case):
            return 10*case["config"]["model"]["steps_per_year"] if row else 1.
        field = "slope" if row else "level"
        scalar_posterior_panel(ctx, axes[row, 1], cases, CH,
                              lambda c: f"{c}.initial_{field}", priors,
                              quantity, unit, multiplier)
    ctx.save(fig, "structural_coefficients_prior_posterior")
    for case in states:
        pr = case["config"]["priors"]
        case["label"] = f'Initial contrast SD = {pr["initial_seasonal_sd"]:g} °C'
    seasonal_comparison(ctx, states, "initial_seasonal_prior_posterior", initial_cycle=True)


def plot_observation_priors(ctx):
    shapes = prior_cases(ctx, ["shape_0.15", "reference", "shape_0.6"])
    scales = prior_cases(ctx, ["variance_scale_0.5", "reference", "variance_scale_8"])
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1., 1.4]})
    priors = []
    x = np.linspace(-1.5, 1.5, 500)
    for case in shapes:
        pr = case["config"]["priors"]
        sd = pr["xi_sd"]
        priors.append(normal_prior(sd))
        axes[0, 0].plot(x, norm.pdf(x, scale=sd), color=case["color"], label=f'Prior SD = {sd:g}')
    axes[0, 0].set(xlabel="GEV shape $\\xi$", ylabel="Prior density", ylim=(0, None))
    axes[0, 0].set_title("A  GEV shape", loc="left", weight="bold", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    scalar_posterior_panel(ctx, axes[0, 1], shapes, ["TXx", "TXn", "TNx", "TNn"],
                          lambda c: f"{c}.xi", priors, "GEV_shape", "GEV shape $\\xi$")
    priors = []
    for case in scales:
        a, b = case["config"]["priors"]["variance_shape"], case["config"]["priors"]["variance_scale"]
        priors.append(dict(mean=np.sqrt(b)*np.exp(gammaln(a-.5)-gammaln(a)),
                           lower=np.sqrt(invgamma.ppf(.025, a=a, scale=b)),
                           upper=np.sqrt(invgamma.ppf(.975, a=a, scale=b))))
    x = np.linspace(.001, 1.05*max(pr["upper"] for pr in priors), 500)
    for case in scales:
        a, b = case["config"]["priors"]["variance_shape"], case["config"]["priors"]["variance_scale"]
        axes[1, 0].plot(x, 2*x*invgamma.pdf(x*x, a=a, scale=b), color=case["color"],
                        label=f'Variance prior IG({a:g}, {b:g})')
    unit = "Geometric-mean scale / °C"
    axes[1, 0].set(xlabel=unit, ylabel="Prior density", ylim=(0, None))
    axes[1, 0].set_title("B  Baseline observation scale", loc="left", weight="bold", fontsize=10)
    axes[1, 0].legend(fontsize=8)
    scalar_posterior_panel(ctx, axes[1, 1], scales, CH, lambda c: f"{c}.sigma",
                          priors, "geometric_mean_observation_scale", unit)
    ctx.save(fig, "observation_coefficients_prior_posterior")
    seasonal = prior_cases(ctx, ["scale_contrast_0.15", "reference", "scale_contrast_0.6"])
    for case in seasonal:
        sd = case["config"]["model"]["scale_prior_sd"]
        case["label"] = f'Log-contrast prior SD = {sd:g}'
    seasonal_comparison(ctx, seasonal, "observation_seasonal_prior_posterior", initial_cycle=False)


def rebuild(ctx):
    """The usual case is a complete main fit with optional sibling fits."""
    baseline(ctx)
    plot_exploration(ctx)
    plot_trajectories(ctx)
    plot_prior(ctx)
    if ctx.native:
        print('Reading main fit. No MCMC is run.',flush=True)
        fit = load_fit(ctx.run,ctx.record,ctx.obs)
        learning(ctx,fit)
        seasonal_plot(ctx,fit)
        joint_checks(ctx,fit)
        ctx.try_plot("9",lambda c: risk_plot(c,fit))
        forecast_plot(ctx,fit)
        del fit
        gc.collect()
    else:
        for i in ['4','5','6','9','12']:
            ctx.skips[i] = 'Needs the complete main fit.bucex'
        seasonal_plot(ctx)
        ctx.try_plot("9",risk_plot)
        ctx.try_plot("12",forecast_plot)
    if not ctx.csv_only:
        ctx.try_plot("10",summer_2019)
        ctx.try_plot("11",recent_validation)
        ctx.try_plot("S2 S3",plot_sensitivity)
        ctx.try_plot("S4",seasonal_sensitivity)
        ctx.try_plot("S5 S6",plot_structural_priors)
        ctx.try_plot("S7 S8",plot_observation_priors)
    else:
        for i in ['10','11','S2','S3','S4','S5','S6','S7','S8']:
            ctx.skips[i] = 'Skipped sibling runs with --csv-only'
    ctx.finish()


def unpack_export(path, folder):
    """Read only the named analysis files. Ignore unrelated paths in the ZIP."""
    with zipfile.ZipFile(path) as z:
        records = [p for p in z.namelist() if p.split('/')[-1]=='run.json' and not p.startswith('__MACOSX/')]
        if len(records)!=1:
            raise ValueError('Please specify a single extracted main run with --run.')
        prefix = records[0][:-len('run.json')]
        for item in ['observations.csv','posterior_summary.csv','run.json','risk_probabilities.csv',
                     'forecasts.csv','fit.bucex']:
            if prefix+item in z.namelist():
                with z.open(prefix+item) as src,(folder/item).open('wb') as dst:
                    shutil.copyfileobj(src,dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('results/main/paper'),
                        help='Main seasonal paper run directory or its ZIP export')
    parser.add_argument('--root',type=Path,help='Parent of main, pre2019, validation_recent and sensitivity')
    parser.add_argument('--out',type=Path,default=Path('manuscript_rebuilt'),help='Separate figure and table destination')
    parser.add_argument('--require-all', action='store_true', help='Fail if any manuscript PDF is missing.')
    parser.add_argument('--csv-only',action='store_true',help='Skip fit archives and sibling runs')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.run.expanduser()
        if path.is_file() and zipfile.is_zipfile(path):
            unpack_export(path,Path(tmp))
            path = Path(tmp)
        if not (path/'run.json').is_file():
            parser.error(f'Cannot find {path}/run.json. Use --run with a main paper folder or ZIP.')
        path = path.resolve()
        root = args.root or (path.parent.parent if path.parent.name=='main' else Path('results'))
        if args.out.resolve()==path:
            parser.error('Use an output directory separate from the run.')
        study = Study(path, args.out, root, args.csv_only)
        rebuild(study)
        missing = [v for v in NAMES.values() if v not in study.ready]
        if args.require_all and missing:
            raise SystemExit("Missing manuscript figures, see index.csv in the output directory: " + ', '.join(missing))


if __name__ == '__main__':
    main()
