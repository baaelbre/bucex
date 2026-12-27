"""Scientific quantities on a common scale for structural and local linear trends.

Historical quantities use smoothed states. Forecasts use the training window
only. A predictive row represents a whole simulated future, including its
common parameter draw. All risk calculations use the original temperature sign.
"""
import numpy as np
import pandas as pd
from bucex.diagnostics import rhat, ess_bulk, ess_tail

SEASONS = {2: 'DJF', 5: 'MAM', 8: 'JJA', 11: 'SON'}


def prior_effects(job, config, years):
    """Marginal SD under the half-normal hierarchy. No observation error."""
    from bucex import prior_change_sd
    return prior_change_sd(years, period=config['model']['period'], level=job.level,
                           slope=job.slope, seasonal=job.seasonal,
                           initial_slope=config['priors']['initial_slope_sd'])


def summary(x, label, axis=None):
    if not np.isfinite(x).all():
        raise ValueError(f'Non-finite {label}.')
    lower, upper = np.quantile(x, [.025,.975], axis=axis)
    return {label: x.mean(axis=axis), label+'_lower': lower, label+'_upper': upper}


def diagnose(x, label, fixed=False):
    if fixed:
        return {label+'_fixed': True}
    return {label+'_fixed': False, label+'_rhat': rhat(x),
            label+'_ess_bulk': ess_bulk(x), label+'_ess_tail': ess_tail(x)}


def check_states(fit, job):
    """Verify exact restrictions, including state zero, for every posterior draw."""
    active = {'seasonal'} | ({'level'} if job.level else set()) | ({'slope'} if job.slope else set())
    if set(fit.shared_scales) != active:
        raise ValueError(f'{job.path}: wrong number or names of shared scales.')
    for c in fit.channels.values():
        if {g.name for g in c.compiled.groups} != active:
            raise ValueError('Mismatch in active innovations for '+c.name)
        for group in {'level','slope'}-active:
            if np.any(c.parameters['variance.'+group] != 0):
                raise ValueError('Nonzero inactive variance.')
        # Operate one chain at a time to bound memory for long paper fits.
        for states in c.states:
            a = states[..., c.compiled.state_names.index('level')]
            b = states[..., c.compiled.state_names.index('slope')]
            if not job.level and not np.allclose(np.diff(a,axis=1), b[:,:-1], atol=2e-9, rtol=0):
                raise ValueError(f'{c.name}: deterministic level recursion failed.')
            if not job.slope and not np.all(b == b[:, :1]):
                raise ValueError(f'{c.name}: nonconstant linear rate.')


def allocation(level, rate, q_level, q_slope, years, steps_per_year):
    """Decompose a realised level change and the variance of future shocks.

    Inputs hold paired posterior draws. Rates here are in degrees per decade.
    Variance contributions condition on the current state and parameters.
    """
    h = int(years * steps_per_year)
    if h >= level.shape[-1]:
        raise ValueError('Not enough observations for the retrospective window.')
    slope = rate[..., -h-1:-1] / (10*steps_per_year)
    change = level[..., -1] - level[..., -h-1]
    drift = h * slope[..., 0]
    level_shocks = change - slope.sum(axis=-1)
    slope_shocks = slope.sum(axis=-1) - drift
    if not np.any(q_level):
        np.testing.assert_allclose(level_shocks, 0., rtol=0, atol=2e-8)
        level_shocks = np.zeros_like(change)
    if not np.any(q_slope):
        np.testing.assert_allclose(slope_shocks, 0., rtol=0, atol=2e-8)
        slope_shocks = np.zeros_like(change)
    v_level = h * q_level
    v_slope = (h-1)*h*(2*h-1)/6 * q_slope
    total = v_level + v_slope
    result = dict(years=years, **summary(change, 'change'), **summary(drift, 'starting_drift'),
                  **summary(level_shocks, 'level_shocks'), **summary(slope_shocks, 'slope_shocks'),
                  **summary(np.sqrt(v_level), 'sd_level'), **summary(np.sqrt(v_slope), 'sd_slope'),
                  **summary(np.sqrt(total), 'sd_new_trend'))
    if np.all(total > 0):
        fraction = v_slope / total
        result.update(summary(fraction, 'slope_share'))
        result['p_slope_majority'] = (fraction > .5).mean()
    if np.ptp(q_level) > 0 and np.ptp(q_slope) > 0:
        result['sd_correlation'] = np.corrcoef(np.sqrt(q_level).ravel(), np.sqrt(q_slope).ravel())[0,1]
    return result


def historical(fit, job, config, spec):
    curves, endpoints, risks, allocations = [], [], [], []
    for name,c in fit.channels.items():
        calendar = c.index
        year = spec['comparison_year']
        ref = calendar.year == year
        if ref.sum() != 4:
            raise ValueError(f'Need four training seasons in {year}.')
        level = c.path('level')
        rate = 10*c.steps_per_year*c.path('slope')
        seasonal = c.path('seasonal')
        frame = pd.DataFrame(dict(channel=name, date=calendar, season=calendar.month.map(SEASONS),
            **summary(level, 'level', (0,1)), **summary(rate, 'rate', (0,1)),
            **summary(seasonal, 'seasonal', (0,1))))
        curves.append(frame)
        da = level[:,:,-1] - level[:,:,0]
        final = rate[:,:,-1]
        db = final - rate[:,:,ref].mean(axis=-1)
        # Compare average warmings over the last ten years and the end-state drift.
        realized = level[:,:,-1] - level[:,:,-1-int(10*c.steps_per_year)]
        row = dict(channel=name, through=calendar[-1].date(), reference_year=year,
                   **summary(da,'level_change'), **summary(level[:,:,-1],'final_level'),
                   **summary(realized,'last_decade_change'), **summary(final,'final_rate'),
                   **summary(rate[:,:,ref].mean(axis=-1),'reference_rate'),
                   **summary(db,'rate_change'), p_rate_increase=(db>0).mean(),
                   p_positive_final_rate=(final>0).mean(),
                   **diagnose(da,'level_change'), **diagnose(final,'final_rate'),
                   **diagnose(db,'rate_change'))
        for group in (('level','slope','seasonal') if job.level else ('slope','seasonal')):
            sd = np.sqrt(c.parameters['variance.'+group])
            gain = dict(level=np.sqrt(120), slope=np.sqrt(568820), seasonal=np.sqrt(60))[group]
            row.update(summary(sd*gain, group+'_effect_30y'))
        endpoints.append(row)
        if job.level:
            for years in (1, 10, 30):
                d = allocation(level, rate, c.parameters['variance.level'],
                               c.parameters['variance.slope'], years, c.steps_per_year)
                allocations.append(dict(channel=name,end=calendar[-1].date(),**d))
        del level,rate,seasonal
        rule = config['risk_thresholds'][name]
        select = calendar.month == rule['month']
        dates = calendar[select]
        # Only evaluate the configured calendar season. A separate risk is
        # retained for each draw so 30-year means have correct uncertainty.
        loc = c.path()[:,:,select]
        params = dict(sigma=c.sigma()[:,:,select],
                      xi=c.parameters.get('xi', np.zeros(loc.shape[:2]))[:,:,None])
        obs = c.model.observation
        fn = obs.sf if rule['tail']=='upper' else obs.cdf
        p = fn(rule['threshold'], loc, params)
        row = dict(channel=name, **rule, first_year=dates[0].year, last_year=dates[-1].year,
                   **summary(p[:,:,:30].mean(axis=2),'first30'),
                   **summary(p[:,:,-30:].mean(axis=2),'last30'),
                   **summary(p[:,:,-1],'last'))
        for n in config['return_years']:
            u = 1-1/n if rule['tail']=='upper' else 1/n
            rp = obs.ppf(u, loc[:,:,-1], {k:v[:,:,-1] for k,v in params.items()})
            row.update(summary(rp,f'return_{n}y'))
        risks.append(row)
        frame['risk'] = frame['risk_lower'] = frame['risk_upper'] = np.nan
        for key,x in summary(p,'risk',(0,1)).items():
            frame.loc[select,key] = x
    result = {'history':pd.concat(curves,ignore_index=True),
            'changes':pd.DataFrame(endpoints), 'historical_risks':pd.DataFrame(risks)}
    if allocations:
        result['allocation']=pd.DataFrame(allocations)
    return result


def crps(samples, observations):
    """CRPS of each empirical predictive distribution, O(M log M) per date."""
    x = np.asarray(samples,float)
    y = np.asarray(observations,float)
    if x.ndim != 2 or not x.shape[0] or x.shape[1:] != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite predictive draws by date and one observation per date.')
    n = len(x)
    weights = (2*np.arange(n,dtype=float)+1-n)/(n*n)
    return np.mean(np.abs(x-y),axis=0) - weights @ np.sort(x,axis=0)


def crossing(values, rule):
    return values > rule['threshold'] if rule['tail']=='upper' else values < rule['threshold']


def event_counts(sim, observed, risks, rule):
    obs = crossing(observed,rule).astype(int)
    counts = crossing(sim,rule).sum(axis=1)
    n = int(obs.sum())
    # Expected count via conditional CDF averaging. Intervals use simulated counts.
    lo, hi = np.quantile(counts,[.025,.975],method='inverted_cdf')
    return dict(**rule,seasons=len(obs), observed=n, expected=risks.sum(axis=1).mean(),
        lower=int(lo),upper=int(hi),probability_at_least_observed=(counts>=n).mean(),
        probability_at_most_observed=(counts<=n).mean(),
        brier=np.mean((risks.mean(axis=0)-obs)**2))


def score_prediction(pred, held, config):
    """Strictly paired held-out observations. All thresholds are season-specific."""
    if not held.index.equals(pred.index) or not held.columns.is_unique or set(held.columns)!=set(pred.models):
        raise ValueError('The forecast and verification calendars or responses differ.')
    rows, counts = [], []
    for name in pred.models:
        obs = held[name].to_numpy()
        sim = pred.y[name]
        rule = config['risk_thresholds'][name]
        select = held.index.month==rule['month']
        risks = pred.risk(rule['threshold'],channel=name,tail=rule['tail'])[:,select]
        if not select.any() or not np.isfinite(risks).all():
            raise ValueError('Invalid seasonal risk window.')
        counts.append(dict(channel=name,**event_counts(sim[:,select],obs[select],risks,rule)))
        frame = pd.DataFrame(dict(date=held.index,channel=name,season=held.index.month.map(SEASONS),
                    lead=np.arange(len(obs))+1,observed=obs,forecast=sim.mean(axis=0),
                    error=sim.mean(axis=0)-obs, crps=crps(sim,obs),pit=(sim<=obs).mean(axis=0)))
        frame.loc[select,'event_probability'] = risks.mean(axis=0)
        frame.loc[select,'event_observed'] = crossing(obs[select],rule).astype(int)
        frame.loc[select,'brier'] = (frame.loc[select,'event_probability']-frame.loc[select,'event_observed'])**2
        for interval in config['validation']['intervals']:
            pct = str(round(interval*100))
            q = (1-interval)/2
            lo,hi = np.quantile(sim,[q,1-q],axis=0)
            frame['lower'+pct], frame['upper'+pct] = lo,hi
            frame['inside'+pct] = ((obs>=lo)&(obs<=hi)).astype(int)
            frame['width'+pct] = hi-lo
        rows.append(frame)
    return {'held_out':pd.concat(rows,ignore_index=True),'threshold_counts':pd.DataFrame(counts)}


def prediction_tables(fit, job, data, config, spec, profile):
    """Simulate from a single training fit. No updates inside verification windows."""
    origin = fit.channel('TXx').index[-1]
    if job.origin and origin != pd.Timestamp(job.origin):
        raise ValueError(f'Training data end at {origin}, expected {job.origin}.')
    settings = config['profiles'][profile]
    draws = settings['predictive_draws']
    seed = spec['predictive_seed'] + int(origin.strftime('%Y%m%d'))
    if job.origin:
        n = 1 if job.role=='record' else config['validation']['years']*4
        held = data.loc[data.index>origin].iloc[:n]
        pred = fit.predict(len(held),dates=held.index,draws=draws,seed=seed)
        if job.role=='hindcast':
            return score_prediction(pred,held,config)
        if list(held.index) != [pd.Timestamp('2019-08-31')]:
            raise ValueError('The record case must forecast summer 2019 from spring 2019.')
        rows = []
        for threshold in spec['record_thresholds']:
            pr = pred.risk(threshold,channel='TXx')[:,0]
            rows.append(dict(channel='TXx',date=held.index[0],threshold=threshold,
                observed=held.TXx.iloc[0],previous_summer_max=float(data.loc[(data.index<=origin)&(data.index.month==8),'TXx'].max()),
                **summary(pr,'probability')))
        return {'summer_2019':pd.DataFrame(rows)}
    pred = fit.predict(config['forecast_years']*4,draws=draws,seed=seed)
    rows = []
    for name,rule in config['risk_thresholds'].items():
        select = pred.index.month==rule['month']
        pr = pred.risk(rule['threshold'],channel=name,tail=rule['tail'])[:,select]
        frame = pd.DataFrame(dict(channel=name,date=pred.index[select],threshold=rule['threshold'],
                                  tail=rule['tail'],**summary(pr,'risk',0),
                                  **summary(pred.y[name][:,select],'prediction',0),
                                  **summary(pred.location[name][:,select],'location',0)))
        if name=='TXx':
            frame = frame.assign(**summary(pred.risk(39.7,channel=name)[:,select],'risk_39_7',0))
        rows.append(frame)
    return {'projection':pd.concat(rows,ignore_index=True)}

