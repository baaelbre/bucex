"""Small, per-fit checks of the initial state, early and final rates, and innovation scales."""
import numpy as np
import pandas as pd
from bucex.diagnostics import rhat, ess_bulk, ess_tail


def slope_diagnostics(fit):
    rows = []
    seconds = sum(fit.metadata['chain_seconds'])

    def record(name, key, values, units, date=''):
        lo, hi = np.quantile(values, [.025, .975])
        usable = fit.draws >= 8
        bulk = ess_bulk(values) if usable else np.nan
        x = values - values.mean(axis=1, keepdims=True)
        den = np.sum(x*x)
        lag1 = np.sum(x[:, 1:]*x[:, :-1])/den if usable and den > 0 else np.nan
        rows.append(dict(channel=name, quantity=key, date=date, units=units,
                         mean=values.mean(), lower=lo, upper=hi,
                         rhat=rhat(values) if usable else np.nan, ess_bulk=bulk,
                         ess_tail=ess_tail(values) if usable else np.nan, lag1=lag1,
                         bulk_ess_per_chain_second=bulk/seconds if seconds else np.nan))

    for name, c in fit.channels.items():
        factor = 10*c.steps_per_year
        record(name, 'initial_slope', factor*c.parameters['initial_slope'], 'C/decade')
        for label, t in [('after_1y', 3), ('after_5y', 19), ('after_10y', 39), ('final_slope', len(c.y)-1)]:
            if t >= len(c.y) or 'slope' not in c.compiled.outputs:
                continue
            v = c.states[:, :, t+1] @ c.compiled.outputs['slope'][t]
            record(name, label, factor*v, 'C/decade', str(c.index[t].date()))
        record(name, 'slope_innovation_sd', np.sqrt(c.parameters['variance.slope']), 'C/season')
    if 'slope' in fit.shared_scales:
        record('shared', 'slope_scale', fit.shared_scales['slope'], 'C/season')
    return pd.DataFrame(rows)
