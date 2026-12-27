import numpy as np
import pandas as pd


def convergence_flags(summary, cfg):
    """Exclude only innovation variances fixed to zero by the model."""
    fixed = pd.Series(False, index=summary.index)
    for name in ('level', 'slope', 'seasonal'):
        if cfg['model'][name] == 'static':
            fixed |= (summary.parameter.str.endswith('.variance.' + name)
                      & summary['mean'].eq(0) & summary.sd.eq(0))
    x = summary.loc[~fixed, ['rhat','ess_bulk','ess_tail']]
    bad = (~np.isfinite(x).all(axis=1) | (x.rhat >= 1.01)
           | (x.ess_bulk < 400) | (x.ess_tail < 400))
    return summary.loc[x.index[bad]], x


