"""Check one saved seasonal run without changing its files or starting a fit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bucex as bx


def verify_run(folder, fit):
    from research.configuration import build_model
    from bucex.serialization import encode
    from bucex.fitting import target_fingerprint
    run = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    obsfile = folder/'observations.csv'
    raw = obsfile.read_bytes().replace(b'\r\n', b'\n')
    digests = {hashlib.sha256(b).hexdigest() for b in (raw,raw.replace(b'\n',b'\r\n'))}
    if run.get('data_sha256') not in digests:
        raise ValueError('observations.csv does not match run.json')
    # Preserve the float64 values as written by the original pandas export.
    obs = pd.read_csv(obsfile, parse_dates=['date'], index_col='date',float_precision='round_trip')
    cfg = run['config']
    if cfg['model']['period'] != 4:
        raise ValueError('This checker is intended for seasonal paper runs.')
    if list(obs.columns)!=list(fit.channels) or list(obs.columns)!=cfg['data']['series']:
        raise ValueError('Different series or channel order in the saved files.')
    if encode(build_model(cfg)) != encode(fit.model):
        raise ValueError('The archive model differs from run.json')
    if (fit.chains,fit.draws)!=(run['mcmc']['chains'],run['mcmc']['draws']):
        raise ValueError('Chain counts or draws differ from run.json')
    for key in ('warmup','seed','chain_ids'):
        if fit.metadata['mcmc'].get(key) != run['mcmc'].get(key):
            raise ValueError('The archive and run.json disagree on '+key)
    mode = run['mcmc'].get('slope_update', 'original')
    if mode != cfg.get('slope_update', 'joint') or mode != fit.metadata['mcmc'].get('slope_update', 'original'):
        raise ValueError('The archive and run.json disagree on slope_update.')
    if fit.metadata['laplace'] != cfg['laplace']:
        raise ValueError('The archive and run.json disagree on Laplace settings.')
    for name,c in fit.channels.items():
        if not np.array_equal(c.index.to_numpy(dtype='datetime64[ns]'),
                              obs.index.to_numpy(dtype='datetime64[ns]')):
            raise ValueError('Dates differ for '+name)
        if not np.array_equal(c.y,obs[name].to_numpy(dtype=float)):
            raise ValueError('Observation values differ for '+name)
        if c.steps_per_year != 4 or c.states.shape[:3] != (fit.chains,fit.draws,len(obs)+1):
            raise ValueError('Unexpected stored state dimensions for '+name)
    first = next(iter(fit.channels.values()))
    fp = target_fingerprint(fit.model,{k:c.y for k,c in fit.channels.items()},first.index,
                          first.steps_per_year,{k:c.exog for k,c in fit.channels.items()})
    if fp != fit.metadata['target_fingerprint']:
        raise ValueError('Final fingerprint check failed.')
    print('Verified model, fingerprint, observations and chain settings.')
    print(f'{len(obs)} seasons through {obs.index[-1].date()}, {first.index.dtype}, '
          f'{fit.chains} chains x {fit.draws} draws.')

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory with fit.bucex, observations.csv and run.json')
    args = parser.parse_args()
    fit = bx.load(args.folder/'fit.bucex')
    verify_run(args.folder, fit)
    if fit.chains >= 2 and fit.draws >= 8:
        from .slope_diagnostics import slope_diagnostics
        table = slope_diagnostics(fit)
        print(table[table.quantity == 'initial_slope'].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
