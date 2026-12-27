"""Fit and export a single structural specification."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import bucex as bx
from .configuration import build_model
from .data import ROOT, load_summaries



def check_update(fit, config):
    """Check the actual kernel traces for a dynamic research trend."""
    mode = config.get('slope_update', 'joint')
    if mode == 'original' or config['model']['slope'] != 'dynamic':
        return
    import numpy as np
    if mode != fit.metadata['mcmc']['slope_update']:
        raise RuntimeError('The requested and stored slope updates disagree.')
    for name, channel in fit.channels.items():
        required = ['joint_slope_evaluations']
        gev = channel.model.observation.name == 'gev'
        if mode == 'joint_laplace' and gev:
            required += ['joint_slope_reference_' + field for field in
                         ('converged', 'iterations', 'fallback', 'regularized', 'support_repaired')]
        for field in required:
            v = np.asarray(channel.metrics.get(field, []))
            if v.shape != (fit.chains, fit.draws) or not np.isfinite(v).all():
                raise RuntimeError(f'{name} has missing or invalid {field}.')
        count = channel.metrics['joint_slope_evaluations']
        if (count < 1).any() or (not gev and (count != 1).any()):
            raise RuntimeError(f'{name} has incorrect joint slope evaluation counts.')


def export_fit(fit, output, settings, *, include_paths=False):
    """Shared export path for direct fits and combined independent chains."""
    from .slope_diagnostics import slope_diagnostics
    slope_diagnostics(fit).to_csv(output/'slope_diagnostics.csv', index=False)
    fit.summary(include_paths=include_paths).to_csv(output/'posterior_summary.csv')
    from bucex.diagnostics import posterior_checks, residual_association
    posterior_checks(fit, draws=settings['check_draws']).to_csv(output/'posterior_checks.csv', index=False)
    residual_association(fit).to_csv(output/'residual_association.csv')
    metrics = {name: {k: float(v.mean()) for k, v in c.metrics.items()} for name, c in fit.channels.items()}
    (output/'sampler.json').write_text(json.dumps(metrics, indent=2)+'\n')


def run(config, *, profile='screen', output=None, workers=None, chain_id=None,
        figures=False, channel=None, end=None, export=True):
    settings = dict(config['profiles'][profile])
    if workers is not None:
        settings['workers'] = workers
    if channel is not None:
        if config['pooling'] != 'private':
            raise ValueError('A pooled fit must include all channels in each chain.')
        if channel not in config['data']['series']:
            raise ValueError('Channel is absent from this configuration.')
        config = json.loads(json.dumps(config))
        config['data']['series'] = [channel]
    data = load_summaries(config['data']['source'])
    data = data[config['data']['series']]
    if config['data'].get('start'):
        data = data.loc[config['data']['start']:]
    end = config['data'].get('end') if end is None else end
    if end is not None:
        data = data.loc[:end]
    if settings.get('max_blocks'):
        data = data.iloc[:settings['max_blocks']]
    output = Path(output or ROOT/'results'/config['name']/profile)
    if channel:
        output = output/channel
    if chain_id is not None:
        output = output/'chains'/f'chain_{chain_id}'
    output.mkdir(parents=True, exist_ok=True)
    mcmc = bx.MCMC(draws=settings['draws'], warmup=settings['warmup'],
        chains=1 if chain_id is not None else settings['chains'],
        workers=1 if chain_id is not None else settings['workers'],
        chain_ids=(chain_id,) if chain_id is not None else None, seed=config['seed'],
        slope_update=config.get('slope_update', 'joint'))
    laplace = bx.Laplace(**config['laplace'])
    resolved = {'config': config, 'profile': profile, 'settings': settings, 'mcmc': asdict(mcmc),
                'end': end, 'bucex_version': bx.__version__, 'data_sha256': hashlib.sha256(data.to_csv().encode()).hexdigest()}
    record = output/'run.json'
    serialized = json.dumps(resolved, sort_keys=True, indent=2)
    if record.exists() and json.loads(record.read_text()) != json.loads(serialized):
        raise ValueError(f'{output} belongs to a different run. Use a new output directory.')
    archive = output/'fit.bucex'
    if archive.exists():
        from .check_fit import verify_run
        fit = bx.load(archive)
        verify_run(output, fit)
    else:
        if not record.exists() and (output/'observations.csv').exists():
            raise ValueError(f'{output} has observations without a run record. Choose a new directory.')
        record.write_text(serialized+'\n')
        data.to_csv(output/'observations.csv')
        print(f'{config["name"]}: {len(data)} blocks, {len(data.columns)} channels, '
              f'slope update {mcmc.slope_update}, {mcmc.chains} chains, {mcmc.warmup} warmup + {mcmc.draws} retained; {output}', flush=True)
        fit = bx.fit(data, model=build_model(config), steps_per_year=config['model']['steps_per_year'],
                     mcmc=mcmc, laplace=laplace)
        check_update(fit, config)
        print(f"Saving archive {archive}", flush=True)
        fit.save(archive)
    if export:
        print(f"Exporting diagnostics to {output}", flush=True)
        export_fit(fit, output, settings, include_paths=profile in ('paper', 'final'))
    print(f'Fit ready at {archive}', flush=True)
    return fit, output


