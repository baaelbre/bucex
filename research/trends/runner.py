"""Each worker fits one model once. Scoring happens next to its saved draws."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import bucex as bx
from ..configuration import build_model
from ..data import load_summaries
from ..run import run
from ..check_fit import verify_run
from .metrics import historical, prediction_tables, check_states
from .storage import complete, mark, signature, tables_for


def training_data(cfg, job):
    frame = load_summaries(cfg['data']['source'])[cfg['data']['series']]
    if job.origin and pd.Timestamp(job.origin) not in frame.index:
        raise ValueError(f'Origin absent from the source record: {job.origin}')
    train = frame if not job.origin else frame.loc[:job.origin]
    return frame,train


def fit_one(root, job, base, spec, profile, workers=None, *, refresh=False):
    cfg = job.config(base)
    folder = Path(root)/job.path
    token = signature(job,base,spec,profile)
    if not refresh and complete(folder,job,token,verify=True):
        print(f'Already complete {job.path}',flush=True)
        return
    data,train = training_data(cfg,job)
    if (folder/'run.json').exists() and (folder/'fit.bucex').exists():
        # A change in the requested CPU count does not change a saved posterior.
        workers = json.loads((folder/'run.json').read_text())['settings']['workers']
    (folder/'.complete.json').unlink(missing_ok=True)
    fit,_ = run(cfg,profile=profile,output=folder,workers=workers,figures=False,end=job.origin)
    del fit
    saved = bx.load(folder/'fit.bucex')
    verify_run(folder,saved)
    for name,c in saved.channels.items():
        if not c.index.equals(train.index) or not np.array_equal(c.y,train[name].to_numpy()):
            raise ValueError(f'Unexpected training data for {name} in {job.path}.')
    check_states(saved,job)
    tables = historical(saved,job,cfg,spec) if not job.origin else {}
    tables.update(prediction_tables(saved,job,data,cfg,spec,profile))
    if set(tables)!=set(tables_for(job)):
        raise RuntimeError('Missing study table.')
    for key,frame in tables.items():
        if frame.empty:
            raise RuntimeError('No rows in '+key)
        frame.to_csv(folder/(key+'.csv'),index=False)
    mark(folder,job,token)
    print('Verified and scored',job.path,flush=True)


def preflight(root, spec, base, jobs):
    """Exercise the paper model and forecast calendar before launching the array."""
    for job in (item for item in jobs if item.role == 'reference'):
        cfg = job.config(base)
        data, _ = training_data(cfg,job)
        model = build_model(cfg)
        fit = bx.fit(data.iloc[:36],model=model,steps_per_year=4,
                     mcmc=bx.MCMC(draws=3,warmup=2,chains=2,workers=2,
                                   slope_update=cfg['slope_update'],progress=False),
                     laplace=bx.Laplace(**cfg['laplace']))
        from ..run import check_update
        check_update(fit,cfg)
        check_states(fit,job)
        folder = Path(root)/job.model
        folder.mkdir(exist_ok=True,parents=True)
        fit.save(folder/'fit.bucex')
        restored = bx.load(folder/'fit.bucex')
        check_states(restored,job)
        from .metrics import score_prediction
        pred = restored.predict(4,dates=data.index[36:40],draws=32)
        score_prediction(pred,data.iloc[36:40],cfg)
        print('Checked',job.path,flush=True)

