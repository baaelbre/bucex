"""Assemble the comparison from verified exports, without reloading posterior arrays."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import bucex as bx

from ..audit import convergence_flags
from .plan import ROOT
from .metrics import prior_effects
from .storage import TABLES, complete, signature


def compare_forecasts(daily):
    """Report each origin separately. Never score a pooled set of overlapping windows."""
    keys = ['origin','channel','date','lead']
    pivot = daily.pivot(index=keys,columns='model',values='observed')
    if set(pivot.columns)!={'smooth'} or pivot.isna().any().any() or (pivot.nunique(axis=1)!=1).any():
        raise ValueError('Models do not evaluate the same verification cases.')
    rows = []
    for (model,origin,name),group in daily.groupby(['model','origin','channel'],sort=False):
        for part,x in [('all',group), *[(f'decade_{n+1}',v) for n,v in group.groupby((group.lead-1)//40)]]:
            rows.append(dict(model=model,origin=origin,channel=name,window=part,n=len(x),
                start=x.date.min(),end=x.date.max(),crps=x.crps.mean(),mae=x.error.abs().mean(),
                bias=x.error.mean(),coverage90=x.inside90.mean(),coverage95=x.inside95.mean(),
                coverage99=x.inside99.mean(),width95=x.width95.mean(),
                high_misses=(x.observed>x.upper95).sum(),low_misses=(x.observed<x.lower95).sum(),
                n_events_evaluated=x.brier.count(),brier=x.brier.mean()))
    scores = pd.DataFrame(rows)
    return scores


def sensitivity(changes,risks,projections,history):
    """Ranges compare the same estimand, series and time across calibrations."""
    keys = ['run','channel']
    latest = projections.sort_values('date').groupby(keys,as_index=False).tail(1)
    summary = changes[['model','role','level_sd','slope_sd','seasonal_sd',*keys,'final_level','level_change',
                  'final_rate','final_rate_lower','final_rate_upper','rate_change','p_rate_increase']]
    summary = summary.merge(risks[keys+['last','last30']],on=keys,validate='one_to_one')
    summary = summary.merge(latest[keys+['date','risk']],on=keys,validate='one_to_one')
    summary = summary.rename(columns={'last':'last_risk','last30':'last30_risk',
                                      'date':'projection_date','risk':'projection_risk'})
    rows = []
    for (m,c),d in summary.groupby(['model','channel']):
        if m=='linear':
            continue
        for key in ('final_level','level_change','final_rate','final_rate_lower','final_rate_upper',
                    'rate_change','p_rate_increase','last_risk','last30_risk','projection_risk'):
            v = d[key]
            rows.append(dict(model=m,channel=c,quantity=key,n=len(d),minimum=v.min(),
                maximum=v.max(),spread=v.max()-v.min(),minimum_fit=d.loc[v.idxmin(),'run'],
                maximum_fit=d.loc[v.idxmax(),'run']))
    spans=[]
    for col in ('rate','level'):
        bounds=history.groupby(['model','channel','date'])[col].agg(['min','max']).reset_index()
        bounds['spread']=bounds['max']-bounds['min']
        spans.append(bounds.assign(quantity=col))
    return {'calibrations':summary,'calibration_spreads':pd.DataFrame(rows),
            'history_spreads':pd.concat(spans,ignore_index=True)}


def diagnostics(folder, job, cfg, profile, changes):
    summary=pd.read_csv(folder/'posterior_summary.csv')
    if changes is not None:
        extra = []
        for _, row in changes.iterrows():
            for key in ('level_change','rate_change','final_rate'):
                if not row[key+'_fixed']:
                    extra.append(dict(parameter=row.channel+'.'+key,mean=row[key],
                        rhat=row[key+'_rhat'],ess_bulk=row[key+'_ess_bulk'],ess_tail=row[key+'_ess_tail']))
        summary=pd.concat([summary,pd.DataFrame(extra)],ignore_index=True)
    bad,checked=convergence_flags(summary,cfg)
    info=json.loads((folder/'run.json').read_text())
    if (info['config']!=cfg or info['end']!=job.origin or info['profile']!=profile
            or info['bucex_version']!=bx.__version__):
        raise ValueError('Stale training record in '+str(folder))
    metric=json.loads((folder/'sampler.json').read_text())
    metrics=pd.DataFrame.from_dict(metric,orient='index').rename_axis('channel').reset_index()
    if set(metrics.channel)!=set(cfg['data']['series']):
        raise ValueError('Missing sampler metrics.')
    dates=pd.read_csv(folder/'observations.csv',usecols=['date']).date
    row=dict(fitted_version=info['bucex_version'], through=dates.iloc[-1],n_train=len(dates),chains=info['mcmc']['chains'],
        warmup=info['mcmc']['warmup'],draws=info['mcmc']['draws'],
        n_diagnostics=len(checked),flagged=len(bad),max_rhat=checked.rhat.max(),
        min_bulk_ess=checked.ess_bulk.min(),min_tail_ess=checked.ess_tail.min(),
        status='SMOKE ONLY' if profile=='smoke' else ('REVIEW' if len(bad) else 'OK'))
    return {'diagnostics':pd.DataFrame([row]),'flags':bad,'sampler':metrics}


def collect(root, jobs, spec, base, profile):
    out=defaultdict(list)
    priors=[]
    for job in jobs:
        folder=root/job.path
        if not complete(folder,job,signature(job,base,spec,profile),verify=True):
            raise ValueError(f'Incomplete or stale {folder}. Resume the study before reporting.')
        meta=dict(run=job.path, model=job.model, role=job.role,origin=job.origin or 'full',
                  level_sd=job.level,slope_sd=job.slope,seasonal_sd=job.seasonal)
        tables={key:pd.read_csv(folder/(key+'.csv')) for key in TABLES[job.role]}
        tables.update(diagnostics(folder,job,job.config(base),profile,tables.get('changes')))
        for key,df in tables.items():
            out[key].append(df.assign(**meta))
        if not job.origin:
            for n in (10,30):
                priors.append(dict(**meta,**prior_effects(job,base,n)))
    data={name:pd.concat(rows,ignore_index=True) for name,rows in out.items()}
    data['prior_horizons']=pd.DataFrame(priors)
    data['scores']=compare_forecasts(data['held_out'])
    data.update(sensitivity(data['changes'], data['historical_risks'],data['projection'],data['history']))
    for name in ('changes','historical_risks','projection','history'):
        data['reference_'+name]=data[name].query("role == 'reference'").copy()
    return data


def build(root, jobs, spec, base, profile, bundle=None):
    """Rebuild only aggregate files. No fitting and no modification to chain archives."""
    root=Path(root)
    data=collect(root,jobs,spec,base,profile)
    from .. import sensitivity as irw
    irw.summarize(root,profile)
    out=root/'comparison'
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(profile=profile,version=bx.__version__,spec=spec,base=base,
                  data_sha256=hashlib.sha256((ROOT/base['data']['source']).read_bytes()).hexdigest(),
                  jobs=[j.__dict__ for j in jobs])
    (out/'study.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for key,table in data.items():
        table.to_csv(out/(key+'.csv'),index=False)
    status='SMOKE ONLY. These short chains test the workflow and cannot support inference.' if profile=='smoke' else (
        f"{len(data['flags'])} diagnostic flags in {len(jobs)} fits. Check diagnostics.csv and flags.csv first.")
    (out/'README.md').write_text('# BUCEX 1.1.0 structural trend study\n\n'+
        status+'\n')
    target=Path(bundle) if bundle else root/f'bucex110_trends_{profile}.zip'
    tmp=target.with_suffix('.zip.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
        for group in ('sensitivity',):
            for path in sorted((root/group).glob('*')):
                if path.is_file() and path.suffix in ('.csv','.txt'):
                    z.write(path,path.relative_to(root))
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path,path.relative_to(root))
        for job in jobs:
            for name in ('sampler.json','slope_diagnostics.csv','posterior_checks.csv',
                         'posterior_summary.csv','run.json','residual_association.csv'):
                z.write(root/job.path/name,job.path+'/'+name)
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise RuntimeError('Invalid summary archive.')
    tmp.replace(target)
    print(status,flush=True)
    print('Comparison',out,'\nSummary archive',target,flush=True)
    return target

