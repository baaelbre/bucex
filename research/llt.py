"""Study how level and slope innovations share trend variation.

Run python -m research.llt --profile paper to fit the nine unrestricted
specifications. All exports stay separate from the structural prior grid.
"""
from pathlib import Path
import pandas as pd
from .trends.plan import llt_jobs, settings
from .trends.storage import complete, signature


def summarize(root, profile):
    """Summarize paired draws and preserve the extremizing priors for each contrast."""
    root = Path(root)
    spec, base = settings()
    out = root/'exploratory'/'llt'
    out.mkdir(exist_ok=True)
    tables = {'allocation':[], 'changes':[], 'history':[], 'historical_risks':[], 'projection':[]}
    for job in llt_jobs(base):
        if job.model != 'local':
            continue
        folder=root/job.path
        if not complete(folder, job, signature(job,base,spec,profile), verify=True):
            raise ValueError(f'Complete the LLT stage before summarizing {folder}.')
        for key in tables:
            frame = pd.read_csv(folder/(key+'.csv'))
            tables[key].append(frame.assign(run=job.path,level_sd=job.level,slope_sd=job.slope,
                                            seasonal_sd=job.seasonal, role=job.role))
    for k in tables:
        tables[k] = pd.concat(tables[k],ignore_index=True)
        tables[k].to_csv(out/(k+'.csv'),index=False)
    rows=[]
    for c,h in tables['history'].groupby('channel'):
        for q in ('level','rate','level_lower','level_upper','rate_lower','rate_upper'):
            values=h.pivot(index='date',columns='run',values=q)
            span=values.max(axis=1)-values.min(axis=1)
            t=span.idxmax()
            rows.append(dict(channel=c,quantity=q,date=t,spread=span.at[t],
                       minimum=values.loc[t].min(),maximum=values.loc[t].max(),
                       minimum_fit=values.loc[t].idxmin(),maximum_fit=values.loc[t].idxmax()))
    spans = pd.DataFrame(rows)
    spans.to_csv(out/'maximum_spreads.csv',index=False)
    spans.loc[spans.groupby('quantity').spread.idxmax()].to_csv(out/'largest_spreads.csv',index=False)
    (out/'README.txt').write_text(f'Profile {profile}. Nine unrestricted fits. '
        'The variance share excludes initial-state uncertainty and observation noise. '
        'Only paper results should be used in the manuscript.\n')


if __name__ == '__main__':
    from .workflow import run
    run('llt')

