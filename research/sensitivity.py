"""Refit the structural model over the two innovation scales.

Run python -m research.sensitivity --profile paper. This also ensures the
reference fit is present.
"""
from pathlib import Path
import pandas as pd
from .trends.plan import jobs, settings, grid
from .trends.storage import complete, signature


def summarize(root, profile):
    """Simple effects, joint ranges and posterior results."""
    root=Path(root)
    spec,base=settings()
    out=root/'sensitivity'
    out.mkdir(exist_ok=True)
    ref_b=base['priors']['slope_sd']
    ref_g=base['priors']['seasonal_sd']
    betas=grid(ref_b,spec['smooth_multipliers'])
    frames=[]
    for j in jobs(spec,base):
        if j.model!='smooth' or j.origin or j.slope not in betas:
            continue
        folder=root/j.path
        if not complete(folder,j,signature(j,base,spec,profile),verify=True):
            raise ValueError(f'Missing structural fit {j.path}.')
        tab=pd.read_csv(folder/'changes.csv')
        proj=pd.read_csv(folder/'projection.csv').sort_values('date').groupby('channel').tail(1)
        tab=tab.merge(proj[['channel','date','risk']],on='channel',validate='one_to_one')
        tab=tab.rename(columns={'date':'projection_date','risk':'projection_risk'})
        frames.append(tab.assign(run=j.path,A_beta=j.slope,A_gamma=j.seasonal))
    data=pd.concat(frames,ignore_index=True)
    data.sort_values(['channel','A_beta','A_gamma']).to_csv(out/'grid.csv',index=False)
    rows=[]
    for name,c in data.groupby('channel'):
        for k in ('level_change','final_level','final_rate','final_rate_lower','final_rate_upper',
                  'rate_change','p_rate_increase','projection_risk','seasonal_effect_30y'):
            m=c.pivot(index='A_beta',columns='A_gamma',values=k)
            if m.isna().any().any():
                raise ValueError('Incomplete prior grid.')
            # Corner difference of differences. Report on the estimand's own scale.
            interaction=m.iloc[-1,-1]-m.iloc[0,-1]-m.iloc[-1,0]+m.iloc[0,0]
            middle=m.loc[(m.index>=.5*ref_b)&(m.index<=2*ref_b),
                         (m.columns>=.5*ref_g)&(m.columns<=2*ref_g)]
            slope=m[ref_g]
            season=m.loc[ref_b]
            rows.append(dict(channel=name,quantity=k,reference=m.at[ref_b,ref_g],
                minimum=m.min().min(),maximum=m.max().max(),
                central_minimum=middle.min().min(),central_maximum=middle.max().max(),
                central_spread=middle.max().max()-middle.min().min(),
                change_beta_only=slope.iloc[-1]-slope.iloc[0],
                change_gamma_only=season.iloc[-1]-season.iloc[0],
                spread_beta_only=slope.max()-slope.min(),
                spread_gamma_only=season.max()-season.min(),corner_interaction=interaction))
    pd.DataFrame(rows).to_csv(out/'contrasts.csv',index=False)
    (out/'README.txt').write_text(f'Profile {profile}. Only integrated random walks. '
        'Changes subtract the small-scale setting from the large-scale setting at the other reference scale. '
        'Central columns restrict both multipliers to [0.5, 2]. Spreads are maximum minus minimum. Corner interaction is the change in the slope-prior '
        'contrast when the seasonal scale goes from smallest to largest. '
        'Probabilities are fractions. Use the paper profile for inference and review comparison/flags.csv.\n')


if __name__ == '__main__':
    from .workflow import run
    run('sensitivity')

