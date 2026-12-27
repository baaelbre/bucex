"""Independent checks for the seasonal trend specifications."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import bucex as bx
from bucex.inference._sampler import initialize
from bucex.inference.slope import SlopeBlock, basis
from bucex.inference.smoothers import smooth_gaussian
from research.audit import convergence_flags
from research.configuration import build_model
from research.run import check_update
from research.trends.plan import settings, jobs, llt_jobs
from research.trends.metrics import (check_states, crps, event_counts, prior_effects,
                                     score_prediction, allocation)
from research.trends.storage import mark, complete, required
from research.trends.report import compare_forecasts


class TrendChecks(unittest.TestCase):
    def setUp(self):
        self.spec,self.base=settings()
        self.plan=jobs(self.spec,self.base)
        self.optional=llt_jobs(self.base)

    def test_calendar_and_design(self):
        self.assertEqual(len(self.plan),31)
        self.assertEqual(len(set(j.path for j in self.plan)),31)
        self.assertEqual(len([j for j in self.plan if j.role=='record']),1)
        full=[j for j in self.plan if j.origin is None]
        self.assertEqual({j.slope for j in full if j.model=='smooth'}, {.000625,.00125,.0025,.005,.01})
        self.assertEqual(len(self.optional),9)
        self.assertTrue(all(j.model=='smooth' and j.level==0 for j in self.plan))
        grid={(j.slope,j.seasonal) for j in full if j.model=='smooth'}
        self.assertEqual(grid,{(u,v) for u in [.000625,.00125,.0025,.005,.01] for v in [.025,.05,.1,.2,.4]})
        for j in self.plan+self.optional:
            self.assertAlmostEqual(build_model(j.config(self.base)).pooling.seasonal.sd,j.seasonal)
            self.assertAlmostEqual(prior_effects(j,self.base,10)['seasonal'],j.seasonal*np.sqrt(20))
            cfg=j.config(self.base)
            m=build_model(cfg)
            active={'seasonal'}|({'slope'} if j.slope else set())|({'level'} if j.level else set())
            self.assertEqual(set(m.pooling.scales),active)
            self.assertEqual(len(m.channels),6)
            for c in m.channels:
                self.assertEqual(set(c.model.active),active)
                self.assertEqual(c.model.period,4)
                self.assertIsNotNone(c.model.observation.scale)
        for event in set(j.origin for j in self.plan if j.origin):
            self.assertEqual([j.model for j in self.plan if j.origin==event],['smooth'])
        self.assertIsNone(self.base['profiles']['smoke']['max_blocks'])

    def test_discrete_second_difference_penalty_identity(self):
        # Fix level_0=rate_0=0. Then level_1=0 and the remaining levels
        # are free. Directly solve for them with a second-difference penalty.
        x=np.random.default_rng(591).normal(size=20)
        n=len(x)
        q,r=.071,.31
        d=np.diff(np.eye(n+1),2,axis=0)[:,2:]
        expected=np.linalg.solve(np.eye(n-1)+r/q*(d.T@d),x[1:])
        block=bx.LocalLinearTrend.smooth().build(n,bx.Priors())
        Q=q*block.innovations[0].loading@block.innovations[0].loading.T
        got=smooth_gaussian(x,block.transition,Q,block.design,np.full(n,r))
        np.testing.assert_allclose(got[2:,0],expected,atol=2e-12)
        np.testing.assert_allclose(np.diff(got[:,0]),got[:-1,1],atol=2e-12)

    @threadpool_limits.wrap(limits=1)
    def test_reduced_slope_update_against_dense_conditional(self):
        n=69
        rng=np.random.default_rng(924)
        y=rng.normal(size=n)
        model=build_model(self.plan[0].config(self.base))
        state=initialize(model.channels[0],y,None,rng,dict(slope=.0025,seasonal=.1))
        block=SlopeBlock(state)
        g=state.compiled.groups[0]
        self.assertEqual(g.name,'slope')
        self.assertIsNone(block.level)
        state.theta[g.coefficient]=-.003
        state.z[1:,1]=rng.normal(size=n).cumsum()
        state.z[1:,0]=state.z[:-1,1].cumsum()
        B=basis(n)[0]
        t=np.arange(1,n+1)
        X=np.column_stack([np.ones(n),t,-.003*np.maximum(t[:,None]-t[None,:],0)@B])
        np.testing.assert_allclose(block.design(state),X,atol=1e-14)
        offset=state.location()-X@block.coordinates(state)
        P=np.diag(np.r_[10.,.01,np.ones(B.shape[1])]**-2)+X.T@X/state.sigma2
        mu=np.linalg.solve(P,X.T@(y-offset)/state.sigma2)
        samples=[]
        for _ in range(1600):
            block.update(state,rng)
            samples.append(block.coordinates(state))
        whitened=(np.asarray(samples)-mu)@np.linalg.cholesky(P)
        self.assertLess(np.abs(whitened.mean(0)).max(),.10)
        self.assertLess(np.abs(np.cov(whitened.T)-np.eye(len(mu))).max(),.16)
        np.testing.assert_allclose(offset+X@samples[-1],state.location(),atol=1e-10)
        np.testing.assert_allclose(np.diff(state.z[:,0]),state.z[:-1,1],atol=1e-10)

    def test_seasonal_fit_roundtrip_forecast_and_alignment(self):
        n=16
        index=pd.date_range('1998-05-31',periods=n+4,freq=pd.offsets.QuarterEnd(startingMonth=11))
        y=pd.DataFrame(np.random.default_rng(801).normal(size=(n+4,6)),index=index,
                       columns=self.base['data']['series'])
        scored=[]
        with tempfile.TemporaryDirectory() as d:
            for j in [self.plan[0],self.optional[0]]:
                cfg=j.config(self.base)
                fitted=bx.fit(y.iloc[:n],model=build_model(cfg),
                    mcmc=bx.MCMC(draws=4,chains=2,warmup=2,slope_update='joint_laplace',progress=False))
                path=Path(d)/'fit.bucex'
                fitted.save(path)
                fit=bx.load(path)
                check_states(fit,j)
                check_update(fit,cfg)
                self.assertEqual('joint_slope_evaluations' in fit['TXx'].metrics,bool(j.slope))
                pred=fit.predict(4,dates=index[n:],draws=48,seed=10)
                if j.model!='local':
                    np.testing.assert_allclose(np.diff(pred.level['TXx'],axis=1),pred.slope['TXx'][:,:-1],atol=1e-12)
                if j.model=='linear':
                    self.assertTrue((np.diff(pred.slope['TXm'],axis=1)==0).all())
                held=y.iloc[n:,::-1]
                if j.model=='smooth':
                    scored.append(score_prediction(pred,held,cfg)['held_out'].assign(origin='test',model=j.model))
                with self.assertRaises(ValueError):
                    score_prediction(pred,y.iloc[n-1:-1],cfg)
        scores=compare_forecasts(pd.concat(scored,ignore_index=True))
        self.assertEqual(len(scores[scores.window=='all']),6)
        with self.assertRaises(ValueError):
            compare_forecasts(pd.concat(scored+scored,ignore_index=True))

    def test_forecast_variance_and_trend_priors(self):
        # Innovations at step t first affect the level one step later.
        model=bx.Model(bx.Gaussian(),[bx.LocalLinearTrend.smooth(slope_prior=bx.Fixed(.0025))],
                       bx.Priors(variance=bx.Fixed(1.)))
        fit=bx.fit(np.arange(12.)/10,model=model,
                   mcmc=bx.MCMC(draws=3,chains=1,warmup=1,progress=False))
        p=fit.predict(40,draws=15000,seed=80)
        c=fit.channel()
        ix=p.draw_indices
        level0=c.path('level')[0,ix,-1]
        rate0=c.path('slope')[0,ix,-1]
        level=p.path('level')
        np.testing.assert_allclose(level[:,0],level0+rate0,atol=1e-12)
        err=level[:,-1]-level0-40*rate0
        expected=.0025*np.sqrt(sum(k*k for k in range(40)))
        self.assertAlmostEqual(err.std()/expected,1.,delta=.03)
        self.assertAlmostEqual(prior_effects(self.plan[0],self.base,30)['new_trend'],1.8855,places=4)
        self.assertAlmostEqual(prior_effects(self.optional[0],self.base,30)['new_trend'],1.86421,places=4)

    def test_allocation_uses_previous_slope_and_paired_variances(self):
        # Four increments. Initial slope 1, three slope shocks of 1, level shocks 2 each.
        level = np.array([[[0., 3., 7., 12., 18.]]])
        rate = 40*np.array([[[1., 2., 3., 4., 99.]]])
        q = np.ones((1,1))
        x = allocation(level, rate, q, q, 1, 4.0)
        self.assertAlmostEqual(x['change'], 18.)
        self.assertAlmostEqual(x['starting_drift'], 4.)
        self.assertAlmostEqual(x['level_shocks'], 8.)
        self.assertAlmostEqual(x['slope_shocks'], 6.)
        self.assertAlmostEqual(x['slope_share'], 14/18)
        self.assertAlmostEqual(x['sd_new_trend'], np.sqrt(18))
        y = allocation(np.array([[[0.,1.,3.,6.,10.]]]),rate,q*0,q,1,4)
        self.assertEqual(y['slope_share'],1.)
        z = allocation(np.arange(5.)[None,None,:],np.full_like(rate,40.),q*0,q*0,1,4)
        self.assertNotIn('slope_share', z)
        self.assertEqual(z['sd_new_trend'],0.)

    def test_proper_scores_and_counts(self):
        rng=np.random.default_rng(19)
        x,y=rng.normal(size=(17,6)),rng.normal(size=6)
        brute=np.abs(x-y).mean(0)-.5*np.abs(x[:,None]-x[None,:]).mean((0,1))
        np.testing.assert_allclose(crps(x,y),brute)
        with self.assertRaises(ValueError):
            crps(x,y[:5])
        rule=dict(month=2,tail='lower',threshold=-10)
        values=np.array([[-12,-11],[-10,-9],[-13,-9]])
        stats=event_counts(values,np.array([-10,-8]),np.array([[.4,.6],[.2,.3],[.3,.3]]),rule)
        self.assertEqual(stats['observed'],0)
        self.assertAlmostEqual(stats['expected'],.7)
        self.assertAlmostEqual(stats['probability_at_most_observed'],1/3)
        self.assertEqual(stats['upper'],2)

    def test_static_variances_exempt_but_stuck_parameters_flagged(self):
        df=pd.DataFrame(dict(parameter=['TXx.variance.level','TXx.variance.slope','TXx.xi'],
                         mean=[0,0,0],sd=[0,0,0],rhat=np.nan,ess_bulk=np.nan,ess_tail=np.nan))
        for j,n in zip([self.plan[0],self.optional[0]],[2,3]):
            bad,_=convergence_flags(df,j.config(self.base))
            self.assertEqual(len(bad),n)
            self.assertIn('TXx.xi',bad.parameter.to_list())

    def test_recovery_rejects_stale_or_damaged_exports(self):
        j=self.plan[1]
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in required(j):
                (d/name).write_text('v1')
            mark(d,j,'token')
            self.assertTrue(complete(d,j,'token',verify=True))
            self.assertFalse(complete(d,j,'other'))
            (d/'changes.csv').write_text('v2')
            self.assertFalse(complete(d,j,'token',verify=True))
            (d/'changes.csv').unlink()
            self.assertFalse(complete(d,j,'token'))


if __name__=='__main__':
    unittest.main()
