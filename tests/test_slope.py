"""Numerical checks of the default trend update."""
from dataclasses import replace
import unittest
import numpy as np
from threadpoolctl import threadpool_limits

import bucex as bx
from bucex.inference._sampler import initialize
from bucex.inference.slope import SlopeBlock, basis
from research.configuration import build_model, load_config


class JointTrendTests(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_gaussian_conditional_against_independent_dense_design(self):
        rng=np.random.default_rng(42)
        cfg=load_config()
        cfg['model']['level']='dynamic'
        cfg['priors']['level_sd']=.1
        model=build_model(cfg)
        n=121
        c=next(c for c in model.channels if c.name=='TNm')
        y=rng.normal(size=n)
        state=initialize(c,y,None,rng,dict(level=.05,slope=.001,seasonal=.03))
        g={v.name:v for v in state.compiled.groups}
        il,ir=g['level'].state_slice.start,g['slope'].state_slice.start
        l,r=g['level'].coefficient,g['slope'].coefficient
        state.theta[l]=-.06
        state.theta[r]=.0013
        state.sigma2=.7
        state.scale_contrasts[:]=[.2,-.25,.1]
        B,S,D=basis(n)
        k=B.shape[1]
        np.testing.assert_allclose(B.T@B,np.eye(k),atol=1.e-14)
        # Independent check using dense trend matrices with (t-j)+ weights.
        t=np.arange(1,n+1)
        G=np.tril(np.ones((n,n)))
        H=np.maximum(t[:,None]-t[None,:],0.)
        X=np.column_stack([np.ones(n),t,state.theta[l]*G@B,state.theta[r]*H@B])
        # Start with non-zero, arbitrary complementary innovation contrasts.
        state.z[1:,il]=rng.normal(size=n).cumsum()
        state.z[1:,ir+1]=rng.normal(size=n).cumsum()
        state.z[1:,ir]=state.z[:-1,ir+1].cumsum()
        other=state.location()-X@SlopeBlock(state).coordinates(state)
        sd=np.r_[10.,.01,np.ones(2*k)]
        W=1/state.observation_params()['sigma']**2
        P=np.diag(sd**-2)+X.T@(W[:,None]*X)
        mu=np.linalg.solve(P,X.T@(W*(y-other)))
        kernel=SlopeBlock(state)
        rows=[]
        for i in range(3000):
            kernel.update(state,rng)
            block=np.r_[state.theta[:2],B.T@np.diff(state.z[:,il]),B.T@np.diff(state.z[:,ir+1])]
            rows.append(block)
            if i%100==0:
                np.testing.assert_allclose(state.location(),other+X@block,atol=1e-10)
                np.testing.assert_allclose(np.diff(state.z[:,ir]),state.z[:-1,ir+1],atol=1e-10)
        whitened=(np.asarray(rows)-mu)@np.linalg.cholesky(P)
        mean_err=np.abs(whitened.mean(axis=0)).max()
        cov_err=np.abs(np.cov(whitened.T)-np.eye(len(mu))).max()
        self.assertLess(mean_err, .09)
        self.assertLess(cov_err, .12)

    def test_eligibility_and_streams(self):
        y = np.linspace(1., 2., 12)
        controls = bx.MCMC(chains=1, draws=6, warmup=2, seed=18, progress=False)
        self.assertEqual(controls.slope_update, 'joint')
        with self.assertRaises(ValueError):
            replace(controls, slope_update='invalid')
        model = bx.Model(bx.Gaussian(), [bx.LocalLinearTrend()])
        joint = bx.fit(y, model=model, mcmc=controls)
        original = bx.fit(y, model=model, mcmc=replace(controls, slope_update='original', seed=20))
        self.assertEqual(joint.metadata['target_fingerprint'], original.metadata['target_fingerprint'])
        self.assertIn('joint_slope_evaluations', joint.channel().metrics)
        self.assertNotIn('joint_slope_evaluations', original.channel().metrics)
        with self.assertRaises(ValueError):
            bx.combine_fits(joint, original)
        for m in [bx.Model(bx.Gaussian(), [bx.LocalLevel()]),
                  bx.Model(bx.Gaussian(), [bx.LocalLinearTrend('static','static')]),
                  bx.Model(bx.Gaussian(), [bx.LocalLinearTrend()], bx.Priors(slope=bx.Fixed(0))),
                  bx.Model(bx.Gaussian(), [bx.LocalLinearTrend()], bx.Priors(initial_slope=bx.Fixed(0)))]:
            f = bx.fit(y, model=m, mcmc=controls)
            self.assertNotIn('joint_slope_evaluations', f.channel().metrics)

    @threadpool_limits.wrap(limits=1)
    def test_gev_joint_slope_against_quadrature(self):
        # A sharply concentrated intercept and negligible innovations give
        # a one-dimensional reference posterior for beta0 to numerical tolerance.
        from scipy.stats import genextreme, norm
        t = np.arange(1., 9.)
        y = np.array([-.3, .7, 1., -.1, .6, 1.7, 1.2, 1.9])
        xi = -.22
        grid = np.linspace(-1., 1., 8001)
        logp = norm.logpdf(grid, loc=.08, scale=.18)
        logp += genextreme.logpdf(y, -xi, loc=grid[:, None]*t).sum(axis=1)
        weights = np.exp(logp - logp.max())
        exact = np.average(grid, weights=weights)
        sd = np.sqrt(np.average((grid-exact)**2, weights=weights))
        for tail, sign in [('upper', 1.), ('lower', -1.)]:
            priors = bx.Priors(initial_level=bx.Normal(0.,1.e-9), initial_slope=bx.Normal(.08*sign,.18),
                               level=bx.Fixed(1.e-10), slope=bx.Fixed(1.e-10),
                               variance=bx.Fixed(1.), shape=bx.Fixed(xi))
            channel = bx.Channel('x', bx.Model(bx.GEV(tail), [bx.LocalLinearTrend()], priors))
            rng = np.random.default_rng(785)
            state = initialize(channel, sign*y, None, rng, {})
            state.theta[:2] = [0., sign*.1]
            kernel = SlopeBlock(state)
            draws = []
            for i in range(3100):
                kernel.update(state, rng)
                if i >= 100:
                    draws.append(sign*state.theta[1])
            self.assertAlmostEqual(np.mean(draws), exact, delta=.15*sd)
            self.assertAlmostEqual(np.std(draws), sd, delta=.15*sd)

    @threadpool_limits.wrap(limits=1)
    def test_joint_laplace_against_quadrature(self):
        # A sharply concentrated intercept and negligible innovations give
        # a one-dimensional reference posterior for beta0 to numerical tolerance.
        from scipy.stats import genextreme, norm
        t = np.arange(1., 9.)
        y = np.array([-.3, .7, 1., -.1, .6, 1.7, 1.2, 1.9])
        xi = -.22
        grid = np.linspace(-1., 1., 8001)
        logp = norm.logpdf(grid, loc=.08, scale=.18)
        logp += genextreme.logpdf(y, -xi, loc=grid[:, None]*t).sum(axis=1)
        weights = np.exp(logp - logp.max())
        exact = np.average(grid, weights=weights)
        sd = np.sqrt(np.average((grid-exact)**2, weights=weights))
        for tail, sign in [('upper', 1.), ('lower', -1.)]:
            priors = bx.Priors(initial_level=bx.Normal(0.,1.e-9), initial_slope=bx.Normal(.08*sign,.18),
                               level=bx.Fixed(1.e-10), slope=bx.Fixed(1.e-10),
                               variance=bx.Fixed(1.), shape=bx.Fixed(xi))
            channel = bx.Channel('x', bx.Model(bx.GEV(tail), [bx.LocalLinearTrend()], priors))
            rng = np.random.default_rng(785)
            state = initialize(channel, sign*y, None, rng, {})
            state.theta[:2] = [0., sign*.1]
            kernel = SlopeBlock(state, bx.Laplace())
            draws = []
            for i in range(3100):
                kernel.update(state, rng)
                if i >= 100:
                    draws.append(sign*state.theta[1])
            self.assertAlmostEqual(np.mean(draws), exact, delta=.15*sd)
            self.assertAlmostEqual(np.std(draws), sd, delta=.15*sd)

    def test_gaussian_results_identical_and_metadata_distinguish_modes(self):
        y = np.linspace(1., 2., 12)
        cfg = bx.MCMC(chains=1, draws=15, warmup=2, seed=18, progress=False)
        model = bx.Model(bx.Gaussian(), [bx.LocalLinearTrend()])
        f = bx.fit(y, model=model, mcmc=cfg)
        g = bx.fit(y, model=model, mcmc=replace(cfg, slope_update='joint_laplace'))
        np.testing.assert_array_equal(f.channel().states, g.channel().states)
        self.assertEqual(f.metadata['target_fingerprint'],g.metadata['target_fingerprint'])
        self.assertEqual(g.metadata['mcmc']['slope_update'],'joint_laplace')
        with self.assertRaises(ValueError):
            bx.combine_fits(f, g)

    def test_reference_independent_of_current_joint_coordinates(self):
        from unittest.mock import patch
        from bucex.inference.slope import coefficient_reference
        rng = np.random.default_rng(117)
        channel = next(c for c in build_model(load_config()).channels if c.name=='TNx')
        y = rng.normal(size=67)
        state = initialize(channel,y,None,rng,{})
        state.xi = -.18
        state.sigma2 = 1.7
        state.theta[:2] = [0.,0.]
        state.theta[2:5] = [0.,0.,0.]
        state.z[1:,0]=np.cumsum(rng.normal(size=len(y)))
        block = SlopeBlock(state,bx.Laplace())
        refs=[]
        def record(*args):
            ref, metrics = coefficient_reference(*args)
            refs.append(ref)
            return ref, metrics
        with patch('bucex.inference.slope.coefficient_reference',side_effect=record):
            for _ in range(4):
                block.update(state,rng)
        self.assertEqual(len(refs),4)
        for ref in refs[1:]:
            for a,b in zip(ref,refs[0]):
                np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-7)
        self.assertEqual(block.metrics['coefficient_reference_fallback'],0.)
