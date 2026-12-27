import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import bucex as bx

from research.data import ROOT, DEFAULT_SOURCE, load_summaries
from research.configuration import CONFIG, load_config, build_model, read_config
from research.slope_diagnostics import slope_diagnostics


class ResearchTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/DEFAULT_SOURCE).is_file(), 'Private seasonal data unavailable')
    def test_complete_blocks(self):
        seasonal = load_summaries()
        self.assertEqual(len(seasonal), 539)
        self.assertEqual(str(seasonal.index[0].date()), '1892-05-31')
        self.assertEqual(str(seasonal.index[-1].date()), '2026-11-30')
        self.assertEqual(seasonal.loc['2019-08-31', 'TXx'], 39.7)
        for origin in load_config()['validation']['origins']:
            self.assertGreaterEqual((seasonal.index > pd.Timestamp(origin)).sum(), 120)

    def test_reference(self):
        c = load_config()
        m = build_model(c)
        self.assertEqual(m.pooling.slope.sd, .0025)
        self.assertEqual(m.channels[0].model.priors.initial_slope.sd, .01)
        self.assertEqual(m.channels[0].model.priors.initial_seasonal.sd, 10)
        self.assertEqual(c['slope_update'], 'joint_laplace')
        self.assertEqual(c['model']['steps_per_year'], 4)
        self.assertEqual(c['profiles']['paper']['chains'], 4)
        self.assertIsNone(c['profiles']['paper']['max_blocks'])

    def test_seasonal_analysis_models_fit(self):
        for name in ['main', 'private', 'constant_dispersion']:
            c = load_config()
            if name == 'private':
                c['pooling'] = 'private'
            if name == 'constant_dispersion':
                c['model']['seasonal_scale'] = False
            data = pd.DataFrame(np.random.default_rng(42).normal(size=(24, 6)),
                columns=c['data']['series'], index=pd.date_range('1892-05-31', periods=24,
                freq=pd.offsets.QuarterEnd(startingMonth=11)))
            f = bx.fit(data, model=build_model(c), mcmc=bx.MCMC(draws=2, warmup=1, chains=1, progress=False, slope_update=c["slope_update"]))
            from research.run import check_update
            check_update(f, c)
            self.assertEqual(len(f.channels), 6)
            for channel, result in f.channels.items():
                self.assertEqual('joint_slope_reference_fallback' in result.metrics,
                                 channel not in ('TXm', 'TNm'))
            self.assertTrue(all(np.isfinite(v.states).all() for v in f.channels.values()))
            self.assertTrue(all((v.metrics['joint_slope_evaluations'] >= 1).all() for v in f.channels.values()))
            self.assertEqual(bool(f.shared_scales), c['pooling'] == 'shared')
            self.assertEqual('sigma[0]' in f['TXx'].parameters, c['model']['seasonal_scale'])
            slopes = slope_diagnostics(f)
            self.assertEqual(len(slopes[slopes.quantity == 'initial_slope']), 6)
            self.assertAlmostEqual(slopes.iloc[0]['mean'], 40*f['TXm'].parameters['initial_slope'].mean())
            f['TNn'].metrics.pop('joint_slope_reference_fallback')
            with self.assertRaisesRegex(RuntimeError, 'TNn has missing'):
                check_update(f, c)

    def test_convergence_review(self):
        from research.audit import convergence_flags
        t = pd.DataFrame([
            ('ok', 0., 1., 1.009, 400., 400.),
            ('mix', 0., 1., 1.01, 450., 450.),
            ('bulk', 0., 1., 1., 399., 401.),
            ('tail', 0., 1., 1., 401., 399.),
            ('invalid', 0., 1., np.nan, 500., 410.),
            ('TXx.variance.seasonal', 0., 0., np.nan, np.nan, np.nan),
        ], columns=['parameter','mean','sd','rhat','ess_bulk','ess_tail'])
        cfg = load_config()
        self.assertEqual(len(convergence_flags(t, cfg)[0]), 5)
        cfg['model']['seasonal'] = 'static'
        flagged, checked = convergence_flags(t, cfg)
        self.assertEqual(len(checked), 5)
        self.assertEqual(list(flagged.parameter), ['mix','bulk','tail','invalid'])

    def test_no_inactive_pooling(self):
        default = bx.structural_model(bx.Gaussian(),period=12)
        self.assertEqual(default.period,12)
        self.assertEqual(set(default.active),{'slope','seasonal'})
        self.assertEqual(default.components[0],bx.LocalLinearTrend.smooth())
        with self.assertRaises(ValueError):
            bx.structural_model({'Y':bx.Gaussian()},pooling=bx.Pooling(level=bx.HalfNormal(.1)))
        with self.assertRaises(ValueError):
            bx.structural_model(bx.Gaussian(bx.SeasonalScale(12,.3)),period=4)

    def test_calendar_and_colours(self):
        from research.figures import colour,CHANNELS,BLUE,RED
        for c in CHANNELS:
            self.assertEqual(colour(c),RED if c.startswith('TX') else BLUE)
        with self.assertRaises(ValueError):
            cfg=load_config()
            cfg['model']['period']=12
            build_model(cfg)

    def test_smoothed_pit_and_native_plot(self):
        from bucex.diagnostics import pit
        from scipy.stats import norm
        import matplotlib.pyplot as plt
        model=bx.structural_model({'TXm':bx.Gaussian(),'TNn':bx.GEV('lower')},period=4)
        df=pd.DataFrame(np.random.default_rng(42).normal(size=(20,2)),columns=['TXm','TNn'])
        fit=bx.fit(df,model=model,mcmc=bx.MCMC(chains=1,draws=4,warmup=2,progress=False))
        for c in df:
            u=pit(fit[c]).mean((0,1))
            np.testing.assert_allclose(bx.smoothed_pit(fit[c]),u)
            ax=bx.plot(fit,'normal_qq',channel=c)
            np.testing.assert_allclose(ax.lines[0].get_ydata(),np.sort(norm.ppf(np.clip(u,1e-10,1-1e-10))))
            self.assertEqual(ax.lines[0].get_color(),'#bf302a' if c=='TXm' else '#2065a2')
            plt.close(ax.figure)

    def test_horizon_calibration(self):
        q=bx.prior_change_sd(30,period=4,slope=.0025,seasonal=.1,initial_slope=.01)
        self.assertAlmostEqual(q['seasonal'],.1*np.sqrt(60))
        self.assertAlmostEqual(q['new_trend'],.0025*np.sqrt(sum(i*i for i in range(120))))
        self.assertEqual(q['level'],0)
        with self.assertRaises(ValueError):
            bx.prior_change_sd(.25,period=4,slope=.1,seasonal=0,initial_slope=.01)
