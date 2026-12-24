import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import bucex as bx

from research.data import ROOT, DEFAULT_SOURCE, load_summaries
from research.configuration import CONFIG, load_config, build_model, read_config
from research.sensitivity import plan
from research.paper import commands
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
        self.assertEqual(m.pooling.slope.sd, .002)
        self.assertEqual(m.channels[0].model.priors.initial_slope.sd, .01)
        self.assertEqual(m.channels[0].model.priors.initial_seasonal.sd, 10)
        self.assertEqual(c['slope_update'], 'joint')
        self.assertEqual(c['model']['steps_per_year'], 4)
        self.assertEqual(c['profiles']['paper']['chains'], 4)
        self.assertIsNone(c['profiles']['paper']['max_blocks'])

    def test_seasonal_analysis_models_fit(self):
        for name in ['main', 'private', 'constant_dispersion']:
            c = load_config(CONFIG/(name+'.json'))
            data = pd.DataFrame(np.random.default_rng(42).normal(size=(24, 6)),
                columns=c['data']['series'], index=pd.date_range('1892-05-31', periods=24,
                freq=pd.offsets.QuarterEnd(startingMonth=11)))
            f = bx.fit(data, model=build_model(c), mcmc=bx.MCMC(draws=2, warmup=1, chains=1, progress=False))
            self.assertEqual(len(f.channels), 6)
            self.assertTrue(all(np.isfinite(v.states).all() for v in f.channels.values()))
            self.assertTrue(all((v.metrics['joint_slope_evaluations'] >= 1).all() for v in f.channels.values()))
            self.assertEqual(bool(f.shared_scales), c['pooling'] == 'shared')
            self.assertEqual('sigma[0]' in f['TXx'].parameters, c['model']['seasonal_scale'])
            slopes = slope_diagnostics(f)
            self.assertEqual(len(slopes[slopes.quantity == 'initial_slope']), 6)
            self.assertAlmostEqual(slopes.iloc[0]['mean'], 40*f['TXm'].parameters['initial_slope'].mean())

    def test_sensitivity_plan_and_config_failures(self):
        variants = plan()
        self.assertEqual(len(variants), 23)
        self.assertEqual(sum(c['name'].startswith('level_') for c in variants), 9)
        private = plan(CONFIG/'private_sensitivity.json')
        self.assertEqual(len(private), 9)
        for c in variants+private:
            build_model(c)
            self.assertEqual(c['slope_update'], 'joint')
            self.assertEqual(c['model']['period'], 4)
        jobs = commands('paper', Path('results'), 4, ['analyses','sensitivity','private_sensitivity','validation','pre2019','priors'])
        self.assertEqual(len(set(n for n, _ in jobs)), 39)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'bad.json'
            p.write_text(json.dumps({'extends':'bad.json'}))
            with self.assertRaises(ValueError):
                read_config(p)
            for key, value in [('priros', {}), ('slope_update', 'bad')]:
                p.write_text(json.dumps({'extends':str(CONFIG/'main.json'), key:value}))
                with self.assertRaises(ValueError):
                    load_config(p)


if __name__ == '__main__':
    unittest.main()
