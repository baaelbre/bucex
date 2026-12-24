"""Calendar checks for the same observations saved with different timestamp units."""
from pathlib import Path
import hashlib
import io
import json
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

import bucex as bx
from bucex.fitting import target_fingerprint


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'fit.bucex'
        self.dates = pd.date_range('1892-05-31', periods=12, freq=pd.offsets.QuarterEnd(startingMonth=11))
        self.model = bx.Model(bx.Gaussian(), [bx.LocalLinearTrend()])
        self.mcmc = bx.MCMC(chains=1, warmup=1, draws=3, progress=False)
        self.y = np.arange(12, dtype=float)/10.

    def test_calendar_units_roundtrip(self):
        fingerprints = set()
        for unit in ('ns', 'us', 'ms', 's'):
            dates = self.dates.to_numpy(dtype='datetime64['+unit+']')
            f = bx.fit(self.y, dates=dates, model=self.model, mcmc=self.mcmc)
            fingerprints.add(target_fingerprint(f.model, {'y':self.y}, dates, 4))
            f.save(self.path)
            g = bx.load(self.path)
            np.testing.assert_array_equal(g.channel().index.to_numpy(), dates)
            np.testing.assert_array_equal(g.channel().states, f.channel().states)
            if hasattr(self.dates, 'as_unit'):
                self.assertEqual(g.channel().index.dtype, f.channel().index.dtype)
        self.assertEqual(len(fingerprints), 1)

    def test_reject_modified_observations_and_calendar(self):
        f = bx.fit(self.y, dates=self.dates, model=self.model, mcmc=self.mcmc)
        f.save(self.path)
        with zipfile.ZipFile(self.path) as z:
            meta = json.loads(z.read('metadata.json'))
            payload = z.read('arrays.npz')
        def write(raw):
            with zipfile.ZipFile(self.path, 'w') as archive:
                archive.writestr('metadata.json', json.dumps(meta))
                archive.writestr('arrays.npz', raw)
        write(payload[:-1])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            bx.load(self.path)
        for key in ('channel0.index', 'channel0.y'):
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                values = dict(data)
            values[key][0] += 86400*10**9 if key.endswith('index') else .5
            out = io.BytesIO()
            np.savez_compressed(out, **values)
            meta['sha256'] = hashlib.sha256(out.getvalue()).hexdigest()
            write(out.getvalue())
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                bx.load(self.path)
