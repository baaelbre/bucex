"""Study design shared by local execution and Slurm. Standard library only."""
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from itertools import product
import json
import math
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / 'research' / 'config' / 'trends.json'
MODELS = ('smooth',)
GROUPS = ('main', 'sensitivity', 'forecasts', 'llt')


@dataclass(frozen=True)
class Job:
    path: str
    model: str
    role: str
    origin: Optional[str]
    level: float
    slope: float
    seasonal: float

    @property
    def group(self):
        if self.model == 'local':
            return 'llt'
        if self.origin:
            return 'forecasts'
        return 'main' if self.role == 'reference' else 'sensitivity'

    def config(self, base):
        cfg = deepcopy(base)
        cfg['name'] = self.path.replace('/', '_')
        cfg['description'] = f'Seasonal trend comparison, {self.model}, {self.role}'
        cfg['model'].update(level='dynamic' if self.level else 'static', slope='dynamic')
        if self.level:
            cfg['priors']['level_sd'] = self.level
        cfg['priors'].update(slope_sd=self.slope, seasonal_sd=self.seasonal)
        return cfg


def settings(path=SETTINGS):
    path = Path(path)
    spec = json.loads(path.read_text())
    base = json.loads((path.parent / spec['base']).read_text())
    if (base['pooling'] != 'shared' or base['model']['seasonal'] != 'dynamic'
            or not base['model']['seasonal_scale'] or base['model']['period'] != 4
            or base['model']['level'] != 'static' or base['model']['slope'] != 'dynamic'
            or base['data'].get('start') or base['data'].get('end')
            or any(p.get('max_blocks') for p in base['profiles'].values())):
        raise ValueError('Use the full seasonal record and a pooled integrated random walk.')
    return spec, base


def grid(scale, factors):
    if (1 not in factors or len(set(factors)) != len(factors)
            or not all(math.isfinite(x) and x > 0 for x in (scale, *factors))):
        raise ValueError('Use positive distinct prior multipliers including 1.')
    return [scale * f for f in factors]


def jobs(spec, base):
    p = base['priors']
    b, g = p['slope_sd'], p['seasonal_sd']
    plan = [Job('full/smooth', 'smooth', 'reference', None, 0., b, g)]
    for u, v in product(grid(b, spec['smooth_multipliers']), grid(g, spec['seasonal_multipliers'])):
        if (u, v) != (b, g):
            name = f'smooth_b{u:g}' + (f'_g{v:g}' if v != g else '')
            plan.append(Job('calibration/'+name, 'smooth', 'calibration', None, 0., u, v))
    val = base['validation']
    for origin in val['origins'] + val['recent_origins'] + [spec['record_origin']]:
        if date.fromisoformat(origin).isoformat() != origin:
            raise ValueError('Use ISO calendar dates for the forecast origins.')
        role = 'record' if origin == spec['record_origin'] else 'hindcast'
        plan.append(Job(f'{role}/{origin}/smooth', 'smooth', role, origin, 0., b, g))
    if len(set(j.path for j in plan)) != len(plan):
        raise ValueError('Duplicate job names or forecast origins.')
    return plan



def llt_jobs(base):
    """Optional experiments kept out of the paper registry."""
    spec=json.loads((SETTINGS.parent/'llt.json').read_text())
    a, match=spec['local_level_sd'],spec['local_slope_sd']
    g=base['priors']['seasonal_sd']
    plan=[]
    plan.append(Job('exploratory/full/local', 'local', 'reference', None, a, match, g))
    for u, v in product(grid(a, spec['local_level_multipliers']), grid(match, spec['local_slope_multipliers'])):
        if (u, v) != (a, match):
            plan.append(Job(f'exploratory/calibration/local_a{u:g}_b{v:g}', 'local', 'calibration', None, u, v, g))
    return plan
