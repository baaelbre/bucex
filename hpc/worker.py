"""Compute-side code. Run this from hpc/job.sh, never on a login node."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import scipy
import threadpoolctl
import bucex as bx

from research.trends.plan import settings,jobs,ROOT as BASE
from research.workflow import run

RELEASE = "1.1.0"
EXPECTED = "3142e9de9c1271f244e995463523e82410f578cc6f098354bb2fd08a9eae3d39"


def environment():
    # Keep one release and numerical stack across the full run and any repairs.
    if bx.__version__ != RELEASE or Path(bx.__file__).resolve().parent != BASE/'src'/'bucex':
        raise ValueError(f'Unexpected package at {bx.__file__}')
    versions = {m.__name__:m.__version__ for m in (np, pd, scipy, matplotlib, threadpoolctl, bx)}
    versions['python'] = platform.python_version()
    print('Software', versions, flush=True)
    return versions



def main(stage):
    versions = environment()
    spec, base = settings()
    plan = jobs(spec,base)
    dest = BASE/'results_110'
    marker = dest/'software.json'
    if hashlib.sha256((BASE/base['data']['source']).read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Check the supplied seasonal record.')
    if stage == 'figures':
        from research.figures import arguments, build
        build(arguments(['--input',str(dest/'paper'),'--out',str(dest/'paper'/'plots')]))
        return
    if marker.is_file() and json.loads(marker.read_text())!=versions:
        raise RuntimeError('Software stack differs from preflight. Use the same stack when resuming.')
    opts=['--profile','paper']
    if stage=='check':
        from research.configuration import build_model
        from research.data import load_summaries
        from research.trends.runner import preflight
        if hasattr(os,'sched_getaffinity') and len(os.sched_getaffinity(0))<4:
            raise RuntimeError('Fewer than four CPUs in this allocation.')
        data=load_summaries(base['data']['source'])
        p=base['profiles']['paper']
        if (p['chains'],p['workers'],p['warmup'],p['draws'],base['slope_update'])!=(4,4,2000,4000,'joint_laplace'):
            raise ValueError('Unexpected sampling settings.')
        for j in plan:
            build_model(j.config(base))
            if j.origin and j.origin not in data.index:
                raise ValueError('Invalid origin '+j.origin)
        preflight(dest/'preflight'/os.environ['SLURM_JOB_ID'],spec,base,plan)
        marker.write_text(json.dumps(versions,indent=2)+'\n')
        return
    if not marker.is_file():
        raise FileNotFoundError('Preflight did not finish.')
    if stage=='array':
        run('fit', opts+['--workers','4','--task',os.environ['SLURM_ARRAY_TASK_ID']])
    elif stage=='report':
        run('report',['--profile','paper'])
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main(*sys.argv[1:])

