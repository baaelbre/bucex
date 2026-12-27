"""Small restart records, independent of the numerical stack."""
from hashlib import sha256
import json
from pathlib import Path
from .plan import ROOT

COMMON = ('fit.bucex','observations.csv','run.json','posterior_summary.csv','sampler.json',
          'slope_diagnostics.csv','posterior_checks.csv','residual_association.csv')
TABLES = {
    'reference': ('history','changes','historical_risks','projection'),
    'calibration': ('history','changes','historical_risks','projection'),
    'hindcast': ('held_out','threshold_counts'),
    'record': ('summer_2019',)
}


def signature(job, base, spec, profile):
    """Report-only changes do not invalidate posterior draws."""
    h = sha256(json.dumps([job.__dict__, base, spec, profile], sort_keys=True).encode())
    for path in [ROOT/base['data']['source'], ROOT/'src/bucex/_version.py',
                 Path(__file__).with_name('metrics.py')]:
        h.update(path.read_bytes())
    return h.hexdigest()


def tables_for(job):
    return TABLES[job.role] + (('allocation',) if job.model=='local' else ())


def required(job):
    return COMMON + tuple(k+'.csv' for k in tables_for(job))


def complete(folder, job, token, *, verify=False):
    try:
        record = json.loads((folder/'.complete.json').read_text())
        if record['token'] != token or record['path'] != job.path:
            return False
        for name in required(job):
            file = folder/name
            if file.stat().st_size != record['bytes'][name] or record['bytes'][name] <= 0:
                return False
            if verify and name != 'fit.bucex' and sha256(file.read_bytes()).hexdigest() != record['digests'][name]:
                return False
        return True
    except (OSError,ValueError,TypeError,KeyError):
        return False


def mark(folder, job, token):
    sizes = {k:(folder/k).stat().st_size for k in required(job)}
    if not all(sizes.values()):
        raise RuntimeError(f'Empty export under {folder}.')
    digests = {k:sha256((folder/k).read_bytes()).hexdigest() for k in sizes if k != 'fit.bucex'}
    tmp = folder/'.complete.tmp'
    tmp.write_text(json.dumps(dict(path=job.path,token=token,bytes=sizes,digests=digests),indent=2)+'\n')
    tmp.replace(folder/'.complete.json')

