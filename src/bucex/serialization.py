"""Versioned JSON + NPZ archives. No pickle, arbitrary imports or code execution."""
from dataclasses import fields, is_dataclass
import hashlib
import shutil
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
import pandas as pd
from ._version import __version__
from . import priors, components, distributions, models, parameters

REGISTRY = {c.__name__: c for c in (priors.Normal, priors.HalfNormal, priors.InverseGamma,
    priors.Fixed, priors.Priors, priors.Pooling, components.LocalLevel, components.LocalLinearTrend,
    components.DummySeasonal, components.Regression, components.Cycle, parameters.Constant, parameters.Latent, distributions.Gaussian, distributions.GEV, distributions.SeasonalScale,
    models.Model, models.Channel, models.MultiSeriesModel)}


def register_type(cls, *, name=None):
    """Opt in a trusted dataclass for configuration/fit round trips.

    Extensions must register on both writing and reading processes. Loading
    never imports modules named in an archive or executes archive code.
    """
    if not is_dataclass(cls):
        raise TypeError('Only dataclass configurations can be registered.')
    name = cls.__name__ if name is None else name
    if not isinstance(name, str) or not name or (name in REGISTRY and REGISTRY[name] is not cls):
        raise ValueError('A distinct nonempty serialization name is required.')
    REGISTRY[name] = cls
    return cls


def encode(value):
    if is_dataclass(value):
        names = [name for name, cls in REGISTRY.items() if cls is type(value)]
        if not names:
            raise TypeError(f'Register configuration type {type(value).__name__} with register_type first.')
        return {'type': names[0], **{f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    return value


def decode(value):
    if isinstance(value, list):
        return tuple(decode(v) for v in value)
    if isinstance(value, dict):
        if 'type' not in value:
            return {k: decode(v) for k, v in value.items()}
        if value['type'] not in REGISTRY:
            raise ValueError('Unknown configuration type; explicitly register trusted extensions before loading.')
        cls = REGISTRY[value['type']]
        valid = {f.name for f in fields(cls)}
        if set(value)-{'type'}-valid:
            raise ValueError(f'Unknown fields for {cls.__name__}: {set(value)-valid-{"type"}}')
        return cls(**{k: decode(v) for k, v in value.items() if k != 'type'})
    return value


def save(fit, path):
    from .fitting import calendar_ns
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, channel_info = {}, []
    for i, (name, c) in enumerate(fit.channels.items()):
        prefix = f'channel{i}'
        arrays[prefix+'.y'], arrays[prefix+'.states'] = c.y, c.states
        if c.exog is not None:
            arrays[prefix+'.exog'] = c.exog.to_numpy(dtype=float)
        for group in ('parameters', 'metrics'):
            for j, (key, value) in enumerate(getattr(c, group).items()):
                arrays[f'{prefix}.{group}.{j}'] = value
        datetime = isinstance(c.index, pd.DatetimeIndex)
        unit = np.datetime_data(np.asarray(c.index).dtype)[0] if datetime else None
        arrays[prefix+'.index'] = calendar_ns(c.index).astype('int64') if datetime else np.asarray(c.index)
        channel_info.append(dict(name=name, prefix=prefix, datetime=datetime, datetime_unit=unit,
            steps_per_year=c.steps_per_year,
            parameters=list(c.parameters), metrics=list(c.metrics), exog_columns=list(c.exog.columns) if c.exog is not None else None))
    for i, value in enumerate(fit.shared_scales.values()):
        arrays[f'shared.{i}'] = value
    # Spool large fits to disk instead of holding a second full payload in RAM.
    with tempfile.SpooledTemporaryFile(max_size=32*1024**2, dir=path.parent) as payload:
        np.savez_compressed(payload, **arrays)
        metadata = dict(format='bucex-fit', schema=2, version=__version__, model=encode(fit.model),
                        channels=channel_info, shared=list(fit.shared_scales), metadata=fit.metadata,
                        sha256=_checksum(payload))
        fd, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
                archive.writestr('metadata.json', json.dumps(metadata, allow_nan=False, indent=2))
                with archive.open('arrays.npz', 'w', force_zip64=True) as dest:
                    shutil.copyfileobj(payload, dest, length=1024**2)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return path


def _checksum(file):
    digest = hashlib.sha256()
    file.seek(0)
    for chunk in iter(lambda: file.read(1024**2), b''):
        digest.update(chunk)
    file.seek(0)
    return digest.hexdigest()


def _restore_dates(ns, unit):
    if unit not in ('ns', 'us', 'ms', 's'):
        raise ValueError('Unsupported datetime resolution in archive.')
    restored = ns.astype('datetime64['+unit+']')
    if not np.array_equal(restored.astype('datetime64[ns]'), ns):
        raise ValueError('Calendar cannot be restored without losing precision.')
    return pd.DatetimeIndex(restored)


def _verify_target(fit, legacy):
    """Require the full fingerprint, including model, data, covariates and dates."""
    from .fitting import _fingerprint, target_fingerprint
    first = next(iter(fit.channels.values()))
    data = {k: c.y for k, c in fit.channels.items()}
    exog = {k: c.exog for k, c in fit.channels.items()}
    for c in fit.channels.values():
        if (c.steps_per_year != first.steps_per_year or
                not np.array_equal(np.asarray(c.index), np.asarray(first.index))):
            raise ValueError('Channels disagree about the saved calendar.')
    expected = fit.metadata['target_fingerprint']
    canonical = target_fingerprint(fit.model, data, first.index, first.steps_per_year, exog)
    if expected == canonical:
        return
    if legacy and isinstance(first.index, pd.DatetimeIndex):
        # 1.0.0 stored dates as ns but fingerprinted the original unit.
        # Only a lossless change of units is admissible on this path.
        ns = first.index.to_numpy(dtype='datetime64[ns]')
        for unit in ('us', 'ms', 's'):
            original = ns.astype('datetime64['+unit+']')
            if not np.array_equal(original.astype('datetime64[ns]'), ns):
                continue
            if _fingerprint(fit.model, data, original, first.steps_per_year, exog) == expected:
                index = pd.DatetimeIndex(original)
                for c in fit.channels.values():
                    c.index = index
                    if c.exog is not None:
                        c.exog.index = index
                fit.metadata['legacy_target_fingerprint'] = expected
                fit.metadata['legacy_datetime_unit'] = unit
                fit.metadata['target_fingerprint'] = canonical
                return
    raise ValueError('Stored model/data fingerprint mismatch.')


def load(path):
    with zipfile.ZipFile(path) as archive, tempfile.SpooledTemporaryFile(max_size=32*1024**2) as payload:
        meta = json.loads(archive.read('metadata.json'))
        if meta.get('format') != 'bucex-fit' or meta.get('schema') != 2:
            raise ValueError('Unsupported archive. Expected BUCEX schema 2.')
        with archive.open('arrays.npz') as source:
            shutil.copyfileobj(source, payload, length=1024**2)
        if _checksum(payload) != meta['sha256']:
            raise ValueError('Archive checksum mismatch.')
        return _load_arrays(meta, payload)


def _load_arrays(meta, payload):
    from .results import FitResult, ChannelResult
    model = decode(meta['model'])
    channels = {}
    if len(model.channels) != len(meta['channels']):
        raise ValueError('Archive channel count mismatch.')
    with np.load(payload, allow_pickle=False) as arrays:
        for channel, info in zip(model.channels, meta['channels']):
            if info['name'] != channel.name:
                raise ValueError('Archive channel order mismatch.')
            prefix = info['prefix']
            index = arrays[prefix+'.index']
            if info['datetime']:
                index = _restore_dates(index.astype('datetime64[ns]'), info.get('datetime_unit', 'ns'))
            channels[channel.name] = ChannelResult(channel.name, channel.model, arrays[prefix+'.y'], index,
                arrays[prefix+'.states'],
                {k: arrays[f'{prefix}.parameters.{i}'] for i, k in enumerate(info['parameters'])},
                {k: arrays[f'{prefix}.metrics.{i}'] for i, k in enumerate(info['metrics'])}, info['steps_per_year'],
                pd.DataFrame(arrays[prefix+'.exog'], columns=info['exog_columns'], index=index) if info.get('exog_columns') is not None else None)
        shared = {k: arrays[f'shared.{i}'] for i, k in enumerate(meta['shared'])}
    fit = FitResult(model, channels, shared, meta['metadata'])
    _verify_target(fit, legacy=all('datetime_unit' not in info for info in meta['channels']))
    return fit
