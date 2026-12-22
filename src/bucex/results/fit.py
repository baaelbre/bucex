from .channel import ChannelResult
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from ..models import compile_model

@dataclass
class FitResult:
    model: object
    channels: dict[str, ChannelResult]
    shared_scales: dict
    metadata: dict

    def __getitem__(self, name):
        return self.channels[name]

    def channel(self, name=None):
        if name is None:
            if len(self.channels) != 1:
                raise ValueError('Select a channel by name for a multiseries result.')
            name = next(iter(self.channels))
        return self.channels[name]

    @property
    def chains(self):
        return next(iter(self.channels.values())).states.shape[0]

    @property
    def draws(self):
        return next(iter(self.channels.values())).states.shape[1]

    def summary(self, interval=.95, *, include_paths=False):
        from ..diagnostics import summary
        return summary(self, interval=interval, include_paths=include_paths)

    def predict(self, horizon, **kwargs):
        from ..prediction import predict
        return predict(self, horizon, **kwargs)

    def replicate(self, **kwargs):
        from ..prediction import replicate
        return replicate(self, **kwargs)

    def plot(self, type='level', **kwargs):
        from ..plots import plot
        return plot(self, type=type, **kwargs)

    def save(self, path):
        from ..serialization import save
        return save(self, path)

    @classmethod
    def load(cls, path):
        from ..serialization import load
        return load(path)
