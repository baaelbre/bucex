from dataclasses import dataclass
from functools import cached_property
import numpy as np
from ..models import compile_model

@dataclass
class ChannelResult:
    name: str
    model: object
    y: np.ndarray
    index: object
    states: np.ndarray  # (chain, draw, time including time zero, state)
    parameters: dict
    metrics: dict
    steps_per_year: float

    exog: object = None

    @cached_property
    def compiled(self):
        return compile_model(self.model, len(self.y), self.exog)

    @property
    def component_names(self):
        return tuple(self.compiled.outputs)

    def path(self, component='location'):
        """Draws for any named component or state, on the original scale."""
        row = self.compiled.design if component == 'location' else self.compiled.outputs.get(component)
        if row is None:
            if component in {'level', 'slope', 'seasonal'}:
                return np.zeros(self.states.shape[:2]+(len(self.y),))
            raise ValueError(f'Unknown path {component!r}. Available: {self.component_names}')
        return np.einsum('cdti,ti->cdt', self.states[:, :, 1:], row)

    def sigma(self):
        if self.model.observation.scale:
            values = np.stack([self.parameters[f'sigma[{i}]'] for i in range(self.model.period)], axis=-1)
            return values[:, :, np.arange(len(self.y)) % self.model.period]
        return np.broadcast_to(self.parameters['sigma'][:, :, None], self.path().shape)

    def risk(self, threshold, *, tail='upper'):
        if tail not in {'upper', 'lower'}:
            raise ValueError('tail must be upper or lower.')
        params = {'sigma': self.sigma(), 'xi': self.parameters.get('xi', np.zeros(self.states.shape[:2]))[:, :, None]}
        fn = self.model.observation.sf if tail == 'upper' else self.model.observation.cdf
        return fn(threshold, self.path(), params)

    def return_level(self, years, *, tail='upper'):
        """Season-specific stationary-equivalent quantile, one opportunity/year.

        Select a phase from the returned path; this is not an annual maximum
        quantile over all seasons. years must exceed one.
        """
        if not np.isfinite(years) or years <= 1 or tail not in {'upper', 'lower'}:
            raise ValueError('years must exceed one and tail must be upper or lower.')
        p = 1-1/years if tail == 'upper' else 1/years
        params = {'sigma': self.sigma(), 'xi': self.parameters.get('xi', np.zeros(self.states.shape[:2]))[:, :, None]}
        return self.model.observation.ppf(p, self.path(), params)

    def plot(self, type='level', **kwargs):
        from ..plots import plot
        return plot(self, type=type, **kwargs)


