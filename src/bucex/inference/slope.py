"""Joint update for the initial conditions of a local linear trend.

Each selected normalised innovation sum is a coordinate of an orthogonal
transformation. All contrasts not touched here are still sampled by the
ordinary full-path sweep. No initial, amplitude or innovation prior is changed.
"""
from functools import lru_cache

import numpy as np

from ..components import LocalLinearTrend
from ..priors import Fixed, Normal
from ._coefficients import gaussian_reference, reference_slice


@lru_cache(maxsize=8)
def basis(steps):
    """Orthonormal interval indicators and their two cumulative responses."""
    ends = [0] + [e for e in (20, 40, 80, 160, 320) if e < steps] + [steps]
    B = np.zeros((steps, len(ends)-1))
    for j, (lo, hi) in enumerate(zip(ends, ends[1:])):
        B[lo:hi, j] = 1 / np.sqrt(hi-lo)
    level = B.cumsum(axis=0)
    # A slope innovation in block t affects location from t+1 onward.
    integrated = np.zeros_like(B)
    integrated[1:] = level[:-1].cumsum(axis=0)
    for x in (B, level, integrated):
        x.flags.writeable = False
    return B, level, integrated


def joint_trend(model):
    """Return the eligible built-in trend, or None for other model structures."""
    trends = [c for c in model.components if type(c) is LocalLinearTrend]
    if len(trends) != 1:
        return None
    trend = trends[0]
    if (trend.level_mode, trend.trend_mode) != ('dynamic', 'dynamic'):
        return None
    initial = (trend.initial_level_prior or model.priors.initial_level,
               trend.initial_slope_prior or model.priors.initial_slope)
    if not all(isinstance(p, Normal) for p in initial):
        return None
    scales = (trend.level_prior or model.priors.level, trend.slope_prior or model.priors.slope)
    if any(isinstance(p, Fixed) and p.value == 0 for p in scales):
        return None
    return trend


class SlopeBlock:
    """Cache time-invariant design terms once per chain and channel."""

    def __init__(self, state):
        trend = joint_trend(state.model)
        if trend is None:
            raise ValueError('This model has no eligible dynamic local linear trend.')
        prefix = '' if trend.name == 'trend' else trend.name + '.'
        b = state.compiled
        groups = {g.name: g for g in b.groups}
        if not all(prefix + key in groups for key in ('level', 'slope')):
            raise ValueError("slope_update='joint' needs both active trend innovations.")
        self.level = groups[prefix + 'level']
        self.rate = groups[prefix + 'slope']
        self.indices = [b.coefficient_names.index(prefix + key)
                        for key in ('initial_level', 'initial_slope')]
        self.initial = b.initial_design[:, self.indices]
        self.B, self.S, self.D = basis(len(state.y))
        self.k = self.B.shape[1]
        self.mu = np.zeros(2 + 2*self.k)
        self.sd = np.ones_like(self.mu)
        self.mu[:2] = [b.priors[i].mean for i in self.indices]
        self.sd[:2] = [b.priors[i].sd for i in self.indices]
        self.prior_root = np.diag(self.sd)

    def coordinates(self, state):
        a, b = self.level.state_slice.start, self.rate.state_slice.start
        return np.r_[state.theta[self.indices],
                     self.B.T @ np.diff(state.z[:, a]),
                     self.B.T @ np.diff(state.z[:, b+1])]

    def update(self, state, rng):
        """Draw jointly given signed amplitudes and the complementary paths."""
        old = self.coordinates(state)
        X = np.column_stack((self.initial, state.theta[self.level.coefficient]*self.S,
                             state.theta[self.rate.coefficient]*self.D))
        offset = state.location() - X @ old
        y = state.y - offset
        op = state.observation_params()
        v = op['sigma']**2
        m, root, _ = gaussian_reference(X, y, v, self.mu, self.prior_root)
        if getattr(state.obs, 'gaussian_location', False):
            w = m + root @ rng.normal(size=len(m))
            evaluations = 1
        else:
            # The reference conditional is proportional to the block prior
            # times a Gaussian likelihood. Divide out that likelihood exactly.
            def log_ratio(w):
                eta = X @ (self.mu + self.sd*w)
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    ll = state.obs.logpdf(state.y, offset + eta, op).sum()
                    ratio = ll + .5*np.sum((y-eta)**2 / v)
                return float(ratio) if np.isfinite(ratio) else -np.inf

            w, evaluations = reference_slice((old-self.mu)/self.sd, m, root, log_ratio, rng)

        new = self.mu + self.sd*w
        delta = new-old
        a, b = self.level.state_slice.start, self.rate.state_slice.start
        state.theta[self.indices] = new[:2]
        state.z[1:, a] += self.S @ delta[2:2+self.k]
        state.z[1:, b] += self.D @ delta[2+self.k:]
        state.z[1:, b+1] += self.S @ delta[2+self.k:]
        return evaluations
