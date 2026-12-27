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
from ._reference import coefficient_reference
from .paths import pseudo_observations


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
    if trend.trend_mode != 'dynamic':
        return None
    initial = (trend.initial_level_prior or model.priors.initial_level,
               trend.initial_slope_prior or model.priors.initial_slope)
    if not all(isinstance(p, Normal) for p in initial):
        return None
    scale = trend.slope_prior or model.priors.slope
    if isinstance(scale, Fixed) and scale.value == 0:
        return None
    return trend


class SlopeBlock:
    """Cache time-invariant design terms once per chain and channel."""

    def __init__(self, state, controls=None):
        self.controls = controls
        self.metrics = {}
        trend = joint_trend(state.model)
        if trend is None:
            raise ValueError('This model has no eligible dynamic local linear trend.')
        prefix = '' if trend.name == 'trend' else trend.name + '.'
        b = state.compiled
        groups = {g.name: g for g in b.groups}
        # A smooth trend has no level innovation coordinates. The slope
        # block still updates both initial conditions and the integrated path.
        self.level = groups.get(prefix + 'level')
        self.rate = groups[prefix + 'slope']
        self.indices = [b.coefficient_names.index(prefix + key)
                        for key in ('initial_level', 'initial_slope')]
        self.initial = b.initial_design[:, self.indices]
        self.B, self.S, self.D = basis(len(state.y))
        self.k = self.B.shape[1]
        self.rate_start = 2 if self.level is None else 2 + self.k
        self.mu = np.zeros(self.rate_start + self.k)
        self.sd = np.ones_like(self.mu)
        self.mu[:2] = [b.priors[i].mean for i in self.indices]
        self.sd[:2] = [b.priors[i].sd for i in self.indices]
        self.prior_root = np.diag(self.sd)

    def coordinates(self, state):
        parts = [state.theta[self.indices]]
        if self.level is not None:
            parts.append(self.B.T @ np.diff(state.z[:, self.level.state_slice.start]))
        parts.append(self.B.T @ np.diff(state.z[:, self.rate.state_slice.start+1]))
        return np.concatenate(parts)

    def design(self, state):
        columns = [self.initial]
        if self.level is not None:
            columns.append(state.theta[self.level.coefficient] * self.S)
        columns.append(state.theta[self.rate.coefficient] * self.D)
        return np.column_stack(columns)

    def update(self, state, rng):
        """Draw jointly given signed amplitudes and the complementary paths."""
        old = self.coordinates(state)
        X = self.design(state)
        offset = state.location() - X @ old
        y = state.y - offset
        op = state.observation_params()
        v = op['sigma']**2
        if getattr(state.obs, 'gaussian_location', False):
            m, root, _ = gaussian_reference(X, y, v, self.mu, self.prior_root)
            w = m + root @ rng.normal(size=len(m))
            evaluations = 1
        elif self.controls is not None and state.obs.name == "gev":
            # A Laplace reference in prior-standardized coordinates.
            # Use only data and the complement held fixed during this update.
            # GEV log densities are equivariant under y -> y - offset.
            response, variance = pseudo_observations(y, y, state.obs, op, self.controls)
            first = gaussian_reference(X, response, variance, self.mu, self.prior_root)
            (m, root, precision), self.metrics = coefficient_reference(
                X, y, state.obs, op, self.mu, self.prior_root, first, self.controls)

            # log p(w) + log L_GEV(w) - log q_L(w), up to a constant.
            # The full target is evaluated at the original observations.
            def correction(w):
                eta = X @ (self.mu + self.sd*w)
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    ll = float(np.sum(state.obs.logpdf(state.y, offset + eta, op)))
                delta = w - m
                return ll - .5*(w@w) + .5*(delta@precision@delta) if np.isfinite(ll) else -np.inf

            w, evaluations = reference_slice((old-self.mu)/self.sd, m, root, correction, rng)
        else:
            m, root, _ = gaussian_reference(X, y, v, self.mu, self.prior_root)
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
        state.theta[self.indices] = new[:2]
        if self.level is not None:
            state.z[1:, self.level.state_slice.start] += self.S @ delta[2:self.rate_start]
        b = self.rate.state_slice.start
        state.z[1:, b] += self.D @ delta[self.rate_start:]
        state.z[1:, b+1] += self.S @ delta[self.rate_start:]
        return evaluations
