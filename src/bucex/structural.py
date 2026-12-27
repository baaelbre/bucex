"""Construct common structural specifications from ordinary BUCEX objects."""
from collections.abc import Mapping
from .components import DummySeasonal, LocalLinearTrend
from .models import Channel, Model, MultiSeriesModel
from .priors import Priors, Pooling


def integrated_random_walk(*, name="trend", initial_level_prior=None,
                           initial_slope_prior=None, slope_prior=None):
    """Return a discrete smooth trend compatible with the standard archive format.

    alpha[t] = alpha[t-1] + beta[t-1]
    beta[t]  = beta[t-1] + s_beta * epsilon[t]

    The initial level and slope are estimated unless assigned Fixed priors.
    No level innovation is created. The first slope shock affects alpha[2].
    """
    return LocalLinearTrend.smooth(name=name, initial_level_prior=initial_level_prior,
                                   initial_slope_prior=initial_slope_prior, slope_prior=slope_prior)


def structural_model(observations, *, period=None, trend=None, seasonal="dynamic",
                     priors=None, pooling=None, extra_components=()):
    """Build a Model for one law or a MultiSeriesModel for a mapping of laws.

    A discrete integrated random walk is the default trend. Pass a component,
    for example LocalLinearTrend(), to change it. With a period, add a dummy
    seasonal component. Seasonal observation scale is specified on each law.
    Pass Pooling explicitly for shared innovation scales across channels.
    """
    if priors is None:
        priors = Priors()
    if not isinstance(priors, Priors):
        raise TypeError("priors must be a Priors object.")
    if pooling is not None and not isinstance(pooling, Pooling):
        raise TypeError("pooling must be a Pooling object.")
    if trend is None:
        trend = integrated_random_walk()
    components = [trend]
    if seasonal not in {"dynamic", "static", "off"}:
        raise ValueError("seasonal must be dynamic, static or off.")
    if period is not None and seasonal != "off":
        components.append(DummySeasonal(period, seasonal))
    elif period is None and seasonal == "static":
        raise ValueError("A static seasonal component requires a period.")
    components.extend(extra_components)

    def single(law):
        if period is not None and getattr(law, "scale", None) is not None and law.scale.period != period:
            raise ValueError("Observation scale and structural periods must agree.")
        return Model(law, tuple(components), priors)

    if isinstance(observations, Mapping):
        return MultiSeriesModel([Channel(k, single(v)) for k, v in observations.items()], pooling)
    if pooling is not None:
        raise ValueError("Use a mapping of named observation laws with pooling.")
    return single(observations)


def prior_change_sd(years, *, period, slope, seasonal, initial_slope, level=0.0):
    """Prior SDs for a same-season change in latent location.

    The arguments slope, seasonal and level are the A scales in the independent
    half-normal hierarchy. For a private zero-mean normal amplitude use its SD.
    The initial slope SD is per block. The variance excludes observation noise.
    Assumes one complete seasonal cycle per year and integer horizons.
    """
    import math
    from numbers import Integral
    if (isinstance(period,bool) or not isinstance(period,Integral) or period<2 or
            isinstance(years,bool) or not isinstance(years,Integral) or years<1):
        raise ValueError("Supply a whole number of years and a period of at least two.")
    if not all(math.isfinite(x) and x >= 0 for x in (slope,seasonal,initial_slope,level)):
        raise ValueError("All scales must be nonnegative and finite.")
    h=int(period)*int(years)
    s_level = level*math.sqrt(h)
    s_slope = slope*math.sqrt(h*(h-1)*(2*h-1)/6)
    s_seasonal = seasonal*math.sqrt(2*years)
    s_initial = h*initial_slope
    departure = math.hypot(s_level,s_slope)
    return dict(years=years,level=s_level,integrated_slope=s_slope,seasonal=s_seasonal,
                initial_rate=s_initial,new_trend=departure,
                total_location=math.hypot(departure,s_seasonal,s_initial))

