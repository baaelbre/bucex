"""Small synthetic example. Run with python examples/integrated_random_walk.py."""
import numpy as np
import pandas as pd
import bucex as bx


def main():
    rng = np.random.default_rng(2026)
    t = np.arange(60)
    dates = pd.date_range('2000-05-31', periods=len(t),
                          freq=pd.offsets.QuarterEnd(startingMonth=11))
    slope = .02 + .002*rng.normal(size=len(t)).cumsum()
    level = 12 + np.r_[0., np.cumsum(slope[:-1])]
    season = np.array([0., 6., 1., -7.])[t % 4]
    data = pd.DataFrame({'TXm': level+season+rng.normal(size=len(t)),
                         'TXx': level+season+9+rng.gumbel(size=len(t)),
                         'TNn': level+season-9-rng.gumbel(size=len(t))},index=dates)
    scale = bx.SeasonalScale(period=4)
    model = bx.structural_model(
        {'TXm': bx.Gaussian(scale), 'TXx': bx.GEV('upper',scale), 'TNn': bx.GEV('lower',scale)},
        period=4, trend=bx.integrated_random_walk(),
        pooling=bx.Pooling(slope=bx.HalfNormal(.0025),seasonal=bx.HalfNormal(.1)))
    fit = bx.fit(data,model=model,steps_per_year=4,
                 mcmc=bx.MCMC(chains=2,workers=1,warmup=4,draws=8,
                              seed=2026,slope_update='joint_laplace',progress=False))
    level_draws = fit['TXx'].path('level')
    slope_draws = fit['TXx'].path('slope')
    np.testing.assert_allclose(np.diff(level_draws,axis=-1),slope_draws[...,:-1],atol=1e-10)
    print('Smoothed PIT vector',bx.smoothed_pit(fit['TNn']).shape)
    pred = fit.predict(4,draws=100,seed=1337)
    print('Next four seasons',pred.index)
    print('This example uses short chains for demonstration only.')


if __name__ == '__main__':
    main()

