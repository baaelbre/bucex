import numpy as np

def summarize(draws, interval=.95, axis=(0, 1)):
    if not 0 < interval < 1:
        raise ValueError('interval must lie strictly between zero and one.')
    q = (1-interval)/2
    return dict(mean=np.mean(draws, axis=axis), lower=np.quantile(draws, q, axis=axis),
                upper=np.quantile(draws, 1-q, axis=axis))


