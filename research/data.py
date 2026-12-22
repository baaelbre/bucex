"""Read the precomputed Uccle summaries; no daily data or aggregation required."""
from pathlib import Path
import numpy as np
import pandas as pd

SERIES = ('TXm', 'TNm', 'TXx', 'TXn', 'TNx', 'TNn')
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = 'research/data/Uccle_summaries.csv'


def load_summaries(source=DEFAULT_SOURCE, *, frequency='seasonal'):
    """Return one complete, ordered series of precomputed block-end observations."""
    if frequency not in {'seasonal', 'monthly'}:
        raise ValueError('frequency must be seasonal or monthly.')
    path = Path(source)
    if not path.is_absolute():
        path = ROOT / path
    data = pd.read_csv(path, parse_dates=['date'])
    required = {'frequency', 'date', *SERIES}
    if set(data.columns) != required:
        raise ValueError(f'Expected summary columns: {sorted(required)}.')
    if not data['frequency'].isin({'seasonal', 'monthly'}).all():
        raise ValueError('Unknown temporal frequency in summary CSV.')
    block = data.loc[data['frequency'] == frequency, ['date', *SERIES]]
    if block.empty or block['date'].isna().any():
        raise ValueError(f'No valid {frequency} summaries in {path}.')
    block = block.set_index('date').sort_index()
    index = block.index
    if not index.is_unique or not index.is_month_end.all():
        raise ValueError('Block-end dates must be unique calendar month ends.')
    if frequency == 'seasonal' and not index.month.isin((2, 5, 8, 11)).all():
        raise ValueError('Seasonal block ends must be February, May, August or November.')
    offset = pd.offsets.MonthEnd() if frequency == 'monthly' else pd.offsets.QuarterEnd(startingMonth=11)
    expected = pd.date_range(index[0], index[-1], freq=offset)
    if not index.equals(expected):
        raise ValueError('Non-consecutive block-end dates in summary CSV.')
    try:
        block = block.apply(pd.to_numeric, errors='raise')
    except (ValueError, TypeError) as exc:
        raise ValueError('Temperature summaries must be numeric.') from exc
    if not np.isfinite(block.to_numpy()).all():
        raise ValueError('Non-finite temperature summaries; no automatic imputation.')
    if ((block.TXn > block.TXm) | (block.TXm > block.TXx) |
        (block.TNn > block.TNm) | (block.TNm > block.TNx)).any():
        raise ValueError('Summary means must lie between their corresponding extremes.')
    return block.loc[:, list(SERIES)]


def phase_labels(index, frequency='seasonal'):
    if frequency == 'monthly':
        return [d.strftime('%b') for d in index[:12]]
    mapping = {2: 'DJF', 5: 'MAM', 8: 'JJA', 11: 'SON'}
    return [mapping[d.month] for d in index[:4]]
