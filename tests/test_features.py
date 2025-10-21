import pandas as pd
import numpy as np
from features import add_scalp_features


def make_sample_bars(n=100):
    # Create a simple increasing price series with some noise
    t = pd.date_range(end=pd.Timestamp.now(), periods=n, freq='T')
    close = np.linspace(1800, 1810, n) + np.random.normal(0, 0.1, n)
    openp = close + np.random.normal(0, 0.05, n)
    high = np.maximum(openp, close) + np.abs(np.random.normal(0, 0.1, n))
    low = np.minimum(openp, close) - np.abs(np.random.normal(0, 0.1, n))
    volume = np.random.randint(1, 100, n)

    df = pd.DataFrame({
        'timestamp': t,
        'open': openp,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    return df


def test_add_scalp_features_basic():
    df = make_sample_bars(120)
    out = add_scalp_features(df)

    # Expected columns
    expected = set(['upper_wick_ratio','lower_wick_ratio','wick_to_body','body_to_range',
                    'atr_pct','ma_dist_to_atr','ma_cross_signal','vol_spike','volume_momentum','rsi',
                    'open','high','low','close','volume','atr'])
    assert expected.issubset(set(out.columns))

    # No NaNs
    assert not out.isnull().values.any()
