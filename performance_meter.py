"""Performance meter: evaluate past signals against subsequent price action and produce metrics.

Approach:
- Reads `signals_log.csv` for signals without an 'outcome' field.
- For each pending signal, fetches M5 bars around the signal timestamp from MT5,
  computes ATR using `add_scalp_features` and checks the next M5 bar movement.
- Classifies outcome as 'win', 'loss', or 'neutral' using a threshold (0.1 * ATR by default).
- Appends evaluation rows to `performance_log.csv` and returns a performance summary.

Assumptions:
- Signals timestamps are in the system local timezone string produced by the main script.
- Uses M5 next-bar direction as the outcome measure (simple, fast). This can be enhanced.
"""
import os
import pandas as pd
from datetime import datetime, timedelta
import MetaTrader5 as mt5
import logging
from typing import Dict

from features import add_scalp_features

LOG = logging.getLogger("performance")

SIGNALS_FILE = "signals_log.csv"
PERF_FILE = "performance_log.csv"
SYMBOL = "XAUUSDm"
M5_TF = mt5.TIMEFRAME_M5


def _parse_timestamp(ts_str: str) -> datetime:
    # Try multiple common formats; fallback to datetime.fromisoformat
    try:
            # Accept either 'YYYY-MM-DD HH:MM:SS' or ISO formats with Z
            try:
                return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
    except Exception:
            try:
                # Handle ISO with Z
                if ts_str.endswith('Z'):
                    return datetime.fromisoformat(ts_str.replace('Z', '+00:00')).replace(tzinfo=None)
                return datetime.fromisoformat(ts_str)
            except Exception:
                try:
                    return datetime.strptime(ts_str.split('.')[0], "%Y-%m-%d %H:%M:%S")
                except Exception:
                    raise


def evaluate_pending_signals(lookahead_bars: int = 1, atr_multiplier: float = 0.10) -> Dict[str, float]:
    """Evaluate signals in `signals_log.csv` that don't yet have an outcome recorded.

    Returns a summary dict with counts and rates. Also appends to `performance_log.csv`.
    """
    if not os.path.exists(SIGNALS_FILE):
        LOG.info("No signals file found; nothing to evaluate.")
        return {}

    df = pd.read_csv(SIGNALS_FILE)
    if df.empty:
        return {}

    # Determine which rows are pending: prefer matching by signal UUID `id` if available
    evaluated_ids = set()
    evaluated_keys = set()
    if os.path.exists(PERF_FILE):
        perf = pd.read_csv(PERF_FILE)
        for _, r in perf.iterrows():
            # PERF_FILE may contain 'signal_id' if previously written
            sid = r.get('signal_id') if 'signal_id' in r.index else None
            if sid and not pd.isna(sid):
                evaluated_ids.add(sid)
            else:
                evaluated_keys.add((r.get('timestamp'), r.get('entry')))

    pending = []
    for _, row in df.iterrows():
        sid = row.get('id')
        if sid and sid in evaluated_ids:
            continue
        # fallback to timestamp/entry matching
        ts = row.get('timestamp_utc') if 'timestamp_utc' in row.index else row.get('timestamp')
        key = (ts, row.get('entry'))
        if key in evaluated_keys:
            continue
        pending.append(row)

    if not pending:
        LOG.info("No pending signals to evaluate.")
        return {}

    # Initialize MT5
    try:
        if not mt5.initialize():
            LOG.error("MT5 init failed for performance evaluation")
            return {}
    except Exception as e:
        LOG.error(f"MT5 initialization exception: {e}")
        return {}

    results = []
    for r in pending:
        ts = _parse_timestamp(r['timestamp'])
        # Fetch a larger window of M5 bars for robust timestamp matching
        try:
            bars = mt5.copy_rates_from_pos(SYMBOL, M5_TF, 0, 200)
        except Exception as e:
            LOG.error(f"MT5 fetch error during perf eval: {e}")
            continue

        if bars is None or len(bars) == 0:
            LOG.warning("No M5 bars available for performance eval; skipping signal")
            continue

        df_b = pd.DataFrame(bars)
        df_b['timestamp'] = pd.to_datetime(df_b['time'], unit='s')
        df_b = df_b[['timestamp','open','high','low','close','tick_volume']].rename(columns={'tick_volume':'volume'})

        # Prefer the last M5 bar with timestamp <= ts; else use the first >= ts
        idxs_le = df_b.index[df_b['timestamp'] <= ts]
        if len(idxs_le) > 0:
            idx0 = idxs_le[-1]
        else:
            idxs_ge = df_b.index[df_b['timestamp'] >= ts]
            if len(idxs_ge) == 0:
                LOG.warning("Signal timestamp beyond available M5 data; skipping")
                continue
            idx0 = idxs_ge[0]
        # Need the next bar after idx0 as our lookahead
        idx_target = idx0 + lookahead_bars
        if idx_target >= len(df_b):
            LOG.warning("Not enough future bars for evaluation; skipping")
            continue

        entry_price = float(r.get('entry'))
        target_close = float(df_b.iloc[idx_target]['close'])

        # Compute ATR at the time using local features
        try:
            feat_df = add_scalp_features(df_b.iloc[max(0, idx0-100):idx_target+1].reset_index(drop=True))
            if feat_df.empty:
                LOG.warning("Feature calc empty for perf eval; skipping")
                continue
            atr = float(feat_df['atr'].iloc[-1])
        except Exception as e:
            LOG.error(f"Error computing ATR for perf eval: {e}")
            continue

        threshold = atr * atr_multiplier
        delta = target_close - entry_price
        side = r.get('side')
        outcome = 'neutral'
        if side == 'buy' and delta > threshold:
            outcome = 'win'
        elif side == 'buy' and delta < -threshold:
            outcome = 'loss'
        elif side == 'sell' and delta < -threshold:
            outcome = 'win'
        elif side == 'sell' and delta > threshold:
            outcome = 'loss'

        results.append({
            'timestamp': r.get('timestamp_utc') if 'timestamp_utc' in r.index else r.get('timestamp'),
            'signal_id': r.get('id'),
            'side': side,
            'entry': entry_price,
            'qty': float(r.get('qty')) if r.get('qty') is not None else None,
            'score': r.get('score'),
            'outcome': outcome,
            'delta': delta,
            'atr': atr
        })

    # Shutdown MT5
    try:
        mt5.shutdown()
    except Exception:
        pass

    if results:
        df_res = pd.DataFrame(results)
        header = not os.path.exists(PERF_FILE)
        df_res.to_csv(PERF_FILE, mode='a', header=header, index=False)

    # Compute summary metrics
    total = len(results)
    wins = sum(1 for r in results if r['outcome'] == 'win')
    losses = sum(1 for r in results if r['outcome'] == 'loss')
    neutrals = sum(1 for r in results if r['outcome'] == 'neutral')
    avg_conf = 0.0
    try:
        avg_conf = sum(abs(float(r.get('score') or 0)) for r in results) / total
    except Exception:
        pass

    summary = {
        'total_evaluated': total,
        'wins': wins,
        'losses': losses,
        'neutrals': neutrals,
        'win_rate': wins / total if total else 0.0,
        'avg_confidence': avg_conf
    }

    LOG.info(f"Performance evaluation summary: {summary}")
    return summary


def get_overall_metrics():
    """Return aggregated metrics from `performance_log.csv` if present."""
    if not os.path.exists(PERF_FILE):
        return {}
    df = pd.read_csv(PERF_FILE)
    if df.empty:
        return {}
    total = len(df)
    wins = len(df[df['outcome'] == 'win'])
    losses = len(df[df['outcome'] == 'loss'])
    neutrals = len(df[df['outcome'] == 'neutral'])
    return {
        'total': total,
        'wins': wins,
        'losses': losses,
        'neutrals': neutrals,
        'win_rate': wins / total if total else 0.0
    }
