import os
import sys
import pathlib
import pandas as pd
import numpy as np
from datetime import datetime

# Ensure project root is importable when running from scripts/
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse functions and constants from main module
import scalp_realtime_xauusd as mainmod
from joblib import load
import tensorflow as tf
from features import add_scalp_features

# Aliases to match the original usage
LGBM_MODEL_PATH = mainmod.LGBM_MODEL_PATH
LSTM_MODEL_PATH = mainmod.LSTM_MODEL_PATH
SCALER_PATH = mainmod.SCALER_PATH
ENSEMBLE_ENTRY_SCORE_THRESHOLD = mainmod.ENSEMBLE_ENTRY_SCORE_THRESHOLD
compute_qty = mainmod.compute_qty
log_signal_to_csv = mainmod.log_signal_to_csv
hybrid_ensemble_decision = mainmod.hybrid_ensemble_decision

# Backtest config
DATA_CSV = 'data/XAUUSD_M5.csv'
WINDOW_BARS = 800  # number of bars used as "recent history" per step
MAX_STEPS = 1000   # how many steps to simulate
OUTPUT_SIGNALS = 'signals_log_backtest.csv'
OUTPUT_PERF = 'performance_log_backtest.csv'

# Load models
print('Loading models...')
if not (os.path.exists(LGBM_MODEL_PATH) and os.path.exists(LSTM_MODEL_PATH) and os.path.exists(SCALER_PATH)):
    print('Models or scaler not found. Ensure models exist in models/ folder.')
    raise SystemExit(1)

lgbm_saved = load(LGBM_MODEL_PATH)
lgbm_model = lgbm_saved['model']
lgbm_features = lgbm_saved['features']

lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
scaler = load(SCALER_PATH)

# Read CSV
print('Reading data...')
try:
    # Read file as text first to strip BOM if present, then parse with pandas
    with open(DATA_CSV, 'rb') as f:
        raw_bytes = f.read()
    # Try common encodings to automatically handle BOMs (utf-8-sig, utf-16, latin-1)
    text = None
    for enc in ('utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1'):
        try:
            text = raw_bytes.decode(enc)
            break
        except Exception:
            continue
    if text is None:
        raise ValueError('Failed to decode CSV with known encodings')

    from io import StringIO
    df_raw = pd.read_csv(StringIO(text), header=None)
except Exception as e:
    print(f'Warning: failed to read CSV via text decode ({e}), attempting direct read with latin-1')
    df_raw = pd.read_csv(DATA_CSV, header=None, encoding='latin-1')
# CSV columns: datetime, open, high, low, close, volume, ?
df_raw = df_raw.iloc[:, :6]
df_raw.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
# Parse timestamp like '2025.01.01 23:05'
df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'], format='%Y.%m.%d %H:%M')

# Ensure numeric types
for c in ['open','high','low','close','volume']:
    df_raw[c] = pd.to_numeric(df_raw[c], errors='coerce')

df_raw = df_raw.dropna().reset_index(drop=True)

n = len(df_raw)
print(f'Total bars loaded: {n}')

start_idx = WINDOW_BARS
end_idx = min(n - 50, start_idx + MAX_STEPS)  # leave some room for lookahead

signals = []
perf_rows = []

print(f'Running backtest from idx {start_idx} to {end_idx} ({end_idx-start_idx} steps)')
for i in range(start_idx, end_idx):
    # build window up to i (inclusive)
    window = df_raw.iloc[i - WINDOW_BARS + 1: i + 1].copy().reset_index(drop=True)
    if len(window) < WINDOW_BARS:
        continue

    # prepare multi_df containing only M5
    multi_df = {'M5': window}

    # reuse hybrid_ensemble_decision logic by importing function dynamically
    from scalp_realtime_xauusd import hybrid_ensemble_decision

    try:
        ensemble_result = hybrid_ensemble_decision(
            lgbm_model, lgbm_features, lstm_model, scaler,
            ['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal'],
            30, multi_df
        )
    except Exception as e:
        print(f'Ensemble error at idx {i}: {e}')
        continue

    score = ensemble_result['score']
    if abs(score) < ENSEMBLE_ENTRY_SCORE_THRESHOLD:
        continue

    side = 'buy' if score > 0 else 'sell'
    price = window['close'].iloc[-1]

    # compute ATR from processed features
    processed = add_scalp_features(window.copy())
    if processed.empty:
        continue
    current_atr = processed['atr'].iloc[-1]

    SL_MULT = 1.8
    TP_MULT = 3.6
    sl_distance = current_atr * SL_MULT
    tp_distance = current_atr * TP_MULT

    if side == 'buy':
        stop_price = price - sl_distance
        tp_price = price + tp_distance
    else:
        stop_price = price + sl_distance
        tp_price = price - tp_distance

    qty = compute_qty(price, current_atr)

    ts = window['timestamp'].iloc[-1]

    record = {
        'timestamp_utc': ts.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'timestamp': ts.strftime('%Y-%m-%d %H:%M:%S'),
        'side': side,
        'score': round(score,4),
        'qty': round(qty,2),
        'entry': round(price,4),
        'sl': round(stop_price,4),
        'tp': round(tp_price,4),
        'details': str(ensemble_result['details'])
    }

    # append to signals list and CSV
    signals.append(record)
    try:
        log_signal_to_csv(record, filename=OUTPUT_SIGNALS)
    except Exception as e:
        print(f'Failed to log signal at idx {i}: {e}')

    # Immediate evaluation using next bar (lookahead 1)
    next_idx = i + 1
    if next_idx < n:
        next_close = df_raw['close'].iloc[next_idx]
        delta = next_close - price
        threshold = current_atr * 0.10
        outcome = 'neutral'
        if side == 'buy' and delta > threshold:
            outcome = 'win'
        elif side == 'buy' and delta < -threshold:
            outcome = 'loss'
        elif side == 'sell' and delta < -threshold:
            outcome = 'win'
        elif side == 'sell' and delta > threshold:
            outcome = 'loss'

        perf_rows.append({
            'timestamp': record['timestamp_utc'],
            'signal_id': record.get('id'),
            'side': side,
            'entry': record['entry'],
            'qty': record['qty'],
            'score': record['score'],
            'outcome': outcome,
            'delta': round(delta,4),
            'atr': round(current_atr,4)
        })

# Save performance log
if perf_rows:
    df_perf = pd.DataFrame(perf_rows)
    header = not os.path.exists(OUTPUT_PERF)
    df_perf.to_csv(OUTPUT_PERF, mode='a', header=header, index=False)

# Print summary
if perf_rows:
    total = len(perf_rows)
    wins = sum(1 for r in perf_rows if r['outcome']=='win')
    losses = sum(1 for r in perf_rows if r['outcome']=='loss')
    neutrals = sum(1 for r in perf_rows if r['outcome']=='neutral')
    win_rate = wins/total if total else 0.0
    print('\nBacktest summary:')
    print(f'  Signals generated: {len(signals)}')
    print(f'  Evaluated: {total}, Wins: {wins}, Losses: {losses}, Neutrals: {neutrals}, Win rate: {win_rate:.3f}')
else:
    print('No signals generated in backtest.')

print('Backtest complete.')
