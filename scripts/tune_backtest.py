import os
import sys
import pathlib
import pandas as pd
import numpy as np
from datetime import datetime

# Ensure project root on path
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scalp_realtime_xauusd as mainmod
from joblib import load
import tensorflow as tf
from features import add_scalp_features

# Config
DATA_CSV = 'data/XAUUSD_M5.csv'
WINDOW_BARS = 800
MAX_STEPS = 1000
MIN_SIGNALS = 20  # require reasonable sample size

# Load models
print('Loading models...')
if not (os.path.exists(mainmod.LGBM_MODEL_PATH) and os.path.exists(mainmod.LSTM_MODEL_PATH) and os.path.exists(mainmod.SCALER_PATH)):
    print('Models or scaler not found. Aborting.')
    raise SystemExit(1)

lgbm_saved = load(mainmod.LGBM_MODEL_PATH)
lgbm_model = lgbm_saved['model']
lgbm_features = lgbm_saved['features']

lstm_model = tf.keras.models.load_model(mainmod.LSTM_MODEL_PATH)
scaler = load(mainmod.SCALER_PATH)

# Read CSV with robust decoding
with open(DATA_CSV, 'rb') as f:
    raw = f.read()
text = None
for enc in ('utf-8-sig','utf-16','utf-16-le','utf-16-be','latin-1'):
    try:
        text = raw.decode(enc)
        break
    except Exception:
        continue
if text is None:
    raise SystemExit('Could not decode CSV')

from io import StringIO
df_raw = pd.read_csv(StringIO(text), header=None)
df_raw = df_raw.iloc[:, :6]
df_raw.columns = ['timestamp','open','high','low','close','volume']
# tolerant timestamp parsing
df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'], errors='coerce', format='%Y.%m.%d %H:%M')
# fallback for any unparsable
if df_raw['timestamp'].isna().any():
    df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'].astype(str), errors='coerce')

for c in ['open','high','low','close','volume']:
    df_raw[c] = pd.to_numeric(df_raw[c], errors='coerce')

df_raw = df_raw.dropna().reset_index(drop=True)

n = len(df_raw)
start_idx = WINDOW_BARS
end_idx = min(n - 50, start_idx + MAX_STEPS)

# Parameter grid
entry_thresholds = [0.02, 0.03, 0.04, 0.06]
sl_multipliers = [1.2, 1.8, 2.4]
rr_ratios = [1.5, 2.0, 2.5]  # TP_MULT = SL_MULT * ratio

results = []

print(f'Running tuning over grid: {len(entry_thresholds)*len(sl_multipliers)*len(rr_ratios)} combos')

for eth in entry_thresholds:
    for slm in sl_multipliers:
        for rr in rr_ratios:
            tp_mult = slm * rr
            perf_rows = []
            signals_count = 0
            for i in range(start_idx, end_idx):
                window = df_raw.iloc[i - WINDOW_BARS + 1: i + 1].copy().reset_index(drop=True)
                if len(window) < WINDOW_BARS:
                    continue
                multi_df = {'M5': window}
                try:
                    ensemble_result = mainmod.hybrid_ensemble_decision(
                        lgbm_model, lgbm_features, lstm_model, scaler,
                        ['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal'],
                        30, multi_df
                    )
                except Exception:
                    continue
                score = ensemble_result['score']
                if abs(score) < eth:
                    continue
                side = 'buy' if score > 0 else 'sell'
                price = window['close'].iloc[-1]
                processed = add_scalp_features(window.copy())
                if processed.empty:
                    continue
                current_atr = processed['atr'].iloc[-1]
                sl_distance = current_atr * slm
                tp_distance = current_atr * tp_mult
                # immediate next-bar outcome
                next_idx = i + 1
                if next_idx >= len(df_raw):
                    continue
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
                perf_rows.append(outcome)
                signals_count += 1
            # summarize
            if signals_count >= MIN_SIGNALS:
                wins = sum(1 for o in perf_rows if o == 'win')
                losses = sum(1 for o in perf_rows if o == 'loss')
                neutrals = sum(1 for o in perf_rows if o == 'neutral')
                win_rate = wins / len(perf_rows) if perf_rows else 0.0
                results.append({'entry_thresh':eth, 'sl_mult':slm, 'tp_mult':tp_mult,
                                'signals':signals_count, 'wins':wins, 'losses':losses, 'neutrals':neutrals, 'win_rate':win_rate})

# Save results
if results:
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(['win_rate','signals'], ascending=[False,False])
    os.makedirs('logs', exist_ok=True)
    df_res.to_csv('logs/tune_results.csv', index=False)
    print('\nTop results:')
    print(df_res.head(10).to_string(index=False))
else:
    print('No parameter combination produced >= MIN_SIGNALS signals; consider lowering MIN_SIGNALS or grid.')

print('\nTune complete. Results written to logs/tune_results.csv (if any).')
