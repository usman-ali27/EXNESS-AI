import sys
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scalp_realtime_xauusd as mainmod
from joblib import load
import tensorflow as tf
from features import add_scalp_features

# Load models
lgbm_saved = load(mainmod.LGBM_MODEL_PATH)
lgbm_model = lgbm_saved['model']
lgbm_features = lgbm_saved['features']

lstm_model = tf.keras.models.load_model(mainmod.LSTM_MODEL_PATH)
scaler = load(mainmod.SCALER_PATH)

# Read CSV robustly
with open('data/XAUUSD_M5.csv','rb') as f:
    raw = f.read()
text = None
for enc in ('utf-8-sig','utf-16','latin-1'):
    try:
        text = raw.decode(enc)
        break
    except Exception:
        continue
if text is None:
    raise SystemExit('Cannot decode CSV')
from io import StringIO
df = pd.read_csv(StringIO(text), header=None)
df = df.iloc[:,:6]
df.columns = ['timestamp','open','high','low','close','volume']
for c in ['open','high','low','close','volume']:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df = df.dropna().reset_index(drop=True)

# Sample windows
START = 800
END = 1800
SEQUENCE_LENGTH = 30
lgbm_confs = []
lstm_confs = []

for i in range(START, END):
    window = df.iloc[i-800+1:i+1].reset_index(drop=True)
    if len(window) < 800:
        continue
    # LightGBM per-tf: we only have M5 here
    try:
        # LGBM
        df_f = add_scalp_features(window.copy())
        X_recent = df_f[lgbm_features].iloc[-1:].copy()
        probs = lgbm_model.predict(X_recent)[0]
        lgbm_conf = float(np.max(probs))
        lgbm_confs.append(lgbm_conf)
    except Exception:
        lgbm_confs.append(None)
    try:
        # LSTM
        lstm_raw_features = ['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal']
        if len(df_f) >= SEQUENCE_LENGTH:
            recent = df_f[lstm_raw_features].iloc[-SEQUENCE_LENGTH:]
            scaled = scaler.transform(recent)
            preds = lstm_model.predict(np.expand_dims(scaled, axis=0), verbose=0)[0]
            lstm_conf = float(np.max(preds))
            lstm_confs.append(lstm_conf)
        else:
            lstm_confs.append(None)
    except Exception:
        lstm_confs.append(None)

# Convert to arrays removing None
lgbm_arr = np.array([v for v in lgbm_confs if v is not None])
lstm_arr = np.array([v for v in lstm_confs if v is not None])

print('LightGBM confidence stats: count', len(lgbm_arr))
if len(lgbm_arr):
    print('  min', lgbm_arr.min(), 'max', lgbm_arr.max(), 'mean', lgbm_arr.mean(), 'std', lgbm_arr.std())

print('LSTM confidence stats: count', len(lstm_arr))
if len(lstm_arr):
    print('  min', lstm_arr.min(), 'max', lstm_arr.max(), 'mean', lstm_arr.mean(), 'std', lstm_arr.std())

# thresholds from config
print('\nCurrent thresholds:')
print('  LGBM_CONF_THRESHOLD', mainmod.LGBM_CONF_THRESHOLD)
print('  LSTM_CONF_THRESHOLD', mainmod.LSTM_CONF_THRESHOLD)
print('  ENSEMBLE_ENTRY_SCORE_THRESHOLD', mainmod.ENSEMBLE_ENTRY_SCORE_THRESHOLD)

# counts above thresholds
if len(lgbm_arr):
    print('LGBM count >= LGBM_CONF_THRESHOLD:', (lgbm_arr >= mainmod.LGBM_CONF_THRESHOLD).sum(), 'of', len(lgbm_arr))
if len(lstm_arr):
    print('LSTM count >= LSTM_CONF_THRESHOLD:', (lstm_arr >= mainmod.LSTM_CONF_THRESHOLD).sum(), 'of', len(lstm_arr))

# sample top values
print('\nTop LGBM confs (10):', sorted(lgbm_arr, reverse=True)[:10])
print('Top LSTM confs (10):', sorted(lstm_arr, reverse=True)[:10])
