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

# Read CSV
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

START = 800
END = 1800
SEQUENCE_LENGTH = 30

lgbm_class_counts = {0:0,1:0,2:0}
lstm_class_counts = {0:0,1:0,2:0}
lgbm_dir_scores = []
lstm_dir_scores = []

for i in range(START, END):
    window = df.iloc[i-800+1:i+1].reset_index(drop=True)
    if len(window) < 800:
        continue
    df_f = add_scalp_features(window.copy())
    # LGBM
    try:
        X_recent = df_f[lgbm_features].iloc[-1:].copy()
        probs = lgbm_model.predict(X_recent)[0]
        idx = int(np.argmax(probs))
        lgbm_class_counts[idx] += 1
        prob_up = probs[2]
        prob_down = probs[0]
        dir_score = prob_up - prob_down
        lgbm_dir_scores.append(dir_score)
    except Exception:
        pass
    # LSTM
    try:
        lstm_raw_features = ['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal']
        if len(df_f) >= SEQUENCE_LENGTH:
            recent = df_f[lstm_raw_features].iloc[-SEQUENCE_LENGTH:]
            scaled = scaler.transform(recent)
            preds = lstm_model.predict(np.expand_dims(scaled, axis=0), verbose=0)[0]
            idx = int(np.argmax(preds))
            lstm_class_counts[idx] += 1
            prob_up = preds[2]
            prob_down = preds[0]
            lstm_dir_scores.append(prob_up - prob_down)
    except Exception:
        pass

# Summaries
print('LGBM class distribution:', lgbm_class_counts)
print('LSTM class distribution:', lstm_class_counts)

lgbm_arr = np.array(lgbm_dir_scores)
lstm_arr = np.array(lstm_dir_scores)
print('\nLGBM directional score stats (prob_up - prob_down): count', len(lgbm_arr))
if len(lgbm_arr):
    print(' min', lgbm_arr.min(), 'max', lgbm_arr.max(), 'mean', lgbm_arr.mean(), 'std', lgbm_arr.std())
print('\nLSTM directional score stats (prob_up - prob_down): count', len(lstm_arr))
if len(lstm_arr):
    print(' min', lstm_arr.min(), 'max', lstm_arr.max(), 'mean', lstm_arr.mean(), 'std', lstm_arr.std())

# If using signed expectation, compute combined signed score as example
if len(lgbm_arr) and len(lstm_arr):
    # align lengths
    m = min(len(lgbm_arr), len(lstm_arr))
    comb = 0.6 * lgbm_arr[:m] + 0.4 * lstm_arr[:m]
    print('\nCombined signed score stats (0.6 LGBM + 0.4 LSTM):')
    print(' min', comb.min(), 'max', comb.max(), 'mean', comb.mean(), 'std', comb.std())

print('\nCurrent ENSEMBLE_ENTRY_SCORE_THRESHOLD:', mainmod.ENSEMBLE_ENTRY_SCORE_THRESHOLD)
