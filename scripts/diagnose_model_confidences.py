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
        text = None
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
start = 800
end = 1800
SEQUENCE_LENGTH = 30

lgbm_confs = []
lstm_confs = []

for i in range(start, end):
    window = df.iloc[i-800+1:i+1].reset_index(drop=True)
    if len(window) < 800:
        continue
    # lightgbm per-tf prediction: use lgbm_features on window processed
    try:
        df_f = add_scalp_features(window.copy())
        if df_f.empty:
            continue
        X_recent = df_f[lgbm_features].iloc[-1:].copy()
        # lgb model stored as booster inside dict
        probs = lgbm_model.predict(X_recent)[0]
        idx = np.argmax(probs)
        conf = float(probs[idx])
        lgbm_confs.append(conf)
    except Exception as e:
        lgbm_confs.append(None)
    # LSTM confidence
    try:
        recent_seq = df_f[['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal']].iloc[-SEQUENCE_LENGTH:].copy()
        scaled = scaler.transform(recent_seq)
        Xseq = np.expand_dims(scaled, axis=0)
        probs_l = lstm_model.predict(Xseq, verbose=0)[0]
        idxl = np.argmax(probs_l)
        conf_l = float(probs_l[idxl])
        lstm_confs.append(conf_l)
    except Exception as e:
        lstm_confs.append(None)

# Clean
lgbm_clean = [c for c in lgbm_confs if c is not None]
lstm_clean = [c for c in lstm_confs if c is not None]

print('LightGBM confs: n=', len(lgbm_clean), 'min=', np.min(lgbm_clean), 'max=', np.max(lgbm_clean), 'mean=', np.mean(lgbm_clean), 'std=', np.std(lgbm_clean))
print('LSTM confs: n=', len(lstm_clean), 'min=', np.min(lstm_clean), 'max=', np.max(lstm_clean), 'mean=', np.mean(lstm_clean), 'std=', np.std(lstm_clean))
print('\nCounts above thresholds:')
print('LGBM_CONF_THRESHOLD=', mainmod.LGBM_CONF_THRESHOLD, 'count=', sum(1 for c in lgbm_clean if c >= mainmod.LGBM_CONF_THRESHOLD))
print('LSTM_CONF_THRESHOLD=', mainmod.LSTM_CONF_THRESHOLD, 'count=', sum(1 for c in lstm_clean if c >= mainmod.LSTM_CONF_THRESHOLD))
