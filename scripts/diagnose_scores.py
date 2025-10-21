import sys
import pathlib
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scalp_realtime_xauusd as mainmod
from joblib import load
import tensorflow as tf
from features import add_scalp_features

# load models
lgbm_saved = load(mainmod.LGBM_MODEL_PATH)
lgbm_model = lgbm_saved['model']
lgbm_features = lgbm_saved['features']
lstm_model = tf.keras.models.load_model(mainmod.LSTM_MODEL_PATH)
scaler = load(mainmod.SCALER_PATH)

# read CSV
import pandas as pd
with open('data/XAUUSD_M5.csv','rb') as f:
    raw = f.read()
for enc in ('utf-8-sig','utf-16','latin-1'):
    try:
        text = raw.decode(enc)
        break
    except Exception:
        text=None
if text is None:
    raise SystemExit('Cannot decode')
from io import StringIO
df = pd.read_csv(StringIO(text), header=None)
df = df.iloc[:,:6]
df.columns = ['timestamp','open','high','low','close','volume']
for c in ['open','high','low','close','volume']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna().reset_index(drop=True)

# compute ensemble scores over a sliding window and collect
scores = []
SEQUENCE_LENGTH = 30
for i in range(800, 1800):
    window = df.iloc[i-800+1:i+1].reset_index(drop=True)
    if len(window) < 800:
        continue
    multi = {'M5': window}
    try:
        res = mainmod.hybrid_ensemble_decision(lgbm_model, lgbm_features, lstm_model, scaler, ['open','high','low','close','volume','atr_pct','rsi','ma_cross_signal'], SEQUENCE_LENGTH, multi)
        scores.append(res['score'])
    except Exception as e:
        scores.append(None)

import numpy as np
scores_clean = [s for s in scores if s is not None]
if not scores_clean:
    print('No scores computed')
    raise SystemExit(0)

arr = np.array(scores_clean)
print('Stats: min', arr.min(), 'max', arr.max(), 'mean', arr.mean(), 'std', arr.std())
th = mainmod.ENSEMBLE_ENTRY_SCORE_THRESHOLD
print('Entry threshold from config:', th)
print('Count above threshold:', sum(abs(arr) >= th), 'of', len(arr))

# show top 10 scores
print('\nTop positive scores:')
print(sorted([s for s in arr if s>0], reverse=True)[:10])
print('\nTop negative scores:')
print(sorted([s for s in arr if s<0])[:10])
