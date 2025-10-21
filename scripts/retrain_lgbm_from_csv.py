import os
import sys
import pathlib
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scalp_realtime_xauusd as mainmod
from features import add_scalp_features
import lightgbm as lgb
from joblib import dump

DATA_CSV = 'data/XAUUSD_M5.csv'
LGBM_MODEL_PATH = mainmod.LGBM_MODEL_PATH

print('Reading CSV...')
# robust read
with open(DATA_CSV, 'rb') as f:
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
df = df.iloc[:, :6]
df.columns = ['timestamp','open','high','low','close','volume']
df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y.%m.%d %H:%M', errors='coerce')
for c in ['open','high','low','close','volume']:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df = df.dropna().reset_index(drop=True)
print(f'Loaded {len(df)} bars')

# Feature engineering on full DF may be heavy; do in chunks to preserve memory
print('Engineering features and labeling...')
processed = add_scalp_features(df.copy())
from scalp_realtime_xauusd import label_next
labeled = label_next(processed)

if labeled.empty:
    raise SystemExit('No labeled data after processing; aborting')

# Prepare LightGBM features
lgbm_features = [c for c in labeled.columns if c not in ['open','high','low','close','volume','atr','target','target_model','timestamp']]
X = labeled[lgbm_features]
y = labeled['target_model']

print(f'Training LightGBM on {len(X)} samples with {len(lgbm_features)} features')
# Simple train/test split (time-series aware)
train_size = int(len(X) * 0.8)
X_train, X_val = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_val = y.iloc[:train_size], y.iloc[train_size:]

train_set = lgb.Dataset(X_train, y_train)
val_set = lgb.Dataset(X_val, y_val)

params = {
    'objective':'multiclass',
    'num_class':3,
    'metric':'multi_logloss',
    'boosting_type':'gbdt',
    'learning_rate':0.05,
    'num_leaves':31,
    'max_depth':6,
    'n_jobs':-1,
    'verbose': -1,
    'seed':42
}

# Use callback for early stopping for compatibility
callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
model = lgb.train(params, train_set, valid_sets=[val_set], callbacks=callbacks, num_boost_round=1000)

# Save model and feature list
dump({'model': model, 'features': lgbm_features}, LGBM_MODEL_PATH)
print(f'LightGBM model saved to {LGBM_MODEL_PATH}')
