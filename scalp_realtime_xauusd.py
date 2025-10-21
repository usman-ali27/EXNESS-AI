"""
World Advanced AI Scalping Script (Hybrid LightGBM + LSTM Ensemble) for XAUUSDm (Exness MT5)

Features:
 - Pulls recent M5 (and other TF) candles from MT5.
 - Engineers advanced scalping features (wick/body ratio, ATR, MA, volume, etc.).
 - **Hybrid Model:**
    - LightGBM: Trains on tabular features to predict next-bar direction (up/neutral/down).
    - LSTM: Trains on sequences of recent candle data (OHLCV) to capture temporal patterns.
 - Ensembles predictions from both LightGBM and LSTM for a robust decision.
 - Saves models; provides live predict function with probabilities, predicted direction, and volatility.
 - Includes dynamic ATR-based position sizing and risk management (TP/SL).
 - Paper-trade decision logic (no live orders by default).
"""
import argparse
import os
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Tuple
import uuid
import json as _json
from logging.handlers import RotatingFileHandler


# Add this import at the top with your other imports
import winsound # For sound alerts on Windows systems
import pandas as pd # Already there, but confirm if needed for general CSV writing

import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# --- Machine Learning Models ---
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump, load

from gpt_optimizer import auto_optimize
from features import add_scalp_features
from performance_meter import evaluate_pending_signals, get_overall_metrics

# --- Deep Learning (LSTM) ---
# Reduce TensorFlow noisy logs
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # ignore INFO, show warnings+errors
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0') # optional: disable oneDNN custom ops
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler # For LSTM input scaling

# --- CONFIG ---
SYMBOL = "XAUUSDm"
PRIMARY_TIMEFRAME = mt5.TIMEFRAME_M5 # Primary TF for training and features
PRIMARY_TF_NAME = "M5"  # String key used when working with multi-timeframe dicts
LGBM_MODEL_PATH = "models/scalp_lgbm_m5_fb.joblib"
LSTM_MODEL_PATH = "models/scalp_lstm_m5_fb.h5" # Keras model saved as .h5
SCALER_PATH = "models/scaler.joblib" # MinMaxScaler for LSTM

# --- CONFIG LOADER ---
CONFIG_PATH = "config.json"

def load_config():
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Failed to load config: {e}")
        return {}


CONFIG = load_config()

# Access like this:
LGBM_CONF_THRESHOLD = CONFIG["LGBM_CONF_THRESHOLD"]
LSTM_CONF_THRESHOLD = CONFIG["LSTM_CONF_THRESHOLD"]
ATR_VOLATILITY_THRESHOLD = CONFIG["ATR_VOLATILITY_THRESHOLD"]
ENSEMBLE_ENTRY_SCORE_THRESHOLD = CONFIG["ENSEMBLE_ENTRY_SCORE_THRESHOLD"]

MIN_BARS = 30100
PAPER_BALANCE = 10000.0 # Increased for better sizing example
RISK_PER_TRADE = 0.01



LOG = logging.getLogger("scalp")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
# Rotating file logger
os.makedirs('logs', exist_ok=True)
fh = RotatingFileHandler('logs/app.log', maxBytes=5*1024*1024, backupCount=3)
fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
LOG.addHandler(fh)

os.makedirs("models", exist_ok=True)

# --- ADVANCED CONFIG (Multi-Timeframe & Execution) ---
TF_LIST = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1
}
# Weights for ensemble on different timeframes and models
TF_WEIGHTS = {"M1": 0.45, "M5": 0.35, "M15": 0.15, "H1": 0.05} 
LGBM_MODEL_WEIGHT = 0.6 # Weight for LightGBM in the final ensemble
LSTM_MODEL_WEIGHT = 0.4 # Weight for LSTM in the final ensemble

MODE = "ALERT"
MAX_DAILY_TRADES = 10
STOP_FLAG = "STOP_TRADING.flag"

# Persistent counter for simple rate limiting (in-memory; persists per-run)
_daily_trade_counter = {"date": None, "count": 0}
TRADE_COUNTER_FILE = 'trade_counter.json'


def load_trade_counter():
    global _daily_trade_counter
    try:
        if os.path.exists(TRADE_COUNTER_FILE):
            with open(TRADE_COUNTER_FILE, 'r') as f:
                _daily_trade_counter = _json.load(f)
                # ensure correct types
                _daily_trade_counter['date'] = datetime.strptime(_daily_trade_counter['date'], "%Y-%m-%d").date() if _daily_trade_counter.get('date') else None
    except Exception as e:
        LOG.warning(f"Failed to load trade counter: {e}")


def save_trade_counter():
    try:
        to_save = _daily_trade_counter.copy()
        if to_save['date'] is not None:
            to_save['date'] = to_save['date'].strftime("%Y-%m-%d")
        with open(TRADE_COUNTER_FILE, 'w') as f:
            _json.dump(to_save, f)
    except Exception as e:
        LOG.warning(f"Failed to save trade counter: {e}")


load_trade_counter()

# --- UTILITY FUNCTIONS ---

def fetch_multi_tf(symbol: str = SYMBOL, bars: int = 800) -> Dict[str, pd.DataFrame]:
    """Return recent bars for all TFs in TF_LIST."""
    results = {}
    try:
        if not mt5.initialize():
            LOG.error("mt5.initialize() failed")
            return {}

        for name, tf in TF_LIST.items():
            try:
                raw = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
            except Exception as e:
                LOG.error(f"Error fetching {name} ({tf}) from MT5: {e}")
                raw = None

            if raw is None or len(raw) == 0:
                LOG.warning(f"No data retrieved for {symbol} on {name} timeframe.")
                continue

            df = pd.DataFrame(raw)
            df['timestamp'] = pd.to_datetime(df['time'], unit='s')
            df = df.rename(columns={'tick_volume':'volume'})
            df = df[['timestamp','open','high','low','close','volume']].sort_values('timestamp').reset_index(drop=True)
            results[name] = df

    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass

    return results

def safe_place_order(symbol, side: str, quantity: float, stop_loss: float = None, take_profit: float = None, paper=True):
    """If paper=True, simulate and log; else send a market order via mt5.order_send."""
    if os.path.exists(STOP_FLAG):
        LOG.warning("STOP flag present. Aborting all order attempts.")
        return None
    
    today = datetime.utcnow().date()
    if _daily_trade_counter['date'] != today:
        _daily_trade_counter['date'] = today
        _daily_trade_counter['count'] = 0
    if _daily_trade_counter['count'] >= MAX_DAILY_TRADES:
        LOG.warning("Daily trade limit reached. No more trades today.")
        return None

    order = {
        'timestamp': str(datetime.utcnow()), 'symbol': symbol, 'side': side, 'qty': quantity,
        'sl': stop_loss, 'tp': take_profit, 'paper': paper
    }
    if paper:
        LOG.info("PAPER ORDER: " + json.dumps(order))
        _daily_trade_counter['count'] += 1
        save_trade_counter()
        return order
    
    # --- LIVE ORDER PATH (USER ENABLE AT OWN RISK) ---
    if not mt5.initialize():
        LOG.error("mt5.initialize() failed, cannot place live order.")
        return None
    
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        LOG.error("Symbol not found in MT5 for live order.")
        mt5.shutdown()
        return None
    
    # Get current prices for market order
    if side == 'buy':
        price = symbol_info.ask
        order_type = mt5.ORDER_TYPE_BUY
    else: # sell
        price = symbol_info.bid
        order_type = mt5.ORDER_TYPE_SELL
        
    deviation = 20 # Max price deviation in points
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(quantity),
        "type": order_type,
        "price": price,
        "sl": float(stop_loss) if stop_loss else 0.0,
        "tp": float(take_profit) if take_profit else 0.0,
        "deviation": deviation,
        "magic": 123456, # Unique ID for your orders
        "comment": "hybrid_scalp",
        "type_time": mt5.ORDER_TIME_GTC, # Good Till Cancel
        "type_filling": mt5.ORDER_FILLING_FOK, # Fill or Kill
    }
    
    result = mt5.order_send(request)
    mt5.shutdown()
    
    LOG.info(f"Live order result: {result}")
    if result and getattr(result, 'retcode', None) == 10009:  # TRADE_RETCODE_DONE
        _daily_trade_counter['count'] += 1
        save_trade_counter()
    return result

# Feature engineering moved to `features.py` (imported at top)
    
def label_next(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    MODIFIED: Creates a binary target (label) for the next bar's direction.
    -1: Down, 1: Up. (Neutral is eliminated/ignored).
    """
    df_l = df_features.copy()
    
    # Define a minimum movement threshold (e.g., 0.1 * ATR) to ignore pure noise
    min_move_threshold = 0.10 * df_l['atr'] # Keeping a tiny band for noise filtering
    
    # The target is the change in CLOSE price of the NEXT bar, relative to the current CLOSE
    next_bar_change = df_l['close'].shift(-1) - df_l['close'] 
    
    # Labeling logic: only consider movement exceeding the noise threshold
    label = np.select(
        [
            next_bar_change > min_move_threshold.shift(-1),  # Next price is significantly higher
            next_bar_change < -min_move_threshold.shift(-1) # Next price is significantly lower
        ],
        [
            1,  # Up
            -1  # Down
        ],
        default=0 # Default to 0 (which we will drop or ignore in training)
    )

    df_l['target'] = pd.Series(label, index=df_l.index)
    
    # KEEP neutrals as their own class for multiclass training
    # Map target: Down (-1) -> 0, Neutral (0) -> 1, Up (1) -> 2
    df_l['target_model'] = df_l['target'].map({-1: 0, 0: 1, 1: 2})

    # Drop rows where the target_model is NaN (e.g., last row)
    df_l.dropna(subset=['target_model'], inplace=True)
    df_l['target_model'] = df_l['target_model'].astype(int)

    return df_l

# --- LSTM DATA PREPARATION ---

def create_sequences(data, target, sequence_length):
    """
    Converts data into sequences for LSTM.
    data: DataFrame with features
    target: Series with target labels
    sequence_length: Number of past bars to consider for each sequence
    """
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data.iloc[i:(i + sequence_length)].values)
        y.append(target.iloc[i + sequence_length]) # Target is for the end of the sequence
    return np.array(X), np.array(y)


# --- CORE LOGIC: TRAINING (LightGBM & LSTM) ---

def train_hybrid_models(main_df: pd.DataFrame):
    """Pulls, engineers, labels, trains both LightGBM and LSTM models."""
    LOG.info(f"Engineering features for {len(main_df)} bars...")
    df_processed = add_scalp_features(main_df.copy())
    df_labeled = label_next(df_processed)
    
    if len(df_labeled) < MIN_BARS:
        LOG.error(f"Need at least {MIN_BARS} bars after feature engineering, only have {len(df_labeled)}. Aborting training.")
        return

    # --- Prepare Data for LightGBM ---
    lgbm_features = [c for c in df_labeled.columns if c not in ['open', 'high', 'low', 'close', 'volume', 'atr', 'target', 'target_model', 'timestamp']]
    X_lgbm = df_labeled[lgbm_features]
    y_lgbm = df_labeled['target_model']

    LOG.info(f"Training LightGBM on {len(X_lgbm)} samples with features: {lgbm_features}")
    
    # Time-series aware split for LightGBM
    train_size_lgbm = int(len(X_lgbm) * 0.8)
    X_train_lgbm, X_test_lgbm = X_lgbm.iloc[:train_size_lgbm], X_lgbm.iloc[train_size_lgbm:]
    y_train_lgbm, y_test_lgbm = y_lgbm.iloc[:train_size_lgbm], y_lgbm.iloc[train_size_lgbm:]
    
    # LightGBM Parameters
    lgbm_params = {
        'objective': 'multiclass',
        'metric': 'multi_logloss',
        'num_class': 3,
        'boosting_type': 'gbdt',
        'n_estimators': 1000,
        'learning_rate': 0.03,
        'num_leaves': 31,
        'max_depth': 6,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_jobs': -1,
        'verbose': -1,
        'seed': 42,
        'is_unbalance': True, 
    }

    lgbm_model = lgb.train(
        lgbm_params,
        lgb.Dataset(X_train_lgbm, y_train_lgbm),
        valid_sets=[lgb.Dataset(X_test_lgbm, y_test_lgbm)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=-1)]
    )

    y_pred_lgbm = np.argmax(lgbm_model.predict(X_test_lgbm, num_iteration=lgbm_model.best_iteration), axis=1)
    LOG.info("\n--- LIGHTGBM CLASSIFICATION REPORT ---")
    # Note: Target 0 (model's view) is now DOWN. Target 1 (model's view) is now UP.
    LOG.info(classification_report(y_test_lgbm, y_pred_lgbm, target_names=['DOWN', 'UP']))
    LOG.info("--------------------------------------")
    dump({'model': lgbm_model, 'features': lgbm_features}, LGBM_MODEL_PATH)
    LOG.info(f"LightGBM Model and features saved to {LGBM_MODEL_PATH}")

    # --- Prepare Data for LSTM ---
    # For LSTM, we use a simpler set of raw OHLCV features to capture price action sequence
    lstm_raw_features = ['open', 'high', 'low', 'close', 'volume', 'atr_pct', 'rsi', 'ma_cross_signal']
    df_lstm_data = df_labeled[lstm_raw_features].copy()

    # Scale data for LSTM
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df_lstm_data)
    dump(scaler, SCALER_PATH) # Save scaler for live prediction
    
    SEQUENCE_LENGTH = 30 # Look back 30 M5 bars (150 minutes)
    X_lstm_sequences, y_lstm_targets = create_sequences(pd.DataFrame(scaled_data, columns=lstm_raw_features), df_labeled['target_model'], SEQUENCE_LENGTH)

    # Time-series aware split for LSTM
    train_size_lstm = int(len(X_lstm_sequences) * 0.8)
    X_train_lstm, X_test_lstm = X_lstm_sequences[:train_size_lstm], X_lstm_sequences[train_size_lstm:]
    y_train_lstm, y_test_lstm = y_lstm_targets[:train_size_lstm], y_lstm_targets[train_size_lstm:]

    LOG.info(f"Training LSTM on {len(X_train_lstm)} sequences...")

    # LSTM Model Architecture
    lstm_model = Sequential([
        LSTM(units=100, return_sequences=True, input_shape=(SEQUENCE_LENGTH, X_train_lstm.shape[2])),
        Dropout(0.3),
        LSTM(units=50, return_sequences=False),
        Dropout(0.3),
        Dense(3, activation='softmax') # 3 classes: Down, Neutral, Up
    ])

    lstm_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Callbacks for better training
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)

    lstm_model.fit(
        X_train_lstm, y_train_lstm,
        epochs=50, # Can increase if needed, early stopping will manage
        batch_size=64,
        validation_data=(X_test_lstm, y_test_lstm),
        callbacks=[early_stopping, reduce_lr],
        verbose=0 # Set to 1 for more verbose training output
    )

    # Evaluation
    y_pred_probs_lstm = lstm_model.predict(X_test_lstm)
    y_pred_lstm = np.argmax(y_pred_probs_lstm, axis=1)
    
    LOG.info("\n--- LSTM CLASSIFICATION REPORT ---")
    LOG.info(classification_report(y_test_lstm, y_pred_lstm, target_names=['DOWN', 'UP']))
    LOG.info("----------------------------------")
    
    lstm_model.save(LSTM_MODEL_PATH)
    LOG.info(f"LSTM Model saved to {LSTM_MODEL_PATH}")


def train_from_mt5(bars: int):
    """Main function to fetch data and train the hybrid models."""
    if not mt5.initialize():
        LOG.error("MT5 initialization failed. Cannot fetch data for training.")
        return
    
    # Fetch primary TF data for training
    raw = mt5.copy_rates_from_pos(SYMBOL, PRIMARY_TIMEFRAME, 0, bars)
    mt5.shutdown() 
    
    if raw is None or len(raw) == 0:
        LOG.error("Failed to retrieve data from MT5 for training.")
        return
    
    df = pd.DataFrame(raw)
    df['timestamp'] = pd.to_datetime(df['time'], unit='s')
    df = df.rename(columns={'tick_volume':'volume'}) 
    df = df[['timestamp','open','high','low','close','volume']].sort_values('timestamp').reset_index(drop=True)
    
    train_hybrid_models(df)


# --- CORE LOGIC: PREDICTION AND HYBRID ENSEMBLE ---

def per_tf_lgbm_prediction(lgbm_model, lgbm_features, df_tf: pd.DataFrame) -> Tuple[int, float]:
    """Returns (pred_dir, conf) for LightGBM on the most recent bar of df_tf."""
    df_f = add_scalp_features(df_tf.copy())
    if df_f.empty: return 0, 0.0
    
    X_recent = df_f[lgbm_features].iloc[-1:].copy()
    
    # --- FIX: Use .predict() instead of .predict_proba() for the Booster object ---
    probs = lgbm_model.predict(X_recent)[0] # <--- THIS IS THE FIX!
    # ---
    
    idx = probs.argmax()
    conf = float(probs[idx])
    
    dir_map = {0:-1, 1:0, 2:1} 
    pred_dir = dir_map[idx]
    
    return pred_dir, conf

def per_tf_lstm_prediction(lstm_model, scaler, lstm_raw_features, sequence_length, df_tf: pd.DataFrame) -> Tuple[int, float]:
    """Returns (pred_dir, conf) for LSTM on the most recent sequence of df_tf."""
    df_f = add_scalp_features(df_tf.copy()) # Ensures ATR, RSI, etc are present for lstm_raw_features
    if len(df_f) < sequence_length: return 0, 0.0 # Not enough data for sequence
    
    # Extract raw features for LSTM, scale them, and create a single sequence
    recent_sequence_data = df_f[lstm_raw_features].iloc[-sequence_length:].copy()
    scaled_sequence = scaler.transform(recent_sequence_data)
    X_recent_sequence = np.expand_dims(scaled_sequence, axis=0) # Add batch dimension

    probs = lstm_model.predict(X_recent_sequence, verbose=0)[0]
    idx = probs.argmax()
    conf = float(probs[idx])
    
    dir_map = {0:-1, 1:0, 2:1} # Map model index (0, 1, 2) back to direction (-1, 0, 1)
    pred_dir = dir_map[idx]
    
    return pred_dir, conf


def hybrid_ensemble_decision(lgbm_model, lgbm_features, lstm_model, scaler, lstm_raw_features, sequence_length, multi_df: Dict[str, pd.DataFrame]):
    """
    Combines LightGBM and LSTM predictions from multiple timeframes.
    Returns: {'score': float in [-1..1], 'details': {...}}
    """
    total_lgbm_score = 0.0
    total_lstm_score = 0.0
    lgbm_details = {}
    lstm_details = {}
    
    # Process each timeframe for both models
    for tf_name, df in multi_df.items():
        if len(df) < (sequence_length + 60): # Ensure enough data for features & LSTM sequence
            continue

        # --- LightGBM Prediction ---
        try:
            lgbm_pred_dir, lgbm_conf = per_tf_lgbm_prediction(lgbm_model, lgbm_features, df)
            w_tf = TF_WEIGHTS.get(tf_name, 0.0)
            
            # Penalize confidence below threshold
            lgbm_contribution = lgbm_pred_dir * max(0, lgbm_conf - LGBM_CONF_THRESHOLD) * w_tf
            total_lgbm_score += lgbm_contribution
            lgbm_details[tf_name] = {'dir': lgbm_pred_dir, 'conf': lgbm_conf, 'contr': lgbm_contribution}
        except Exception as e:
            LOG.error(f"Error in LightGBM prediction for {tf_name}: {e}")
            lgbm_details[tf_name] = {'error': str(e)}

        # --- LSTM Prediction ---
        try:
            lstm_pred_dir, lstm_conf = per_tf_lstm_prediction(lstm_model, scaler, lstm_raw_features, sequence_length, df)
            w_tf = TF_WEIGHTS.get(tf_name, 0.0)
            
            # Penalize confidence below threshold
            lstm_contribution = lstm_pred_dir * max(0, lstm_conf - LSTM_CONF_THRESHOLD) * w_tf
            total_lstm_score += lstm_contribution
            lstm_details[tf_name] = {'dir': lstm_pred_dir, 'conf': lstm_conf, 'contr': lstm_contribution}
        except Exception as e:
            LOG.error(f"Error in LSTM prediction for {tf_name}: {e}")
            lstm_details[tf_name] = {'error': str(e)}

    # Weighted combination of LightGBM and LSTM scores
    final_score = (total_lgbm_score * LGBM_MODEL_WEIGHT) + (total_lstm_score * LSTM_MODEL_WEIGHT)
    
    # Also get current ATR for overall volatility context, primarily from M5
    current_atr_pct = 0.0
    if 'M5' in multi_df and not multi_df['M5'].empty:
        df_m5_f = add_scalp_features(multi_df['M5'])
        if not df_m5_f.empty:
            current_atr_pct = df_m5_f['atr_pct'].iloc[-1]
            
    # Scale final score by overall volatility (dampen in very low vol)
    vol_factor = min(max(current_atr_pct / ATR_VOLATILITY_THRESHOLD, 0.5), 1.5)
    final_score *= vol_factor

    return {
        'score': final_score,
        'details': {
            'lgbm': lgbm_details,
            'lstm': lstm_details,
            'overall_atr_pct': current_atr_pct,
            'vol_factor': vol_factor
        }
    }

# --- DYNAMIC RISK MANAGEMENT ---

def compute_qty(price, current_atr, equity=PAPER_BALANCE, risk_pct=RISK_PER_TRADE, atr_sl_multiplier=1.8):
    """
    Compute qty based on ATR for a constant risk per trade (e.g., 1%).
    Quantity = (Equity * Risk_pct) / (ATR * Multiplier)
    """
    if current_atr <= 0: # Prevent division by zero
        return 0.01 
        
    dollar_risk = equity * risk_pct
    stop_distance = current_atr * atr_sl_multiplier
    
    # Calculate position size in units (e.g., 1 unit = 1 USD for XAUUSD)
    # For XAUUSD, price is often per ounce. A standard lot is 100 oz.
    # So, 1 unit means 1 ounce. If risking $100 and 1 ATR is $2/ounce, then 
    # $100 / ($2 * 1.8) = 27.7 ounces.
    qty = dollar_risk / stop_distance
    
    # Round to standard lot size precision (e.g., 2 decimal places for mini-lots, 0.01 minimum)
    return max(round(qty, 2), 0.01)


# --- TOP-LEVEL EXECUTION ---

def run_hybrid_check(mode_override=None):
    """
    One-pass hybrid model check for false breakout signal and action.
    """
    # Ensure models are trained
    if not (os.path.exists(LGBM_MODEL_PATH) and os.path.exists(LSTM_MODEL_PATH) and os.path.exists(SCALER_PATH)):
        LOG.error("One or more models/scaler not found. Please train models first.")
        return {'action':'error','message':'Models not trained'}
    
    mode = mode_override or MODE
    
    # Load models and scaler
    lgbm_saved = load(LGBM_MODEL_PATH)
    lgbm_model = lgbm_saved['model']
    lgbm_features = lgbm_saved['features']
    
    lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
    scaler = load(SCALER_PATH)
    
    # Define LSTM specific features (must match training)
    # These are the raw features fed into the LSTM (before scaling in live data prep)
    lstm_raw_features = ['open', 'high', 'low', 'close', 'volume', 'atr_pct', 'rsi', 'ma_cross_signal']
    SEQUENCE_LENGTH = 30 # Must match training sequence length

    multi = fetch_multi_tf(bars=800) # Fetch more bars to ensure LSTM sequence is possible even after drops
    
    ensemble_result = hybrid_ensemble_decision(
        lgbm_model, lgbm_features, 
        lstm_model, scaler, lstm_raw_features, SEQUENCE_LENGTH, 
        multi
    )
    score = ensemble_result['score']
    LOG.info(f"Hybrid Ensemble Score: {score:.4f} details: {ensemble_result['details']}")

    if abs(score) < ENSEMBLE_ENTRY_SCORE_THRESHOLD:
        LOG.info("Hybrid Ensemble neutral — score below entry threshold.")
        return {'action':'none','score':score,'details':ensemble_result['details']}

    side = 'buy' if score > 0 else 'sell'
    
    # Estimate entry/SL/TP based on M5 data for best ATR reading
    if PRIMARY_TF_NAME not in multi or len(multi[PRIMARY_TF_NAME]) < (SEQUENCE_LENGTH + 100):
        LOG.warning(f"{PRIMARY_TF_NAME} data incomplete ({len(multi.get(PRIMARY_TF_NAME, []))} bars). Skipping this loop.")
        return {'action': 'skip'}

    
  
    # Get freshest price from M1, but ATR from the primary TF's processed data
    price = multi['M1']['close'].iloc[-1] 
    primary_tf_processed_df = add_scalp_features(multi[PRIMARY_TF_NAME])
    
    if primary_tf_processed_df.empty:
        LOG.error(f"Failed to process features for {PRIMARY_TIMEFRAME}. Aborting.")
        return {'action':'error','message':f'Failed to process features for {PRIMARY_TIMEFRAME}'}

    current_atr = primary_tf_processed_df['atr'].iloc[-1] 
    
    # Dynamic Risk Settings (can be tuned)
    SL_MULT = 1.8 # Stop Loss at 1.8 * ATR
    TP_MULT = 3.6 # Take Profit at 3.6 * ATR (aim for 1:2 Reward:Risk)

    sl_distance = current_atr * SL_MULT
    tp_distance = current_atr * TP_MULT

    if side == 'buy':
        stop_price = price - sl_distance
        tp_price = price + tp_distance
    else: # 'sell'
        stop_price = price + sl_distance
        tp_price = price - tp_distance

    qty = compute_qty(price, current_atr, equity=PAPER_BALANCE, risk_pct=RISK_PER_TRADE, atr_sl_multiplier=SL_MULT)
  # --- START MODIFICATION HERE ---
    
    # 1. Prepare data for logging
    log_data = {
        # Use UTC timestamps to match MT5 server times and make evaluation robust
        'timestamp': datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        'side': side,
        'score': round(score, 4),
        'qty': round(qty, 2),
        'entry': round(price, 4),
        'sl': round(stop_price, 4),
        'tp': round(tp_price, 4),
        'risk_reward': "1:2", # Based on your TP_MULT/SL_MULT ratio
        'atr_pct': round(current_atr / price * 100, 5),
        'details': json.dumps(ensemble_result['details']) # Log detailed data
    }

    # 2. Log to CSV
    log_signal_to_csv(log_data)
    
    # 3. Play sound alert
    play_alert_sound()

    if mode == "ALERT":
        LOG.info(f"🚨 HYBRID SIGNAL ALERT: {side.upper()} | Score: {score:.4f} | Qty: {qty:.2f} units | Entry: {price:.4f} | SL: {stop_price:.4f} | TP: {tp_price:.4f} (R/R 1:2)")
        return {'action':'alert','side':side,'qty':qty,'entry':price,'sl':stop_price,'tp':tp_price,'score':score}
    else: # AUTO_EXECUTE
        res = safe_place_order(SYMBOL, side, qty, stop_loss=stop_price, take_profit=tp_price, paper=True) # Set paper=False for live
        return {'action':'exec','result':res,'score':score}

# --- ARG PARSING AND MAIN EXECUTION ---

def predict_live():
    run_hybrid_check()

def loop_predict(interval):
    LOG.info(f"Starting HYBRID prediction loop every {interval} seconds...")
    iteration = 0
    trade_results = []

    while True:
        try:
            result = run_hybrid_check()

            # Store trade outcomes (for GPT optimization later)
            if result.get('action') in ['alert', 'exec']:
                trade_results.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'side': result.get('side'),
                    'score': result.get('score')
                })

            # --- Every 30 iterations, send stats to GPT for tuning ---
            iteration += 1
            if iteration % 30 == 0 and trade_results:
                # First evaluate pending signals to update performance logs
                perf_summary = evaluate_pending_signals()

                # Build optimization payload from recent trade_results and perf_summary
                win_rate = sum(1 for r in trade_results if r['score'] > 0) / len(trade_results)
                avg_conf = sum(abs(r['score']) for r in trade_results) / len(trade_results)
                performance_summary = {
                    'total_trades': len(trade_results),
                    'win_rate': round(win_rate, 3),
                    'avg_confidence': round(avg_conf, 3),
                    'eval_summary': perf_summary
                }
                auto_optimize(performance_summary)
                trade_results = []  # reset for next round

        except Exception as e:
            LOG.error(f"An error occurred in the loop: {e}", exc_info=True)

        time.sleep(interval)


# --- UTILITY FUNCTIONS ---
# ... (existing functions like fetch_multi_tf, safe_place_order, etc.)

def play_alert_sound():
    """Plays a system sound to alert the user of a signal."""
    try:
        # Frequency: 1000 Hz, Duration: 500 ms (two quick beeps)
        winsound.Beep(1000, 200)
        winsound.Beep(1200, 300)
    except Exception as e:
        # Handle cases where winsound might not be available (e.g., Linux/MacOS)
        LOG.warning(f"Could not play sound (Windows only): {e}")

# ... (continue with other functions)
def log_signal_to_csv(data: dict, filename="signals_log.csv"):
    """Logs the signal details to a CSV file."""
    # Ensure we add UUID, UTC ISO timestamp, and status
    record = data.copy()
    record.setdefault('id', str(uuid.uuid4()))
    # Record UTC ISO timestamp if not present
    record.setdefault('timestamp_utc', datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    record.setdefault('status', 'pending')
    # Ensure fields exist
    record.setdefault('tp', record.get('tp'))
    record.setdefault('sl', record.get('sl'))

    df_new = pd.DataFrame([record])
    
    # Check if file exists to decide if header should be written
    if not os.path.exists(filename):
        header = True
    else:
        header = False
        
    try:
        df_new.to_csv(filename, mode='a', header=header, index=False)
        LOG.info(f"Signal logged to {filename}")
    except Exception as e:
        LOG.error(f"Failed to write to CSV: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="World Advanced AI Scalping Trainer & Predictor")
    parser.add_argument("--mode", type=str, required=True, 
        help="Operation mode: 'train_from_mt5', 'predict_live', or 'loop'.")
    parser.add_argument("--bars", type=int, default=MIN_BARS, 
        help="Number of bars to pull for training.")
    parser.add_argument("--interval", type=int, default=60, 
        help="Prediction interval in seconds for 'loop' mode.")
    args = parser.parse_args()

    if args.mode == "train_from_mt5":
        train_from_mt5(args.bars)
    elif args.mode == "predict_live":
        predict_live()
    elif args.mode == "loop":
        loop_predict(args.interval)
    else:
        LOG.error("Invalid mode specified. Use 'train_from_mt5', 'predict_live', or 'loop'.")