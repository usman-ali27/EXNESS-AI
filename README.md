# AI-EXNESS — XAUUSD Scalping Ensemble

This repository contains a research/trading toolkit for XAUUSD scalping using a hybrid LightGBM + LSTM ensemble. It integrates with MetaTrader5 (MT5) for data collection and optional paper trading.

Main components
- `scalp_realtime_xauusd.py` — Trainer, predictor, and realtime loop with ensemble decision logic.
- `collect_xauusd_data.py` — Simple MT5 data dump helper.
- `gpt_optimizer.py` — Optional OpenAI-based config tuner (reads `config.json`).
- `models/` — Saved model artifacts (scaler, LightGBM, LSTM).
- `data/` — Example data CSVs (e.g., `XAUUSD_M5.csv`).

Setup
1. Create a Python virtual environment and install dependencies:

```powershell
python -m venv venv
; .\venv\Scripts\Activate.ps1
; pip install -r requirements.txt
```

2. Configure MT5 access (install MetaTrader5 and make sure the terminal is logged in).

3. (Optional) Set OpenAI API key for `gpt_optimizer.py`:

```powershell
setx OPENAI_API_KEY "your_api_key_here"
```

Usage
- Train models from MT5:

```powershell
python scalp_realtime_xauusd.py --mode train_from_mt5 --bars 40000
```

- Run a single prediction (paper alert):

```powershell
python scalp_realtime_xauusd.py --mode predict_live
```

- Run continuous loop (every 60 seconds):

```powershell
python scalp_realtime_xauusd.py --mode loop --interval 60
```

Security & notes
- Do NOT commit `venv/`, model artifacts, or any secret keys. Use environment variables for API keys.
- Backtest thoroughly and use paper trading before enabling any live order execution.

License
- MIT (or choose your preferred license)
