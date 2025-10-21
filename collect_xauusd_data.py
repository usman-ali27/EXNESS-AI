import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta

# connect
mt5.initialize()

symbol = "XAUUSDm"
timeframe = mt5.TIMEFRAME_M15  # 15-minute candles
bars = 2000  # how many candles to pull

# fetch recent data
rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
df = pd.DataFrame(rates)
df['time'] = pd.to_datetime(df['time'], unit='s')

# save to file
file_name = f"xauusd_m15_data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
df.to_csv(file_name, index=False)
print(f"✅ Saved {len(df)} candles to {file_name}")

mt5.shutdown()
