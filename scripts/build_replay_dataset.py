import os
import pandas as pd

# Files
SIGNALS = 'signals_log.csv'
PERF = 'performance_log.csv'
OUT_REPLAY = 'replay_dataset.csv'
OUT_MISTAKES = 'logs/mistake_report.csv'

os.makedirs('logs', exist_ok=True)

if not os.path.exists(SIGNALS):
    print('No signals_log.csv found in project root. If you ran backtest, use signals_log_backtest.csv instead or move file.')
    SIGNALS = 'signals_log_backtest.csv'
if not os.path.exists(SIGNALS):
    raise SystemExit('No signals file available to build replay dataset.')
if not os.path.exists(PERF):
    print('No performance_log.csv found; using performance_log_backtest.csv if present.')
    PERF = 'performance_log_backtest.csv'
if not os.path.exists(PERF):
    raise SystemExit('No performance log available to join with signals.')

df_s = pd.read_csv(SIGNALS)
df_p = pd.read_csv(PERF)

# Normalize column names
if 'signal_id' in df_p.columns:
    df_p = df_p.rename(columns={'signal_id':'id'})

# Prefer matching by id, fallback to timestamp+entry
replay_rows = []
missing_matches = 0
for _, s in df_s.iterrows():
    sid = s.get('id') if 'id' in s.index else None
    match = None
    if sid and sid in df_p['id'].astype(str).values:
        match = df_p[df_p['id'].astype(str) == str(sid)].iloc[0]
    else:
        # try matching by timestamp_utc or timestamp
        ts = s.get('timestamp_utc') if 'timestamp_utc' in s.index else s.get('timestamp')
        entry = s.get('entry')
        cand = df_p[(df_p['timestamp'] == ts) & (df_p['entry'] == entry)]
        if not cand.empty:
            match = cand.iloc[0]
    if match is None:
        missing_matches += 1
        continue
    # Build replay row: combine signal features and outcome
    row = s.to_dict()
    for k,v in match.items():
        row[f'perf_{k}'] = v
    replay_rows.append(row)

if not replay_rows:
    raise SystemExit('No matched rows between signals and performance logs; cannot build replay dataset.')

df_replay = pd.DataFrame(replay_rows)
df_replay.to_csv(OUT_REPLAY, index=False)
print(f'Wrote replay dataset {OUT_REPLAY} with {len(df_replay)} rows. Missing matches: {missing_matches}')

# Generate mistake report: high-confidence wrong predictions
# We'll consider 'score' absolute value as confidence; look for outcome != 'win' where confidence >= 0.05 (adjustable)

df_replay['abs_conf'] = df_replay['score'].abs()
mistakes = df_replay[(df_replay['perf_outcome'] != 'win') & (df_replay['abs_conf'] >= 0.05)].copy()
if mistakes.empty:
    print('No high-confidence mistakes found at threshold 0.05. Lower threshold or inspect replay dataset manually.')
else:
    # Rank by abs confidence desc and delta magnitude
    mistakes['delta_abs'] = mistakes['perf_delta'].abs()
    mistakes = mistakes.sort_values(['abs_conf','delta_abs'], ascending=[False, False])
    mistakes.to_csv(OUT_MISTAKES, index=False)
    print(f'Wrote mistake report {OUT_MISTAKES} with {len(mistakes)} rows.')
