import os
import pandas as pd
from datetime import datetime

PERF_FILE = 'performance_log.csv'
CHART_PNG = 'logs/perf.png'
OUT_HTML = 'logs/perf_report.html'


def build_report():
    if not os.path.exists(PERF_FILE):
        print('No performance_log.csv found.')
        return

    df = pd.read_csv(PERF_FILE)
    if df.empty:
        print('performance_log.csv is empty')
        return

    # Normalize timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    # Daily aggregates
    df['date'] = df['timestamp'].dt.date
    daily = df.groupby('date').agg(
        total=('outcome', 'count'),
        wins=('outcome', lambda s: (s=='win').sum()),
        losses=('outcome', lambda s: (s=='loss').sum()),
        neutrals=('outcome', lambda s: (s=='neutral').sum()),
        pnl=('pnl', 'sum') if 'pnl' in df.columns else ('delta', 'sum')
    ).reset_index()

    # Build HTML
    html_parts = []
    html_parts.append('<html><head><title>Performance Report</title></head><body>')
    html_parts.append(f'<h1>Performance Report — generated {datetime.utcnow().isoformat()}Z</h1>')

    # Summary
    total = len(df)
    wins = len(df[df['outcome']=='win'])
    losses = len(df[df['outcome']=='loss'])
    win_rate = wins / total if total else 0
    html_parts.append(f'<p>Total evaluated: {total} — Wins: {wins} — Losses: {losses} — Win rate: {win_rate:.2%}</p>')

    # Embed chart if available
    if os.path.exists(CHART_PNG):
        html_parts.append(f'<h2>Performance Chart</h2><img src="{CHART_PNG}" style="max-width:100%;height:auto;"/>')

    # Daily table
    html_parts.append('<h2>Daily summary</h2>')
    html_parts.append(daily.to_html(index=False))

    # Recent evaluations table (last 50)
    html_parts.append('<h2>Recent evaluations</h2>')
    cols = ['timestamp','signal_id','side','entry','qty','score','outcome','delta','atr']
    present = [c for c in cols if c in df.columns]
    recent = df.tail(50)[present].fillna('')
    html_parts.append(recent.to_html(index=False))

    html_parts.append('</body></html>')

    os.makedirs('logs', exist_ok=True)
    with open(OUT_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_parts))

    print(f'Report written to {OUT_HTML}')


if __name__ == '__main__':
    build_report()
