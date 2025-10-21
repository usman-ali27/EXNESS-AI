import utils.transport
import utils.session
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PERF_FILE = 'performance_log.csv'
OUT_PNG = 'logs/perf.png'


def build_dashboard():
    if not os.path.exists(PERF_FILE):
        print('No performance_log.csv found.')
        return

    df = pd.read_csv(PERF_FILE)
    if df.empty:
        print('performance_log.csv is empty')
        return

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    # Basic metrics
    total = len(df)
    wins = len(df[df['outcome'] == 'win'])
    losses = len(df[df['outcome'] == 'loss'])
    win_rate = wins / total if total else 0
    avg_conf = df['score'].abs().mean() if 'score' in df.columns else 0

    print(f"Total: {total}, Wins: {wins}, Losses: {losses}, Win rate: {win_rate:.2f}, Avg conf: {avg_conf:.3f}")

    # Approx USD PnL using delta * qty (note: for XAUUSD this is an approximation)
    if 'qty' in df.columns:
        df['pnl'] = df.apply(lambda r: (r['delta'] * float(r['qty'])) if r['outcome']=='win' else (-abs(r['delta']) * float(r['qty']) if r['outcome']=='loss' else 0), axis=1)
    else:
        df['pnl'] = df.apply(lambda r: r['delta'] if r['outcome']=='win' else (-abs(r['delta']) if r['outcome']=='loss' else 0), axis=1)
    df['cum_pnl'] = df['pnl'].cumsum()

    # Rolling win rate (window 10)
    df['is_win'] = df['outcome'] == 'win'
    df['rolling_win_rate'] = df['is_win'].rolling(window=10, min_periods=1).mean()

    os.makedirs('logs', exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Cumulative PnL
    axes[0].plot(df['timestamp'], df['cum_pnl'], marker='o')
    axes[0].set_title('Cumulative PnL (approx USD)')
    axes[0].set_ylabel('USD (approx)')
    axes[0].grid(True)

    # Rolling win rate
    axes[1].plot(df['timestamp'], df['rolling_win_rate'], color='orange')
    axes[1].set_title('Rolling Win Rate (window=10)')
    axes[1].set_ylabel('Win Rate')
    axes[1].grid(True)

    # Confidence histogram if score present
    if 'score' in df.columns:
        axes[2].hist(df['score'].dropna().abs(), bins=20, color='green')
        axes[2].set_title('Confidence (abs) distribution')
        axes[2].set_xlabel('Abs Confidence')
    else:
        axes[2].text(0.5, 0.5, 'No score data', horizontalalignment='center')

    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    plt.close()

    print(f'Dashboard written to {OUT_PNG}')


if __name__ == '__main__':
    build_dashboard()
