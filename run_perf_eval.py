from performance_meter import evaluate_pending_signals, get_overall_metrics

if __name__ == '__main__':
    print('Running evaluate_pending_signals...')
    res = evaluate_pending_signals()
    print('Result:', res)
    print('Overall:', get_overall_metrics())
