"""Quick smoke test for AI-EXNESS.

Checks presence of saved model artifacts and tries to load the LightGBM object and scaler.
Optionally attempts to load the LSTM model when `--load-lstm` is passed (TensorFlow required).
"""
import os
import argparse
import joblib

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


def main(load_lstm: bool = False) -> int:
    files = {
        'lgbm': 'models/scalp_lgbm_m5_fb.joblib',
        'scaler': 'models/scaler.joblib',
        'lstm': 'models/scalp_lstm_m5_fb.h5'
    }

    missing = [p for p in files.values() if not os.path.exists(p)]
    for name, p in files.items():
        print(f"{name}: {p} -> {'FOUND' if os.path.exists(p) else 'MISSING'}")

    if missing:
        print('\n⚠️ One or more model files are missing. Place trained artifacts under the `models/` folder before running full predictions.')
        return 2

    # Try loading LightGBM + scaler
    try:
        obj = joblib.load(files['lgbm'])
        print(f"Loaded LGBM object type: {type(obj)}")
    except Exception as e:
        print(f"Failed to load LGBM model: {e}")

    try:
        scaler = joblib.load(files['scaler'])
        print(f"Loaded scaler type: {type(scaler)}")
    except Exception as e:
        print(f"Failed to load scaler: {e}")

    if load_lstm:
        if not TF_AVAILABLE:
            print("TensorFlow not available in this environment; skipping LSTM load.")
        else:
            try:
                m = tf.keras.models.load_model(files['lstm'])
                print('LSTM model loaded successfully. Summary:')
                m.summary()
            except Exception as e:
                print(f"Failed to load LSTM model: {e}")

    print('\nSmoke test completed.')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Smoke test for AI-EXNESS model artifacts')
    parser.add_argument('--load-lstm', action='store_true', help='Also attempt to load the LSTM model (requires TensorFlow)')
    args = parser.parse_args()
    raise SystemExit(main(args.load_lstm))
