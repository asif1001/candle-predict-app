# Candle Predictor

Web app that predicts the next M5 or M15 candle and learns from right/wrong feedback.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install flask pandas numpy scikit-learn
cd candle_app
../.venv/bin/python app.py
```

Open http://127.0.0.1:8765

The app reads XM MT5 history from the local terminal folder. Pairs currently available on this machine: EURUSD, GBPUSD, USDJPY, GOLD.
