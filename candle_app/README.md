# Candle Predictor

Local web app that predicts the next M5 or M15 candle for EURUSD, GBPUSD, USDJPY, and GOLD.

## Run

```bash
cd /home/administrator/Downloads/MT5-bot/candle_app
../.venv/bin/python app.py
```

Open http://127.0.0.1:8765

## How it learns

1. Select a pair.
2. Press **Predict M5** or **Predict M15**.
3. The app shows UP % and DOWN %.
4. After the candle closes, press **Check closed candle**, or mark **It was right** / **It was wrong**.
5. The result is stored and that pair/timeframe model retrains, giving the feedback extra weight.

The first prediction for a pair and timeframe trains the model, so it can take a short while.
