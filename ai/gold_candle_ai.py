#!/usr/bin/env python3
"""Walk-forward AI model that predicts the next GOLD M15 candle and backtests trades."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

ROOT = Path("/home/administrator/Downloads/MT5-bot")
sys.path.insert(0, str(ROOT / "backtest"))
from gold_m15_backtest import POINT, SPREAD_FALLBACK, load_m1, to_m15  # noqa: E402

OUT = ROOT / "reports" / "ai"
MODEL_DIR = ROOT / "ai" / "models"
LOT = 0.05
# XM GOLD: 0.05 lot ~= $0.05 per 0.01 price move? Contract is typically 100 oz,
# so 1.00 price move on 0.05 lot = $5. Use tick value from price delta * 5.
USD_PER_PRICE = 5.0  # 0.05 lot * 100 oz


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def build_frame(m15: pd.DataFrame) -> pd.DataFrame:
    df = m15.copy()
    df["ret1"] = df["close"].pct_change()
    df["body"] = (df["close"] - df["open"]) / df["close"]
    df["range"] = (df["high"] - df["low"]) / df["close"]
    df["upper"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"]
    df["lower"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"]
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["atr_pct"] = df["atr"] / df["close"]
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema_gap"] = (df["ema20"] - df["ema50"]) / df["close"]
    df["dist_ema20"] = (df["close"] - df["ema20"]) / df["close"]
    vol = df["tick_volume"].replace(0, np.nan)
    df["vol_z"] = (vol - vol.rolling(48).mean()) / vol.rolling(48).std()
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    for lag in range(1, 9):
        df[f"ret_lag{lag}"] = df["ret1"].shift(lag)
        df[f"body_lag{lag}"] = df["body"].shift(lag)
        df[f"range_lag{lag}"] = df["range"].shift(lag)
    # Next candle direction: 1 if next close > next open.
    df["next_up"] = (df["close"].shift(-1) > df["open"].shift(-1)).astype(float)
    df["next_open"] = df["open"].shift(-1)
    df["next_high"] = df["high"].shift(-1)
    df["next_low"] = df["low"].shift(-1)
    df["next_close"] = df["close"].shift(-1)
    df["next_spread"] = df["spread_price"].shift(-1)
    return df


FEATURES = (
    ["ret1", "body", "range", "upper", "lower", "rsi", "atr_pct", "ema_gap", "dist_ema20", "vol_z", "hour", "dow"]
    + [f"ret_lag{i}" for i in range(1, 9)]
    + [f"body_lag{i}" for i in range(1, 9)]
    + [f"range_lag{i}" for i in range(1, 9)]
)


def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    months = pd.period_range(index.min().to_period("M"), index.max().to_period("M"), freq="M")
    return [p.to_timestamp().tz_localize("UTC") for p in months]


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    usable = df.dropna(subset=FEATURES + ["next_up", "next_open", "next_close"]).copy()
    usable = usable[usable.index >= "2023-01-01"]
    preds = []
    starts = month_starts(usable.index)
    for i, start in enumerate(starts):
        if start < pd.Timestamp("2024-01-01", tz="UTC"):
            continue
        end = starts[i + 1] if i + 1 < len(starts) else usable.index.max() + pd.Timedelta(minutes=15)
        train = usable[usable.index < start]
        test = usable[(usable.index >= start) & (usable.index < end)]
        if len(train) < 2000 or test.empty:
            continue
        model = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=180,
            min_samples_leaf=40,
            l2_regularization=0.1,
            random_state=42,
        )
        model.fit(train[FEATURES], train["next_up"].astype(int))
        proba = model.predict_proba(test[FEATURES])[:, 1]
        part = test[["next_up", "next_open", "next_high", "next_low", "next_close", "next_spread", "atr"]].copy()
        part["proba_up"] = proba
        part["pred_up"] = (proba >= 0.5).astype(int)
        preds.append(part)
        print(f"trained through {start.date()}  test_bars={len(test)}", flush=True)
    if not preds:
        raise RuntimeError("no walk-forward predictions")
    return pd.concat(preds).sort_index()


def backtest(pred: pd.DataFrame, min_conf: float) -> dict:
    trades = []
    equity = 10000.0
    peak = equity
    max_dd = 0.0
    for ts, row in pred.iterrows():
        conf = abs(row["proba_up"] - 0.5) * 2
        if conf < min_conf:
            continue
        side = 1 if row["proba_up"] >= 0.5 else -1
        spread = float(row["next_spread"]) if row["next_spread"] > 0 else SPREAD_FALLBACK
        entry = float(row["next_open"]) + (spread / 2 if side > 0 else -spread / 2)
        exit_px = float(row["next_close"]) - (spread / 2 if side > 0 else -spread / 2)
        pnl = (exit_px - entry) * side * USD_PER_PRICE
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100)
        trades.append(
            {
                "time": ts.isoformat(),
                "side": "BUY" if side > 0 else "SELL",
                "proba_up": round(float(row["proba_up"]), 4),
                "entry": round(entry, 2),
                "exit": round(exit_px, 2),
                "pnl": round(pnl, 2),
                "correct": int((side > 0 and row["next_up"] == 1) or (side < 0 and row["next_up"] == 0)),
            }
        )
    wins = sum(1 for t in trades if t["pnl"] > 0)
    n = len(trades)
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = -sum(t["pnl"] for t in trades if t["pnl"] < 0)
    return {
        "min_confidence": min_conf,
        "trades": n,
        "win_rate": round(100 * wins / n, 2) if n else 0.0,
        "direction_accuracy": round(100 * sum(t["correct"] for t in trades) / n, 2) if n else 0.0,
        "net_pnl": round(sum(t["pnl"] for t in trades), 2),
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss else None,
        "max_dd_pct": round(max_dd, 2),
        "end_equity": round(equity, 2),
        "trade_list": trades,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("loading GOLD history...", flush=True)
    m15 = to_m15(load_m1())
    frame = build_frame(m15)
    print(f"m15 bars={len(frame)} from {frame.index.min()} to {frame.index.max()}", flush=True)
    pred = walk_forward(frame)
    pred.to_csv(OUT / "walkforward_preds.csv")

    y = pred["next_up"].astype(int)
    hat = pred["pred_up"].astype(int)
    base_up = float(y.mean())
    overall = {
        "bars": int(len(pred)),
        "from": str(pred.index.min()),
        "to": str(pred.index.max()),
        "direction_accuracy": round(100 * accuracy_score(y, hat), 2),
        "always_up_accuracy": round(100 * max(base_up, 1 - base_up), 2),
        "up_rate": round(100 * base_up, 2),
    }
    # Confidence buckets
    buckets = []
    conf = (pred["proba_up"] - 0.5).abs() * 2
    for lo, hi in [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 1.01)]:
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        buckets.append(
            {
                "confidence": f"{lo:.1f}-{hi:.1f}",
                "bars": int(mask.sum()),
                "accuracy": round(100 * accuracy_score(y[mask], hat[mask]), 2),
            }
        )

    results = []
    chosen = None
    for thr in (0.0, 0.10, 0.20, 0.30, 0.40):
        bt = backtest(pred, thr)
        slim = {k: v for k, v in bt.items() if k != "trade_list"}
        results.append(slim)
        print(slim, flush=True)
        if bt["trades"] >= 80 and bt["net_pnl"] > 0 and (chosen is None or bt["net_pnl"] > chosen["net_pnl"]):
            chosen = bt

    # Fit final model on all completed history for live use.
    live = frame.dropna(subset=FEATURES + ["next_up"])
    live = live[live.index < live.index.max()]  # last row has no known next candle
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.06,
        max_iter=180,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42,
    )
    model.fit(live[FEATURES], live["next_up"].astype(int))
    import joblib

    joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "gold_m15_candle.joblib")

    summary = {
        "overall": overall,
        "confidence_buckets": buckets,
        "backtests": results,
        "chosen": None if chosen is None else {k: v for k, v in chosen.items() if k != "trade_list"},
        "lot": LOT,
        "usd_per_price": USD_PER_PRICE,
        "point": POINT,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    if chosen is not None:
        pd.DataFrame(chosen["trade_list"]).to_csv(OUT / "chosen_trades.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
