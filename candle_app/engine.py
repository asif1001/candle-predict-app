#!/usr/bin/env python3
"""Load pair history, predict the next M5/M15 candle, and retrain from feedback."""

from __future__ import annotations

import json
import sqlite3
import struct
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path("/home/administrator/Downloads/MT5-bot")
sys.path.insert(0, str(ROOT / "ai"))
from gold_candle_ai import FEATURES, build_frame  # noqa: E402

HISTORY = Path(
    "/home/administrator/.mt5-xm/drive_c/Program Files/XM Global MT5/"
    "Bases/XMGlobal-MT5 5/history"
)
APP_DIR = ROOT / "candle_app"
DB_PATH = APP_DIR / "data" / "predictions.db"
MODEL_DIR = APP_DIR / "models"
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "GOLD"]
TIMEFRAMES = {"M5": "5min", "M15": "15min"}
TRAIN_BARS = 30000

_lock = threading.Lock()
_m1_cache: dict[str, pd.DataFrame] = {}
_frame_cache: dict[tuple[str, str], pd.DataFrame] = {}
_model_cache: dict[tuple[str, str], HistGradientBoostingClassifier] = {}


def read_hcc(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    rows = []
    i = 502
    n = len(raw)
    while i <= n - 60:
        t, o, h, l, c, tv, sp, rv = struct.unpack_from("<qddddqiq", raw, i)
        if (
            1_600_000_000 < t < 1_900_000_000
            and o > 0
            and l > 0
            and h >= max(o, c)
            and l <= min(o, c)
            and h >= l
            and h / l < 1.05
        ):
            rows.append((t, o, h, l, c, tv, sp, rv))
            i += 60
            continue
        i += 1
    df = pd.DataFrame(
        rows, columns=["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
    )
    if df.empty:
        return df
    df = df.drop_duplicates("time").sort_values("time")
    midnight = df["time"] % 86400 == 0
    vol_cut = df["tick_volume"].median() * 20
    df = df[~(midnight & (df["tick_volume"] > vol_cut))].copy()
    df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.reset_index(drop=True)


def load_m1(symbol: str) -> pd.DataFrame:
    if symbol in _m1_cache:
        return _m1_cache[symbol]
    folder = HISTORY / symbol
    files = sorted(folder.glob("*.hcc"))
    if not files:
        raise FileNotFoundError(f"No MT5 history for {symbol}")
    m1 = pd.concat([read_hcc(p) for p in files], ignore_index=True)
    m1 = m1.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    _m1_cache[symbol] = m1
    return m1


def load_frame(symbol: str, timeframe: str) -> pd.DataFrame:
    key = (symbol, timeframe)
    if key in _frame_cache:
        return _frame_cache[key]
    rule = TIMEFRAMES[timeframe]
    m1 = load_m1(symbol).set_index("datetime")
    bars = m1.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "tick_volume": "sum",
            "spread": "median",
        }
    ).dropna()
    bars["spread_price"] = bars["spread"].clip(lower=0)
    median = bars["close"].rolling(96, min_periods=20).median()
    sane = (
        (bars[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (bars["high"] / bars["low"] < 1.05)
        & ((bars["close"] / median - 1).abs() < 0.08)
    )
    frame = build_frame(bars[sane].copy())
    _frame_cache[key] = frame
    return frame


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.06,
        max_iter=160,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42,
    )


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            bar_time TEXT NOT NULL,
            close REAL NOT NULL,
            proba_up REAL NOT NULL,
            proba_down REAL NOT NULL,
            prediction TEXT NOT NULL,
            features_json TEXT NOT NULL,
            status TEXT NOT NULL,
            actual TEXT,
            correct INTEGER,
            grade_source TEXT
        )
        """
    )
    conn.commit()
    return conn


def feedback_rows(symbol: str, timeframe: str) -> pd.DataFrame:
    conn = connect()
    rows = conn.execute(
        """
        SELECT features_json, actual FROM predictions
        WHERE symbol=? AND timeframe=? AND status='graded' AND actual IN ('UP','DOWN')
        """,
        (symbol, timeframe),
    ).fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame(columns=FEATURES + ["next_up"])
    records = []
    for row in rows:
        feat = json.loads(row["features_json"])
        feat["next_up"] = 1 if row["actual"] == "UP" else 0
        records.append(feat)
    return pd.DataFrame(records)


def train(symbol: str, timeframe: str) -> HistGradientBoostingClassifier:
    frame = load_frame(symbol, timeframe)
    labeled = frame.dropna(subset=FEATURES + ["next_up"]).copy()
    labeled = labeled[labeled.index < frame.dropna(subset=FEATURES).index.max()]
    labeled = labeled.tail(TRAIN_BARS)
    extra = feedback_rows(symbol, timeframe)
    x = labeled[FEATURES]
    y = labeled["next_up"].astype(int)
    weights = pd.Series(1.0, index=labeled.index)
    if not extra.empty:
        x = pd.concat([x, extra[FEATURES]], ignore_index=True)
        y = pd.concat([y, extra["next_up"].astype(int)], ignore_index=True)
        weights = pd.concat([weights.reset_index(drop=True), pd.Series([8.0] * len(extra))], ignore_index=True)
    model = make_model()
    model.fit(x, y, sample_weight=weights)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _model_cache[(symbol, timeframe)] = model
    return model


def get_model(symbol: str, timeframe: str) -> HistGradientBoostingClassifier:
    key = (symbol, timeframe)
    if key not in _model_cache:
        train(symbol, timeframe)
    return _model_cache[key]


def predict(symbol: str, timeframe: str) -> dict:
    if symbol not in PAIRS:
        raise ValueError("Unknown pair")
    if timeframe not in TIMEFRAMES:
        raise ValueError("Unknown timeframe")
    with _lock:
        frame = load_frame(symbol, timeframe)
        usable = frame.dropna(subset=FEATURES)
        row = usable.iloc[-1]
        model = get_model(symbol, timeframe)
        proba_up = float(model.predict_proba(pd.DataFrame([row[FEATURES]]))[0, 1])
    proba_down = 1.0 - proba_up
    prediction = "UP" if proba_up >= 0.5 else "DOWN"
    features = {name: float(row[name]) for name in FEATURES}
    conn = connect()
    cur = conn.execute(
        """
        INSERT INTO predictions (
            created_at, symbol, timeframe, bar_time, close, proba_up, proba_down,
            prediction, features_json, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            symbol,
            timeframe,
            str(usable.index[-1]),
            float(row["close"]),
            proba_up,
            proba_down,
            prediction,
            json.dumps(features),
        ),
    )
    conn.commit()
    pred_id = int(cur.lastrowid)
    conn.close()
    return {
        "id": pred_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "bar_time": str(usable.index[-1]),
        "close": round(float(row["close"]), 5),
        "up_pct": round(proba_up * 100, 2),
        "down_pct": round(proba_down * 100, 2),
        "prediction": prediction,
        "feedback_count": graded_count(symbol, timeframe),
    }


def grade(pred_id: int, actual: str, source: str) -> dict:
    actual = actual.upper()
    if actual not in {"UP", "DOWN"}:
        raise ValueError("Actual direction must be UP or DOWN")
    conn = connect()
    row = conn.execute("SELECT * FROM predictions WHERE id=?", (pred_id,)).fetchone()
    if row is None:
        conn.close()
        raise ValueError("Prediction not found")
    correct = int(row["prediction"] == actual)
    conn.execute(
        """
        UPDATE predictions
        SET status='graded', actual=?, correct=?, grade_source=?
        WHERE id=?
        """,
        (actual, correct, source, pred_id),
    )
    conn.commit()
    symbol = row["symbol"]
    timeframe = row["timeframe"]
    conn.close()
    with _lock:
        train(symbol, timeframe)
    return stats(symbol, timeframe)


def mark_wrong(pred_id: int) -> dict:
    conn = connect()
    row = conn.execute("SELECT prediction FROM predictions WHERE id=?", (pred_id,)).fetchone()
    conn.close()
    if row is None:
        raise ValueError("Prediction not found")
    actual = "DOWN" if row["prediction"] == "UP" else "UP"
    return grade(pred_id, actual, "user_wrong")


def mark_right(pred_id: int) -> dict:
    conn = connect()
    row = conn.execute("SELECT prediction FROM predictions WHERE id=?", (pred_id,)).fetchone()
    conn.close()
    if row is None:
        raise ValueError("Prediction not found")
    return grade(pred_id, row["prediction"], "user_right")


def check_closed_candle(pred_id: int) -> dict:
    conn = connect()
    row = conn.execute("SELECT * FROM predictions WHERE id=?", (pred_id,)).fetchone()
    conn.close()
    if row is None:
        raise ValueError("Prediction not found")
    frame = load_frame(row["symbol"], row["timeframe"])
    bar_time = pd.Timestamp(row["bar_time"])
    later = frame[frame.index > bar_time]
    if later.empty:
        return {"ready": False, "message": "The next candle is not in history yet. Mark right or wrong yourself."}
    nxt = later.iloc[0]
    actual = "UP" if float(nxt["close"]) > float(nxt["open"]) else "DOWN"
    result = grade(pred_id, actual, "closed_candle")
    result["ready"] = True
    result["actual"] = actual
    result["next_bar_time"] = str(later.index[0])
    return result


def graded_count(symbol: str | None = None, timeframe: str | None = None) -> int:
    conn = connect()
    sql = "SELECT COUNT(*) AS n FROM predictions WHERE status='graded'"
    args: list = []
    if symbol:
        sql += " AND symbol=?"
        args.append(symbol)
    if timeframe:
        sql += " AND timeframe=?"
        args.append(timeframe)
    n = int(conn.execute(sql, args).fetchone()["n"])
    conn.close()
    return n


def stats(symbol: str | None = None, timeframe: str | None = None) -> dict:
    conn = connect()
    sql = "SELECT correct FROM predictions WHERE status='graded'"
    args: list = []
    if symbol:
        sql += " AND symbol=?"
        args.append(symbol)
    if timeframe:
        sql += " AND timeframe=?"
        args.append(timeframe)
    rows = conn.execute(sql, args).fetchall()
    conn.close()
    n = len(rows)
    wins = sum(int(r["correct"]) for r in rows)
    return {
        "graded": n,
        "correct": wins,
        "accuracy": round(100 * wins / n, 2) if n else None,
    }


def recent(limit: int = 12) -> list[dict]:
    conn = connect()
    rows = conn.execute(
        """
        SELECT id, created_at, symbol, timeframe, bar_time, close, proba_up, proba_down,
               prediction, status, actual, correct, grade_source
        FROM predictions ORDER BY id DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    out = []
    for row in rows:
        item = dict(row)
        item["up_pct"] = round(float(item.pop("proba_up")) * 100, 2)
        item["down_pct"] = round(float(item.pop("proba_down")) * 100, 2)
        out.append(item)
    return out
