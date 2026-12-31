#!/usr/bin/env python3
"""Parse XM GOLD HCC history and backtest free gold M15 strategies."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HCC_DIR = Path(
    "/home/administrator/.mt5-xm/drive_c/Program Files/XM Global MT5/"
    "Bases/XMGlobal-MT5 5/history/GOLD"
)
OUT_DIR = Path("/home/administrator/Downloads/MT5-bot/reports")
DATA_DIR = Path("/home/administrator/Downloads/MT5-bot/data")
POINT = 0.01  # XM GOLD is quoted to 2 decimals
SPREAD_FALLBACK = 0.35


def read_hcc(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    rows = []
    i = 502
    n = len(raw)
    while i <= n - 60:
        t, o, h, l, c, tv, sp, rv = struct.unpack_from("<qddddqiq", raw, i)
        if (
            1_600_000_000 < t < 1_900_000_000
            and 500 < o < 10_000
            and h >= max(o, c)
            and l <= min(o, c)
            and h >= l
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
    # Daily summary bars sit at 00:00 with abnormally large tick volume.
    midnight = df["time"] % 86400 == 0
    vol_cut = df["tick_volume"].median() * 20
    df = df[~(midnight & (df["tick_volume"] > vol_cut))].copy()
    df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.reset_index(drop=True)


def load_m1() -> pd.DataFrame:
    frames = [read_hcc(p) for p in sorted(HCC_DIR.glob("*.hcc"))]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df


def to_m15(m1: pd.DataFrame) -> pd.DataFrame:
    x = m1.set_index("datetime")
    m15 = x.resample("15min").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "tick_volume": "sum",
            "spread": "median",
        }
    ).dropna()
    m15["spread_price"] = m15["spread"].clip(lower=1) * POINT
    m15.loc[m15["spread_price"] <= 0, "spread_price"] = SPREAD_FALLBACK
    return m15


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


@dataclass
class Trade:
    entry_time: str
    exit_time: str
    side: str
    entry: float
    exit: float
    pnl: float
    reason: str


@dataclass
class Result:
    name: str
    source: str
    trades: int
    wins: int
    losses: int
    win_rate: float
    net_pnl: float
    profit_factor: float
    max_dd: float
    avg_win: float
    avg_loss: float
    expectancy: float
    notes: str


def simulate(df: pd.DataFrame, signals: pd.Series, sl: pd.Series, tp: pd.Series, name: str, source: str, notes: str) -> tuple[Result, list[Trade]]:
    trades: list[Trade] = []
    i = 1
    n = len(df)
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    times = df.index
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    spreads = df["spread_price"].to_numpy()
    sig = signals.to_numpy()
    slv = sl.to_numpy()
    tpv = tp.to_numpy()

    while i < n - 1:
        side = sig[i]
        if side == 0 or math.isnan(slv[i]) or math.isnan(tpv[i]) or slv[i] <= 0 or tpv[i] <= 0:
            i += 1
            continue
        # Enter next bar open, paying half spread.
        entry_i = i + 1
        spread = spreads[entry_i] if spreads[entry_i] > 0 else SPREAD_FALLBACK
        if side > 0:
            entry = opens[entry_i] + spread / 2
            stop = entry - slv[i]
            target = entry + tpv[i]
        else:
            entry = opens[entry_i] - spread / 2
            stop = entry + slv[i]
            target = entry - tpv[i]
        exit_price = None
        reason = "eod"
        exit_i = n - 1
        for j in range(entry_i, n):
            if side > 0:
                hit_sl = lows[j] <= stop
                hit_tp = highs[j] >= target
            else:
                hit_sl = highs[j] >= stop
                hit_tp = lows[j] <= target
            if hit_sl and hit_tp:
                # Conservative: assume stop first on the same bar.
                exit_price = stop
                reason = "sl"
                exit_i = j
                break
            if hit_sl:
                exit_price = stop
                reason = "sl"
                exit_i = j
                break
            if hit_tp:
                exit_price = target
                reason = "tp"
                exit_i = j
                break
        if exit_price is None:
            exit_price = closes[-1]
            exit_i = n - 1
        pnl = (exit_price - entry) if side > 0 else (entry - exit_price)
        # 0.01 lot gold: $1 move = $1 PnL on XM standard? Use $1 per $1 price for 0.01 lot (1 oz).
        trades.append(
            Trade(
                entry_time=str(times[entry_i]),
                exit_time=str(times[exit_i]),
                side="buy" if side > 0 else "sell",
                entry=round(float(entry), 2),
                exit=round(float(exit_price), 2),
                pnl=round(float(pnl), 2),
                reason=reason,
            )
        )
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        i = exit_i + 1

    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    result = Result(
        name=name,
        source=source,
        trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=round(100.0 * len(wins) / len(trades), 2) if trades else 0.0,
        net_pnl=round(sum(t.pnl for t in trades), 2),
        profit_factor=round(gross_win / gross_loss, 2) if gross_loss else (999.0 if gross_win else 0.0),
        max_dd=round(max_dd, 2),
        avg_win=round(float(np.mean(wins)), 2) if wins else 0.0,
        avg_loss=round(float(np.mean(losses)), 2) if losses else 0.0,
        expectancy=round(float(np.mean([t.pnl for t in trades])), 2) if trades else 0.0,
        notes=notes,
    )
    return result, trades


def prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = ema(out["close"], 20)
    out["ema34"] = ema(out["close"], 34)
    out["ema50"] = ema(out["close"], 50)
    out["ema89"] = ema(out["close"], 89)
    out["ema200"] = ema(out["close"], 200)
    out["rsi"] = rsi(out["close"], 14)
    out["atr"] = atr(out, 14)
    out["hour"] = out.index.hour
    return out


def signals_ema_rsi(df: pd.DataFrame, sl_pts=200, tp_pts=400, oversold=30, overbought=70, ema_period=200):
    ema_col = ema(df["close"], ema_period)
    rsi_col = df["rsi"]
    sig = pd.Series(0, index=df.index)
    buy = (df["close"].shift(1) > ema_col.shift(1)) & (rsi_col.shift(2) < oversold) & (rsi_col.shift(1) >= oversold)
    sell = (df["close"].shift(1) < ema_col.shift(1)) & (rsi_col.shift(2) > overbought) & (rsi_col.shift(1) <= overbought)
    sig[buy] = 1
    sig[sell] = -1
    sl = pd.Series(sl_pts * POINT, index=df.index)
    tp = pd.Series(tp_pts * POINT, index=df.index)
    return sig, sl, tp


def signals_ma_cross(df: pd.DataFrame, sl_atr=1.5, tp_atr=2.0):
    fast = df["ema20"]
    slow = df["ema50"]
    sig = pd.Series(0, index=df.index)
    buy = (fast.shift(2) <= slow.shift(2)) & (fast.shift(1) > slow.shift(1))
    sell = (fast.shift(2) >= slow.shift(2)) & (fast.shift(1) < slow.shift(1))
    sig[buy] = 1
    sig[sell] = -1
    sl = df["atr"] * sl_atr
    tp = df["atr"] * tp_atr
    return sig, sl, tp


def signals_fvg(df: pd.DataFrame):
    sig = pd.Series(0, index=df.index)
    sl = pd.Series(np.nan, index=df.index)
    tp = pd.Series(np.nan, index=df.index)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()
    atrs = df["atr"].to_numpy()
    ema50 = df["ema50"].to_numpy()
    ema200 = df["ema200"].to_numpy()
    hours = df["hour"].to_numpy()
    n = len(df)
    for i in range(5, n - 1):
        if hours[i] not in list(range(7, 10)) + list(range(12, 16)):
            continue
        # Bullish FVG: low[i] > high[i-2]
        bull = lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= 0.25
        bear = highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= 0.25
        if not bull and not bear:
            continue
        body = abs(closes[i - 1] - opens[i - 1])
        if atrs[i] <= 0 or body < 0.6 * atrs[i]:
            continue
        if bull and ema50[i] > ema200[i] and closes[i] > ema50[i]:
            gap = lows[i] - highs[i - 2]
            sig.iloc[i] = 1
            sl.iloc[i] = gap + 3.0
            tp.iloc[i] = (gap + 3.0) * 1.5
        elif bear and ema50[i] < ema200[i] and closes[i] < ema50[i]:
            gap = lows[i - 2] - highs[i]
            sig.iloc[i] = -1
            sl.iloc[i] = gap + 3.0
            tp.iloc[i] = (gap + 3.0) * 1.5
    return sig, sl, tp


def signals_smc(df: pd.DataFrame, lookback=5):
    sig = pd.Series(0, index=df.index)
    sl = pd.Series(np.nan, index=df.index)
    tp = pd.Series(np.nan, index=df.index)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()
    atrs = df["atr"].to_numpy()
    ema50 = df["ema50"].to_numpy()
    n = len(df)
    last_sh = np.nan
    last_slw = np.nan
    pending = None
    for i in range(lookback * 2 + 2, n - 1):
        # confirmed swing at i-lookback
        c = i - lookback
        window_h = highs[c - lookback : c + lookback + 1]
        window_l = lows[c - lookback : c + lookback + 1]
        if highs[c] == window_h.max():
            last_sh = highs[c]
        if lows[c] == window_l.min():
            last_slw = lows[c]
        if pending is not None:
            side, ob_high, ob_low, sweep_ext, expire = pending
            if i > expire:
                pending = None
            else:
                rng = highs[i] - lows[i]
                if side > 0 and closes[i] > ob_high and rng >= 0.3 * atrs[i]:
                    stop = (closes[i] - (sweep_ext - 0.1 * atrs[i]))
                    if stop >= 0.5 * atrs[i]:
                        sig.iloc[i] = 1
                        sl.iloc[i] = stop
                        tp.iloc[i] = stop * 2.0
                    pending = None
                    continue
                if side < 0 and closes[i] < ob_low and rng >= 0.3 * atrs[i]:
                    stop = ((sweep_ext + 0.1 * atrs[i]) - closes[i])
                    if stop >= 0.5 * atrs[i]:
                        sig.iloc[i] = -1
                        sl.iloc[i] = stop
                        tp.iloc[i] = stop * 2.0
                    pending = None
                    continue
        if math.isnan(last_sh) or math.isnan(last_slw) or atrs[i] <= 0:
            continue
        # sweep low, close back above, H1 proxy = ema50 on M15*4 ~ use ema50 rising
        if lows[i] < last_slw - 0.15 * atrs[i] and closes[i] > last_slw and closes[i] > ema50[i]:
            pending = (1, max(opens[i], closes[i]), min(opens[i], closes[i]), lows[i], i + 3)
        elif highs[i] > last_sh + 0.15 * atrs[i] and closes[i] < last_sh and closes[i] < ema50[i]:
            pending = (-1, max(opens[i], closes[i]), min(opens[i], closes[i]), highs[i], i + 3)
    return sig, sl, tp


def signals_breakout(df: pd.DataFrame, lookback=20):
    sig = pd.Series(0, index=df.index)
    hh = df["high"].shift(1).rolling(lookback).max()
    ll = df["low"].shift(1).rolling(lookback).min()
    buy = (df["close"].shift(1) > hh.shift(1)) & (df["ema20"].shift(1) > df["ema50"].shift(1))
    sell = (df["close"].shift(1) < ll.shift(1)) & (df["ema20"].shift(1) < df["ema50"].shift(1))
    sig[buy] = 1
    sig[sell] = -1
    sl = df["atr"] * 1.2
    tp = sl * 1.8
    return sig, sl, tp


def signals_rsi_reversion_tight(df: pd.DataFrame):
    """High win-rate candidate: fade RSI extremes with small TP and wider SL."""
    sig = pd.Series(0, index=df.index)
    buy = (df["rsi"].shift(1) < 25) & (df["close"].shift(1) > df["ema200"].shift(1))
    sell = (df["rsi"].shift(1) > 75) & (df["close"].shift(1) < df["ema200"].shift(1))
    sig[buy] = 1
    sig[sell] = -1
    sl = pd.Series(4.0, index=df.index)  # $4 stop
    tp = pd.Series(1.5, index=df.index)  # $1.50 target
    return sig, sl, tp


def signals_london_pullback(df: pd.DataFrame):
    sig = pd.Series(0, index=df.index)
    hour = df["hour"]
    buy = (
        hour.isin([7, 8, 9])
        & (df["ema34"] > df["ema89"])
        & (df["low"] <= df["ema34"])
        & (df["close"] > df["ema34"])
        & (df["close"] > df["open"])
    )
    sell = (
        hour.isin([7, 8, 9])
        & (df["ema34"] < df["ema89"])
        & (df["high"] >= df["ema34"])
        & (df["close"] < df["ema34"])
        & (df["close"] < df["open"])
    )
    sig[buy.shift(1).fillna(False)] = 1
    sig[sell.shift(1).fillna(False)] = -1
    sl = df["atr"] * 1.0
    tp = df["atr"] * 0.6
    return sig, sl, tp


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading GOLD M1 history...")
    m1 = load_m1()
    print("M1 bars", len(m1), "from", m1["datetime"].iloc[0], "to", m1["datetime"].iloc[-1])
    m15 = to_m15(m1)
    print("M15 bars", len(m15), "from", m15.index[0], "to", m15.index[-1])
    m15.to_csv(DATA_DIR / "gold_m15.csv")
    df = prep(m15)
    # Use 2024-01-01 through last complete day for a multi-year test.
    df = df[df.index >= "2024-01-01"]
    print("Test window", df.index[0], "->", df.index[-1], "bars", len(df))

    jobs = [
        ("EMA RSI Crossback (free MQL5 EA)", "mql5.com/code/81602", "Default SL 200 / TP 400 points, EMA200 + RSI 30/70", signals_ema_rsi(df)),
        ("EMA RSI Crossback tight TP", "mql5.com/code/81602 variant", "Same entries, SL 400 / TP 150 points to chase win rate", signals_ema_rsi(df, sl_pts=400, tp_pts=150)),
        ("MA Crossover Gold EMA20/50", "mql5.com/code/79234", "EMA20/50 cross, SL 1.5 ATR, TP 2.0 ATR", signals_ma_cross(df)),
        ("FvgGold-style FVG killzone", "github.com/foeed/FvgGold-EA", "M15 FVG + H1-style EMA bias + London/NY hours, RR 1.5", signals_fvg(df)),
        ("SMC Gold sweep + confirmation", "mql5.com/code/77639", "Liquidity sweep, confirmation close, RR 2.0", signals_smc(df)),
        ("Adaptive Gold Donchian breakout", "mql5.com/code/79872", "20-bar breakout with EMA trend, ATR stops", signals_breakout(df)),
        ("RSI fade tight target", "high win-rate mean reversion", "RSI 25/75 with trend filter, TP $1.50 / SL $4.00", signals_rsi_reversion_tight(df)),
        ("London EMA pullback small TP", "CLMCA-style pullback", "London hours, EMA34/89 pullback, TP 0.6 ATR / SL 1.0 ATR", signals_london_pullback(df)),
    ]

    results = []
    all_trades = {}
    for name, source, notes, (sig, sl, tp) in jobs:
        result, trades = simulate(df, sig, sl, tp, name, source, notes)
        results.append(asdict(result))
        all_trades[name] = [asdict(t) for t in trades[:20]]
        print(
            f"{name}: trades={result.trades} WR={result.win_rate}% PF={result.profit_factor} "
            f"PnL={result.net_pnl} DD={result.max_dd}"
        )

    payload = {
        "symbol": "GOLD",
        "broker": "XMGlobal-MT5 5",
        "timeframe": "M15",
        "from": str(df.index[0]),
        "to": str(df.index[-1]),
        "bars": int(len(df)),
        "spread_model": "XM HCC median spread, applied on entry",
        "lot": "0.01 lot, $1 PnL per $1 gold move",
        "results": results,
        "sample_trades": all_trades,
    }
    (OUT_DIR / "gold_m15_backtest.json").write_text(json.dumps(payload, indent=2))
    print("Wrote", OUT_DIR / "gold_m15_backtest.json")


if __name__ == "__main__":
    main()
