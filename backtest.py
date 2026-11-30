"""
اختبار الاستراتيجية على بيانات تاريخية قبل ما تخاطر بريال.

    python backtest.py SOUN 2026-09-01 2026-11-28
    python backtest.py SOUN,RGTI,IONQ 2026-09-01 2026-11-28

النتيجة بوحدة R (R = المبلغ اللي خاطرت فيه بالصفقة).
+0.3R بالمتوسط وفوق = إشارة كويسة.  تحت الصفر = الاستراتيجية خسرانة على هالسهم.
ملاحظة: لو الوقف والهدف انضربوا بنفس الشمعة نحسبها خسارة (افتراض متحفظ).
"""
import os
import sys
from datetime import datetime

import pandas as pd

from strategy import Settings, check_signal

S = Settings()


def simulate_day(symbol: str, day: pd.DataFrame, s: Settings = S) -> list:
    trades, orb_taken, pos = [], False, None
    ny_t = day.index.tz_convert("America/New_York").time
    for i in range(4, len(day)):
        bar = day.iloc[i]
        if pos:
            if bar["low"] <= pos["stop"]:
                trades.append({**pos, "exit": pos["stop"]}); pos = None
            elif bar["high"] >= pos["target"]:
                trades.append({**pos, "exit": pos["target"]}); pos = None
            elif ny_t[i] >= s.flatten_at:
                trades.append({**pos, "exit": float(bar["open"])}); pos = None
            continue
        if ny_t[i] >= s.flatten_at:
            break
        sig = check_signal(symbol, day.iloc[:i], s, orb_already_taken=orb_taken)
        if sig:
            entry = float(bar["open"])  # الدخول مع افتتاح الشمعة التالية
            if entry <= sig.stop:
                continue
            pos = {"symbol": symbol, "date": day.index[i].date(), "setup": sig.setup,
                   "entry": entry, "stop": sig.stop, "target": sig.target}
            orb_taken |= sig.setup == "ORB"
            # الشمعة نفسها ممكن تضرب الوقف/الهدف
            if bar["low"] <= pos["stop"]:
                trades.append({**pos, "exit": pos["stop"]}); pos = None
            elif bar["high"] >= pos["target"]:
                trades.append({**pos, "exit": pos["target"]}); pos = None
    if pos:
        trades.append({**pos, "exit": float(day["close"].iloc[-1])})
    return trades


def run_backtest(bars_by_symbol: dict, s: Settings = S) -> pd.DataFrame:
    trades = []
    for sym, df in bars_by_symbol.items():
        local = df.index.tz_convert("America/New_York")
        df = df[(local.time >= pd.Timestamp("09:30").time()) & (local.time < pd.Timestamp("16:00").time())]
        for _, day in df.groupby(df.index.tz_convert("America/New_York").date):
            trades += simulate_day(sym, day, s)
    t = pd.DataFrame(trades)
    if t.empty:
        return t
    t["R"] = (t["exit"] - t["entry"]) / (t["entry"] - t["stop"])
    return t


def report(t: pd.DataFrame):
    if t.empty:
        print("ما طلعت ولا صفقة بهالفترة."); return
    print(t[["date", "symbol", "setup", "entry", "stop", "target", "exit", "R"]].round(2).to_string(index=False))
    print("\n================ الملخص ================")
    for name, g in [("الكل", t)] + list(t.groupby("setup")):
        print(f"{name:14} صفقات={len(g):3}  نسبة الربح={(g['R'] > 0).mean():5.0%}  "
              f"متوسط={g['R'].mean():+.2f}R  المجموع={g['R'].sum():+.1f}R")


def fetch(symbols, start, end) -> dict:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    c = StockHistoricalDataClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"])
    df = c.get_stock_bars(StockBarsRequest(
        symbol_or_symbols=symbols, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=datetime.fromisoformat(start), end=datetime.fromisoformat(end))).df
    return {s: df.xs(s, level="symbol") for s in symbols if s in df.index.get_level_values(0)}


def gate(bars: pd.DataFrame, symbol: str, base: Settings = S):
    """يجرب كل الأهداف على تاريخ السهم ويرجع (أفضل هدف، متوسط R) أو (None, 0) = ممنوع."""
    from dataclasses import replace
    from strategy import TARGET_VARIANTS, pick_target
    res = {}
    for orb_m, rr in TARGET_VARIANTS:
        t = run_backtest({symbol: bars}, replace(base, orb_target_mult=orb_m, pullback_rr=rr))
        res[(orb_m, rr)] = list(t["R"]) if not t.empty else []
    return pick_target(res)


if __name__ == "__main__":
    syms = [x.strip().upper() for x in sys.argv[1].split(",")]
    data = fetch(syms, sys.argv[2], sys.argv[3])
    report(run_backtest(data))
    print("\n=========== قرار البوت لكل سهم (فكرة StockEdge) ===========")
    for sym, df in data.items():
        best, avg = gate(df, sym)
        if best:
            print(f"{sym:6} ✅ مسموح — هدف الاختراق ×{best[0]} / هدف الارتداد {best[1]}R  (متوسط {avg:+.2f}R)")
        else:
            print(f"{sym:6} ⛔ ممنوع — ما له نتيجة موجبة تاريخياً")
