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

from strategy import Settings, check_signal, features, trail_line

S = Settings()

# تكاليف واقعية: الأسهم الصغيرة ما تنفذ بالسعر المثالي
SLIP = 0.0015        # 0.15% انزلاق بكل اتجاه (دخول وخروج)
STOP_SLIP = 0.003    # الوقف ينفذ أسوأ: 0.3% إضافية (أمر الوقف يصير أمر سوق)
LIMIT_PCT = 0.003    # أمر الدخول محدد السعر: أعلى من الإشارة بـ 0.3% كحد أقصى


def simulate_day(symbol: str, day: pd.DataFrame, s: Settings = S, costs: bool = True, ctx_fn=None) -> list:
    """
    محاكاة يوم واحد بنفس منطق البوت الحي:
    - الدخول بأمر محدد السعر (ما ينفذ إذا السعر طار فوق الحد)
    - نقل الوقف لسعر الدخول عند 1R
    - إذا الوقف والهدف بنفس الشمعة نحسبها وقف (افتراض متحفظ)
    """
    slip = SLIP if costs else 0.0
    sslip = STOP_SLIP if costs else 0.0
    trades, orb_taken, pos = [], False, None
    ny_t = day.index.tz_convert("America/New_York").time

    def close_pos(exit_price, how, extra=0.0):
        nonlocal pos
        px = exit_price * (1 - slip - extra)
        trades.append({**pos, "exit": round(px, 4), "how": how})
        pos = None

    def manage(bar, upto):
        if bar["low"] <= pos["stop"]:
            close_pos(min(pos["stop"], float(bar["open"])), "وقف" if pos["stop"] < pos["entry"] else "تعادل", sslip)
        elif bar["high"] >= pos["target"]:
            close_pos(pos["target"], "هدف")
        elif s.exit_mode in ("vwap", "ema9") and float(bar["close"]) < trail_line(upto, s.exit_mode):
            close_pos(float(bar["close"]), "كسر الخط المتحرك")  # الزخم انتهى
        elif s.breakeven_r and bar["high"] >= pos["entry"] + s.breakeven_r * pos["risk"]:
            pos["stop"] = max(pos["stop"], pos["entry"])

    for i in range(2, len(day)):
        bar = day.iloc[i]
        if pos:
            if ny_t[i] >= s.flatten_at:
                close_pos(float(bar["open"]), "إغلاق")
            else:
                manage(bar, day.iloc[:i + 1])
            continue
        if ny_t[i] >= s.flatten_at:
            break
        sig = check_signal(symbol, day.iloc[:i], s, orb_already_taken=orb_taken)
        if not sig:
            continue
        ctx = ctx_fn(symbol, day.index[i - 1]) if ctx_fn is not None else None
        if ctx is not None and ctx.get("rvol", 99) < s.min_rvol:
            continue  # الحجم النسبي لحظة الإشارة (بدون النظر للمستقبل) أقل من المطلوب
        limit = sig.entry * (1 + LIMIT_PCT)
        if float(bar["open"]) <= limit:
            fill = float(bar["open"])
        elif float(bar["low"]) <= limit:
            fill = limit
        else:
            continue  # السعر هرب — الأمر المحدد ما تنفذ
        fill *= (1 + slip)
        if fill <= sig.stop:
            continue
        pos = {"symbol": symbol, "date": day.index[i].date(), "setup": sig.setup,
               "entry": round(fill, 4), "stop": sig.stop, "stop0": sig.stop, "target": sig.target,
               "risk": fill - sig.stop}
        if ctx is not None:  # نسجل وصف لحظة الدخول عشان التدريب
            pos.update({f"f_{k}": v for k, v in features(day.iloc[:i], sig, ctx).items()})
        orb_taken |= sig.setup == "ORB"
        manage(bar, day.iloc[:i + 1])  # الشمعة نفسها ممكن تضرب الوقف/الهدف
    if pos:
        close_pos(float(day["close"].iloc[-1]), "إغلاق")
    return trades


def run_backtest(bars_by_symbol: dict, s: Settings = S, costs: bool = True, ctx_fn=None) -> pd.DataFrame:
    trades = []
    for sym, df in bars_by_symbol.items():
        local = df.index.tz_convert("America/New_York")
        df = df[(local.time >= pd.Timestamp("09:30").time()) & (local.time < pd.Timestamp("16:00").time())]
        for _, day in df.groupby(df.index.tz_convert("America/New_York").date):
            trades += simulate_day(sym, day, s, costs, ctx_fn)
    t = pd.DataFrame(trades)
    if t.empty:
        return t
    t["R"] = (t["exit"] - t["entry"]) / (t["entry"] - t["stop0"])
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


# ------------------------------------------------------------------ نسخة البحث
def simulate_sip_day(symbol: str, day: pd.DataFrame, daily_atr: float, stop_atr: float = 0.10,
                     costs: bool = True) -> list:
    """
    اختراق أول 5 دقايق على الأسهم النشطة (Zarattini, Barbon & Aziz 2024) — شراء فقط:
    - إذا شمعة 9:30 خضراء: أمر شراء عند قمتها (Stop order)
    - الوقف = الدخول - 10% من ATR اليومي (14 يوم)
    - ما فيه هدف: نطلع عند الإغلاق أو الوقف
    """
    if len(day) < 3 or daily_atr <= 0:
        return []
    # أسهم سيولتها عالية (متوسط حجم > مليون): انزلاق أقل من الأسهم الصغيرة
    slip = 0.0005 if costs else 0.0
    sslip = 0.001 if costs else 0.0
    first = day.iloc[0]
    if float(first["close"]) <= float(first["open"]):
        return []
    trigger = float(first["high"])
    ny_t = day.index.tz_convert("America/New_York").time
    pos = None
    for i in range(1, len(day)):
        bar = day.iloc[i]
        if pos is None:
            if ny_t[i] >= pd.Timestamp("15:55").time():
                return []
            if float(bar["high"]) >= trigger:
                fill = max(trigger, float(bar["open"])) * (1 + slip)
                stop = fill - stop_atr * daily_atr
                pos = {"symbol": symbol, "date": day.index[i].date(), "setup": "SIP_ORB5",
                       "entry": round(fill, 4), "stop": stop, "stop0": stop, "target": None, "risk": fill - stop}
                if float(bar["low"]) <= stop:
                    return [{**pos, "exit": round(min(stop, float(bar["close"])) * (1 - slip - sslip), 4), "how": "وقف"}]
            continue
        if float(bar["low"]) <= pos["stop"]:
            return [{**pos, "exit": round(min(pos["stop"], float(bar["open"])) * (1 - slip - sslip), 4), "how": "وقف"}]
        if ny_t[i] >= pd.Timestamp("15:55").time():
            return [{**pos, "exit": round(float(bar["open"]) * (1 - slip), 4), "how": "إغلاق"}]
    if pos:
        return [{**pos, "exit": round(float(day["close"].iloc[-1]) * (1 - slip), 4), "how": "إغلاق"}]
    return []
