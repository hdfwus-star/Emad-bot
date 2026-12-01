"""
اختبار استراتيجيات حساب Trend is Your Friend (تيك توك) — على أكبر الأسهم الحلال سيولة + SPUS.
شراء فقط (البيع على المكشوف فيه إشكال شرعي). تكاليف الأسهم الكبيرة: 0.03% بكل اتجاه + 0.05% على الوقف.

  T1  ORB بشمعة تأكيد: نطاق أول 15 دقيقة → على 5 دقايق شمعة تقفل فوق القمة + شمعة خضراء ثانية تقفل فوقها
      → دخول، الوقف تحت شمعة الاختراق، الهدف 2R
  T1v نفسها + VWAP: السعر لازم فوق VWAP، والوقف تحت VWAP إذا كان أقرب
  T2  "الاستراتيجية الغبية": نطاق شمعة 9:30 (5 دقايق) → على الدقيقة اختراق بإغلاق يترك فجوة سعرية (FVG)
      → دخول لما يرجع السعر للفجوة، الوقف تحت أول شمعة في الفجوة، الهدف 2R
  T3  اختراق قمة الأسبوع اللي قبله على 30 دقيقة، الوقف تحت شمعة الاختراق، الهدف 2R، صفقتين بالأسبوع،
      ونتجاهل الأسبوع اللي يفتح بفجوة فوق القمة

الفترات: السنة الأولى والسنة الثانية منفصلة — الاستراتيجية لازم تربح في الاثنتين.
"""
import json
import os
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
SLIP, STOP_SLIP = 0.0003, 0.0005
DAYS = int(os.environ.get("TR_DAYS", "730"))


def _close(pos, px, how, extra=0.0):
    out = px * (1 - SLIP - extra)
    return {**pos, "exit": out, "how": how, "R": (out - pos["entry"]) / pos["risk0"]}


def _walk(pos, bars, start_i, last_t=time(15, 55)):
    """يدير صفقة شمعة شمعة: وقف (متحفظ: أول) ثم هدف ثم إغلاق آخر اليوم."""
    t = bars.index.tz_convert(NY).time
    for k in range(start_i, len(bars)):
        b = bars.iloc[k]
        if t[k] >= last_t:
            return _close(pos, float(b["open"]), "إغلاق")
        if b["low"] <= pos["stop"]:
            return _close(pos, min(pos["stop"], float(b["open"])), "وقف", STOP_SLIP)
        if b["high"] >= pos["target"]:
            return _close(pos, pos["target"], "هدف")
    return _close(pos, float(bars["close"].iloc[-1]), "إغلاق")


def vwap(bars):
    tp = (bars["high"] + bars["low"] + bars["close"]) / 3
    return (tp * bars["volume"]).cumsum() / bars["volume"].cumsum().replace(0, np.nan)


def t1(sym, day5: pd.DataFrame, use_vwap=False):
    """day5: شمعات 5 دقايق ليوم واحد (9:30 → 16:00)."""
    t = day5.index.tz_convert(NY).time
    rng = day5[[x < time(9, 45) for x in t]]
    if len(rng) < 3:
        return []
    hi = float(rng["high"].max())
    vw = vwap(day5)
    i = len(rng)
    while i < len(day5) - 1 and t[i] < time(15, 0):
        b = day5.iloc[i]
        if b["close"] > hi and (not use_vwap or b["close"] > vw.iloc[i]):
            c = day5.iloc[i + 1]
            if c["close"] > c["open"] and c["close"] > hi and (not use_vwap or c["close"] > vw.iloc[i + 1]):
                entry = float(c["close"]) * (1 + SLIP)
                stop = float(b["low"])
                if use_vwap and vw.iloc[i + 1] < entry:
                    stop = max(stop, float(vw.iloc[i + 1]) * 0.999) if vw.iloc[i + 1] > stop else stop
                if stop >= entry:
                    return []
                risk = entry - stop
                pos = {"symbol": sym, "date": day5.index[i].date(), "entry": entry, "stop": stop,
                       "target": entry + 2 * risk, "risk0": risk}
                return [_walk(pos, day5, i + 2)]
            i += 2
            continue
        i += 1
    return []


def t2(sym, day1: pd.DataFrame):
    """day1: شمعات دقيقة ليوم واحد."""
    t = day1.index.tz_convert(NY).time
    first = day1[[x < time(9, 35) for x in t]]
    if len(first) < 3:
        return []
    hi = float(first["high"].max())
    H, L, C = day1["high"].values, day1["low"].values, day1["close"].values
    n = len(day1)
    j = len(first)
    while j < n - 2 and t[j] < time(11, 0):
        if C[j] > hi:
            # فجوة سعرية صاعدة: قاع الشمعة k+1 فوق قمة الشمعة k-1، والشمعة k هي الاندفاع
            for k in range(max(j, 1), min(j + 3, n - 1)):
                if L[k + 1] > H[k - 1] and C[k] > hi:
                    top, stop = float(L[k + 1]), float(L[k - 1])
                    for m in range(k + 2, min(k + 32, n)):  # ننتظر الرجوع للفجوة 30 دقيقة
                        if t[m] >= time(15, 55):
                            break
                        if L[m] <= top:
                            entry = top * (1 + SLIP)
                            if L[m] <= stop or entry <= stop:
                                return [{"symbol": sym, "date": day1.index[m].date(), "entry": entry, "stop": stop,
                                         "target": entry, "risk0": max(entry - stop, 1e-6),
                                         "exit": stop * (1 - SLIP - STOP_SLIP), "how": "وقف",
                                         "R": (stop * (1 - SLIP - STOP_SLIP) - entry) / max(entry - stop, 1e-6)}]
                            risk = entry - stop
                            pos = {"symbol": sym, "date": day1.index[m].date(), "entry": entry, "stop": stop,
                                   "target": entry + 2 * risk, "risk0": risk}
                            return [_walk(pos, day1, m + 1)]
                    return []
            j += 1
            continue
        j += 1
    return []


def t3(sym, bars30: pd.DataFrame):
    """bars30: شمعات 30 دقيقة لكل الفترة. يمسك الصفقة لين الهدف أو الوقف أو نهاية الأسبوع."""
    if bars30.empty:
        return []
    loc = bars30.index.tz_convert(NY)
    wk = pd.Series(pd.Index(loc.tz_localize(None)).to_period("W-FRI"), index=bars30.index)
    weeks = wk.unique()
    out = []
    for w_prev, w in zip(weeks[:-1], weeks[1:]):
        prev = bars30[wk == w_prev]
        cur = bars30[wk == w]
        if prev.empty or cur.empty:
            continue
        hi = float(prev["high"].max())
        if float(cur["open"].iloc[0]) > hi:  # فتح بفجوة فوق القمة = نتجاهل
            continue
        tries, k = 0, 0
        while k < len(cur) - 1 and tries < 2:
            b = cur.iloc[k]
            if b["close"] > hi:
                entry = float(cur["open"].iloc[k + 1]) * (1 + SLIP)
                stop = float(b["low"])
                if stop >= entry:
                    k += 1
                    continue
                risk = entry - stop
                pos = {"symbol": sym, "date": cur.index[k].date(), "entry": entry, "stop": stop,
                       "target": entry + 2 * risk, "risk0": risk}
                res = None
                for m in range(k + 1, len(cur)):
                    bb = cur.iloc[m]
                    if bb["low"] <= stop:
                        res = _close(pos, min(stop, float(bb["open"])), "وقف", STOP_SLIP); break
                    if bb["high"] >= pos["target"]:
                        res = _close(pos, pos["target"], "هدف"); break
                if res is None:
                    res = _close(pos, float(cur["close"].iloc[-1]), "نهاية الأسبوع")
                    m = len(cur)
                out.append(res)
                tries += 1
                if res["how"] != "وقف":
                    break
                k = m + 1
                continue
            k += 1
    return out


# ------------------------------------------------------------------ البيانات والتقرير
def stats(t: pd.DataFrame) -> str:
    if t.empty:
        return "| — | — | — | — | — |"
    eq = t["R"].cumsum()
    return (f"| {len(t)} | {(t['R'] > 0).mean():.0%} | {t['R'].mean():+.2f}R | {t['R'].sum():+.1f}R | "
            f"{(eq - eq.cummax()).min():.1f}R |")


def run():
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.trading.client import TradingClient
    from guards import sec_shares_outstanding
    from halal import screen
    from scanner import universe
    k, s = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
    trading, data = TradingClient(k, s, paper=True), StockHistoricalDataClient(k, s)
    end = datetime.now(NY) - timedelta(minutes=20)
    start = end - timedelta(days=DAYS)

    def bars(syms, tf, a, b):
        for feed in (DataFeed.SIP, DataFeed.IEX):
            try:
                return data.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms, timeframe=tf, start=a, end=b,
                                                            feed=feed, adjustment="all")).df
            except Exception as e:
                last = e
        print("⚠️", last)
        return pd.DataFrame()

    # أكبر الأسهم سيولة → الفحص الشرعي → أول N متوافق
    syms = universe(trading)
    rec = []
    for i in range(0, len(syms), 1000):
        df = bars(syms[i:i + 1000], TimeFrame.Day, end - timedelta(days=30), end)
        if not df.empty:
            rec.append(df)
    r = pd.concat(rec).reset_index()
    r["dv"] = r["close"] * r["volume"]
    liq = r.groupby("symbol").agg(dv=("dv", "mean"), px=("close", "last"))
    liq = liq[liq["px"] > 20].sort_values("dv", ascending=False)
    picked = []
    for sym in liq.index[:150]:
        if screen(sym, float(liq.loc[sym, "px"]), sec_shares_outstanding(sym))["halal"]:
            picked.append(sym)
        if len(picked) >= int(os.environ.get("TR_N", "30")):
            break
    picked.append("SPUS")
    print("الأسهم:", picked, flush=True)

    res = {"T1": [], "T1v": [], "T2": [], "T3": []}
    for sym in picked:
        d5 = bars(sym, TimeFrame(5, TimeFrameUnit.Minute), start, end)
        d30 = bars(sym, TimeFrame(30, TimeFrameUnit.Minute), start, end)
        if not d5.empty:
            d5 = d5.xs(sym, level="symbol")
            d5 = d5[[time(9, 30) <= x < time(16, 0) for x in d5.index.tz_convert(NY).time]]
            for _, day in d5.groupby(d5.index.tz_convert(NY).date):
                res["T1"] += t1(sym, day)
                res["T1v"] += t1(sym, day, use_vwap=True)
        if not d30.empty:
            d30 = d30.xs(sym, level="symbol")
            d30 = d30[[time(9, 30) <= x < time(16, 0) for x in d30.index.tz_convert(NY).time]]
            res["T3"] += t3(sym, d30)
        # الدقيقة: شهر شهر عشان الحجم
        a = start
        while a < end:
            b = min(a + timedelta(days=31), end)
            d1 = bars(sym, TimeFrame.Minute, a, b)
            if not d1.empty:
                d1 = d1.xs(sym, level="symbol")
                d1 = d1[[time(9, 30) <= x < time(16, 0) for x in d1.index.tz_convert(NY).time]]
                for _, day in d1.groupby(d1.index.tz_convert(NY).date):
                    res["T2"] += t2(sym, day)
            a = b
        print(f"  {sym}: " + ", ".join(f"{k}={len(v)}" for k, v in res.items()), flush=True)

    names = {"T1": "ORB بشمعة تأكيد", "T1v": "ORB بشمعة تأكيد + VWAP",
             "T2": "الاستراتيجية الغبية (فجوة الدقيقة)", "T3": "اختراق قمة الأسبوع (30 دقيقة)"}
    mid = (start + timedelta(days=DAYS // 2)).date()
    L = [f"# اختبار استراتيجيات Trend is Your Friend — {datetime.now(NY):%Y-%m-%d}", "",
         f"{len(picked)} سهم حلال من الأعلى سيولة + SPUS · من {start:%Y-%m-%d} لين {end:%Y-%m-%d} · شراء فقط · "
         "تكاليف 0.03% + 0.05% على الوقف", "",
         f"| الاستراتيجية | الفترة | صفقات | نسبة الربح | متوسط | المجموع | أكبر نزول |", "|---|---|---|---|---|---|---|"]
    verdict = []
    for key, rows in res.items():
        t = pd.DataFrame(rows)
        if t.empty:
            L.append(f"| {names[key]} | الكل " + stats(t)); continue
        a, b = t[t["date"] < mid], t[t["date"] >= mid]
        L += [f"| {names[key]} | السنة الأولى " + stats(a), f"| {names[key]} | السنة الثانية " + stats(b),
              f"| **{names[key]}** | **الكل** " + stats(t)]
        if len(a) >= 30 and len(b) >= 30 and a["R"].mean() > 0.05 and b["R"].mean() > 0.05:
            verdict.append(names[key])
        if key != "T3":
            spus = t[t["symbol"] == "SPUS"]
            L.append(f"| {names[key]} | SPUS بس " + stats(spus))
    L += ["", "## الحكم", "",
          ("✅ ربحت في السنتين (فوق +0.05R و30 صفقة على الأقل بكل سنة): " + "، ".join(verdict)) if verdict else
          "❌ ولا استراتيجية ربحت بشكل ثابت في السنتين بعد التكاليف."]
    open("trend_report.md", "w", encoding="utf-8").write("\n".join(L))
    pd.concat([pd.DataFrame(v).assign(strategy=k) for k, v in res.items() if v]).to_csv(
        "trend_trades.csv", index=False, encoding="utf-8-sig")
    print("\n".join(L))


if __name__ == "__main__":
    run()
