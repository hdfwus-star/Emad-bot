"""
الباك تست الحقيقي: هل استراتيجية سرحان تربح على الأسهم اللي انفجرت فعلاً؟

يشتغل على GitHub (Actions → backtest → Run workflow):
  1) يلقى كل يوم في آخر N يوم الأسهم اللي فتحت بفجوة 4%+ (سعر 5–50$، حجم ضعف المعتاد،
     فوق متوسط 200 يوم، أسهم قائمة < 20 مليون من SEC)
  2) يشغّل البوت عليها شمعة شمعة بنفس قواعده، مع تكاليف تنفيذ واقعية
  3) يقارن: كل الصفقات / بعد فلتر الباك تست لكل سهم (StockEdge)
  4) يكتب backtest_report.md و backtest_trades.csv

ملاحظات صدق:
- الفحص الشرعي مو مطبق هنا (عشان يكون عندنا عينة كافية) — الهدف نعرف إذا الفكرة نفسها تربح.
- عدد الأسهم القائمة من SEC هو الحالي مو التاريخي (تقريب).
"""
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from backtest import gate, run_backtest
from strategy import Settings

NY = ZoneInfo("America/New_York")
DAYS = int(os.environ.get("BT_DAYS", "90"))
MAX_CANDIDATES = int(os.environ.get("BT_MAX", "400"))
S = Settings()


def clients():
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.trading.client import TradingClient
    k, sct = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
    return TradingClient(k, sct, paper=True), StockHistoricalDataClient(k, sct)


def bars(data, symbols, tf, start, end):
    """يجرب بيانات السوق الكامل (SIP) أول، وإذا ما سمح يرجع لـ IEX."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            df = data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbols, timeframe=tf,
                                                      start=start, end=end, feed=feed)).df
            return df, feed.value
        except Exception as e:
            last = e
    print("⚠️ فشل جلب البيانات:", last)
    return pd.DataFrame(), "none"


def find_gappers(trading, data):
    from alpaca.data.timeframe import TimeFrame
    from scanner import universe
    syms = universe(trading)
    end = datetime.now(NY) - timedelta(minutes=20)
    start = end - timedelta(days=DAYS + 45)
    frames, feed = [], None
    for i in range(0, len(syms), 1000):
        df, feed = bars(data, syms[i:i + 1000], TimeFrame.Day, start, end)
        if not df.empty:
            frames.append(df)
        print(f"  بيانات يومية: {min(i + 1000, len(syms))}/{len(syms)}", flush=True)
    d = pd.concat(frames).reset_index()
    d["date"] = d["timestamp"].dt.tz_convert(NY).dt.date
    d = d.sort_values(["symbol", "date"])
    g = d.groupby("symbol")
    d["prev_close"] = g["close"].shift(1)
    d["avg_vol"] = g["volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
    d["gap"] = d["open"] / d["prev_close"] - 1
    d["rvol"] = d["volume"] / d["avg_vol"]
    cut = (datetime.now(NY) - timedelta(days=DAYS)).date()
    c = d[(d["date"] >= cut) & (d["gap"] >= 0.04) & (d["gap"] <= 0.6)
          & (d["open"].between(S.min_price, S.max_price)) & (d["rvol"] >= S.min_rvol)]
    print(f"فجوات بالسعر والحجم: {len(c)} (المصدر: {feed})", flush=True)
    return c, feed


def sma200_ok(data, cands):
    from alpaca.data.timeframe import TimeFrame
    syms = sorted(cands["symbol"].unique())
    end = datetime.now(NY) - timedelta(minutes=20)
    df, _ = bars(data, syms, TimeFrame.Day, end - timedelta(days=DAYS + 320), end)
    if df.empty:
        return cands
    df = df.reset_index()
    df["date"] = df["timestamp"].dt.tz_convert(NY).dt.date
    df = df.sort_values(["symbol", "date"])
    df["sma200"] = df.groupby("symbol")["close"].transform(lambda c: c.shift(1).rolling(200, min_periods=150).mean())
    m = cands.merge(df[["symbol", "date", "sma200"]], on=["symbol", "date"], how="left")
    return m[m["sma200"].isna() | (m["open"] > m["sma200"])]


def float_ok(cands):
    from guards import sec_shares_outstanding
    keep = {}
    for sym in cands["symbol"].unique():
        sh = sec_shares_outstanding(sym)
        keep[sym] = sh is not None and sh < S.max_float
    print(f"أسهم قائمة < {S.max_float / 1e6:.0f} مليون: {sum(keep.values())} من {len(keep)} سهم", flush=True)
    return cands[cands["symbol"].map(keep)]


def run():
    trading, data = clients()
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    cands, feed = find_gappers(trading, data)
    cands = sma200_ok(data, cands)
    print(f"بعد متوسط 200 يوم: {len(cands)}", flush=True)
    strict = float_ok(cands) if os.environ.get("SEC_USER_AGENT") else cands.iloc[0:0]
    loose = cands.sort_values("rvol", ascending=False).head(MAX_CANDIDATES)

    results = {}
    for label, cset in (("صارم (Float<20M)", strict), ("موسّع (بدون شرط Float)", loose)):
        rows_all, rows_gated = [], []
        for sym, grp in (cset.groupby("symbol") if not cset.empty else []):
            days = sorted(grp["date"])
            start = datetime.combine(days[0] - timedelta(days=70), datetime.min.time(), NY)
            end = datetime.combine(days[-1] + timedelta(days=1), datetime.min.time(), NY)
            df, _ = bars(data, sym, TimeFrame(5, TimeFrameUnit.Minute), start, end)
            if df.empty:
                continue
            df = df.xs(sym, level="symbol")
            local = df.index.tz_convert(NY)
            for day in days:
                today = df[local.date == day]
                if len(today) < 10:
                    continue
                t = run_backtest({sym: today}, S)
                if t.empty:
                    continue
                rows_all.append(t)
                hist = df[(local.date < day) & (local.date >= day - timedelta(days=60))]
                best, _ = gate(hist, sym, S) if len(hist) > 300 else (None, 0)
                if best:
                    from dataclasses import replace
                    tg = run_backtest({sym: today}, replace(S, orb_target_mult=best[0], pullback_rr=best[1]))
                    if not tg.empty:
                        rows_gated.append(tg)
        results[label] = (pd.concat(rows_all) if rows_all else pd.DataFrame(),
                          pd.concat(rows_gated) if rows_gated else pd.DataFrame())
        print(f"{label}: {sum(len(x) for x in rows_all)} صفقة", flush=True)
    write_report(results, feed, len(cands))


def stats(t: pd.DataFrame) -> str:
    if t.empty:
        return "| — | — | — | — | — |"
    wins = (t["R"] > 0).mean()
    eq = t["R"].cumsum()
    dd = (eq - eq.cummax()).min()
    return f"| {len(t)} | {wins:.0%} | {t['R'].mean():+.2f}R | {t['R'].sum():+.1f}R | {dd:.1f}R |"


def write_report(results, feed, n):
    L = [f"# تقرير الباك تست الحقيقي — {datetime.now(NY):%Y-%m-%d}",
         "", f"آخر {DAYS} يوم · مصدر البيانات: **{feed.upper()}** · مرشحين بعد الفلاتر: {n}",
         "", "التكاليف محسوبة: انزلاق 0.15% دخول وخروج + 0.3% على الوقف، أمر دخول محدد، ونقل الوقف للتعادل عند 1R.", ""]
    all_trades = []
    for label, (t_all, t_g) in results.items():
        L += [f"## {label}", "", "| | صفقات | نسبة الربح | متوسط | المجموع | أكبر نزول |", "|---|---|---|---|---|---|",
              "| كل الإشارات " + stats(t_all), "| بعد فلتر StockEdge " + stats(t_g), ""]
        for name, g in (t_all.groupby("setup") if not t_all.empty else []):
            L.append(f"- {name}: " + stats(g).replace("|", " ").strip())
        if not t_all.empty:
            all_trades.append(t_all.assign(group=label))
        L.append("")
    best = max((t for t, _ in results.values() if not t.empty), key=len, default=pd.DataFrame())
    verdict = "ما فيه صفقات كافية للحكم." if len(best) < 30 else (
        "✅ متوسط موجب بعد التكاليف — الفكرة تستاهل نكمل التجربة." if best["R"].mean() > 0.05 else
        "⚠️ قريب من الصفر — لازم تعديل قبل الفلوس الحقيقية." if best["R"].mean() > -0.05 else
        "❌ خسرانة بعد التكاليف — لازم نغيّر الاستراتيجية.")
    L += ["## الحكم", "", verdict, ""]
    open("backtest_report.md", "w", encoding="utf-8").write("\n".join(L))
    if all_trades:
        pd.concat(all_trades).round(4).to_csv("backtest_trades.csv", index=False, encoding="utf-8-sig")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DAYS = int(sys.argv[1])
    run()
