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

from dataclasses import replace

from backtest import run_backtest
from strategy import Settings, apply_params

NY = ZoneInfo("America/New_York")
DAYS = int(os.environ.get("BT_DAYS", "180"))
OFFSET = int(os.environ.get("BT_OFFSET", "0"))  # >0: نختبر فترة قديمة (مثلاً 180 = من سنة لين 6 شهور قبل)
MAX_CANDIDATES = int(os.environ.get("BT_MAX", "1500"))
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


def end_time():
    return datetime.now(NY) - timedelta(days=OFFSET, minutes=20)


def find_gappers(trading, data):
    from alpaca.data.timeframe import TimeFrame
    from scanner import universe
    syms = universe(trading)
    end = end_time()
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
    cut = (end - timedelta(days=DAYS)).date()
    c = d[(d["date"] >= cut) & (d["gap"] >= 0.04) & (d["gap"] <= 0.6)
          & (d["open"].between(S.min_price, S.max_price)) & (d["avg_vol"] >= 100_000)]
    # ملاحظة: شرط الحجم النسبي ينفحص لحظة الإشارة (من شمعات اليوم لين ذيك اللحظة) مو من حجم اليوم كامل،
    # لأن حجم اليوم كامل ما يكون معروف إلا بعد الإغلاق (هذا كان "نظر للمستقبل" في النسخة الأولى)
    print(f"فجوات بالسعر: {len(c)} (المصدر: {feed})", flush=True)
    global DAILY
    DAILY = d
    return c, feed


def sma200_ok(data, cands):
    from alpaca.data.timeframe import TimeFrame
    syms = sorted(cands["symbol"].unique())
    end = end_time()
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


# نسخ الاستراتيجية اللي نقارنها — التعديلات مبنية على نتائج أول باك تست:
# التعادل يضر، الوقف القريب يضر، والهدف الثابت يقص الرابحين
VARIANT_PARAMS = {
    "سرحان الأصلي": {},
    "وقف أوسع (ATR×1.5)": {"atr_stop_mult": 1.5},
    "وقف أوسع بدون تعادل": {"atr_stop_mult": 1.5, "breakeven_r": 0},
    "اختراق فقط + وقف أوسع": {"use_pullback": False, "atr_stop_mult": 1.5},
    # من تحليل 525 صفقة: بدون تعادل، وقف ≥ 1% وأوسع حسب السرعة، ما ندخل لاصقين في VWAP،
    # السهم صاعد من الافتتاح بس مو طاير فوق 8%. لازم يُختبر على فترة ما انصمم عليها (BT_OFFSET)
    "سرحان المحسّن": {"atr_stop_mult": 1.5, "breakeven_r": 0, "min_risk_pct": 0.01,
                      "min_vwap_dist": 0.01, "min_day_change": 0.0, "max_day_change": 0.08},
    "اختراق 15د + خروج VWAP": {"use_pullback": False, "orb_stop": "low", "exit_mode": "vwap",
                               "breakeven_r": 0, "max_vwap_extension": 0.05},
    "اختراق 5د + خروج VWAP": {"use_pullback": False, "orb_minutes": 5, "orb_stop": "low",
                              "exit_mode": "vwap", "breakeven_r": 0, "max_vwap_extension": 0.05,
                              "open_window": ["09:35", "10:30"]},
    "اختراق 5د + وقف متحرك EMA9": {"use_pullback": False, "orb_minutes": 5, "orb_stop": "low",
                                   "exit_mode": "ema9", "breakeven_r": 0, "max_vwap_extension": 0.05,
                                   "open_window": ["09:35", "10:30"]},
}
VARIANTS = {k: apply_params(S, v) for k, v in VARIANT_PARAMS.items()}


DAILY = pd.DataFrame()
SIP_NAME = "بحث الأسهم النشطة (اختراق 5د)"


def run_sip(data) -> pd.DataFrame:
    """
    نسخة البحث (Zarattini, Barbon & Aziz 2024) — شراء فقط:
    أسهم سيولتها عالية (متوسط حجم > مليون، سعر > 5$، ATR > 0.5$)، نرتبها كل يوم بحجم أول 5 دقايق
    مقارنة بالمعتاد، ناخذ أنشط 20، ونشتري اختراق قمة أول شمعة إذا كانت خضراء.
    حجم أول 5 دقايق المعتاد = 5% من متوسط الحجم اليومي (تقريب بدون النظر للمستقبل).
    """
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from backtest import simulate_sip_day
    if DAILY.empty:
        return pd.DataFrame()
    d = DAILY.copy()
    g = d.groupby("symbol")
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["prev_close"]).abs(),
                    (d["low"] - d["prev_close"]).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.groupby(d["symbol"]).transform(lambda x: x.shift(1).rolling(14, min_periods=10).mean())
    d["avg14"] = g["volume"].transform(lambda v: v.shift(1).rolling(14, min_periods=10).mean())
    cut = (end_time() - timedelta(days=DAYS)).date()
    c = d[(d["date"] >= cut) & (d["prev_close"] > 5) & (d["avg14"] > 1e6) & (d["atr14"] > 0.5) & (d["gap"] >= 0.02)]
    c = c.sort_values("gap", ascending=False).groupby("date").head(30)
    print(f"نسخة البحث: {len(c)} سهم-يوم مرشح", flush=True)
    rows, n = [], 0
    for r in c.itertuples():
        start = datetime.combine(r.date, datetime.min.time(), NY).replace(hour=9, minute=30)
        df, _ = bars(data, r.symbol, TimeFrame(5, TimeFrameUnit.Minute), start, start + timedelta(hours=6, minutes=30))
        n += 1
        if n % 200 == 0:
            print(f"  نسخة البحث: {n}/{len(c)}", flush=True)
        if df.empty:
            continue
        day = df.xs(r.symbol, level="symbol")
        rv5 = float(day["volume"].iloc[0]) / (r.avg14 * 0.05)
        rows.append((r.date, r.symbol, rv5, day, r.atr14))
    picked = pd.DataFrame([(a, b, c_) for a, b, c_, _, _ in rows], columns=["date", "symbol", "rv5"])
    keep = set(map(tuple, picked[picked["rv5"] >= 1].sort_values("rv5", ascending=False)
                   .groupby("date").head(20)[["date", "symbol"]].values)) if len(picked) else set()
    trades = []
    for dt, sym, rv5, day, a in rows:
        if (dt, sym) in keep:
            trades += simulate_sip_day(sym, day, a)
    t = pd.DataFrame(trades)
    if not t.empty:
        t["R"] = (t["exit"] - t["entry"]) / (t["entry"] - t["stop0"])
        t["shares"] = None
    return t


def mark_halal(results: dict) -> dict:
    """
    الفحص الشرعي لكل سهم دخله الباك تست (نفس halal.py اللي يستخدمه البوت الحي).
    ملاحظة: يستخدم آخر قوائم مالية في SEC، مو القوائم وقت الصفقة (تقريب).
    """
    if not os.environ.get("SEC_USER_AGENT"):
        return results
    import json
    from halal import screen
    frames = [t for t in results.values() if not t.empty]
    if not frames:
        return results
    allt = pd.concat(frames)
    counts = allt.groupby("symbol").size().sort_values(ascending=False)
    syms = list(counts.index[:int(os.environ.get("BT_HALAL_MAX", "800"))])
    verdict = {}
    for i, sym in enumerate(syms):
        px = float(allt.loc[allt["symbol"] == sym, "entry"].median())
        sh = allt.loc[allt["symbol"] == sym, "shares"].dropna()
        if sh.empty:
            from guards import sec_shares_outstanding
            sh_v = sec_shares_outstanding(sym)
        else:
            sh_v = float(sh.iloc[0])
        r = screen(sym, px, sh_v)
        verdict[sym] = {"halal": bool(r["halal"]), "reason": r["reason"]}
        if (i + 1) % 100 == 0:
            print(f"  فحص شرعي: {i + 1}/{len(syms)}", flush=True)
    ok = sum(v["halal"] for v in verdict.values())
    print(f"الفحص الشرعي: {ok} متوافق من {len(verdict)} سهم", flush=True)
    json.dump(verdict, open("halal_backtest_old.json" if OFFSET else "halal_backtest.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    return {k: (t.assign(halal=t["symbol"].map(lambda x: verdict.get(x, {}).get("halal"))) if not t.empty else t)
            for k, t in results.items()}


def spy_changes(data, start, end):
    """تغير SPY من افتتاح اليوم لكل شمعة 5 دقايق — اتجاه السوق كامل."""
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    df, _ = bars(data, "SPY", TimeFrame(5, TimeFrameUnit.Minute), start, end)
    if df.empty:
        return pd.Series(dtype=float)
    df = df.xs("SPY", level="symbol")
    d = df.index.tz_convert(NY).date
    opens = df.groupby(d)["open"].transform("first")
    return (df["close"] / opens - 1)


def run():
    trading, data = clients()
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from guards import sec_shares_outstanding
    cands, feed = find_gappers(trading, data)
    cands = sma200_ok(data, cands)
    print(f"بعد متوسط 200 يوم: {len(cands)}", flush=True)
    cands = cands.sort_values("gap", ascending=False).head(MAX_CANDIDATES)
    shares = {sym: (sec_shares_outstanding(sym) if os.environ.get("SEC_USER_AGENT") else None)
              for sym in cands["symbol"].unique()}
    t_start = datetime.combine(min(cands["date"]), datetime.min.time(), NY) if len(cands) else end_time()
    spy = spy_changes(data, t_start, end_time())
    info = {(r.symbol, r.date): (r.gap, r.avg_vol) for r in cands.itertuples()}
    current = {}  # شمعات اليوم اللي نختبره الحين

    def ctx_fn(sym, ts):
        """نفس حساب البوت الحي بالضبط: حجم اليوم لين هاللحظة ÷ (المتوسط × نسبة الجلسة اللي مضت)."""
        g, avg = info.get((sym, ts.tz_convert(NY).date()), (0, 0))
        day = current.get("bars")
        vol = float(day.loc[:ts, "volume"].sum()) if day is not None else 0.0
        t = ts.tz_convert(NY)
        elapsed = ((t.hour - 9) * 60 + t.minute - 30 + 5) / 390
        rv = vol / (avg * min(max(elapsed, 0.05), 1.0)) if avg else 0.0
        sc = float(spy.asof(ts)) if len(spy) else 0.0
        return {"gap": g, "rvol": rv, "shares": shares.get(sym) or 0, "spy_change": sc}

    results = {name: [] for name in VARIANTS}
    done = 0
    for sym, grp in (cands.groupby("symbol") if not cands.empty else []):
        days = sorted(grp["date"])
        start = datetime.combine(days[0], datetime.min.time(), NY)
        end = datetime.combine(days[-1] + timedelta(days=1), datetime.min.time(), NY)
        df, _ = bars(data, sym, TimeFrame(5, TimeFrameUnit.Minute), start, end)
        done += 1
        if done % 50 == 0:
            print(f"  أسهم: {done}", flush=True)
        if df.empty:
            continue
        df = df.xs(sym, level="symbol")
        local = df.index.tz_convert(NY)
        for day in days:
            today = df[local.date == day]
            if len(today) < 10:
                continue
            current["bars"] = today
            for name, st in VARIANTS.items():
                t = run_backtest({sym: today}, st, ctx_fn=ctx_fn)
                if not t.empty:
                    t["shares"] = shares.get(sym)
                    results[name].append(t)
    results = {k: (pd.concat(v) if v else pd.DataFrame()) for k, v in results.items()}
    try:
        results[SIP_NAME] = run_sip(data)
    except Exception as e:
        print("⚠️ نسخة البحث تعطلت:", e)
    results = mark_halal(results)
    write_report(results, feed, len(cands))


def stats(t: pd.DataFrame) -> str:
    if t.empty:
        return "| — | — | — | — | — |"
    wins = (t["R"] > 0).mean()
    eq = t["R"].cumsum()
    dd = (eq - eq.cummax()).min()
    return f"| {len(t)} | {wins:.0%} | {t['R'].mean():+.2f}R | {t['R'].sum():+.1f}R | {dd:.1f}R |"


def write_report(results, feed, n):
    e = end_time()
    period = f"من {(e - timedelta(days=DAYS)):%Y-%m-%d} لين {e:%Y-%m-%d}"
    L = [f"# تقرير الباك تست الحقيقي — {'فترة تحقق قديمة · ' if OFFSET else ''}{datetime.now(NY):%Y-%m-%d}",
         "", f"{period} ({DAYS} يوم) · مصدر البيانات: **{feed.upper()}** · أيام مرشحة: {n}",
         "", "التكاليف محسوبة: الأسهم الصغيرة انزلاق 0.15% دخول وخروج + 0.3% على الوقف · نسخة البحث (أسهم سيولتها عالية) 0.05% + 0.1% على الوقف.",
         "", "| النسخة | صفقات | نسبة الربح | متوسط | المجموع | أكبر نزول |", "|---|---|---|---|---|---|"]
    frames = []
    for name, t in results.items():
        L.append(f"| {name} " + stats(t))
        if not t.empty:
            frames.append(t.assign(variant=name))
    L.append("")
    if any("halal" in t for t in results.values()):
        L += ["### 🕌 نفس الجدول على الأسهم المتوافقة شرعاً فقط (اللي البوت الحي يتداولها)", "",
              "| النسخة | صفقات | نسبة الربح | متوسط | المجموع | أكبر نزول |", "|---|---|---|---|---|---|"]
        for name, t in results.items():
            if "halal" in t:
                L.append(f"| {name} " + stats(t[t["halal"] == True]))
        L.append("")
    for name, t in results.items():
        if t.empty:
            continue
        L.append(f"**{name}** حسب الإعداد وحسب الـ Float:")
        for setup, g in t.groupby("setup"):
            L.append(f"- {setup}: " + stats(g).replace("|", " ").strip())
        small = t[t["shares"].fillna(1e12) < 20_000_000]
        L.append(f"- أسهم < 20 مليون فقط: " + stats(small).replace("|", " ").strip())
        if "halal" in t:
            L.append(f"- 🕌 الأسهم المتوافقة شرعاً فقط: " + stats(t[t["halal"] == True]).replace("|", " ").strip())
        L.append("")
    best_name, best = max(((k, v) for k, v in results.items() if not v.empty), key=lambda kv: kv[1]["R"].mean(),
                          default=(None, pd.DataFrame()))
    verdict = "ما فيه صفقات كافية للحكم." if len(best) < 30 else (
        f"✅ أفضل نسخة ({best_name}) متوسطها موجب بعد التكاليف." if best["R"].mean() > 0.05 else
        f"⚠️ أفضل نسخة ({best_name}) قريبة من الصفر — نحتاج فلتر ذكي (التدريب)." if best["R"].mean() > -0.05 else
        "❌ كل النسخ خسرانة بعد التكاليف — نحتاج فلتر ذكي أو استراتيجية مختلفة.")
    L += ["## الحكم", "", verdict, ""]
    name = "validation_report.md" if OFFSET else "backtest_report.md"
    open(name, "w", encoding="utf-8").write("\n".join(L))
    if frames and not OFFSET:  # فترة التحقق ما تدخل في التدريب
        pd.concat(frames).round(5).to_csv("ml_dataset.csv", index=False, encoding="utf-8-sig")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DAYS = int(sys.argv[1])
    if len(sys.argv) > 2:
        OFFSET = int(sys.argv[2])
    run()
