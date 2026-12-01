"""
مضاربة يومية مبنية على أبحاث منشورة — نسخة حلال (شراء فقط، بدون رافعة، كل شي يتقفل قبل الإغلاق).

1) «منطقة الضجيج» — Zarattini, Aziz & Barbon (2024) «Beat the Market»:
   على SPY من 2007 لين 2024: 19.6% سنوياً بعد التكاليف، شارب 1.33 (شراء وبيع على المكشوف، برافعة).
   الفكرة: نحسب كم يتحرك السهم عادةً من الافتتاح لكل دقيقة (متوسط 14 يوم). إذا طلع السعر فوق هالحد
   = يوم اتجاه حقيقي مو ضجيج ← نشتري. نتابع كل نص ساعة، ونطلع إذا نزل تحت max(الحد، VWAP)، ونقفل آخر اليوم.
   نسختنا: شراء فقط، بدون رافعة (أقصى 100% من الحصة)، وحجم الصفقة يصغر وقت التذبذب العالي.

2) «زخم آخر نص ساعة» — Gao, Han, Li & Zhou (2018, Journal of Financial Economics):
   عائد السوق من إغلاق أمس لين 10:00 يتنبأ بعائد آخر نص ساعة. نسختنا: إذا موجب نشتري 15:30 ونبيع 16:00.

الأدوات: SPUS (مؤشر حلال) + أكثر الأسهم الحلال سيولة (حسب الفحص الشرعي في swing_halal.json).
الاختبار: آخر NZ_YEARS سنين، مقسومة نصين بالتاريخ — لازم تربح بعد التكاليف في النصين.
"""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
YEARS = float(os.environ.get("NZ_YEARS", "5"))
CANDIDATES = ["SPUS", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "AVGO", "AMD", "LLY", "NFLX", "COST", "MU"]
COST = {"SPUS": 0.0004}           # تكلفة لكل اتجاه (انتشار + انزلاق) — SPUS سيولته أقل
DEFAULT_COST = 0.0002             # الأسهم الكبيرة جداً
LOOKBACK = 14
TARGET_DAILY_VOL = 0.02           # من البحث: حجم الصفقة = 2% ÷ تذبذب السهم اليومي (بحد أقصى 1 = بدون رافعة)
CHECK_MIN = list(range(30, 390, 30))   # 10:00، 10:30 ... 15:30 (دقيقة من الافتتاح)


# ================================================================ البيانات
def load_minutes(symbols):
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    cl = StockHistoricalDataClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"])
    end = datetime.now(NY) - timedelta(minutes=20)
    start = end - timedelta(days=int(365 * YEARS) + 40)
    out = {}
    for s in symbols:
        df = pd.DataFrame()
        for feed in (DataFeed.SIP, DataFeed.IEX):
            try:
                df = cl.get_stock_bars(StockBarsRequest(symbol_or_symbols=s, timeframe=TimeFrame.Minute,
                                                        start=start, end=end, feed=feed, adjustment="all")).df
                if not df.empty:
                    break
            except Exception as e:
                print("⚠️", s, feed, e, flush=True)
        if df.empty:
            continue
        x = df.xs(s, level="symbol")[["open", "high", "low", "close", "volume"]]
        x.index = x.index.tz_convert(NY)
        out[s] = x
        print(f"  {s}: {len(x):,} دقيقة", flush=True)
    return out


def to_grid(x: pd.DataFrame):
    """جداول (يوم × دقيقة 0..389) للجلسة العادية 9:30–16:00 فقط."""
    x = x[(x.index.time >= datetime.strptime("09:30", "%H:%M").time()) &
          (x.index.time < datetime.strptime("16:00", "%H:%M").time())]
    day = x.index.date
    minute = (x.index.hour - 9) * 60 + x.index.minute - 30
    grid = {}
    for f in ("open", "close", "volume"):
        g = pd.DataFrame({"d": day, "m": minute, "v": x[f].values}).pivot_table(index="d", columns="m", values="v",
                                                                                 aggfunc="last")
        grid[f] = g.reindex(columns=range(390))
    full = grid["close"].notna().sum(axis=1) >= 300          # نشيل الأيام الناقصة (نص يوم)
    for f in grid:
        grid[f] = grid[f][full]
    grid["close"] = grid["close"].ffill(axis=1)
    grid["volume"] = grid["volume"].fillna(0)
    return grid


# ================================================================ الاستراتيجيات
VARIANTS = {
    "base":   ("منطقة الضجيج — الأصلية", {}),
    "ema":    ("+ فلتر EMA100 (blackswan)", {"ema": True}),
    "persist": ("+ تأكيد الخروج 4 شموع (blackswan)", {"persist": True}),
    "both":   ("+ الاثنين (blackswan الأفضل)", {"ema": True, "persist": True}),
    "regime": ("+ الاثنين + اتجاه السوق (الحارس)", {"ema": True, "persist": True, "regime": True}),
    "liquid": ("+ الكل + أكبر 6 أدوات سيولة بس", {"ema": True, "persist": True, "regime": True, "liquid": True}),
}


def noise_area(g, cost, ema=False, persist=False, regime=None):
    """
    يرجع عائد يومي لسهم واحد + عدد الصفقات والرابحة.
    ema: الدخول بس إذا السعر فوق EMA100 على شموع 5 دقايق (blackswan-quants: يحسن نسبة الربح والنزول)
    persist: الخروج يحتاج 4 شموع 5 دقايق ورا بعض تحت الوقف (يقلل الخروج الكاذب)
    regime: مصفوفة True/False لكل يوم — نتداول بس والسوق فوق متوسط 200 يوم (شراء فقط يشتغل أحسن بالاتجاه الصاعد)
    """
    C, V = g["close"].values, g["volume"].values
    O = g["open"].values[:, 0]
    O = np.where(np.isnan(O), C[:, 0], O)
    n = len(C)
    prev_close = np.r_[np.nan, C[:-1, -1]]
    move = np.abs(C / O[:, None] - 1)
    sigma = pd.DataFrame(move).rolling(LOOKBACK).mean().shift().values       # متوسط آخر 14 يوم لكل دقيقة
    ub = np.maximum(O, prev_close)[:, None] * (1 + sigma)
    vwap = np.cumsum(C * V, axis=1) / np.maximum(np.cumsum(V, axis=1), 1)
    dret = pd.Series(C[:, -1] / prev_close - 1)
    dvol = dret.rolling(LOOKBACK).std().shift().values
    ema5 = None
    if ema:
        c5 = C[:, 4::5]                                                       # إغلاق كل شمعة 5 دقايق
        ema5 = pd.Series(c5.ravel()).ewm(span=100, adjust=False).mean().values.reshape(c5.shape)
    rets, trades, wins = np.zeros(n), 0, 0
    for d in range(n):
        if np.isnan(sigma[d, CHECK_MIN[0]]) or np.isnan(prev_close[d]) or np.isnan(dvol[d]) or dvol[d] <= 0:
            continue
        if regime is not None and not regime[d]:
            continue
        size = min(1.0, TARGET_DAILY_VOL / dvol[d])
        entry, below = None, 0
        for m in range(CHECK_MIN[0], 390, 5):
            p = C[d, m]
            if entry is None:
                if m in CHECK_MIN and p > ub[d, m] and (ema5 is None or p > ema5[d, (m + 1) // 5 - 1]):
                    entry, below = p, 0
                continue
            if not persist and m not in CHECK_MIN:
                continue
            if p < max(ub[d, m], vwap[d, m]):
                below += 1
                if not persist or below >= 4:
                    r = p / entry - 1 - 2 * cost
                    rets[d] += size * r
                    trades += 1
                    wins += r > 0
                    entry = None
            else:
                below = 0
        if entry is not None:
            r = C[d, -1] / entry - 1 - 2 * cost
            rets[d] += size * r
            trades += 1
            wins += r > 0
    return pd.Series(rets, index=pd.to_datetime(g["close"].index)), trades, wins


def market_regime(g):
    """True إذا إغلاق أمس فوق متوسط 200 يوم (بيانات معروفة قبل افتتاح اليوم)."""
    dc = pd.Series(g["close"].values[:, -1])
    return (dc > dc.rolling(200).mean()).shift().fillna(False).values


def last_half_hour(g, cost):
    """Gao وآخرين: إذا من إغلاق أمس لين 10:00 موجب ← شراء 15:30 بيع 16:00."""
    C = g["close"].values
    prev_close = np.r_[np.nan, C[:-1, -1]]
    sig = C[:, 30] / prev_close - 1
    r = np.where(sig > 0, C[:, -1] / C[:, 360] - 1 - 2 * cost, 0.0)
    r = np.nan_to_num(r)
    return pd.Series(r, index=pd.to_datetime(g["close"].index)), int((sig > 0).sum()), int(((sig > 0) & (r > 0)).sum())


# ================================================================ المقاييس
def stats(r: pd.Series):
    if len(r) < 20 or r.std() == 0:
        return {"CAGR": 0.0, "MaxDD": 0.0, "Sharpe": 0.0}
    eq = (1 + r).cumprod()
    yrs = max((r.index[-1] - r.index[0]).days / 365.25, 0.1)
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MaxDD": (eq / eq.cummax() - 1).min(),
            "Sharpe": r.mean() / r.std() * np.sqrt(252)}


def pct(x):
    return f"{x * 100:+.1f}%"


def run():
    halal = {}
    if os.path.exists("swing_halal.json"):
        halal = json.load(open("swing_halal.json", encoding="utf-8"))
    syms = [s for s in CANDIDATES if s == "SPUS" or halal.get(s, {}).get("halal", True)]
    print("الأدوات:", syms, flush=True)
    data = load_minutes(syms)
    grids = {s: to_grid(x) for s, x in data.items()}
    # اتجاه السوق من SPUS (وإذا ما فيه، من كل أداة نفسها)
    mkt_days = None
    if "SPUS" in grids:
        mg = grids["SPUS"]
        mkt_days = pd.Series(market_regime(mg), index=pd.to_datetime(mg["close"].index))
    # السيولة: أكبر 6 أدوات بمتوسط تداول بالدولار
    dv = {s: float((g["close"] * g["volume"]).sum(axis=1).mean()) for s, g in grids.items()}
    liquid = set(sorted(dv, key=dv.get, reverse=True)[:6])
    res = {k: {} for k in list(VARIANTS) + ["lhh", "hold"]}
    counts = {k: {} for k in res}
    for s, g in grids.items():
        c = COST.get(s, DEFAULT_COST)
        idx = pd.to_datetime(g["close"].index)
        reg = (mkt_days.reindex(idx).fillna(False).values if mkt_days is not None else market_regime(g))
        for k, (_, kw) in VARIANTS.items():
            if kw.get("liquid") and s not in liquid:
                continue
            r, t, w = noise_area(g, c, ema=kw.get("ema", False), persist=kw.get("persist", False),
                                 regime=reg if kw.get("regime") else None)
            res[k][s], counts[k][s] = r, (t, w)
        res["lhh"][s], t2, w2 = last_half_hour(g, c)
        counts["lhh"][s] = (t2, w2)
        cl = g["close"].iloc[:, -1]
        res["hold"][s] = pd.Series(cl.pct_change().fillna(0).values, index=idx)
        print("  ✓", s, flush=True)
    names = {k: v[0] for k, v in VARIANTS.items()}
    names.update({"lhh": "آخر نص ساعة (Gao)", "hold": "شراء واحتفاظ (نفس الأدوات)"})
    all_days = sorted(set().union(*[set(r.index) for r in res["hold"].values()]))
    mid = all_days[len(all_days) // 2]
    halves = [("النص الأول", all_days[0], mid), ("النص الثاني (الأحدث)", mid, all_days[-1] + pd.Timedelta(days=1))]
    L = [f"# مضاربة يومية حلال من الأبحاث + تحسينات GitHub — {datetime.now(NY):%Y-%m-%d}", "",
         f"آخر {YEARS:g} سنين بيانات دقيقة · شراء فقط · بدون رافعة · كل شي يتقفل قبل الإغلاق · "
         f"تكاليف {DEFAULT_COST * 100:.2f}% لكل اتجاه للأسهم و{COST['SPUS'] * 100:.2f}% لـ SPUS", "",
         f"الأدوات: {', '.join(grids)} · أكبر 6 سيولة: {', '.join(sorted(liquid))}", "",
         "التحسينات من مستودعات GitHub اللي أعادت اختبار البحث: فلتر EMA100 وتأكيد الخروج (blackswan-quants). "
         "ومن شغلنا: التداول بس والسوق فوق متوسط 200 يوم، وحصر الأدوات بالأعلى سيولة (الربح بالصفقة صغير "
         "~2–3 نقاط أساس حسب giovannibrusco، فالتكلفة تفرق).", "",
         "الحكم: لازم المحفظة تربح بعد التكاليف بشارب فوق 0.5 في النصين — والنص الثاني هو الأهم "
         "لأن الأبحاث لقت إن الميزة ضعفت بعد 2024.", ""]
    verdict = []
    for label, a, b in halves:
        L += [f"## {label}: {a} → {b - pd.Timedelta(days=1):%Y-%m-%d}", "",
              "| الاستراتيجية | عائد سنوي | أكبر نزول | شارب | أيام فيها صفقة |", "|---|---|---|---|---|"]
        for k in res:
            port = pd.DataFrame(res[k]).fillna(0)
            port = port[(port.index >= pd.Timestamp(a)) & (port.index < pd.Timestamp(b))].mean(axis=1)
            s_ = stats(port)
            active = f"{(port != 0).mean():.0%}" if k != "hold" else "—"
            L.append(f"| {names[k]} | {pct(s_['CAGR'])} | {pct(s_['MaxDD'])} | {s_['Sharpe']:.2f} | {active} |")
            if k != "hold":
                verdict.append((k, label, s_))
        L.append("")
    L += ["## كل أداة لحالها — أفضل نسخة blackswan (الفترة كاملة)", "",
          "| الأداة | عائد | شارب | صفقات | نسبة ربح | شراء واحتفاظ |", "|---|---|---|---|---|---|"]
    for s in grids:
        a1, h = stats(res["both"][s]), stats(res["hold"][s])
        t1, w1 = counts["both"][s]
        L.append(f"| {s} | {pct(a1['CAGR'])} | {a1['Sharpe']:.2f} | {t1} | {w1 / max(t1, 1):.0%} | {pct(h['CAGR'])} |")
    L += ["", "## الحكم", ""]
    for k in res:
        if k == "hold":
            continue
        ok = all(s_["CAGR"] > 0 and s_["Sharpe"] > 0.5 for kk, _, s_ in verdict if kk == k)
        L.append(f"- {names[k]}: " + ("✅ ربحت بعد التكاليف في النصين" if ok else "❌ ما ثبتت في النصين"))
    L += ["", "⚠️ البحث الأصلي يبيع على المكشوف ويستخدم رافعة لين 4 أضعاف — نسختنا الحلال بدونهم، "
          "فالمتوقع أقل من أرقام البحث."]
    open("intraday_report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    run()
