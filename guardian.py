"""
عماد الحارس — صندوق المؤشر الحلال + فلتر اتجاه السوق.

الفكرة (Faber 2007، أكثر ورقة تحميلاً في SSRN): نمسك صندوق المؤشر وقت السوق فوق متوسطه الطويل،
ونطلع منه وقت ينزل تحته. ما يزيد العائد كثير، لكن يقص النزولات الكبيرة (2008، 2020، 2022).

النسخ المختبرة:
  1) شراء واحتفاظ (المرجع)
  2) يومي: فوق/تحت متوسط 200 يوم
  3) يومي + هامش 3%: نطلع تحت المتوسط بـ 3%، ونرجع فوقه — يقلل الدخول والخروج الكاذب
  4) شهري (فابر): آخر الشهر نقارن السعر بمتوسط آخر 10 شهور
  5) شهري + صكوك: وقت الطلوع نمسك صندوق الصكوك SPSK بدل الكاش
  6) نص ثابت + نص شهري: نص الفلوس دايماً بالمؤشر، والنص الثاني يتبع الفلتر (صكوك وقت الطلوع)
  7) شهري + صكوك + ضبط التذبذب (Moreira & Muir 2017): وقت السوق هايج نخفف الأسهم لين
     تذبذب المحفظة ~15% سنوياً، والباقي صكوك. نغيّر الوزن بس إذا الفرق 10% أو أكثر (نقلات أقل)

اختبار التاريخ الطويل: مؤشر S&P 500 الشهري من 1950 (Stooq، وإذا ما اشتغل بيانات شيلر)
عشان نشوف الفلتر في انهيار 2000–2002 و2008 — مو بس 2020 و2022.

الأصول: SPUS (مؤشر أمريكي حلال، من نهاية 2019) — قبله نستخدم SPY كبديل للاختبار فقط.
          SPSK (صكوك حلال، من نهاية 2019) — قبله الكاش بدون عائد.

الاستخدام:
  python guardian.py backtest   ← تقرير guardian_report.md + اختيار النسخة guardian_choice.json
  python guardian.py live       ← يطبّق النسخة المختارة على الحساب الورقي (Paper فقط)
"""
import json
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
COST = 0.0005                     # لكل اتجاه
START = os.environ.get("GD_START", "2016-01-01")
SPLIT = pd.Timestamp(os.environ.get("GD_SPLIT", "2023-01-01"))
EQUITY, SAFE = "SPUS", "SPSK"
MONTHLY_ADD = 1000                # محاكاة إيداع شهري ثابت من الراتب

VARIANTS = {
    "hold": "شراء واحتفاظ",
    "d200": "يومي: متوسط 200",
    "d200b": "يومي: متوسط 200 + هامش 3%",
    "m10": "شهري: متوسط 10 شهور (فابر)",
    "m10s": "شهري + صكوك وقت الطلوع",
    "half": "نص ثابت + نص شهري (صكوك)",
    "m10vt": "شهري + صكوك + ضبط التذبذب",
}
TARGET_VOL = 0.15
SUKUK_EST = 0.025   # مؤشر داو جونز للصكوك من نهاية 2019: تقريباً 2.2–2.7% سنوياً قبل الرسوم


# ================================================================ البيانات
def _client():
    from alpaca.data.historical import StockHistoricalDataClient
    return StockHistoricalDataClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"])


def closes(symbols, start) -> pd.DataFrame:
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    cl, end = _client(), datetime.now(NY) - timedelta(minutes=20)
    last = None
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            df = cl.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=start,
                                                    end=end, feed=feed, adjustment="all")).df
            break
        except Exception as e:
            last, df = e, pd.DataFrame()
    if df.empty:
        raise RuntimeError(f"ما قدرت أجيب البيانات: {last}")
    out = {}
    for s in df.index.get_level_values(0).unique():
        x = df.xs(s, level="symbol")["close"]
        x.index = pd.to_datetime(x.index.tz_convert(NY).date)
        out[s] = x
    return pd.DataFrame(out).sort_index()


def build_series(px: pd.DataFrame):
    """عوائد يومية: الأسهم (SPUS وقبله SPY) والأمان (SPSK وقبله كاش)."""
    r = px.pct_change()
    eq = r[EQUITY].where(r[EQUITY].notna() & r[EQUITY].shift().notna(), r["SPY"]) if EQUITY in r else r["SPY"]
    safe = r[SAFE].where(r[SAFE].notna() & r[SAFE].shift().notna(), 0.0) if SAFE in r else pd.Series(0.0, r.index)
    eq, safe = eq.fillna(0), safe.fillna(0)
    price = (1 + eq).cumprod()          # سعر مركّب للإشارة
    return eq, safe, price


# ================================================================ الإشارات
def weights(price: pd.Series, variant: str) -> pd.DataFrame:
    """وزن الأسهم ووزن الصكوك المقرر بإغلاق كل يوم (يطبّق من اليوم اللي بعده)."""
    n = len(price)
    sma200 = price.rolling(200).mean()
    me = price.groupby(price.index.to_period("M")).transform("last")
    is_me = price.index.to_series().groupby(price.index.to_period("M")).transform("max") == price.index.to_series()
    m_close = price[is_me]
    m_sma = m_close.rolling(10).mean()
    m_sig = (m_close > m_sma).astype(float).where(m_sma.notna())
    m_sig = m_sig.reindex(price.index).ffill()           # الإشارة الشهرية تثبت لين آخر الشهر الجاي
    del me
    w_eq = pd.Series(1.0, price.index)
    w_safe = pd.Series(0.0, price.index)
    if variant == "d200":
        w_eq = (price > sma200).astype(float).where(sma200.notna(), 1.0)
    elif variant == "d200b":
        state, out = 1.0, []
        for p, s in zip(price.values, sma200.values):
            if not np.isnan(s):
                if state == 1.0 and p < 0.97 * s:
                    state = 0.0
                elif state == 0.0 and p > s:
                    state = 1.0
            out.append(state)
        w_eq = pd.Series(out, price.index)
    elif variant in ("m10", "m10s"):
        w_eq = m_sig.fillna(1.0)
        if variant == "m10s":
            w_safe = 1 - w_eq
    elif variant == "m10vt":
        sig = m_sig.fillna(1.0)
        vol = price.pct_change().rolling(20).std() * np.sqrt(252)
        raw = (sig * (TARGET_VOL / vol).clip(upper=1.0)).fillna(sig)
        cur, out = 1.0, []
        for x in raw.values:                       # نغيّر الوزن بس إذا الفرق كبير
            if abs(x - cur) >= 0.10 or (x == 0 and cur != 0) or (x == 1 and cur != 1 and abs(x - cur) >= 0.05):
                cur = float(x)
            out.append(cur)
        w_eq = pd.Series(out, price.index)
        w_safe = 1 - w_eq
    elif variant == "half":
        sig = m_sig.fillna(1.0)
        w_eq = 0.5 + 0.5 * sig
        w_safe = 1 - w_eq
    assert len(w_eq) == n
    return pd.DataFrame({"eq": w_eq, "safe": w_safe})


def run_variant(eq_r, safe_r, price, variant):
    w = weights(price, variant).shift().fillna({"eq": 1.0, "safe": 0.0})   # قرار الأمس يطبّق اليوم
    turnover = (w["eq"].diff().abs() + w["safe"].diff().abs()).fillna(0)
    r = w["eq"] * eq_r + w["safe"] * safe_r - turnover * COST
    return r, w


# ================================================================ المقاييس
def stats(r: pd.Series) -> dict:
    if len(r) < 20:
        return {}
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    return {"CAGR": eq.iloc[-1] ** (1 / max(yrs, 0.1)) - 1, "MaxDD": (eq / eq.cummax() - 1).min(),
            "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0,
            "Vol": r.std() * np.sqrt(252)}


def dca(r: pd.Series, monthly=MONTHLY_ADD):
    """إيداع ثابت أول كل شهر — كم يصير المبلغ، وأسوأ نزول بالفلوس."""
    v, paid, peak, worst = 0.0, 0.0, 0.0, 0.0
    month = None
    for d, x in r.items():
        if d.month != month:
            month = d.month
            v += monthly
            paid += monthly
        v *= 1 + x
        peak = max(peak, v)
        worst = min(worst, v - peak)
    return v, paid, worst


# ================================================================ التاريخ الطويل (S&P 500 شهري)
def long_history():
    """سعر S&P 500 الشهري من 1950. يرجع (السلسلة، المصدر) أو (None, سبب الفشل)."""
    import io
    import requests
    errs = []
    try:
        t = requests.get("https://stooq.com/q/d/l/?s=^spx&i=m", timeout=30).text
        df = pd.read_csv(io.StringIO(t))
        s = df.set_index(pd.to_datetime(df["Date"]))["Close"].astype(float)
        if len(s) > 600:
            return s[s.index >= "1949-01-01"], "Stooq (سعر فقط، بدون توزيعات)"
        errs.append("stooq: بيانات ناقصة")
    except Exception as e:
        errs.append(f"stooq: {e}")
    try:
        raw = requests.get("http://www.econ.yale.edu/~shiller/data/ie_data.xls", timeout=60).content
        df = pd.read_excel(io.BytesIO(raw), sheet_name="Data", skiprows=7)
        df = df[pd.to_numeric(df["Date"], errors="coerce").notna()]
        dt = df["Date"].astype(float)
        idx = pd.to_datetime([f"{int(x)}-{int(round((x - int(x)) * 100)):02d}-28" for x in dt])
        s = pd.Series(df["P"].astype(float).values, idx)
        return s[s.index >= "1949-01-01"], "Robert Shiller (سعر فقط)"
    except Exception as e:
        errs.append(f"shiller: {e}")
    return None, " · ".join(errs)


def long_test():
    s, src = long_history()
    if s is None:
        return ["## التاريخ الطويل", "", f"ما قدرت أجيب البيانات ({src}).", ""]
    r = s.pct_change().dropna()
    sma = s.rolling(10).mean()
    sig = (s > sma).astype(float).shift().reindex(r.index).fillna(1.0)   # قرار آخر الشهر للشهر الجاي
    sw = sig.diff().abs().fillna(0)
    sk = (1 + SUKUK_EST) ** (1 / 12) - 1          # عائد صكوك تقديري شهري (قبل 2020 ما فيه صندوق صكوك)
    runs = {"شراء واحتفاظ": r, "شهري (فابر) — كاش وقت الطلوع": sig * r - sw * COST,
            f"شهري + صكوك تقديرية {SUKUK_EST:.1%}": sig * r + (1 - sig) * sk - sw * COST,
            "نص ثابت + نص شهري": (0.5 + 0.5 * sig) * r - 0.5 * sw * COST}
    start = r.index[r.index >= "1950-01-01"][0]
    L = [f"## التاريخ الطويل: S&P 500 شهري من {start:%Y} — المصدر: {src}", "",
         "بدون توزيعات وبدون عائد للكاش (الحلال ما ياخذ فوائد) — الاثنين يظلمون الفلتر شوي.", ""]
    if "Shiller" in src:
        L += ["⚠️ بيانات شيلر = **متوسط سعر الشهر** مو إغلاقه، وهذا يجمّل نتائج الفلتر (يتأخر أقل من الواقع). "
              "خذ الأرقام كاتجاه عام مو كرقم دقيق.", ""]
    L += [
         "| النسخة | عائد سنوي | أكبر نزول | شارب | نقلات |", "|---|---|---|---|---|"]
    for nm, x in runs.items():
        x = x[x.index >= start]
        eq = (1 + x).cumprod()
        yrs = len(x) / 12
        n = int((sig[sig.index >= start].diff().abs() > 0).sum()) if nm != "شراء واحتفاظ" else 0
        L.append(f"| {nm} | {pct(eq.iloc[-1] ** (1 / yrs) - 1)} | {pct((eq / eq.cummax() - 1).min())} | "
                 f"{x.mean() / x.std() * np.sqrt(12):.2f} | {n} |")
    L += ["", "**الانهيارات الكبيرة** (أكبر نزول داخل كل فترة):", "",
          "| الفترة | شراء واحتفاظ | شهري (فابر) | شهري + صكوك | نص + نص |", "|---|---|---|---|---|"]
    for nm, a, b in [("أزمة النفط 1973–74", "1973-01", "1974-12"), ("الاثنين الأسود 1987", "1987-08", "1987-12"),
                     ("الدوت كوم 2000–02", "2000-03", "2002-12"), ("الأزمة المالية 2007–09", "2007-10", "2009-03"),
                     ("كورونا 2020", "2020-01", "2020-04"), ("2022", "2022-01", "2022-10")]:
        cells = []
        for x in runs.values():
            x = x[(x.index >= a) & (x.index <= pd.Timestamp(b) + pd.offsets.MonthEnd(0))]
            eq = (1 + x).cumprod()
            cells.append(pct((eq / eq.cummax().clip(lower=1) - 1).min()) if len(x) else "—")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.1f}%"


def backtest():
    px = closes(["SPY", EQUITY, SAFE], datetime.fromisoformat(START).replace(tzinfo=NY) - timedelta(days=400))
    eq_r, safe_r, price = build_series(px)
    results = {k: run_variant(eq_r, safe_r, price, k) for k in VARIANTS}
    periods = [("التصميم", pd.Timestamp(START), SPLIT), ("التحقق", SPLIT, None), ("كامل الفترة", pd.Timestamp(START), None)]
    L = [f"# عماد الحارس — صندوق المؤشر الحلال + فلتر الاتجاه ({datetime.now(NY):%Y-%m-%d})", "",
         f"الأسهم: {EQUITY} (قبل بدايته نهاية 2019: SPY بديل للاختبار) · الأمان: {SAFE} صكوك (قبله كاش) · "
         f"تكلفة {COST * 100:.2f}% لكل نقلة", ""]
    table = {}
    for label, a, b in periods:
        L += [f"## {label}: {a.date()} → {b.date() if b is not None else 'اليوم'}", "",
              "| النسخة | عائد سنوي | أكبر نزول | شارب | تذبذب | نقلات |", "|---|---|---|---|---|---|"]
        for k, (r, w) in results.items():
            m = r[(r.index >= a) & ((r.index < b) if b is not None else True)]
            ww = w[(w.index >= a) & ((w.index < b) if b is not None else True)]
            s = stats(m)
            table.setdefault(k, {})[label] = s
            switches = int((ww["eq"].diff().abs() > 0).sum())
            L.append(f"| {VARIANTS[k]} | {pct(s['CAGR'])} | {pct(s['MaxDD'])} | {s['Sharpe']:.2f} | "
                     f"{pct(s['Vol'])} | {switches} |")
        L.append("")
    # الإيداع الشهري — بلغة الفلوس
    L += [f"## لو تحط {MONTHLY_ADD:,} كل شهر من {START[:4]} لين اليوم", "",
          "| النسخة | دفعت | صار المبلغ | أسوأ نزول بالفلوس |", "|---|---|---|---|"]
    full = pd.Timestamp(START)
    for k, (r, _) in results.items():
        v, paid, worst = dca(r[r.index >= full])
        L.append(f"| {VARIANTS[k]} | {paid:,.0f} | {v:,.0f} | {worst:,.0f} |")
    L.append("")
    # الاختيار: أعلى «أسوأ شارب» بين الفترتين، بشرط النزول أقل من الشراء والاحتفاظ في الفترتين
    best, best_score = "hold", -9
    for k in VARIANTS:
        if k == "hold":
            continue
        t, h = table[k], table["hold"]
        if all(t[p]["MaxDD"] > h[p]["MaxDD"] for p in ("التصميم", "التحقق")):
            score = min(t[p]["Sharpe"] for p in ("التصميم", "التحقق"))
            if score > best_score:
                best, best_score = k, score
    L += long_test()
    L += ["## الاختيار", "",
          f"المقترح: **{VARIANTS[best]}** — أعلى نسبة عائد للمخاطرة في أضعف فترتيه، "
          "وأكبر نزوله أقل من الشراء والاحتفاظ في الفترتين." if best != "hold" else
          "ولا نسخة قللت النزول في الفترتين — الشراء والاحتفاظ هو المقترح.", "",
          "⚠️ الفلتر يحمي من النزول الكبير، لكن أحياناً يطلع ويرجع بخسارة صغيرة (إشارة كاذبة)، "
          "ويفوّت جزء من الارتداد. الفترة المختبرة قصيرة (من 2016) وفيها نزولين كبار بس (2020، 2022).", ""]
    open("guardian_report.md", "w", encoding="utf-8").write("\n".join(L))
    json.dump({"variant": best, "name": VARIANTS[best], "date": f"{datetime.now(NY):%Y-%m-%d}"},
              open("guardian_choice.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(L))


# ================================================================ التشغيل على الحساب الورقي
def live():
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    from notify import notify
    if os.environ.get("LIVE", "") == "YES":
        sys.exit("الحارس يشتغل على الحساب الورقي بس")
    trading = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=True)
    if not trading.get_clock().is_open:
        print("السوق مسكّر — ما فيه شي اليوم")
        return
    choice = json.load(open("guardian_choice.json", encoding="utf-8")) if os.path.exists("guardian_choice.json") \
        else {"variant": "m10s"}
    variant = os.environ.get("GD_VARIANT") or choice["variant"]
    px = closes(["SPY", EQUITY, SAFE], datetime.now(NY) - timedelta(days=500))
    _, _, price = build_series(px)
    # آخر إغلاق مكتمل = أمس (البيانات توقف قبل الآن بـ 20 دقيقة؛ نشيل شمعة اليوم إن وجدت)
    today = pd.Timestamp(datetime.now(NY).date())
    price = price[price.index < today]
    w = weights(price, variant).iloc[-1]
    target = {EQUITY: float(w["eq"]), SAFE: float(w["safe"])}
    pct_cap = float(os.environ.get("GUARDIAN_PCT", "1.0"))
    acct = trading.get_account()
    budget = float(acct.equity) * pct_cap
    pos = {p.symbol: p for p in trading.get_all_positions()}
    last = {s: float(px[s].dropna().iloc[-1]) for s in (EQUITY, SAFE)}
    cur_val = {s: float(pos[s].market_value) if s in pos else 0.0 for s in (EQUITY, SAFE)}
    msgs = []
    # البيع أول عشان يتوفر الكاش
    plan = []
    for s in (EQUITY, SAFE):
        diff = target[s] * budget - cur_val[s]
        if abs(diff) < 0.05 * budget:              # فرق صغير — نتركه (نقلل النقلات)
            continue
        qty = int(abs(diff) / last[s])
        if qty > 0:
            plan.append((s, OrderSide.SELL if diff < 0 else OrderSide.BUY, qty))
    plan.sort(key=lambda x: x[1] != OrderSide.SELL)
    for s, side, qty in plan:
        try:
            if side == OrderSide.SELL and s in pos:
                qty = min(qty, int(float(pos[s].qty)))
            trading.submit_order(MarketOrderRequest(symbol=s, qty=qty, side=side, time_in_force=TimeInForce.DAY))
            msgs.append(f"{'🟢 شراء' if side == OrderSide.BUY else '🔴 بيع'} {qty} {s}")
            if side == OrderSide.SELL:
                import time
                time.sleep(5)
        except Exception as e:
            msgs.append(f"⚠️ {s}: {e}")
    state = "داخل السوق" if target[EQUITY] >= 0.99 else ("خارج السوق" if target[EQUITY] <= 0.01 else "نص داخل")
    row = {"date": f"{today:%Y-%m-%d}", "variant": variant, "state": state, "w_eq": target[EQUITY],
           "w_safe": target[SAFE], "equity": round(float(acct.equity), 2), "orders": " | ".join(msgs)}
    path = "guardian_log.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(row)
    if msgs:
        notify(f"🛡️ الحارس ({VARIANTS.get(variant, variant)}): {state}\n" + "\n".join(msgs))


if __name__ == "__main__":
    {"backtest": backtest, "live": live}[sys.argv[1] if len(sys.argv) > 1 else "backtest"]()
