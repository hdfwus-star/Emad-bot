"""
استراتيجيات السوينق — صفقات من أيام لأسابيع على أسهم حلال سيولتها عالية (التكاليف صغيرة نسبةً للحركة).

الاستراتيجيات:
  A) زخم قمة 52 أسبوع (George & Hwang 2004): آخر كل شهر نمسك أقرب الأسهم من قمتها السنوية
  B) اختراق قمة 52 أسبوع بحجم عالي، ووقف متحرك 3×ATR
  C) RSI(2) لـ Connors: شراء الهبوط القوي القصير داخل اتجاه صاعد، وبيع أول ارتداد
كلها شراء فقط، وكلها تطلع كاش إذا السوق كامل (SPY) تحت متوسط 200 يوم (إلا RSI2 الأصلية).

الاختبار:
  - التصميم: 2017–2022 · التحقق: 2023 لين اليوم (فترة ما انصممت عليها الإعدادات)
  - تكاليف 0.05% بكل اتجاه، الدخول والخروج بسعر افتتاح اليوم التالي للإشارة
  - مقارنة مع الشراء والاحتفاظ بـ SPY و SPUS (صندوق مؤشر حلال)

تحيّز لازم تعرفه: الأسهم مختارة من الموجودة اليوم وسيولتها عالية اليوم، والفحص الشرعي بآخر قوائم —
هذا يجمّل النتائج شوي (survivorship bias). عشان كذا المقارنة مع SPUS مهمة.
"""
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
COST = 0.0005
START = os.environ.get("SW_START", "2016-01-01")
SPLIT = pd.Timestamp(os.environ.get("SW_SPLIT", "2023-01-01")).date()


# ================================================================ المؤشرات
def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def prepare(px: pd.DataFrame) -> pd.DataFrame:
    """px: أعمدة open/high/low/close/volume لسهم واحد، index تواريخ."""
    p = px.copy()
    c = p["close"]
    p["sma5"] = c.rolling(5).mean()
    p["sma50"] = c.rolling(50).mean()
    p["sma200"] = c.rolling(200).mean()
    p["hi252"] = c.rolling(252).max()
    p["ret252"] = c / c.shift(252) - 1
    p["rsi2"] = rsi(c, 2)
    tr = pd.concat([p["high"] - p["low"], (p["high"] - c.shift()).abs(), (p["low"] - c.shift()).abs()], axis=1).max(axis=1)
    p["atr14"] = tr.rolling(14).mean()
    p["vol50"] = p["volume"].rolling(50).mean()
    return p


# ================================================================ المحاكاة
@dataclass
class Config:
    name: str
    slots: int = 10
    kind: str = "momentum"      # momentum | breakout | rsi2
    market_filter: bool = True  # كاش إذا SPY تحت متوسط 200


FIELDS = ["open", "close", "sma5", "sma50", "sma200", "hi252", "ret252", "rsi2", "atr14", "volume", "vol50"]
_panel_cache = {}


def panel(data: dict, dates) -> dict:
    """جداول عريضة (تاريخ × سهم) لكل حقل — أسرع بكثير من المرور على كل سهم كل يوم."""
    key = (id(data), len(dates))
    if key not in _panel_cache:
        _panel_cache[key] = {f: pd.DataFrame({s: df[f] for s, df in data.items()}).reindex(dates) for f in FIELDS}
    return _panel_cache[key]


def simulate(data: dict, spy: pd.DataFrame, cfg: Config, start=None, end=None):
    """
    data: {symbol: prepared DataFrame}. يرجع (منحنى الرصيد اليومي، قائمة الصفقات).
    كل الإشارات من إغلاق اليوم، والتنفيذ بافتتاح اليوم اللي بعده.
    """
    all_dates = spy.index
    P = panel(data, all_dates)
    syms = np.array(P["close"].columns)
    A = {f: P[f].values for f in FIELDS}
    idx = np.arange(len(all_dates))
    if start:
        idx = idx[all_dates[idx] >= pd.Timestamp(start)]
    if end:
        idx = idx[all_dates[idx] < pd.Timestamp(end)]
    spy_ok = (spy["close"] > spy["sma200"]).values
    col = {s: j for j, s in enumerate(syms)}
    cash, pos, trades, curve = 1.0, {}, [], []
    pending_buy, pending_sell = [], set()
    for k, i in enumerate(idx):
        d = all_dates[i]
        # 1) التنفيذ بافتتاح اليوم
        for sym in list(pending_sell):
            o = A["open"][i, col[sym]]
            if sym not in pos or np.isnan(o):
                continue
            px = o * (1 - COST)
            p = pos.pop(sym)
            cash += p["shares"] * px
            trades.append({"symbol": sym, "in": p["day"], "out": d, "ret": px / p["entry"] - 1, "days": p["n"]})
        pending_sell = set()
        if pending_buy:
            equity = cash + sum(p["shares"] * p["last"] for p in pos.values())
            for sym in pending_buy:
                o = A["open"][i, col[sym]]
                if len(pos) >= cfg.slots or sym in pos or np.isnan(o) or o <= 0:
                    continue
                px = o * (1 + COST)
                alloc = min(equity / cfg.slots, cash)
                if alloc <= 1e-9:
                    break
                sh = alloc / px
                cash -= sh * px
                pos[sym] = {"shares": sh, "entry": px, "peak": px, "day": d, "n": 0, "last": px}
        pending_buy = []
        # 2) تقييم بإغلاق اليوم
        for sym, p in pos.items():
            c = A["close"][i, col[sym]]
            if not np.isnan(c):
                p["last"] = c
                p["peak"] = max(p["peak"], c)
                p["n"] += 1
        curve.append((d, cash + sum(p["shares"] * p["last"] for p in pos.values())))
        # 3) الإشارات بإغلاق اليوم
        C, mkt = A["close"][i], bool(spy_ok[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            if cfg.kind == "momentum":
                month_end = k + 1 >= len(idx) or all_dates[idx[k + 1]].month != d.month
                if not month_end:
                    continue
                if cfg.market_filter and not mkt:
                    pending_sell = set(pos)
                    continue
                score = C / A["hi252"][i]
                ok = (C > A["sma200"][i]) & (A["ret252"][i] > 0) & ~np.isnan(score)
                order = np.argsort(-np.where(ok, score, -np.inf))[:cfg.slots]
                top = [syms[j] for j in order if ok[j]]
                pending_sell = {s for s in pos if s not in top}
                pending_buy = [s for s in top if s not in pos]
            elif cfg.kind == "breakout":
                for s, p in pos.items():
                    j = col[s]
                    if C[j] < p["peak"] - 3 * A["atr14"][i, j] or C[j] < A["sma50"][i, j] or (cfg.market_filter and not mkt):
                        pending_sell.add(s)
                if not cfg.market_filter or mkt:
                    vr = A["volume"][i] / A["vol50"][i]
                    ok = (C >= A["hi252"][i]) & (vr > 1.5)
                    order = np.argsort(-np.where(ok, vr, -np.inf))
                    pending_buy = [syms[j] for j in order[:cfg.slots * 2] if ok[j] and syms[j] not in pos]
            elif cfg.kind == "rsi2":
                for s, p in pos.items():
                    j = col[s]
                    if C[j] > A["sma5"][i, j] or p["n"] >= 10:
                        pending_sell.add(s)
                if not cfg.market_filter or mkt:
                    r2 = A["rsi2"][i]
                    ok = (C > A["sma200"][i]) & (C < A["sma5"][i]) & (r2 < 10)
                    order = np.argsort(np.where(ok, r2, np.inf))
                    pending_buy = [syms[j] for j in order[:cfg.slots * 2] if ok[j] and syms[j] not in pos]
    eq = pd.Series(dict(curve))
    return eq, pd.DataFrame(trades)


def metrics(eq: pd.Series, trades: pd.DataFrame) -> dict:
    if len(eq) < 20:
        return {}
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    dd = (eq / eq.cummax() - 1).min()
    out = {"CAGR": (eq.iloc[-1] / eq.iloc[0]) ** (1 / max(yrs, 0.1)) - 1, "MaxDD": dd,
           "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0,
           "Total": eq.iloc[-1] / eq.iloc[0] - 1}
    if not trades.empty:
        out.update({"Trades": len(trades), "Win": (trades["ret"] > 0).mean(),
                    "AvgTrade": trades["ret"].mean(), "AvgDays": trades["days"].mean()})
    mon = eq.resample("ME").last().pct_change().dropna()
    out["PosMonths"] = (mon > 0).mean() if len(mon) else np.nan
    return out


def buy_hold(df: pd.DataFrame, start=None, end=None) -> pd.Series:
    c = df["close"]
    if start:
        c = c[c.index >= pd.Timestamp(start)]
    if end:
        c = c[c.index < pd.Timestamp(end)]
    return c / c.iloc[0] if len(c) else c


# ================================================================ البيانات
def load_data():
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from scanner import universe
    k, s = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
    trading, data = TradingClient(k, s, paper=True), StockHistoricalDataClient(k, s)
    end = datetime.now(NY) - timedelta(minutes=20)

    def bars(syms, start):
        for feed in (DataFeed.SIP, DataFeed.IEX):
            try:
                return data.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Day,
                                                            start=start, end=end, feed=feed, adjustment="all")).df
            except Exception as e:
                last = e
        print("⚠️", last)
        return pd.DataFrame()

    # 1) الأسهم الأعلى سيولة اليوم
    syms = universe(trading)
    recent = []
    for i in range(0, len(syms), 1000):
        df = bars(syms[i:i + 1000], end - timedelta(days=45))
        if not df.empty:
            recent.append(df)
    r = pd.concat(recent).reset_index()
    r["dv"] = r["close"] * r["volume"]
    liq = r.groupby("symbol").agg(dv=("dv", "mean"), px=("close", "last"))
    liq = liq[(liq["px"] > 10)].sort_values("dv", ascending=False)
    top = list(liq.index[:int(os.environ.get("SW_TOP", "800"))])
    print(f"أعلى سيولة: {len(top)} سهم", flush=True)

    # 2) الفحص الشرعي
    from guards import sec_shares_outstanding
    from halal import screen
    halal_syms, verdict = [], {}
    for j, sym in enumerate(top):
        res = screen(sym, float(liq.loc[sym, "px"]), sec_shares_outstanding(sym))
        verdict[sym] = {"halal": bool(res["halal"]), "reason": res["reason"]}
        if res["halal"]:
            halal_syms.append(sym)
        if (j + 1) % 100 == 0:
            print(f"  فحص شرعي {j + 1}/{len(top)} — متوافق {len(halal_syms)}", flush=True)
    json.dump(verdict, open("swing_halal.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"متوافق شرعاً: {len(halal_syms)}", flush=True)

    # 3) التاريخ الكامل
    out = {}
    for i in range(0, len(halal_syms), 100):
        df = bars(halal_syms[i:i + 100], datetime.fromisoformat(START).replace(tzinfo=NY))
        for sym in (df.index.get_level_values(0).unique() if not df.empty else []):
            x = df.xs(sym, level="symbol")
            x.index = pd.to_datetime(x.index.tz_convert(NY).date)
            out[sym] = prepare(x[["open", "high", "low", "close", "volume"]])
        print(f"  تاريخ: {min(i + 100, len(halal_syms))}/{len(halal_syms)}", flush=True)
    bench = {}
    for b in ("SPY", "SPUS"):
        df = bars(b, datetime.fromisoformat(START).replace(tzinfo=NY))
        if not df.empty:
            x = df.xs(b, level="symbol")
            x.index = pd.to_datetime(x.index.tz_convert(NY).date)
            bench[b] = prepare(x[["open", "high", "low", "close", "volume"]])
    return out, bench


CONFIGS = [
    Config("زخم قمة 52 أسبوع (10 أسهم، شهري)", 10, "momentum"),
    Config("زخم قمة 52 أسبوع (5 أسهم، شهري)", 5, "momentum"),
    Config("اختراق قمة 52 أسبوع + وقف متحرك", 10, "breakout"),
    Config("RSI(2) الأصلية", 10, "rsi2", market_filter=False),
    Config("RSI(2) + فلتر السوق", 10, "rsi2", market_filter=True),
]


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.1f}%"


def run():
    data, bench = load_data()
    spy = bench["SPY"]
    periods = [("التصميم", START, str(SPLIT)), ("التحقق (ما انصممت عليه)", str(SPLIT), None)]
    L = [f"# تقرير استراتيجيات السوينق — {datetime.now(NY):%Y-%m-%d}", "",
         f"أسهم حلال سيولتها عالية: **{len(data)}** · تكاليف 0.05% بكل اتجاه · دخول وخروج بافتتاح اليوم التالي", "",
         "⚠️ الأسهم مختارة من الموجودة والسائلة اليوم وبالفحص الشرعي الحالي — هذا يجمّل النتائج شوي، "
         "فالمقياس الحقيقي هو: هل تتفوق على SPUS (صندوق المؤشر الحلال)؟", ""]
    summary = {}
    for label, a, b in periods:
        L += [f"## {label}: {a} → {b or 'اليوم'}", "",
              "| الاستراتيجية | عائد سنوي | أكبر نزول | شارب | شهور رابحة | صفقات | نسبة الربح | متوسط الصفقة | أيام |",
              "|---|---|---|---|---|---|---|---|---|"]
        for nm, df in bench.items():
            eq = buy_hold(df, a, b)
            m = metrics(eq, pd.DataFrame())
            if m:
                L.append(f"| 📈 شراء واحتفاظ {nm} | {pct(m['CAGR'])} | {pct(m['MaxDD'])} | {m['Sharpe']:.2f} | "
                         f"{m['PosMonths']:.0%} | — | — | — | — |")
                summary.setdefault(nm, {})[label] = m
        for cfg in CONFIGS:
            eq, tr = simulate(data, spy, cfg, a, b)
            m = metrics(eq, tr)
            summary.setdefault(cfg.name, {})[label] = m
            if m:
                L.append(f"| {cfg.name} | {pct(m['CAGR'])} | {pct(m['MaxDD'])} | {m['Sharpe']:.2f} | "
                         f"{m['PosMonths']:.0%} | {m.get('Trades', 0)} | {m.get('Win', 0):.0%} | "
                         f"{pct(m.get('AvgTrade'))} | {m.get('AvgDays', 0):.0f} |")
            print(cfg.name, label, {k: round(v, 3) for k, v in m.items()}, flush=True)
        L.append("")
    # الحكم: لازم تتفوق على SPUS (أو SPY إذا SPUS ما يغطي) في الفترتين
    L += ["## الحكم", ""]
    winners = []
    for cfg in CONFIGS:
        ok = True
        for label, _, _ in periods:
            m = summary[cfg.name].get(label, {})
            ref = summary.get("SPUS", {}).get(label) or summary.get("SPY", {}).get(label)
            if not m or not ref or m["CAGR"] <= ref["CAGR"] or m["Sharpe"] <= ref["Sharpe"]:
                ok = False
        if ok:
            winners.append(cfg.name)
    L.append(("✅ تفوقت على صندوق المؤشر الحلال في الفترتين (عائد وشارب): " + "، ".join(winners)) if winners else
             "❌ ولا استراتيجية تفوقت على صندوق المؤشر الحلال في الفترتين — الشراء والاحتفاظ أفضل.")
    open("swing_report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    run()
