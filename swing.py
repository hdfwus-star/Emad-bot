"""
استراتيجيات السوينق — صفقات من أيام لأسابيع على أسهم حلال سيولتها عالية (التكاليف صغيرة نسبةً للحركة).

الاستراتيجيات:
  A) زخم قمة 52 أسبوع (George & Hwang 2004): آخر كل شهر نمسك أقرب الأسهم من قمتها السنوية
  B) اختراق قمة 52 أسبوع بحجم عالي، ووقف متحرك 3×ATR
  C) RSI(2) لـ Connors: شراء الهبوط القوي القصير داخل اتجاه صاعد، وبيع أول ارتداد
  D) ⭐ عماد المركّبة من أنجح المتداولين:
     - فلتر السوق (أونيل/مينيرفيني): SPY فوق متوسط 200 الصاعد ← صفقات زخم؛ غير كذا لا
     - المحرك A (مينيرفيني/رايان/كيل): قالب الاتجاه + نطاق ضيق + اختراق قمة 20 يوم بحجم عالي،
       وقف قاع يوم الاختراق (أقصى 8%)، ثلث الكمية عند +2R أو بعد 5 أيام، والباقي لين يكسر متوسط 10 (كولاماغي)
     - EP (كولاماغي): فجوة 10%+ بحجم 3×، شراء عند كسر قمة يوم الفجوة
     - المحرك B (تاكاشي): سهم كبير نازل 10–15% تحت متوسط 25 وتحت بولينجر السفلي، خروج عند الرجوع للمتوسط
     - حماية: مخاطرة 1% للصفقة، 6 صفقات كحد أقصى، توقف أسبوعي عند −6%، لا تعزيز على خسران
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
    # ---- إضافات الاستراتيجية المركّبة
    h, lo = p["high"], p["low"]
    p["prevclose"] = c.shift()
    p["sma10"] = c.rolling(10).mean()
    p["sma25"] = c.rolling(25).mean()
    p["sma150"] = c.rolling(150).mean()
    p["sma200_1m"] = p["sma200"].shift(21)                     # عشان نعرف إن متوسط 200 صاعد
    p["lo252"] = c.rolling(252).min()
    p["hi20p"] = h.rolling(20).max().shift()                   # أعلى سعر في 20 يوم قبل اليوم
    p["rng10p"] = h.rolling(10).max().shift() / lo.rolling(10).min().shift() - 1   # ضيق النطاق آخر 10 أيام
    sd20 = c.rolling(20).std()
    p["bbl"] = c.rolling(20).mean() - 2 * sd20                 # الخط السفلي لبولينجر
    p["rs"] = (0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1)
               + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1))   # قوة نسبية بأسلوب أونيل
    p["dv50"] = (c * p["volume"]).rolling(50).mean()           # سيولة بالدولار
    return p


# ================================================================ المحاكاة
@dataclass
class Config:
    name: str
    slots: int = 10
    kind: str = "momentum"      # momentum | breakout | rsi2 | hybrid
    market_filter: bool = True  # كاش إذا SPY تحت متوسط 200
    engines: tuple = ()         # للمركّبة: "A" زخم واختراق، "EP" قفزة على خبر، "B" ارتداد تاكاشي
    park: str = ""              # الكاش الفاضي: "" يبقى كاش · "always" في صندوق المؤشر · "filter" فيه بس والسوق صاعد
    b_dev: float = -0.10        # المحرك B: كم تحت متوسط 25 يوم


FIELDS = ["open", "high", "low", "close", "sma5", "sma50", "sma200", "hi252", "ret252", "rsi2", "atr14",
          "volume", "vol50", "prevclose", "sma10", "sma25", "sma150", "sma200_1m", "lo252", "hi20p", "rng10p",
          "bbl", "rs", "dv50"]
_panel_cache = {}


def panel(data: dict, dates) -> dict:
    """جداول عريضة (تاريخ × سهم) لكل حقل — أسرع بكثير من المرور على كل سهم كل يوم."""
    key = (id(data), len(dates))
    if key not in _panel_cache:
        _panel_cache[key] = {f: pd.DataFrame({s: df[f] for s, df in data.items()}).reindex(dates).astype("float32")
                             for f in FIELDS}
    return _panel_cache[key]


def simulate(data: dict, spy: pd.DataFrame, cfg: Config, start=None, end=None, park=None):
    """
    data: {symbol: prepared DataFrame}. يرجع (منحنى الرصيد اليومي، قائمة الصفقات).
    كل الإشارات من إغلاق اليوم، والتنفيذ بافتتاح اليوم اللي بعده.
    """
    if cfg.kind == "hybrid":
        return simulate_hybrid(data, spy, cfg, start, end, park)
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


# ================================================================ الاستراتيجية المركّبة (عماد)
H = dict(
    max_pos=6,            # أقصى صفقات مفتوحة
    risk_a=0.01,          # مخاطرة صفقة الزخم/الخبر من الحساب
    risk_b=0.005,         # مخاطرة صفقة الارتداد (نص)
    max_pos_pct=0.20,     # أقصى قيمة للصفقة من الحساب (بدون رافعة)
    max_stop=0.08,        # أبعد وقف للاختراق 8%
    min_stop=0.02,        # أقرب وقف 2% (عشان ما يضربه التذبذب العادي)
    ep_max_stop=0.10,     # أبعد وقف للقفزة على خبر
    stop_slip=0.001,      # انزلاق إضافي عند ضرب الوقف
    tight=0.12,           # نطاق آخر 10 أيام أضيق من 12%
    vol_break=1.5,        # حجم يوم الاختراق ≥ 1.5× المتوسط
    rs_pct=0.70,          # قوة نسبية: أقوى 30%
    ep_gap=0.10, ep_vol=3.0,
    b_top=200,            # المحرك B على أعلى 200 سهم سيولة فقط (الكبار)
    b_days=10, b_atr=2.5,
    week_dd=-0.06,        # إذا نزل الحساب 6% بالأسبوع: لا صفقات جديدة لين الأسبوع الجاي
)


def simulate_hybrid(data: dict, spy: pd.DataFrame, cfg: Config, start=None, end=None, park=None):
    """
    فلتر السوق (أونيل/مينيرفيني) + المحرك A (قالب الاتجاه + اختراق، خروج كولاماغي) + EP (قفزة على خبر)
    + المحرك B (ارتداد تاكاشي للمتوسط). الإشارات بالإغلاق، والوقف والهدف يُفحصان داخل اليوم من القمة والقاع.
    """
    all_dates = spy.index
    P = panel(data, all_dates)
    syms = np.array(P["close"].columns)
    A = {f: P[f].values for f in FIELDS}
    rs_rank = P["rs"].rank(axis=1, pct=True).values
    dv_rank = P["dv50"].rank(axis=1, ascending=False).values
    sc = spy["close"]
    s200 = sc.rolling(200).mean()
    mkt_up = ((sc > s200) & (s200 > s200.shift(21))).values
    idx = np.arange(len(all_dates))
    if start:
        idx = idx[all_dates[idx] >= pd.Timestamp(start)]
    if end:
        idx = idx[all_dates[idx] < pd.Timestamp(end)]
    col = {s: j for j, s in enumerate(syms)}
    eng = set(cfg.engines)
    cash, pos, trades, curve = 1.0, {}, [], []
    pend_in, pend_out = [], {}
    # الكاش الفاضي في صندوق المؤشر: عائده اليومي (إغلاق لإغلاق)، وتكلفة نقل عند الدخول والخروج منه
    pr = (park.reindex(all_dates).fillna(0).values if (cfg.park and park is not None) else np.zeros(len(all_dates)))
    parked = False          # pend_out: sym -> "all" | "partial"
    week, week_eq, blocked = None, 1.0, False

    def equity():
        return cash + sum(p["sh"] * p["last"] for p in pos.values())

    def sell(sym, frac, px, d):
        nonlocal cash
        p = pos[sym]
        q = p["sh"] if frac >= 1 else p["sh0"] * frac
        q = min(q, p["sh"])
        cash += q * px * (1 - (COST if parked else 0))       # والفلوس ترجع للصندوق
        p["sh"] -= q
        p["proceeds"] += q * px
        if p["sh"] <= 1e-12:
            pos.pop(sym)
            cost = p["sh0"] * p["entry"]
            trades.append({"symbol": sym, "engine": p["eng"], "in": p["day"], "out": d,
                           "ret": p["proceeds"] / cost - 1,
                           "R": (p["proceeds"] - cost) / (p["sh0"] * p["R"]) if p["R"] > 0 else 0, "days": p["n"]})

    for k, i in enumerate(idx):
        d = all_dates[i]
        O, Hh, Lw, C = A["open"][i], A["high"][i], A["low"][i], A["close"][i]
        if cfg.park:
            want = cfg.park == "always" or bool(mkt_up[i - 1] if i else False)
            if want != parked:
                cash *= 1 - COST                   # بيع/شراء صندوق المؤشر
                parked = want
            if parked:
                cash *= 1 + pr[i]
        wk = d.isocalendar()[:2]
        if wk != week:
            week, week_eq, blocked = wk, equity(), False

        # 1) الخروج المعلّق بافتتاح اليوم
        for sym, what in list(pend_out.items()):
            if sym in pos and not np.isnan(O[col[sym]]):
                p = pos[sym]
                sell(sym, 1 / 3 if what == "partial" else 1, O[col[sym]] * (1 - COST), d)
                if what == "partial" and sym in pos:
                    p["partial"], p["stop"] = True, max(p["stop"], p["entry"])   # الباقي على التعادل
        pend_out = {}

        # 2) الدخول المعلّق
        for o in pend_in:
            sym, j = o["sym"], col[o["sym"]]
            if blocked or len(pos) >= H["max_pos"] or sym in pos or np.isnan(O[j]) or O[j] <= 0:
                continue
            if o["type"] == "stop":                       # أمر شراء عند كسر قمة يوم الخبر
                if Hh[j] < o["trigger"]:
                    continue
                px = max(O[j], o["trigger"]) * (1 + COST)
            else:
                px = O[j] * (1 + COST)
            if o["eng"] == "B":
                stop = px - H["b_atr"] * o["atr"]
            else:
                stop = max(o["siglow"], px * (1 - (H["ep_max_stop"] if o["eng"] == "EP" else H["max_stop"])))
                stop = min(stop, px * (1 - H["min_stop"]))
            rps = px - stop
            if rps <= 0:
                continue
            eq_now = equity()
            risk = H["risk_b"] if o["eng"] == "B" else H["risk_a"]
            if o["eng"] == "B" and not mkt_up[i - 1 if i else 0]:
                risk /= 2                                  # السوق نازل: الارتداد بحجم أصغر
            sh = min(eq_now * risk / rps, eq_now * H["max_pos_pct"] / px, cash / px / (1 + COST))
            if sh * px < eq_now * 0.01:
                continue
            cash -= sh * px * (1 + (COST if parked else 0))   # نبيع من الصندوق عشان نشتري السهم
            pos[sym] = {"sh": sh, "sh0": sh, "entry": px, "stop": stop, "R": rps, "eng": o["eng"],
                        "day": d, "n": 0, "last": px, "partial": False, "proceeds": 0.0}
        pend_in = []

        # 3) داخل اليوم: الوقف ثم الهدف (الوقف أول — افتراض متحفظ)
        for sym in list(pos):
            p, j = pos[sym], col[sym]
            if np.isnan(Lw[j]):
                continue
            if Lw[j] <= p["stop"]:
                fill = min(O[j], p["stop"]) if p["day"] != d else p["stop"]
                sell(sym, 1, fill * (1 - COST - H["stop_slip"]), d)
                continue
            if p["eng"] in ("A", "EP") and not p["partial"]:
                tgt = p["entry"] + 2 * p["R"]
                if Hh[j] >= tgt:
                    sell(sym, 1 / 3, max(O[j] if p["day"] != d else tgt, tgt) * (1 - COST), d)
                    if sym in pos:
                        p["partial"], p["stop"] = True, max(p["stop"], p["entry"])

        # 4) تقييم الإغلاق
        for sym, p in pos.items():
            c = C[col[sym]]
            if not np.isnan(c):
                p["last"] = c
                p["n"] += 1
        eq_c = equity()
        curve.append((d, eq_c))
        if eq_c / week_eq - 1 <= H["week_dd"]:
            blocked = True

        # 5) إدارة الصفقات بالإغلاق
        for sym, p in pos.items():
            j = col[sym]
            if p["eng"] == "B":
                if C[j] >= A["sma25"][i, j] or p["n"] >= H["b_days"]:
                    pend_out[sym] = "all"
            elif not p["partial"] and p["n"] >= 5 and C[j] > p["entry"]:
                pend_out[sym] = "partial"                  # كولاماغي: جزء بعد 3–5 أيام
            elif p["partial"] and C[j] < A["sma10"][i, j]:
                pend_out[sym] = "all"                      # الباقي يمشي لين يكسر متوسط 10

        # 6) إشارات جديدة
        if blocked:
            continue
        free = H["max_pos"] - len(pos) + len(pend_out)
        if free <= 0:
            continue
        held = set(pos)
        with np.errstate(invalid="ignore", divide="ignore"):
            cands = []
            if mkt_up[i] or not cfg.market_filter:
                if "A" in eng:
                    tpl = ((C > A["sma150"][i]) & (C > A["sma200"][i]) & (A["sma150"][i] > A["sma200"][i])
                           & (A["sma200"][i] > A["sma200_1m"][i]) & (A["sma50"][i] > A["sma150"][i])
                           & (C > A["sma50"][i]) & (C >= 1.3 * A["lo252"][i]) & (C >= 0.75 * A["hi252"][i])
                           & (rs_rank[i] >= H["rs_pct"]))
                    brk = ((A["rng10p"][i] <= H["tight"]) & (C > A["hi20p"][i])
                           & (A["volume"][i] >= H["vol_break"] * A["vol50"][i]))
                    ok = tpl & brk
                    for j in np.argsort(-np.where(ok, rs_rank[i], -np.inf)):
                        if not ok[j]:
                            break
                        cands.append({"sym": syms[j], "eng": "A", "type": "open", "siglow": float(Lw[j])})
                if "EP" in eng:
                    gap = O / A["prevclose"][i] - 1
                    ok = ((gap >= H["ep_gap"]) & (A["volume"][i] >= H["ep_vol"] * A["vol50"][i])
                          & (C >= O) & (C > A["sma50"][i]))
                    for j in np.argsort(-np.where(ok, gap, -np.inf)):
                        if not ok[j]:
                            break
                        cands.append({"sym": syms[j], "eng": "EP", "type": "stop",
                                      "trigger": float(Hh[j]), "siglow": float(Lw[j])})
            if "B" in eng:
                dev = C / A["sma25"][i] - 1
                ok = (dev <= cfg.b_dev) & (C < A["bbl"][i]) & (dv_rank[i] <= H["b_top"])
                for j in np.argsort(np.where(ok, dev, np.inf)):
                    if not ok[j]:
                        break
                    cands.append({"sym": syms[j], "eng": "B", "type": "open", "atr": float(A["atr14"][i, j])})
        seen = set()
        for c_ in cands:
            if c_["sym"] in held or c_["sym"] in seen:
                continue
            seen.add(c_["sym"])
            pend_in.append(c_)
            if len(pend_in) >= free * 2:
                break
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
    # ---- المركّبة من الخبراء (مينيرفيني/رايان/كيل/كولاماغي + تاكاشي)
    Config("⭐ عماد المركّبة (زخم + خبر + ارتداد)", kind="hybrid", engines=("A", "EP", "B")),
    Config("المحرك A: قالب الاتجاه + اختراق", kind="hybrid", engines=("A",)),
    Config("A + القفزة على خبر", kind="hybrid", engines=("A", "EP")),
    Config("المحرك B: ارتداد تاكاشي (−10%)", kind="hybrid", engines=("B",)),
    Config("المحرك B: ارتداد تاكاشي (−15%)", kind="hybrid", engines=("B",), b_dev=-0.15),
    # ---- النواة + الأطراف: الكاش الفاضي في صندوق المؤشر
    Config("🧺 صندوق المؤشر + فلتر السوق فقط", kind="hybrid", engines=(), park="filter"),
    Config("🧺 صندوق المؤشر + عماد المركّبة", kind="hybrid", engines=("A", "EP", "B"), park="always"),
    Config("🧺 صندوق المؤشر + عماد + فلتر السوق", kind="hybrid", engines=("A", "EP", "B"), park="filter"),
    Config("🧺 صندوق المؤشر + المحرك A", kind="hybrid", engines=("A",), park="always"),
]


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.1f}%"


def run():
    data, bench = load_data()
    spy = bench["SPY"]
    # صندوق المؤشر الحلال SPUS بدأ نهاية 2019 — قبله نستخدم SPY كبديل للاختبار فقط
    r_spy = spy["close"].pct_change()
    r_spus = bench["SPUS"]["close"].pct_change().reindex(spy.index) if "SPUS" in bench else pd.Series(np.nan, spy.index)
    park = r_spus.where(r_spus.notna() & r_spus.shift().notna(), r_spy).fillna(0)
    combo = (1 + park).cumprod()
    bench["SPY ثم SPUS"] = pd.DataFrame({"close": combo})
    periods = [("التصميم", START, str(SPLIT)), ("التحقق (ما انصممت عليه)", str(SPLIT), None)]
    L = [f"# تقرير استراتيجيات السوينق — {datetime.now(NY):%Y-%m-%d}", "",
         f"أسهم حلال سيولتها عالية: **{len(data)}** · تكاليف 0.05% بكل اتجاه · دخول وخروج بافتتاح اليوم التالي", "",
         "⚠️ الأسهم مختارة من الموجودة والسائلة اليوم وبالفحص الشرعي الحالي — هذا يجمّل النتائج شوي، "
         "فالمقياس الحقيقي هو: هل تتفوق على SPUS (صندوق المؤشر الحلال)؟", ""]
    summary, breakdown, all_trades = {}, [], []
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
            eq, tr = simulate(data, spy, cfg, a, b, park)
            m = metrics(eq, tr)
            summary.setdefault(cfg.name, {})[label] = m
            if m:
                L.append(f"| {cfg.name} | {pct(m['CAGR'])} | {pct(m['MaxDD'])} | {m['Sharpe']:.2f} | "
                         f"{m['PosMonths']:.0%} | {m.get('Trades', 0)} | {m.get('Win', 0):.0%} | "
                         f"{pct(m.get('AvgTrade'))} | {m.get('AvgDays', 0):.0f} |")
            print(cfg.name, label, {k: round(v, 3) for k, v in m.items()}, flush=True)
            if cfg.kind == "hybrid" and "engine" in tr:
                if cfg.engines == ("A", "EP", "B") and not cfg.park:
                    for e, g in tr.groupby("engine"):
                        breakdown.append(f"| {label} | {e} | {len(g)} | {(g['ret'] > 0).mean():.0%} | "
                                         f"{pct(g['ret'].mean())} | {g['R'].mean():+.2f}R | {g['days'].mean():.0f} |")
                all_trades.append(tr.assign(strategy=cfg.name, period=label))
        L.append("")
    if breakdown:
        L += ["## تفصيل محركات عماد المركّبة", "",
              "A = قالب الاتجاه + اختراق · EP = قفزة على خبر · B = ارتداد تاكاشي", "",
              "| الفترة | المحرك | صفقات | نسبة الربح | متوسط الصفقة | متوسط R | أيام |", "|---|---|---|---|---|---|---|"]
        L += breakdown + [""]
    if all_trades:
        pd.concat(all_trades).to_csv("swing_trades.csv", index=False)
    # الحكم: لازم تتفوق على SPUS (أو SPY إذا SPUS ما يغطي) في الفترتين
    L += ["## الحكم", ""]
    winners = []
    for cfg in CONFIGS:
        ok = True
        for label, _, _ in periods:
            m = summary[cfg.name].get(label, {})
            ref = summary.get("SPY ثم SPUS", {}).get(label)
            if not m or not ref or m["CAGR"] <= ref["CAGR"] or m["Sharpe"] <= ref["Sharpe"]:
                ok = False
        if ok:
            winners.append(cfg.name)
    L.append(("✅ تفوقت على صندوق المؤشر الحلال في الفترتين (عائد وشارب): " + "، ".join(winners)) if winners else
             "❌ ولا استراتيجية تفوقت على صندوق المؤشر الحلال في الفترتين — الشراء والاحتفاظ أفضل.")
    L += ["", "المرجع للحكم: «SPY ثم SPUS» = SPY لين بداية SPUS نهاية 2019، وبعدها SPUS (عائد وشارب لازم أعلى في الفترتين)."]
    open("swing_report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    run()
