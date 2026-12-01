"""
منطق الاستراتيجية (بدون أي اتصال بالوسيط) — مأخوذ من فيديوهات حساب أحمد سرحان:

1) الفلتر:   Float أقل من 20 مليون سهم  +  حجم تداول نسبي (RVOL) فوق 2
2) الأوقات:  أول ساعة بعد الافتتاح + آخر ساعة قبل الإغلاق فقط
3) VWAP:     السعر فوق VWAP = نشتري / تحته = نترك السهم / بعيد عنه = ننتظر الرجوع
4) ORB:      نطاق أول 15 دقيقة (3 شمعات 5 دقائق) -> شمعة تقفل فوق القمة -> دخول
             الهدف = عرض النطاق فوق الدخول / الوقف = نص النطاق تحت القمة
5) ارتداد VWAP: السعر فوق الخط، يلمسه، وتطلع شمعة خضراء -> دخول
6) معاييره الخمسة الإجبارية: سعر فوق 5$، RVOL فوق 2 واليوم أخضر، فوق متوسط 200 يوم،
   ما فيه إعلان أرباح خلال 3 أيام، ووقف خسارة واضح
7) فكرة مؤشره StockEdge: باك تست على السهم نفسه قبل الدخول، يمنع الأسهم الخسرانة
   ويختار هدف واحد بس للسهم (الأفضل تاريخياً)
"""
from dataclasses import dataclass
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Settings:
    max_float: float = 20_000_000      # أقل من 20 مليون سهم = سهم خفيف
    min_rvol: float = 2.0              # التداول ضعف العادي
    min_price: float = 5.0             # معيار سرحان الأول: تحت 5$ مرفوض (سهل التلاعب فيه)
    max_price: float = 50.0
    max_vwap_extension: float = 0.02   # لا ندخل إذا السعر أبعد من 2% فوق VWAP
    vwap_touch_tolerance: float = 0.002  # لمس الخط = ضمن 0.2%
    pullback_rr: float = 2.0           # هدف الارتداد = ضعف المخاطرة
    orb_target_mult: float = 1.0       # هدف الاختراق = عرض النطاق × هذا الرقم
    min_risk_pct: float = 0.008        # الوقف لازم يبعد 0.8% على الأقل، وإلا التكاليف تاكل الصفقة
    max_risk_pct: float = 0.08         # والوقف البعيد جداً (فوق 8%) = مخاطرة ما تستاهل
    use_orb: bool = True               # إعداد اختراق نطاق الافتتاح
    use_pullback: bool = True          # إعداد الارتداد من VWAP
    atr_stop_mult: float = 0.0         # >0: الوقف = الدخول - (هذا × متوسط مدى الشمعة ATR) — أوسع للأسهم السريعة
    orb_minutes: int = 15              # نطاق الافتتاح: 15 دقيقة (سرحان) أو 5 دقايق (أول شمعة)
    orb_stop: str = "half"             # "half" = نص النطاق (سرحان) · "low" = قاع النطاق
    exit_mode: str = "target"          # "target" هدف ثابت · "vwap" نطلع إذا قفل تحت VWAP · "ema9" وقف متحرك أسرع (متوسط 9 شمعات)
    breakeven_r: float = 1.0           # ننقل الوقف للدخول عند هالربح (0 = لا)
    min_vwap_dist: float = 0.0         # >0: ما ندخل والسعر لاصق في VWAP (لمس الخط غالباً بداية كسره)
    min_day_change: float = -1.0       # السهم لازم يكون صاعد من افتتاح اليوم بهالنسبة على الأقل
    max_day_change: float = 9.0        # وما يكون طار من الافتتاح أكثر من كذا (فات الوقت)
    # الأوقات بتوقيت نيويورك (البوت يحوّل تلقائياً، ما يهمك فرق التوقيت الصيفي)
    open_window: tuple = (time(9, 45), time(10, 30))
    close_window: tuple = (time(15, 0), time(15, 50))
    flatten_at: time = time(15, 55)    # يقفل كل شي قبل الإغلاق، ما نبيّت صفقات


def apply_params(base: "Settings", params: dict) -> "Settings":
    """يطبق تعديلات نسخة (من JSON) على الإعدادات. الأوقات تنكتب "09:35"."""
    from dataclasses import replace
    p = dict(params)
    for k in ("open_window", "close_window"):
        if k in p and isinstance(p[k][0], str):
            p[k] = tuple(time.fromisoformat(x) for x in p[k])
    return replace(base, **p)


@dataclass
class Signal:
    symbol: str
    setup: str          # "ORB" أو "VWAP_PULLBACK"
    entry: float
    stop: float
    target: float
    bar_time: pd.Timestamp

    @property
    def risk_per_share(self) -> float:
        return self.entry - self.stop


def add_vwap(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: شمعات يوم واحد فيها open/high/low/close/volume مرتبة زمنياً."""
    df = bars.copy()
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol = df["volume"].cumsum().replace(0, pd.NA)
    df["vwap"] = (typical * df["volume"]).cumsum() / cum_vol
    return df


def trail_line(bars: pd.DataFrame, mode: str) -> float:
    """خط الخروج المتحرك: VWAP أو متوسط 9 شمعات (EMA9)."""
    if mode == "ema9":
        return float(bars["close"].ewm(span=9, adjust=False).mean().iloc[-1])
    return float(add_vwap(bars)["vwap"].iloc[-1])


def atr(bars: pd.DataFrame, n: int = 14) -> float:
    """متوسط مدى الشمعة (Average True Range) — يقيس سرعة حركة السهم."""
    h, l, c = bars["high"], bars["low"], bars["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def opening_range(bars: pd.DataFrame, minutes: int = 15) -> Optional[tuple]:
    """أعلى وأقل سعر في أول N دقيقة من الجلسة."""
    t = bars.index.tz_convert("America/New_York").time
    end = (pd.Timestamp("2000-01-01 09:30") + pd.Timedelta(minutes=minutes)).time()
    first = bars[(t >= time(9, 30)) & (t < end)]
    if len(first) < max(1, minutes // 5):
        return None
    return float(first["high"].max()), float(first["low"].min())


def in_window(ts: pd.Timestamp, s: Settings) -> bool:
    t = ts.tz_convert("America/New_York").time()
    return any(a <= t <= b for a, b in (s.open_window, s.close_window))


def screen_reason(float_shares: Optional[float], rvol: float, price: float, s: Settings,
                  change_pct: float = 1.0, sma200: Optional[float] = None,
                  days_to_earnings: Optional[int] = None) -> str:
    """يرجع سبب الرفض بالعربي، أو "" إذا السهم عدّى الفلتر + معايير سرحان الخمسة."""
    if float_shares is None or float_shares <= 0:
        return "Float غير معروف"
    if float_shares >= s.max_float:
        return "Float كبير"
    if not (s.min_price <= price <= s.max_price):
        return "السعر خارج النطاق"
    if rvol < s.min_rvol:
        return "حجم التداول ضعيف"
    if change_pct <= 0:
        return "اليوم أحمر"
    if sma200 is not None and price <= sma200:
        return "تحت متوسط 200 يوم"
    if days_to_earnings is not None and 0 <= days_to_earnings <= 3:
        return "أرباح خلال 3 أيام"
    return ""


def match_screen(open_gap: float, open_price: float, avg_vol: float, sma200: Optional[float],
                 s: Settings) -> str:
    """
    نفس فلتر الباك تست بالضبط (backtest_real.find_gappers + sma200_ok) — عشان البوت الحي
    يتداول نفس الأسهم اللي انختبرت. الحجم النسبي ينفحص لحظة الإشارة، مو هنا.
    """
    if not (0.04 <= open_gap <= 0.60):
        return "فجوة الافتتاح خارج 4–60%"
    if not (s.min_price <= open_price <= s.max_price):
        return "السعر خارج النطاق"
    if avg_vol < 100_000:
        return "سيولة ضعيفة"
    if sma200 is not None and open_price <= sma200:
        return "تحت متوسط 200 يوم"
    return ""


def passes_screen(*args, **kwargs) -> bool:
    return screen_reason(*args, **kwargs) == ""


TARGET_VARIANTS = [(0.5, 1.0), (1.0, 2.0), (1.5, 3.0), (2.0, 4.0)]  # (هدف الاختراق، هدف الارتداد)


def pick_target(results_by_variant: dict, min_trades: int = 8):
    """
    فكرة StockEdge: من نتائج الباك تست لكل هدف، اختر هدف واحد.
    يرجع None = السهم ممنوع الدخول عليه.
    results_by_variant: {(orb_mult, pullback_rr): [R, R, ...]}
    """
    best, best_avg = None, 0.0
    for variant, rs in results_by_variant.items():
        if len(rs) < min_trades:
            continue
        avg = sum(rs) / len(rs)
        if avg > best_avg:
            best, best_avg = variant, avg
    return best, best_avg


def check_signal(symbol: str, bars: pd.DataFrame, s: Settings,
                 orb_already_taken: bool = False) -> Optional[Signal]:
    """
    يفحص آخر شمعة مقفلة فقط. الدخول يكون مع افتتاح الشمعة اللي بعدها
    (نستخدم إغلاق الشمعة كتقدير لسعر الدخول).
    """
    if len(bars) < 2:
        return None
    df = add_vwap(bars)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    ts = df.index[-1]

    if not in_window(ts, s):
        return None
    vwap = float(last["vwap"])
    close = float(last["close"])

    # قاعدة 2: تحت VWAP -> نترك السهم خالص
    if close <= vwap:
        return None
    # قاعدة 3: بعيد عن VWAP -> ننتظر
    if (close - vwap) / vwap > s.max_vwap_extension:
        return None
    # تعديلات "سرحان المحسّن" (مبنية على 525 صفقة)
    if (close - vwap) / vwap < s.min_vwap_dist:
        return None
    day_chg = close / float(df["open"].iloc[0]) - 1
    if not (s.min_day_change < day_chg <= s.max_day_change):
        return None

    a = atr(df) if s.atr_stop_mult > 0 else 0.0

    # --- الإعداد الأول: اختراق نطاق الافتتاح ---
    orng = opening_range(df, s.orb_minutes) if s.use_orb else None
    if orng and not orb_already_taken:
        hi, lo = orng
        width = hi - lo
        first_close_above = close > hi and float(prev["close"]) <= hi
        if width > 0 and first_close_above:
            stop = (hi - width / 2) if s.orb_stop == "half" else lo
            if a:
                stop = min(stop, close - s.atr_stop_mult * a)
            sig = Signal(symbol, "ORB", entry=close,
                         stop=round(stop, 2),
                         target=round(close + width * s.orb_target_mult, 2), bar_time=ts)
            if s.exit_mode in ("vwap", "ema9"):  # هدف بعيد جداً — الخروج يصير بقفلة تحت VWAP
                sig.target = round(close + 20 * sig.risk_per_share, 2)
            if _risk_ok(sig, s):
                return sig

    # --- الإعداد الثاني: ارتداد من VWAP بشمعة خضراء ---
    touched = float(last["low"]) <= vwap * (1 + s.vwap_touch_tolerance)
    green = close > float(last["open"])
    if s.use_pullback and touched and green:
        stop = round(min(float(last["low"]), vwap) * 0.998, 2)
        if a:
            stop = min(stop, round(close - s.atr_stop_mult * a, 2))
        stop = min(stop, round(close * (1 - s.min_risk_pct), 2))  # وقف أوسع من التكاليف
        risk = close - stop
        if risk > 0:
            sig = Signal(symbol, "VWAP_PULLBACK", entry=close, stop=stop,
                         target=round(close + (20 if s.exit_mode in ("vwap", "ema9") else s.pullback_rr) * risk, 2), bar_time=ts)
            if _risk_ok(sig, s):
                return sig
    return None


def features(bars: pd.DataFrame, sig: "Signal", ctx: Optional[dict] = None) -> dict:
    """
    وصف رقمي للحظة الدخول — نفس الدالة للباك تست وللبوت الحي، عشان النموذج يشوف نفس الشي.
    ctx (اختياري): gap, rvol, shares, spy_change, news
    """
    df = add_vwap(bars)
    last = df.iloc[-1]
    close = float(last["close"])
    t = df.index[-1].tz_convert("America/New_York")
    orng = opening_range(df)
    day_open = float(df["open"].iloc[0])
    vols = df["volume"]
    f = {
        "setup_orb": 1.0 if sig.setup == "ORB" else 0.0,
        "minute": (t.hour - 9) * 60 + t.minute - 30,
        "vwap_dist": (close - float(last["vwap"])) / close,
        "orb_width": ((orng[0] - orng[1]) / close) if orng else 0.0,
        "risk_pct": sig.risk_per_share / close,
        "reward_risk": (sig.target - sig.entry) / sig.risk_per_share if sig.risk_per_share > 0 else 0.0,
        "atr_pct": atr(df) / close,
        "day_change": close / day_open - 1,
        "last_bar_vol_ratio": float(vols.iloc[-1] / max(vols.iloc[:-1].mean(), 1)),
        "last_bar_body": (close - float(last["open"])) / close,
        "high_dist": (float(df["high"].max()) - close) / close,
    }
    for k in ("gap", "rvol", "shares", "spy_change", "news"):
        f[k] = float((ctx or {}).get(k) or 0.0)
    f["log_shares"] = float(np.log10(f.pop("shares") + 1))
    return f


def _risk_ok(sig: "Signal", s: Settings) -> bool:
    r = sig.risk_per_share / sig.entry
    return s.min_risk_pct <= r <= s.max_risk_pct


def position_size(equity: float, buying_power: float, sig: Signal,
                  risk_pct: float) -> int:
    """كمية الأسهم بحيث لو ضرب الوقف تخسر risk_pct من المحفظة فقط."""
    if sig.risk_per_share <= 0:
        return 0
    qty = int((equity * risk_pct) / sig.risk_per_share)
    max_by_cash = int((buying_power * 0.95) / sig.entry)
    return max(0, min(qty, max_by_cash))
