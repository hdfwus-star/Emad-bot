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
    # الأوقات بتوقيت نيويورك (البوت يحوّل تلقائياً، ما يهمك فرق التوقيت الصيفي)
    open_window: tuple = (time(9, 45), time(10, 30))
    close_window: tuple = (time(15, 0), time(15, 50))
    flatten_at: time = time(15, 55)    # يقفل كل شي قبل الإغلاق، ما نبيّت صفقات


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


def opening_range(bars: pd.DataFrame) -> Optional[tuple]:
    """أعلى وأقل سعر في أول 15 دقيقة (9:30 - 9:45)."""
    t = bars.index.tz_convert("America/New_York").time
    first = bars[(t >= time(9, 30)) & (t < time(9, 45))]
    if len(first) < 3:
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
    if len(bars) < 4:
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

    # --- الإعداد الأول: اختراق نطاق الافتتاح ---
    orng = opening_range(df)
    if orng and not orb_already_taken:
        hi, lo = orng
        width = hi - lo
        first_close_above = close > hi and float(prev["close"]) <= hi
        if width > 0 and first_close_above:
            sig = Signal(symbol, "ORB", entry=close,
                         stop=round(hi - width / 2, 2),
                         target=round(close + width * s.orb_target_mult, 2), bar_time=ts)
            if _risk_ok(sig, s):
                return sig

    # --- الإعداد الثاني: ارتداد من VWAP بشمعة خضراء ---
    touched = float(last["low"]) <= vwap * (1 + s.vwap_touch_tolerance)
    green = close > float(last["open"])
    if touched and green:
        stop = round(min(float(last["low"]), vwap) * 0.998, 2)
        stop = min(stop, round(close * (1 - s.min_risk_pct), 2))  # وقف أوسع من التكاليف
        risk = close - stop
        if risk > 0:
            sig = Signal(symbol, "VWAP_PULLBACK", entry=close, stop=stop,
                         target=round(close + s.pullback_rr * risk, 2), bar_time=ts)
            if _risk_ok(sig, s):
                return sig
    return None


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
