"""
بوت المضاربة اللحظية على الأسهم الأمريكية — وسيط Alpaca (يبدأ على الحساب التجريبي).

التشغيل:
    pip install alpaca-py pandas requests
    set ALPACA_KEY=...      (ويندوز)
    set ALPACA_SECRET=...
    set FMP_KEY=...         (اختياري: لجلب عدد الأسهم الحرة Float)
    python bot.py

الشرطين الأساسية قبل أي سهم:
    - يعدّي الفحص الشرعي التلقائي (halal.py) أو موجود في halal.txt
    - Float معروف (من FMP أو من floats.csv)
    - يعدّي معايير سرحان الخمسة + الباك تست الخاص فيه
    - السوق مو خايف (VIX)
"""
import csv
import json
import logging
import os
import time as pytime
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import MarketMoversRequest, MostActivesRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderType, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (GetOrdersRequest, LimitOrderRequest, ReplaceOrderRequest,
                                     StopLossRequest, TakeProfitRequest)

from dataclasses import replace

from scanner import scan
from halal import is_halal
from notify import notify
from guards import monte_carlo, risk_check, sec_red_flags, sec_shares_outstanding
from collections import Counter

import numpy as np

from strategy import (Settings, apply_params, check_signal, features, match_screen, position_size,
                      trail_line)

# ====================== الإعدادات ======================
PAPER = os.environ.get("LIVE", "") != "YES"  # تجريبي دائماً إلا إذا كتبت LIVE=YES بنفسك
START_WINDOW = os.environ.get("START_WINDOW")  # مثلاً "08:50-09:40": يشتغل بس إذا بدأ بهالفترة (نيويورك)
RUN_UNTIL = os.environ.get("RUN_UNTIL")  # مثلاً "10:35" = يوقف البوت هالوقت بتوقيت نيويورك (لـ GitHub Actions)
RISK_PER_TRADE = 0.01        # 1% من المحفظة بكل صفقة (سرحان يقول الحد الأقصى 2%)
VIX_MAX = 30                 # فوق 30 = السوق خايف -> لا تداول (من فيديو الانتخابات)
VIX_JUMP_MAX = 0.30          # إذا قفز VIX أكثر من 30% عن أمس -> لا تداول
MAX_TRADES_PER_DAY = 3
LIMIT_PCT = 0.003            # أمر الشراء محدد: ما يدفع أكثر من 0.3% فوق سعر الإشارة
ENTRY_TIMEOUT_MIN = 10       # إذا ما تنفذ أمر الشراء خلال 10 دقايق يتلغى (السعر هرب)
GATE_DAYS = 60               # كم يوم باك تست على كل سهم قبل السماح فيه
LIMITS = {                   # مدير المخاطر: آخر بوابة قبل الوسيط
    "max_trades_per_day": MAX_TRADES_PER_DAY,
    "max_position_pct": 0.25,  # ما فيه سهم واحد ياخذ أكثر من ربع المحفظة
    "max_risk_pct": 0.02,      # سقف سرحان: 2% خسارة بالصفقة
    "blocked": set(),
}
DAILY_LOSS_LIMIT = 0.02      # إذا خسر 2% باليوم يوقف لين بكرة
MAX_OPEN_POSITIONS = 2
WATCHLIST_SIZE = 15          # كم سهم يراقب بعد الفلترة (مرتبة بالفجوة مثل الباك تست)
USE_MONTE_CARLO = False      # آلة الزمن: ما انجربت في الباك تست، فمطفية عشان البوت يطابق الاختبار
BASE = Path(__file__).parent
NY = ZoneInfo("America/New_York")
# =======================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[logging.FileHandler(BASE / "bot.log", encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("bot")

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
trading = TradingClient(KEY, SECRET, paper=PAPER)
data = StockHistoricalDataClient(KEY, SECRET)
screener = ScreenerClient(KEY, SECRET)
S = Settings()
try:  # أفضل نسخة من الاستراتيجية حسب آخر تدريب (ml.py)
    _choice = json.loads((BASE / "strategy_choice.json").read_text(encoding="utf-8"))
    S = apply_params(S, _choice.get("params", {}))
except Exception:
    _choice = {"variant": "سرحان الأصلي"}
try:  # النموذج المدرب — موجود بس إذا نجح في الاختبار على أيام ما شافها
    import joblib
    MODEL = joblib.load(BASE / "model.joblib")
except Exception:
    MODEL = None


def load_float_csv() -> dict:
    f = BASE / "floats.csv"
    if not f.exists():
        return {}
    with f.open(encoding="utf-8") as fh:
        return {r["symbol"].upper(): float(r["float"]) for r in csv.DictReader(fh)}


_float_cache: dict = {}


def get_float(symbol: str):
    if symbol in _float_cache:
        return _float_cache[symbol]
    val = load_float_csv().get(symbol)
    fmp = os.environ.get("FMP_KEY")
    if val is None and fmp:
        try:
            r = requests.get("https://financialmodelingprep.com/stable/shares-float",
                             params={"symbol": symbol, "apikey": fmp}, timeout=10)
            j = r.json()
            if isinstance(j, list) and j:
                val = float(j[0].get("floatShares") or 0) or None
        except Exception as e:
            log.warning("ما قدرت أجيب Float لـ %s: %s", symbol, e)
    if val is None:
        # البديل المجاني: عدد الأسهم القائمة من SEC (أشد من الـ Float، فالفلتر يصير أحوط)
        val = sec_shares_outstanding(symbol)
    _float_cache[symbol] = val
    return val


def relative_volume(symbol: str, today_vol: float, avg: float) -> float:
    """حجم اليوم مقارنة بمتوسط 20 يوم، مع مراعاة كم مضى من الجلسة."""
    end = datetime.now(NY)
    open_t = end.replace(hour=9, minute=30, second=0, microsecond=0)
    elapsed = max((end - open_t).total_seconds() / (6.5 * 3600), 0.05)
    return today_vol / (avg * min(elapsed, 1.0)) if avg else 0.0


def fmp(path: str, **params):
    key = os.environ.get("FMP_KEY")
    if not key:
        return None
    try:
        r = requests.get(f"https://financialmodelingprep.com/stable/{path}",
                         params={**params, "apikey": key}, timeout=10)
        return r.json()
    except Exception as e:
        log.warning("FMP %s: %s", path, e)
        return None


def market_is_scared() -> bool:
    """مؤشر الخوف VIX: فوق 30 أو قفز فجأة = يوم ما نتداول فيه."""
    q = fmp("quote", symbol="^VIX")
    if not q or not isinstance(q, list):
        log.info("ما قدرت أقرأ VIX (يحتاج FMP_KEY) — أكمل بدون فلتر الخوف")
        return False
    vix, prev = float(q[0].get("price") or 0), float(q[0].get("previousClose") or 0)
    jump = (vix - prev) / prev if prev else 0
    log.info("VIX = %.1f (تغير %+.0f%%)", vix, jump * 100)
    return vix > VIX_MAX or jump > VIX_JUMP_MAX


def days_to_earnings(symbol: str):
    today = datetime.now(NY).date()
    cal = fmp("earnings-calendar", **{"from": str(today), "to": str(today + timedelta(days=7))})
    if not isinstance(cal, list):
        return None
    for e in cal:
        if e.get("symbol") == symbol:
            return (datetime.fromisoformat(e["date"]).date() - today).days
    return None


_daily_cache: dict = {}


def daily_context(symbol: str):
    """يرجع (متوسط 200 يوم، متوسط حجم 20 يوم، إغلاق أمس) — مرة وحدة لكل سهم باليوم."""
    if symbol in _daily_cache:
        return _daily_cache[symbol]
    _daily_cache[symbol] = _daily_context(symbol)
    return _daily_cache[symbol]


def _daily_context(symbol: str):
    end = datetime.now(NY)
    req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day,
                           start=end - timedelta(days=300), end=end - timedelta(days=1))
    df = data.get_stock_bars(req).df
    if df.empty:
        return None, 0.0, None
    sma200 = float(df["close"].tail(200).mean()) if len(df) >= 200 else None
    return sma200, float(df["volume"].tail(20).mean()), float(df["close"].iloc[-1])


_gate_cache: dict = {}
_history: dict = {}  # شمعات 60 يوم لكل سهم (للباك تست وآلة الزمن)


def symbol_settings(symbol: str):
    """يحمّل تاريخ السهم (60 يوم) لآلة الزمن. فلتر StockEdge انشال: الباك تست الحقيقي أثبت إنه يضر."""
    if symbol not in _gate_cache:
        end = datetime.now(NY).replace(hour=0, minute=0)
        try:
            df = data.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol,
                                                      timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                                                      start=end - timedelta(days=GATE_DAYS), end=end)).df
            if not df.empty:
                _history[symbol] = df.xs(symbol, level="symbol")
        except Exception:
            pass
        _gate_cache[symbol] = S
    return _gate_cache[symbol]


_spy_cache: dict = {}


def spy_change() -> float:
    """اتجاه السوق كامل: تغير SPY من افتتاح اليوم (يتحدث كل 5 دقايق)."""
    key = datetime.now(NY).strftime("%H%M")[:-1]
    if key not in _spy_cache:
        b = today_bars("SPY")
        _spy_cache[key] = float(b["close"].iloc[-1] / b["open"].iloc[0] - 1) if not b.empty else 0.0
    return _spy_cache[key]


def ml_approves(sym: str, bars: pd.DataFrame, sig) -> bool:
    """النموذج المدرب يقرر: احتمال الربح فوق الحد؟ (إذا ما فيه نموذج = موافق)"""
    if MODEL is None:
        return True
    sma200, avg_vol, prev_close = daily_context(sym)
    ctx = {"gap": float(bars["open"].iloc[0]) / prev_close - 1 if prev_close else 0.0,
           "rvol": relative_volume(sym, float(bars["volume"].sum()), avg_vol),
           "shares": sec_shares_outstanding(sym) or 0, "spy_change": spy_change()}
    f = features(bars, sig, ctx)
    x = np.array([[f.get(k[2:], 0.0) for k in MODEL["features"]]])
    p = float(MODEL["model"].predict_proba(x)[0, 1])
    log.info("🧠 %s: احتمال الربح %.0f%% (الحد %.0f%%)", sym, p * 100, MODEL["threshold"] * 100)
    return p >= MODEL["threshold"]


REJECTS: Counter = Counter()   # ليش انرفضت الأسهم اليوم — يكشف أي شرط يخنق البوت


def build_watchlist() -> list:
    # 1) الماسح: فجوات اليوم من كل السوق + الأخبار
    try:
        found = scan(trading, data, KEY, SECRET, datetime.now(NY))
    except Exception as e:
        log.warning("الماسح تعطل (%s) — أستخدم قائمة الأكثر نشاطاً", e)
        found = []
    for c in found:
        log.info("🔎 %s  فجوة %+.1f%%  حجم نسبي %.1f  %s", c.symbol, c.gap * 100, c.rel_volume,
                 ("📰 " + c.headlines[0][:70]) if c.headlines else "")
    candidates = {c.symbol for c in found}
    # 2) احتياط: الأكثر صعوداً ونشاطاً من Alpaca
    try:
        candidates |= {m.symbol for m in screener.get_market_movers(MarketMoversRequest(top=50)).gainers}
        candidates |= {a.symbol for a in screener.get_most_actives(MostActivesRequest(top=50)).most_actives}
    except Exception:
        pass
    picked = []
    for sym in candidates:
        bars = today_bars(sym)
        if bars.empty:
            continue
        price = float(bars["close"].iloc[-1])
        open_px = float(bars["open"].iloc[0])
        sma200, avg_vol, prev_close = daily_context(sym)
        gap = open_px / prev_close - 1 if prev_close else 0.0
        why = match_screen(gap, open_px, avg_vol, sma200, S)
        if why:
            REJECTS[why] += 1
            continue
        shares = sec_shares_outstanding(sym) or get_float(sym) or 0
        if not is_halal(sym, price, shares, log):
            REJECTS["غير متوافق شرعياً"] += 1
            continue
        flags = sec_red_flags(sym)
        if flags:
            REJECTS["إفصاح خطير في SEC"] += 1
            log.info("🚫 %s مرفوض من إفصاحات SEC: %s", sym, " | ".join(flags))
            continue
        symbol_settings(sym)
        picked.append((gap, sym))
        log.info("✅ %s  سعر=%.2f  فجوة=%+.1f%%  أسهم=%.0fM", sym, price, gap * 100, shares / 1e6)
    picked.sort(reverse=True)
    return [s for _, s in picked[:WATCHLIST_SIZE]]


def today_bars(symbol: str) -> pd.DataFrame:
    now = datetime.now(NY)
    start = now.replace(hour=9, minute=30, second=0, microsecond=0)
    req = StockBarsRequest(symbol_or_symbols=symbol,
                           timeframe=TimeFrame(5, TimeFrameUnit.Minute), start=start, end=now)
    df = data.get_stock_bars(req).df
    if df.empty:
        return df
    df = df.xs(symbol, level="symbol")
    # نشيل الشمعة اللي لسه ما قفلت
    if df.index[-1] + pd.Timedelta(minutes=5) > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return df


def journal(row: dict, name: str):
    """يحفظ سطر في ملف CSV (يفتح بالإكسل)."""
    f = BASE / name
    new = not f.exists()
    with f.open("a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def place(sig, qty):
    limit = round(sig.entry * (1 + LIMIT_PCT), 2)
    order = LimitOrderRequest(
        symbol=sig.symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        limit_price=limit, order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=sig.target),
        stop_loss=StopLossRequest(stop_price=sig.stop),
    )
    o = trading.submit_order(order)
    journal({"التاريخ": datetime.now(NY).strftime("%Y-%m-%d %H:%M"), "السهم": sig.symbol,
             "الإعداد": sig.setup, "الكمية": qty, "الدخول": sig.entry, "الوقف": sig.stop,
             "الهدف": sig.target, "order_id": str(o.id)}, "trades.csv")
    log.info("🟢 أمر شراء %s ×%d [%s] حد أعلى=%.2f وقف=%.2f هدف=%.2f",
             sig.symbol, qty, sig.setup, limit, sig.stop, sig.target)
    notify(f"🟢 شراء {sig.symbol} ×{qty} ({sig.setup})\nدخول ≤ {limit:.2f} · وقف {sig.stop:.2f} · هدف {sig.target:.2f}")


def manage_orders():
    """
    كل دورة:
      1) يلغي أوامر الشراء اللي ما تنفذت خلال 10 دقايق
      2) ينقل الوقف لسعر الدخول إذا الربح وصل 1R (بدون ذاكرة: R = الدخول - الوقف الحالي)
    """
    try:
        orders = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True))
    except Exception as e:
        log.warning("ما قدرت أقرأ الأوامر: %s", e)
        return
    now = datetime.now(NY)
    for o in orders:
        if o.side == OrderSide.BUY and float(o.filled_qty or 0) == 0 and o.created_at and \
                (now - o.created_at.astimezone(NY)).total_seconds() > ENTRY_TIMEOUT_MIN * 60:
            trading.cancel_order_by_id(o.id)
            log.info("⌛ ألغيت أمر %s — ما تنفذ خلال %d دقايق", o.symbol, ENTRY_TIMEOUT_MIN)
    if S.exit_mode in ("vwap", "ema9"):
        exit_below_vwap()
    if not S.breakeven_r:
        return
    stops = {}
    for o in orders:
        for leg in [o] + list(o.legs or []):
            if leg.side == OrderSide.SELL and leg.order_type == OrderType.STOP and leg.stop_price:
                stops[leg.symbol] = leg
    for p in my_positions():
        leg = stops.get(p.symbol)
        if not leg:
            continue
        entry, price, stop = float(p.avg_entry_price), float(p.current_price), float(leg.stop_price)
        risk = entry - stop
        if risk > 0 and price >= entry + S.breakeven_r * risk:
            new_stop = round(entry * 1.001, 2)  # فوق الدخول بشوي يغطي العمولة
            try:
                trading.replace_order_by_id(leg.id, ReplaceOrderRequest(stop_price=new_stop))
                log.info("🛡️ %s وصل %.1fR — نقلت الوقف لـ %.2f (تعادل)", p.symbol, (price - entry) / risk, new_stop)
                notify(f"🛡️ {p.symbol}: الربح وصل 1R — الوقف صار على سعر الدخول")
            except Exception as e:
                log.warning("ما قدرت أنقل وقف %s: %s", p.symbol, e)


GUARDIAN_SYMBOLS = {"SPUS", "SPSK"}   # صفقات الحارس — بوت المضاربة ما يلمسها


def my_positions():
    return [p for p in trading.get_all_positions() if p.symbol not in GUARDIAN_SYMBOLS]


def close_mine():
    """يقفل صفقات المضاربة بس (ويلغي أوامرها) ويخلي صفقات الحارس."""
    for o in trading.get_orders():
        if o.symbol not in GUARDIAN_SYMBOLS:
            try:
                trading.cancel_order_by_id(o.id)
            except Exception:
                pass
    for p in my_positions():
        try:
            trading.close_position(p.symbol)
        except Exception as e:
            log.warning("ما قدرت أقفل %s: %s", p.symbol, e)


_vwap_checked: dict = {}


def exit_below_vwap():
    """خروج بالزخم: إذا قفلت شمعة 5 دقايق تحت VWAP نبيع (نخلي الرابح يمشي لين ينكسر الزخم)."""
    for p in my_positions():
        bars = today_bars(p.symbol)
        if bars.empty or _vwap_checked.get(p.symbol) == bars.index[-1]:
            continue
        _vwap_checked[p.symbol] = bars.index[-1]
        if float(bars["close"].iloc[-1]) < trail_line(bars, S.exit_mode):
            try:
                trading.close_position(p.symbol)  # يلغي الوقف والهدف ويبيع
                pnl = float(p.unrealized_pl or 0)
                log.info("📉 %s كسر الخط المتحرك (%s) — بعت (%+.2f$)", p.symbol, S.exit_mode, pnl)
                notify(f"📉 بيع {p.symbol}: انتهى الزخم ({pnl:+.2f}$)")
            except Exception as e:
                log.warning("ما قدرت أبيع %s: %s", p.symbol, e)


def in_active_time(now) -> bool:
    """وقت البحث عن صفقات: من الافتتاح لين نهاية فترة الصباح، و15 دقيقة قبل فترة الإغلاق لين نهايتها."""
    t = now.time()
    a1, b1 = S.open_window
    a2, b2 = S.close_window
    pre = (datetime.combine(now.date(), a2) - timedelta(minutes=15)).time()
    return time(9, 30) <= t <= b1 or pre <= t <= b2


def daily_report(start_equity: float, trades_today: int):
    pytime.sleep(5)
    acct = trading.get_account()
    start_equity = float(acct.last_equity or start_equity)  # رصيد إغلاق أمس = يشمل صفقات الصباح
    end_equity = float(acct.equity)
    pnl = end_equity - start_equity
    journal({"التاريخ": datetime.now(NY).strftime("%Y-%m-%d"), "رصيد البداية": round(start_equity, 2),
             "رصيد النهاية": round(end_equity, 2), "الربح/الخسارة $": round(pnl, 2),
             "النسبة %": round(pnl / start_equity * 100, 2), "عدد الصفقات": trades_today}, "daily.csv")
    log.info("📊 تقرير اليوم: %+.2f$ (%+.2f%%) من %d صفقات", pnl, pnl / start_equity * 100, trades_today)
    if REJECTS:
        journal({"التاريخ": datetime.now(NY).strftime("%Y-%m-%d"),
                 **{k: REJECTS.get(k, 0) for k in ("فجوة الافتتاح خارج 4–60%", "السعر خارج النطاق",
                    "سيولة ضعيفة", "تحت متوسط 200 يوم", "غير متوافق شرعياً", "إفصاح خطير في SEC",
                    "حجم التداول ضعيف لحظة الإشارة", "النموذج رفض الصفقة")}}, "rejections.csv")
        log.info("🔍 أسباب الرفض اليوم: %s", dict(REJECTS.most_common()))
    notify(f"📊 تقرير اليوم: {pnl:+.2f}$ ({pnl / start_equity * 100:+.2f}%) · صفقات اليوم: {trades_today}\n"
           f"الرصيد: {end_equity:,.2f}$")


def run():
    log.info("البوت اشتغل — %s", "حساب تجريبي" if PAPER else "⚠️ حساب حقيقي")
    acct0 = trading.get_account()  # يتأكد إن المفاتيح شغالة
    log.info("✅ متصل بـ Alpaca — الرصيد: %.2f$", float(acct0.equity))
    log.info("🧭 الاستراتيجية: %s · النموذج المدرب: %s", _choice.get("variant"),
             f"شغال (حد {MODEL['threshold']:.0%})" if MODEL else "ما فيه — يمشي بالقواعد")
    if START_WINDOW:
        a, b = START_WINDOW.split("-")
        t = datetime.now(NY).strftime("%H:%M")
        if not (a <= t <= b):
            log.info("التشغيلة هذي خارج وقتها (%s بتوقيت نيويورك) — التشغيلة الثانية بتتكفل.", t)
            return
    clock = trading.get_clock()
    if not clock.is_open:
        wait = (clock.next_open - clock.timestamp).total_seconds()
        if wait > 3 * 3600:
            log.info("السوق مقفل — الافتتاح الجاي بعد %.1f ساعة. خلاص لهالتشغيلة.", wait / 3600)
            return
        log.info("أنتظر الافتتاح بعد %d دقيقة…", wait // 60)
        pytime.sleep(max(wait, 0) + 5)

    _a = trading.get_account()
    start_equity = float(_a.last_equity or _a.equity)  # رصيد إغلاق أمس
    trades_today, orb_taken, last_bar_seen = 0, set(), {}
    watchlist, last_scan = [], None

    while trading.get_clock().is_open:
        now = datetime.now(NY)

        if RUN_UNTIL and now.strftime("%H:%M") >= RUN_UNTIL:
            log.info("⏸️ انتهت فترة هالتشغيلة — أوامر الوقف والهدف تبقى عند الوسيط")
            return
        if now.time() >= S.flatten_at:
            close_mine()
            log.info("🔒 قفلت كل الصفقات قبل الإغلاق. انتهى اليوم.")
            break

        acct = trading.get_account()
        pnl = (float(acct.equity) - start_equity) / start_equity
        if pnl <= -DAILY_LOSS_LIMIT:
            close_mine()
            log.warning("🛑 وصلنا حد الخسارة اليومي (%.1f%%). وقف لين بكرة.", pnl * 100)
            notify(f"🛑 حد الخسارة اليومي ({pnl * 100:.1f}%) — قفلت كل شي ووقفت لين بكرة")
            break

        manage_orders()
        if not in_active_time(now):
            pytime.sleep(60)  # حارس الظهر: يراقب الخسارة والوقف بس، بدون صفقات جديدة
            continue

        if last_scan is None or (now - last_scan).seconds > 900:
            if market_is_scared():
                log.warning("😨 السوق خايف (VIX) — ما في تداول هالدورة")
                watchlist, last_scan = [], now
                pytime.sleep(60)
                continue
            watchlist = build_watchlist()
            last_scan = now
            log.info("قائمة المراقبة: %s", watchlist or "لا شيء")

        open_syms = {p.symbol for p in my_positions()}
        can_trade = trades_today < MAX_TRADES_PER_DAY and len(open_syms) < MAX_OPEN_POSITIONS

        for sym in watchlist if can_trade else []:
            if sym in open_syms:
                continue
            bars = today_bars(sym)
            if bars.empty or last_bar_seen.get(sym) == bars.index[-1]:
                continue
            last_bar_seen[sym] = bars.index[-1]
            sym_s = S  # نفس النسخة للكل (فلتر StockEdge انشال)
            sig = check_signal(sym, bars, sym_s, orb_already_taken=sym in orb_taken)
            if not sig:
                continue
            # الحجم النسبي لحظة الإشارة — نفس حساب الباك تست
            _, _avg, _ = daily_context(sym)
            rv_now = relative_volume(sym, float(bars["volume"].sum()), _avg)
            if rv_now < S.min_rvol:
                REJECTS["حجم التداول ضعيف لحظة الإشارة"] += 1
                log.info("⏭️ %s: إشارة %s بس الحجم النسبي %.1f أقل من %.1f", sym, sig.setup, rv_now, S.min_rvol)
                continue
            if not ml_approves(sym, bars, sig):
                REJECTS["النموذج رفض الصفقة"] += 1
                continue
            # آلة الزمن: نحاكي 2,000 جلسة للصفقة من الحين لين الإغلاق
            bars_left = int((datetime.combine(now.date(), S.flatten_at, NY) - now).total_seconds() // 300)
            hist = _history.get(sym) if USE_MONTE_CARLO else None
            if hist is not None:
                mc = monte_carlo(hist, sig.entry, sig.stop, sig.target, bars_left)
                log.info("🎲 %s: هدف %.0f%% / وقف %.0f%% / متوقع %+.2fR",
                         sym, mc["p_target"] * 100, mc["p_stop"] * 100, mc["ev_r"])
                if not mc["ok"]:
                    log.info("⏭️ %s: المحاكاة سلبية — تخطيت الصفقة", sym)
                    continue
            qty = position_size(float(acct.equity), float(acct.cash), sig, RISK_PER_TRADE)
            qty = min(qty, int(float(acct.equity) * LIMITS["max_position_pct"] / sig.entry))  # سقف ربع المحفظة
            problems = risk_check(sym, qty, sig.entry, sig.stop, float(acct.equity), float(acct.cash),
                                  open_syms, trades_today, LIMITS)
            if problems:
                log.info("🛡️ %s ممنوع: %s", sym, "، ".join(problems))
                continue
            place(sig, qty)
            trades_today += 1
            if sig.setup == "ORB":
                orb_taken.add(sym)
            if trades_today >= MAX_TRADES_PER_DAY:
                break

        pytime.sleep(20)

    daily_report(start_equity, trades_today)


if __name__ == "__main__":
    run()
