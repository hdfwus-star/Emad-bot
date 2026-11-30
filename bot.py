"""
بوت المضاربة اللحظية على الأسهم الأمريكية — وسيط Alpaca (يبدأ على الحساب التجريبي).

التشغيل:
    pip install alpaca-py pandas requests
    set ALPACA_KEY=...      (ويندوز)
    set ALPACA_SECRET=...
    set FMP_KEY=...         (اختياري: لجلب عدد الأسهم الحرة Float)
    python bot.py

الشرطين الأساسية قبل أي سهم:
    - موجود في halal.txt (أنت تعبيها من الموقع الشرعي اللي تثق فيه)
    - Float معروف (من FMP أو من floats.csv)
    - يعدّي معايير سرحان الخمسة + الباك تست الخاص فيه
    - السوق مو خايف (VIX)
"""
import csv
import logging
import os
import time as pytime
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import MarketMoversRequest, MostActivesRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest

from dataclasses import replace

from backtest import gate
from scanner import scan
from guards import monte_carlo, risk_check, sec_red_flags, sec_shares_outstanding
from strategy import Settings, check_signal, passes_screen, position_size

# ====================== الإعدادات ======================
PAPER = os.environ.get("LIVE", "") != "YES"  # تجريبي دائماً إلا إذا كتبت LIVE=YES بنفسك
START_WINDOW = os.environ.get("START_WINDOW")  # مثلاً "08:50-09:40": يشتغل بس إذا بدأ بهالفترة (نيويورك)
RUN_UNTIL = os.environ.get("RUN_UNTIL")  # مثلاً "10:35" = يوقف البوت هالوقت بتوقيت نيويورك (لـ GitHub Actions)
RISK_PER_TRADE = 0.01        # 1% من المحفظة بكل صفقة (سرحان يقول الحد الأقصى 2%)
VIX_MAX = 30                 # فوق 30 = السوق خايف -> لا تداول (من فيديو الانتخابات)
VIX_JUMP_MAX = 0.30          # إذا قفز VIX أكثر من 30% عن أمس -> لا تداول
GATE_DAYS = 60               # كم يوم باك تست على كل سهم قبل السماح فيه
LIMITS = {                   # مدير المخاطر: آخر بوابة قبل الوسيط
    "max_trades_per_day": MAX_TRADES_PER_DAY,
    "max_position_pct": 0.25,  # ما فيه سهم واحد ياخذ أكثر من ربع المحفظة
    "max_risk_pct": 0.02,      # سقف سرحان: 2% خسارة بالصفقة
    "blocked": set(),
}
MAX_TRADES_PER_DAY = 3
DAILY_LOSS_LIMIT = 0.02      # إذا خسر 2% باليوم يوقف لين بكرة
MAX_OPEN_POSITIONS = 2
WATCHLIST_SIZE = 8           # كم سهم يراقب بعد الفلترة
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


def load_halal() -> set:
    f = BASE / "halal.txt"
    if not f.exists():
        return set()
    return {l.strip().upper() for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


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


def daily_context(symbol: str):
    """يرجع (متوسط 200 يوم، متوسط حجم 20 يوم، إغلاق أمس)."""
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
    """فكرة StockEdge: باك تست على السهم -> إما ممنوع أو مسموح بهدف واحد محدد."""
    if symbol in _gate_cache:
        return _gate_cache[symbol]
    end = datetime.now(NY).replace(hour=0, minute=0)
    req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                           start=end - timedelta(days=GATE_DAYS), end=end)
    df = data.get_stock_bars(req).df
    result = None
    if not df.empty:
        _history[symbol] = df.xs(symbol, level="symbol")
        best, avg = gate(_history[symbol], symbol, S)
        if best:
            result = replace(S, orb_target_mult=best[0], pullback_rr=best[1])
            log.info("🧪 %s مسموح: هدف ×%s / %sR (متوسط %+.2fR)", symbol, best[0], best[1], avg)
        else:
            log.info("⛔ %s ممنوع: الباك تست سالب", symbol)
    _gate_cache[symbol] = result
    return result


def build_watchlist() -> list:
    halal = load_halal()
    if not halal:
        log.error("halal.txt فاضي — البوت ما يتداول إلا بأسهم شرعية. عبّه أول.")
        return []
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
    # الأسهم القوية اللي رفضناها لأنها مو بقائمة الحلال -> تنحفظ عشان تفحصها وتضيفها
    for c in found:
        if c.symbol not in halal:
            journal({"التاريخ": datetime.now(NY).strftime("%Y-%m-%d %H:%M"), "السهم": c.symbol,
                     "الفجوة %": round(c.gap * 100, 1), "السعر": c.price,
                     "الخبر": c.headlines[0] if c.headlines else ""}, "candidates.csv")
    candidates &= halal
    picked = []
    for sym in candidates:
        bars = today_bars(sym)
        if bars.empty:
            continue
        price = float(bars["close"].iloc[-1])
        sma200, avg_vol, prev_close = daily_context(sym)
        rvol = relative_volume(sym, float(bars["volume"].sum()), avg_vol)
        change = (price - prev_close) / prev_close if prev_close else 0
        fl = get_float(sym)
        if not passes_screen(fl, rvol, price, S, change, sma200, days_to_earnings(sym)):
            continue
        flags = sec_red_flags(sym)
        if flags:
            log.info("🚫 %s مرفوض من إفصاحات SEC: %s", sym, " | ".join(flags))
            continue
        if symbol_settings(sym) is None:
            continue
        picked.append((rvol, sym))
        log.info("✅ %s  سعر=%.2f  RVOL=%.1f  Float=%.1fM", sym, price, rvol, fl / 1e6)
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
    order = MarketOrderRequest(
        symbol=sig.symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=sig.target),
        stop_loss=StopLossRequest(stop_price=sig.stop),
    )
    o = trading.submit_order(order)
    journal({"التاريخ": datetime.now(NY).strftime("%Y-%m-%d %H:%M"), "السهم": sig.symbol,
             "الإعداد": sig.setup, "الكمية": qty, "الدخول": sig.entry, "الوقف": sig.stop,
             "الهدف": sig.target, "order_id": str(o.id)}, "trades.csv")
    log.info("🟢 شراء %s ×%d [%s] دخول≈%.2f وقف=%.2f هدف=%.2f",
             sig.symbol, qty, sig.setup, sig.entry, sig.stop, sig.target)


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


def run():
    log.info("البوت اشتغل — %s", "حساب تجريبي" if PAPER else "⚠️ حساب حقيقي")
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
            log.info("السوق مقفل اليوم (إجازة أو عطلة). خلاص.")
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
            trading.close_all_positions(cancel_orders=True)
            log.info("🔒 قفلت كل الصفقات قبل الإغلاق. انتهى اليوم.")
            break

        acct = trading.get_account()
        pnl = (float(acct.equity) - start_equity) / start_equity
        if pnl <= -DAILY_LOSS_LIMIT:
            trading.close_all_positions(cancel_orders=True)
            log.warning("🛑 وصلنا حد الخسارة اليومي (%.1f%%). وقف لين بكرة.", pnl * 100)
            break

        if last_scan is None or (now - last_scan).seconds > 900:
            if market_is_scared():
                log.warning("😨 السوق خايف (VIX) — ما في تداول هالدورة")
                watchlist, last_scan = [], now
                pytime.sleep(60)
                continue
            watchlist = build_watchlist()
            last_scan = now
            log.info("قائمة المراقبة: %s", watchlist or "لا شيء")

        open_syms = {p.symbol for p in trading.get_all_positions()}
        can_trade = trades_today < MAX_TRADES_PER_DAY and len(open_syms) < MAX_OPEN_POSITIONS

        for sym in watchlist if can_trade else []:
            if sym in open_syms:
                continue
            bars = today_bars(sym)
            if bars.empty or last_bar_seen.get(sym) == bars.index[-1]:
                continue
            last_bar_seen[sym] = bars.index[-1]
            sym_s = symbol_settings(sym) or S
            sig = check_signal(sym, bars, sym_s, orb_already_taken=sym in orb_taken)
            if not sig:
                continue
            # آلة الزمن: نحاكي 2,000 جلسة للصفقة من الحين لين الإغلاق
            bars_left = int((datetime.combine(now.date(), S.flatten_at, NY) - now).total_seconds() // 300)
            hist = _history.get(sym)
            if hist is not None:
                mc = monte_carlo(hist, sig.entry, sig.stop, sig.target, bars_left)
                log.info("🎲 %s: هدف %.0f%% / وقف %.0f%% / متوقع %+.2fR",
                         sym, mc["p_target"] * 100, mc["p_stop"] * 100, mc["ev_r"])
                if not mc["ok"]:
                    log.info("⏭️ %s: المحاكاة سلبية — تخطيت الصفقة", sym)
                    continue
            qty = position_size(float(acct.equity), float(acct.cash), sig, RISK_PER_TRADE)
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
