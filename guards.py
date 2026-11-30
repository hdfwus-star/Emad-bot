"""
حمايات إضافية مستوحاة من حزمة trader-skill (MIT) — مكتوبة من جديد لتناسب المضاربة:

1) حارس الإفصاحات (SEC):   يمنع السهم إذا نزّل خبر خطير أو طرح أسهم جديدة (تخفيف)
2) آلة الزمن (Monte Carlo): يحاكي 2,000 جلسة للصفقة قبل الدخول ويرفضها إذا القيمة المتوقعة سالبة
3) مدير المخاطر:           آخر بوابة قبل الوسيط — أي شرط مكسور = الأمر ما يطلع
"""
import os
import time
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------- 1) SEC
SEC_UA = os.environ.get("SEC_USER_AGENT", "")  # مطلوب من SEC: "اسمك email@example.com"
DANGER_8K = {
    "1.03": "إفلاس",
    "3.01": "إنذار شطب من البورصة",
    "4.02": "القوائم المالية السابقة غير موثوقة",
    "2.06": "شطب أصول",
    "1.05": "اختراق أمني",
    "3.02": "بيع أسهم جديدة (تخفيف)",
}
DILUTION_FORMS = {"424B1", "424B2", "424B3", "424B4", "424B5", "S-1", "S-1/A", "S-3", "S-3/A", "F-1", "F-3"}
_cik_map: dict = {}


def _sec_get(url: str):
    r = requests.get(url, headers={"User-Agent": SEC_UA}, timeout=10)
    r.raise_for_status()
    time.sleep(0.15)  # قاعدة SEC: أقل من 10 طلبات بالثانية
    return r.json()


def _cik(symbol: str) -> Optional[str]:
    if not _cik_map:
        for row in _sec_get("https://www.sec.gov/files/company_tickers.json").values():
            _cik_map[row["ticker"].upper()] = str(row["cik_str"]).zfill(10)
    return _cik_map.get(symbol.upper())


def sec_shares_outstanding(symbol: str):
    """عدد الأسهم القائمة من آخر تقرير للشركة في SEC (مجاني). أكبر من أو يساوي الـ Float."""
    if not SEC_UA:
        return None
    try:
        cik = _cik(symbol)
        if not cik:
            return None
        d = _sec_get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/dei/EntityCommonStockSharesOutstanding.json")
        rows = d["units"]["shares"]
        latest = max(rows, key=lambda r: (r["end"], r.get("filed", "")))
        if date.fromisoformat(latest["end"]) < date.today() - timedelta(days=200):
            return None  # بيانات قديمة ما نعتمد عليها
        return float(latest["val"])
    except Exception:
        return None


def sec_red_flags(symbol: str, days: int = 3) -> list:
    """يرجع قائمة أسباب المنع (فاضية = السهم نظيف). بدون SEC_USER_AGENT يتخطى الفحص."""
    if not SEC_UA:
        return []
    try:
        cik = _cik(symbol)
        if not cik:
            return []
        recent = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json")["filings"]["recent"]
    except Exception:
        return []
    since = date.today() - timedelta(days=days)
    flags = []
    for form, fdate, items in zip(recent["form"], recent["filingDate"], recent.get("items", [""] * len(recent["form"]))):
        if date.fromisoformat(fdate) < since:
            break  # مرتبة من الأحدث
        if form in DILUTION_FORMS:
            flags.append(f"{fdate}: {form} طرح/تسجيل أسهم جديدة")
        if form.startswith("8-K"):
            for it in str(items).split(","):
                if it.strip() in DANGER_8K:
                    flags.append(f"{fdate}: 8-K بند {it.strip()} ({DANGER_8K[it.strip()]})")
    return flags


# ------------------------------------------------------ 2) آلة الزمن
def monte_carlo(history: pd.DataFrame, entry: float, stop: float, target: float,
                bars_left: int, n: int = 2000, seed: int = 0) -> dict:
    """
    history: شمعات 5 دقائق سابقة للسهم (أيام). نسحب منها حركات عشوائية ونبني n جلسة.
    يرجع احتمال الهدف، احتمال الوقف، والقيمة المتوقعة بوحدة R.
    """
    rets = history["close"].pct_change().dropna().to_numpy()
    if len(rets) < 200 or bars_left <= 0 or entry <= stop:
        return {"p_target": 0.0, "p_stop": 0.0, "ev_r": 0.0, "ok": False}
    rng = np.random.default_rng(seed)
    paths = entry * np.cumprod(1 + rng.choice(rets, size=(n, bars_left)), axis=1)
    hit_t = np.where((paths >= target).any(1), (paths >= target).argmax(1), bars_left + 1)
    hit_s = np.where((paths <= stop).any(1), (paths <= stop).argmax(1), bars_left + 1)
    win = hit_t < hit_s
    loss = hit_s <= hit_t
    loss &= hit_s <= bars_left
    neither = ~(win | loss)
    risk = entry - stop
    r_end = (paths[:, -1] - entry) / risk
    ev = (win.sum() * (target - entry) / risk - loss.sum() + r_end[neither].sum()) / n
    return {"p_target": win.mean(), "p_stop": loss.mean(), "ev_r": float(ev), "ok": ev > 0.1}


# ------------------------------------------------------ 3) مدير المخاطر
def risk_check(symbol: str, qty: int, entry: float, stop: float, equity: float, cash: float,
               open_symbols: set, trades_today: int, limits: dict) -> list:
    """يرجع أسباب المنع. فاضية = PASS."""
    reasons = []
    value = qty * entry
    if qty < 1:
        reasons.append("الكمية صفر")
    if symbol in open_symbols:
        reasons.append("عندك صفقة مفتوحة على نفس السهم")
    if trades_today >= limits["max_trades_per_day"]:
        reasons.append("وصلت حد الصفقات اليومي")
    if value > equity * limits["max_position_pct"]:
        reasons.append(f"الصفقة أكبر من {limits['max_position_pct']:.0%} من المحفظة")
    if value > cash * 0.98:
        reasons.append("ما يكفي كاش (البوت ما يستخدم مارجن)")
    if (entry - stop) * qty > equity * limits["max_risk_pct"] * 1.01:
        reasons.append(f"الخسارة المحتملة فوق {limits['max_risk_pct']:.0%}")
    if stop <= 0 or stop >= entry:
        reasons.append("الوقف غير منطقي")
    if symbol.upper() in limits.get("blocked", set()):
        reasons.append("السهم في قائمة الحظر")
    return reasons
