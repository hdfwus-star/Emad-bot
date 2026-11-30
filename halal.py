"""
الفحص الشرعي التلقائي — من بيانات SEC الرسمية (مجاني).

نفس الطريقة اللي شرحها سرحان (معيار AAOIFI / أيوفي):
  1) نشاط الشركة: لا بنوك ربوية، تأمين تقليدي، خمور، تبغ، قمار، ترفيه محرم...
  2) الديون بفائدة ÷ القيمة السوقية            < 30%
  3) الكاش والاستثمارات بفائدة ÷ القيمة السوقية < 30%
  4) الدخل من الفوائد ÷ الإيرادات               < 5%
إذا البيانات ناقصة = مرفوض (الأحوط).

تنبيه: هذا تطبيق آلي تقريبي للمعيار، مو فتوى. ممكن يختلف عن مصفّى أو غيره
لأن كل موقع يحسب ببيانات وتوقيت مختلف. halal.txt و haram.txt يغلبون الفحص الآلي.
"""
import json
from datetime import date, timedelta
from pathlib import Path

from guards import _cik, _sec_get, SEC_UA

CACHE = Path(__file__).parent / "halal_cache.json"
MAX_AGE_DAYS = 90  # النسب تتغير كل ربع سنة مع القوائم الجديدة

# أكواد SIC للأنشطة المحرمة أصلاً
BANNED_SIC = {
    **{c: "بنوك" for c in range(6020, 6100)},
    **{c: "إقراض وتمويل ربوي" for c in range(6110, 6200)},
    6211: "وساطة مالية تقليدية",
    **{c: "تأمين تقليدي" for c in range(6300, 6412)},
    6798: "صناديق عقارية (REIT)",
    2082: "خمور", 2084: "خمور", 2085: "خمور", 5813: "بارات",
    **{c: "تبغ" for c in range(2100, 2200)},
    7993: "قمار", 7999: "قمار/ترفيه", 7011: "فنادق وكازينوهات",
}

DEBT_TAGS = [["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
              "LongTermNotesPayable", "ConvertibleNotesPayableNoncurrent"],
             ["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
              "ConvertibleNotesPayableCurrent"],
             ["ShortTermBorrowings", "NotesPayableCurrent"]]
CASH_TAGS = [["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments",
              "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
             ["ShortTermInvestments", "MarketableSecuritiesCurrent",
              "AvailableForSaleSecuritiesDebtSecuritiesCurrent"]]
INTEREST_TAGS = ["InvestmentIncomeInterest", "InterestIncomeOther", "InvestmentIncomeInterestAndDividend",
                 "InterestAndDividendIncomeOperating", "InterestIncomeOperating"]
REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"]


def _latest_instant(facts: dict, tags: list):
    """آخر قيمة لحظية (ميزانية) لأول وسم متوفر."""
    best = None
    for t in tags:
        rows = facts.get(t, {}).get("units", {}).get("USD", [])
        rows = [r for r in rows if "start" not in r and r.get("form", "").startswith(("10-", "20-", "40-"))]
        if rows:
            r = max(rows, key=lambda r: (r["end"], r.get("filed", "")))
            if best is None or r["end"] > best["end"]:
                best = r
    return best


def _latest_annual(facts: dict, tags: list):
    """آخر قيمة سنوية (تقريباً 12 شهر)."""
    best = None
    for t in tags:
        for r in facts.get(t, {}).get("units", {}).get("USD", []):
            if "start" not in r:
                continue
            days = (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days
            if 350 <= days <= 380 and (best is None or r["end"] > best["end"]):
                best = r
    return best


def _sum_groups(facts: dict, groups: list):
    total, as_of, found = 0.0, None, False
    for g in groups:
        r = _latest_instant(facts, g)
        if r:
            total += float(r["val"])
            as_of = max(as_of or r["end"], r["end"])
            found = True
    return (total if found else None), as_of


def screen(symbol: str, price: float, shares: float) -> dict:
    """يرجع {"halal": bool, "reason": str, ratios...}"""
    res = {"symbol": symbol, "checked": str(date.today()), "halal": False}
    if not SEC_UA:
        return {**res, "reason": "ما فيه SEC_USER_AGENT"}
    try:
        cik = _cik(symbol)
        if not cik:
            return {**res, "reason": "الشركة مو موجودة في SEC (غالباً أجنبية)"}
        sub = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json")
        sic = int(sub.get("sic") or 0)
        res["activity"] = sub.get("sicDescription", "")
        if sic in BANNED_SIC:
            return {**res, "reason": f"النشاط محرم: {BANNED_SIC[sic]}"}
        facts = _sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")["facts"].get("us-gaap", {})
    except Exception as e:
        return {**res, "reason": f"ما قدرت أجيب البيانات: {e}"}

    if not price or not shares:
        return {**res, "reason": "ما فيه سعر أو عدد أسهم"}
    mcap = price * shares
    debt, d_asof = _sum_groups(facts, DEBT_TAGS)
    cash, c_asof = _sum_groups(facts, CASH_TAGS)
    if cash is None:
        return {**res, "reason": "بيانات الكاش ناقصة"}
    if d_asof and date.fromisoformat(d_asof) < date.today() - timedelta(days=400):
        return {**res, "reason": "القوائم المالية قديمة"}
    debt = debt or 0.0  # شركة ما عندها أي وسم ديون = غالباً بدون ديون
    rev = _latest_annual(facts, REVENUE_TAGS)
    intr = _latest_annual(facts, INTEREST_TAGS)
    revenue = float(rev["val"]) if rev else 0.0
    interest = float(intr["val"]) if intr else 0.0

    res.update({
        "debt_ratio": round(debt / mcap, 4),
        "cash_ratio": round(cash / mcap, 4),
        "impure_ratio": round(interest / revenue, 4) if revenue > 0 else (0.0 if interest == 0 else 1.0),
        "as_of": c_asof,
    })
    problems = []
    if res["debt_ratio"] >= 0.30:
        problems.append(f"الديون {res['debt_ratio']:.0%} من القيمة السوقية")
    if res["cash_ratio"] >= 0.30:
        problems.append(f"الكاش {res['cash_ratio']:.0%} من القيمة السوقية")
    if res["impure_ratio"] >= 0.05:
        problems.append(f"دخل الفوائد {res['impure_ratio']:.0%} من الإيرادات")
    res["halal"] = not problems
    res["reason"] = "، ".join(problems) if problems else "متوافق"
    res["purify_pct"] = round(res["impure_ratio"] * 100, 2)  # نسبة التطهير من الأرباح
    return res


# ------------------------------------------------------------ مع الذاكرة
def _load() -> dict:
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(cache: dict):
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def _list(name: str) -> set:
    f = Path(__file__).parent / name
    if not f.exists():
        return set()
    return {l.strip().upper() for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


def is_halal(symbol: str, price: float, shares: float, log=None) -> bool:
    symbol = symbol.upper()
    if symbol in _list("haram.txt"):
        return False
    if symbol in _list("halal.txt"):
        return True
    cache = _load()
    hit = cache.get(symbol)
    if hit and date.fromisoformat(hit["checked"]) > date.today() - timedelta(days=MAX_AGE_DAYS) \
            and "ما قدرت" not in hit.get("reason", ""):
        return hit["halal"]
    res = screen(symbol, price, shares)
    cache[symbol] = res
    _save(cache)
    if log:
        log.info("%s %s شرعياً: %s", "🟢" if res["halal"] else "🔴", symbol, res["reason"])
    return res["halal"]
