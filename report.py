"""
التقرير الأسبوعي (كل سبت تلقائياً، أو يدوي من Actions → weekly-report).

يقرأ الصفقات المنفذة فعلاً من Alpaca لآخر 7 أيام (أو آخر N يوم) ويطلع:
  - كل صفقة: الدخول، الخروج، الربح بالدولار وبوحدة R، وكيف انقفلت
  - ملخص لكل إعداد (ORB / VWAP_PULLBACK)
  - مبلغ التطهير الشرعي: نسبة الدخل المحرم للشركة × ربح الصفقة
يكتب weekly_report.md ويرسل الملخص لتيليجرام.
"""
import csv
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from notify import notify

NY = ZoneInfo("America/New_York")
BASE = Path(__file__).parent


def load_plans() -> dict:
    f = BASE / "trades.csv"
    if not f.exists():
        return {}
    with f.open(encoding="utf-8-sig") as fh:
        return {r["order_id"]: r for r in csv.DictReader(fh)}


def load_purify() -> dict:
    try:
        cache = json.loads((BASE / "halal_cache.json").read_text(encoding="utf-8"))
        return {k: float(v.get("purify_pct") or 0) / 100 for k, v in cache.items()}
    except Exception:
        return {}


def closed_trades(trading, days: int) -> list:
    from alpaca.trading.enums import OrderSide, QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    after = datetime.now(NY) - timedelta(days=days)
    orders = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=after,
                                                 nested=True, limit=500))
    plans, out = load_plans(), []
    for o in orders:
        if o.side != OrderSide.BUY or not o.filled_avg_price:
            continue
        qty, entry = float(o.filled_qty), float(o.filled_avg_price)
        exit_px, how = None, "مفتوحة/مقفلة يدوي"
        for leg in o.legs or []:
            if leg.filled_avg_price and float(leg.filled_qty or 0) > 0:
                exit_px = float(leg.filled_avg_price)
                how = "هدف" if leg.limit_price else "وقف"
        if exit_px is None:  # انقفلت بأمر الإغلاق آخر اليوم
            sells = [x for x in orders if x.symbol == o.symbol and x.side == OrderSide.SELL
                     and x.filled_avg_price and x.filled_at and o.filled_at and x.filled_at > o.filled_at]
            if sells:
                exit_px, how = float(sells[0].filled_avg_price), "إغلاق آخر اليوم"
        if exit_px is None:
            continue
        plan = plans.get(str(o.id), {})
        stop0 = float(plan.get("الوقف") or 0)
        risk = entry - stop0 if stop0 and stop0 < entry else None
        pnl = (exit_px - entry) * qty
        out.append({"date": o.filled_at.astimezone(NY).strftime("%Y-%m-%d"), "symbol": o.symbol,
                    "setup": plan.get("الإعداد", "؟"), "qty": qty, "entry": entry, "exit": exit_px,
                    "pnl": pnl, "R": (exit_px - entry) / risk if risk else None, "how": how})
    return sorted(out, key=lambda t: t["date"])


def build(trades: list, days: int, equity: float) -> tuple:
    purify = load_purify()
    L = [f"# التقرير الأسبوعي — {datetime.now(NY):%Y-%m-%d}", "", f"آخر {days} أيام · الرصيد الحالي: {equity:,.2f}$", ""]
    if not trades:
        L.append("ما فيه صفقات منفذة بهالفترة. شوف `rejections.csv` تعرف ليش.")
        return "\n".join(L), "📅 التقرير الأسبوعي: ما فيه صفقات هالأسبوع."
    total = sum(t["pnl"] for t in trades)
    wins = [t for t in trades if t["pnl"] > 0]
    rs = [t["R"] for t in trades if t["R"] is not None]
    pur = sum(t["pnl"] * purify.get(t["symbol"], 0) for t in wins)
    L += ["| التاريخ | السهم | الإعداد | دخول | خروج | الربح $ | R | كيف |", "|---|---|---|---|---|---|---|---|"]
    for t in trades:
        r = f"{t['R']:+.2f}" if t["R"] is not None else "—"
        L.append(f"| {t['date']} | {t['symbol']} | {t['setup']} | {t['entry']:.2f} | {t['exit']:.2f} | "
                 f"{t['pnl']:+.2f} | {r} | {t['how']} |")
    L += ["", "## الملخص", "",
          f"- الصفقات: **{len(trades)}** · الرابحة: **{len(wins)}** ({len(wins) / len(trades):.0%})",
          f"- صافي الربح: **{total:+,.2f}$**",
          f"- متوسط R: **{sum(rs) / len(rs):+.2f}R**" if rs else "- متوسط R: —",
          f"- 🤲 مبلغ التطهير المقترح من الأرباح: **{pur:.2f}$**", ""]
    for setup in sorted({t["setup"] for t in trades}):
        g = [t for t in trades if t["setup"] == setup]
        gr = [t["R"] for t in g if t["R"] is not None]
        L.append(f"- {setup}: {len(g)} صفقة · ربح {sum(t['pnl'] for t in g):+.2f}$"
                 + (f" · متوسط {sum(gr) / len(gr):+.2f}R" if gr else ""))
    msg = (f"📅 التقرير الأسبوعي\nصفقات: {len(trades)} · رابحة: {len(wins) / len(trades):.0%}\n"
           f"صافي: {total:+,.2f}$" + (f" · متوسط {sum(rs) / len(rs):+.2f}R" if rs else "")
           + f"\n🤲 التطهير: {pur:.2f}$")
    return "\n".join(L), msg


if __name__ == "__main__":
    from alpaca.trading.client import TradingClient
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    trading = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"],
                            paper=os.environ.get("LIVE", "") != "YES")
    md, msg = build(closed_trades(trading, days), days, float(trading.get_account().equity))
    (BASE / "weekly_report.md").write_text(md, encoding="utf-8")
    print(md)
    notify(msg)
