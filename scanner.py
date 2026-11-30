"""
ماسح الأسهم: يدوّر من كل السوق الأمريكي (حوالي 10 آلاف سهم) على اللي "بتنفجر" اليوم.

قبل الافتتاح وخلال الجلسة:
  1) فجوة/صعود اليوم: السعر الحالي مقارنة بإغلاق أمس (افتراضياً 4% وفوق)
  2) السعر بين 5$ و 50$
  3) حجم تداول اليوم (مع ما قبل الافتتاح) مقارنة بحجم أمس
  4) خبر جديد خلال 24 ساعة (المحفّز) — سرحان: "الأخبار اللي نزلت بالليل تحرك أول ساعة"
الترتيب: الفجوة × الحجم النسبي، والسهم اللي عليه خبر ياخذ أولوية.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class ScanSettings:
    min_gap: float = 0.04
    max_gap: float = 0.60        # فوق 60% غالباً جنون/تلاعب
    min_price: float = 5.0
    max_price: float = 50.0
    min_today_volume: int = 50_000
    top_n: int = 25
    news_bonus: float = 2.0      # السهم اللي عليه خبر يتضاعف ترتيبه


@dataclass
class Candidate:
    symbol: str
    price: float
    gap: float
    volume: float
    rel_volume: float
    headlines: list = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.gap * 100 * max(self.rel_volume, 0.1)


def rank(snapshots: dict, news: dict, s: ScanSettings) -> list:
    """
    snapshots: {symbol: {"price", "prev_close", "volume", "prev_volume"}}
    news:      {symbol: [عناوين]}
    يرجع Candidates مرتبة من الأقوى.
    """
    out = []
    for sym, d in snapshots.items():
        price, prev = d.get("price"), d.get("prev_close")
        if not price or not prev or prev <= 0:
            continue
        gap = price / prev - 1
        if not (s.min_gap <= gap <= s.max_gap and s.min_price <= price <= s.max_price):
            continue
        vol = d.get("volume") or 0
        if vol < s.min_today_volume:
            continue
        rv = vol / d["prev_volume"] if d.get("prev_volume") else 0
        out.append(Candidate(sym, price, gap, vol, rv, news.get(sym, [])))
    out.sort(key=lambda c: c.score * (s.news_bonus if c.headlines else 1), reverse=True)
    return out[: s.top_n]


# ------------------------------------------------------------ الاتصال بـ Alpaca
_universe: Optional[list] = None


def universe(trading) -> list:
    """كل الأسهم الأمريكية النشطة القابلة للتداول (مرة وحدة باليوم)."""
    global _universe
    if _universe is None:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
        assets = trading.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE,
                                                         asset_class=AssetClass.US_EQUITY))
        _universe = [a.symbol for a in assets
                     if a.tradable and str(a.exchange).split(".")[-1] in ("NASDAQ", "NYSE", "AMEX", "ARCA", "BATS")
                     and a.symbol.isalpha()]
    return _universe


def fetch_snapshots(data_client, symbols: list, chunk: int = 500) -> dict:
    from alpaca.data.requests import StockSnapshotRequest
    out = {}
    for i in range(0, len(symbols), chunk):
        try:
            snaps = data_client.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=symbols[i:i + chunk]))
        except Exception:
            continue
        for sym, sn in snaps.items():
            try:
                price = (sn.latest_trade.price if sn.latest_trade else None)
                prev = sn.previous_daily_bar.close if sn.previous_daily_bar else None
                today = sn.daily_bar
                # قبل الافتتاح daily_bar يكون حق أمس — نعتمد على آخر صفقة
                is_today = today and prev and today.timestamp.date() > sn.previous_daily_bar.timestamp.date()
                out[sym] = {"price": price, "prev_close": prev,
                            "volume": today.volume if is_today else (sn.minute_bar.volume if sn.minute_bar else 0),
                            "prev_volume": sn.previous_daily_bar.volume if sn.previous_daily_bar else 0}
            except Exception:
                continue
    return out


def premarket_volume(data_client, symbols: list, now) -> dict:
    """حجم التداول من 4 الفجر (نيويورك) لين الحين، للمرشحين بس."""
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    if not symbols:
        return {}
    start = now.replace(hour=4, minute=0, second=0, microsecond=0)
    try:
        df = data_client.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbols,
                                                         timeframe=TimeFrame.Minute, start=start, end=now)).df
    except Exception:
        return {}
    if df.empty:
        return {}
    return df.groupby(level="symbol")["volume"].sum().to_dict()


def fetch_news(symbols: list, key: str, secret: str, hours: int = 24) -> dict:
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest
    if not symbols:
        return {}
    client = NewsClient(key, secret)
    out: dict = {}
    try:
        res = client.get_news(NewsRequest(symbols=",".join(symbols),
                                          start=datetime.utcnow() - timedelta(hours=hours), limit=50))
        for n in res.data.get("news", []):
            for sym in n.symbols:
                if sym in symbols:
                    out.setdefault(sym, []).append(n.headline)
    except Exception:
        pass
    return out


def scan(trading, data_client, key: str, secret: str, now, s: ScanSettings = ScanSettings()) -> list:
    snaps = fetch_snapshots(data_client, universe(trading))
    # قبل الافتتاح: نكمّل الحجم من شمعات ما قبل الافتتاح لأقوى الفجوات
    pre = [sym for sym, d in snaps.items()
           if d["price"] and d["prev_close"] and d["price"] / d["prev_close"] - 1 >= s.min_gap
           and s.min_price <= d["price"] <= s.max_price]
    pre = sorted(pre, key=lambda x: snaps[x]["price"] / snaps[x]["prev_close"], reverse=True)[:80]
    for sym, v in premarket_volume(data_client, pre, now).items():
        snaps[sym]["volume"] = max(snaps[sym]["volume"] or 0, v)
    first = rank(snaps, {}, ScanSettings(**{**s.__dict__, "top_n": 60}))
    news = fetch_news([c.symbol for c in first], key, secret)
    return rank({c.symbol: snaps[c.symbol] for c in first}, news, s)
