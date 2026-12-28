"""Optional stock price tool (turned off by default; it calls the internet).

Primary source: ``yfinance`` (``uv sync --extra market``). Without it, or when it
fails, Helm tries the Stooq daily CSV. Since 2026 Stooq often answers with an API
key page instead of data, so the extra is the reliable way to get prices.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Callable

logger = logging.getLogger("helm.market")

Fetcher = Callable[[str], str]

_HEADERS = {"User-Agent": "Mozilla/5.0 (PeakWhale Helm)", "Accept": "text/csv,*/*;q=0.8"}


class MarketError(Exception):
    pass


def clean_ticker(ticker: str) -> str:
    text = (ticker or "").strip().upper().replace("$", "")
    return re.sub(r"[^A-Z0-9.\-^=]", "", text)[:15]


def _stooq_symbol(ticker: str) -> str:
    # An index keeps its ^. Without it, ^DJT (an index) would become djt.us (a company).
    t = ticker.lower()
    return t if "." in t or t.startswith("^") else f"{t}.us"


def _price_text(symbol: str, price: float, currency: str | None, as_of: str, source: str) -> str:
    amount = f"{price:,.2f}"
    if currency == "USD":
        amount = f"${amount}"
    elif currency:
        amount = f"{amount} {currency}"
    return f"Ticker: {symbol}\nPrice: {amount}\nAs of: {as_of or 'latest'} (daily close, {source})"


def _http_get(url: str) -> str:
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - fixed https host
        return response.read().decode("utf-8", errors="replace")


def _parse_stooq(text: str) -> tuple[float, str]:
    body = (text or "").strip()
    if not body or body.lstrip().lower().startswith("<"):
        raise MarketError("no CSV data (it may ask for an API key)")
    rows = [row for row in csv.DictReader(io.StringIO(body)) if row]
    if not rows:
        raise MarketError("no rows")
    row = rows[-1]
    close = (row.get("Close") or row.get("close") or "").strip()
    if not close or close.lower() in {"nan", "null", "n/d"}:
        raise MarketError("no close price for this ticker")
    return float(close), (row.get("Date") or row.get("date") or "").strip()


def _from_yfinance(yf: Any, symbol: str) -> str:
    stock = yf.Ticker(symbol)
    closes = stock.history(period="5d", interval="1d")["Close"].dropna()
    info = stock.history_metadata or {}
    # Price and date from the same row: the newest row can have a date but no price yet.
    rows = [(day, float(price)) for day, price in zip(closes.index, closes)]
    if rows and _still_trading(rows[-1][0], info):
        rows.pop()  # today's row holds the latest trade, not a closing price
    if not rows:
        raise MarketError("no recent closing price for this ticker")
    day, price = rows[-1]
    return _price_text(symbol, price, info.get("currency"), str(day.date()), "yfinance")


def _still_trading(day: Any, info: dict[str, Any]) -> bool:
    """True when ``day`` is a trading day that has not closed yet."""
    end = ((info.get("currentTradingPeriod") or {}).get("regular") or {}).get("end")
    if end is None:
        return False
    if isinstance(end, (int, float)):  # yfinance usually turns this into a date and time
        end = dt.datetime.fromtimestamp(end, day.tzinfo or dt.timezone.utc)
    return day.date() == end.date() and dt.datetime.now(dt.timezone.utc) < end


def get_stock_price(ticker: str, fetch: Fetcher | None = None) -> str:
    symbol = clean_ticker(ticker)
    if not symbol:
        raise MarketError("Missing ticker. Try AAPL or $TSLA.")
    errors = []
    hint = ""
    if fetch is None:  # a fetcher passed in (tests) means: do not touch the network
        fetch = _http_get
        try:
            import yfinance as yf  # optional extra: uv sync --extra market
        except ImportError:
            hint = " Install the market extra for a more reliable source: uv sync --extra market"
        else:
            try:
                return _from_yfinance(yf, symbol)
            except Exception as exc:
                errors.append(f"yfinance: {exc}")

    stooq = _stooq_symbol(symbol)
    query = urllib.parse.quote(stooq)
    for url in (
        f"https://stooq.com/q/d/l/?s={query}&i=d",
        f"https://stooq.com/q/l/?s={query}&f=sd2t2ohlcv&h&e=csv",
    ):
        try:
            price, as_of = _parse_stooq(fetch(url))
            # Stooq does not say the currency. Only US listings are sure to be in dollars.
            return _price_text(symbol, price, "USD" if stooq.endswith(".us") else None, as_of, "Stooq")
        except Exception as exc:  # network errors, bad CSV
            errors.append(f"Stooq: {exc}")
    raise MarketError(f"Market data is unavailable for {symbol}. {'; '.join(dict.fromkeys(errors))}.{hint}")
