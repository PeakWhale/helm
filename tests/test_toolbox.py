import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from peakwhale_helm.formatting import format_value
from peakwhale_helm.market import MarketError, clean_ticker, get_stock_price
from peakwhale_helm.sentiment import SentimentAnalyzer
from peakwhale_helm.sources import Source, format_sources, unknown_citations
from peakwhale_helm.toolbox import ToolError


def test_call_checks_names_and_arguments(toolbox):
    with pytest.raises(ToolError, match="turned off"):
        toolbox.call("get_stock_price", {"ticker": "AAPL"})
    with pytest.raises(ToolError, match="Unknown tool 'rm_rf'"):
        toolbox.call("rm_rf", {})
    with pytest.raises(ToolError, match="Bad arguments for query"):
        toolbox.call("query", {"statement": "SELECT 1"})
    assert "Rows: 1" in toolbox.call("query", {"sql": "SELECT 1 AS one"})


def test_describe_and_documents_text(toolbox):
    text = toolbox.describe_table("customers")
    assert text.startswith("Table: customers (table, 100 rows)")
    assert "| risk_score | INTEGER |" in text and "Sample rows:" in text
    listing = toolbox.list_documents()
    assert "credit_policy.md" in listing and "| pdf |" in listing
    assert toolbox.search_documents("zebra").startswith('No passages matched "zebra"')


def test_clean_ticker():
    assert clean_ticker(" $aapl ") == "AAPL"
    assert clean_ticker("brk.b") == "BRK.B"
    assert clean_ticker("a;rm -rf") == "ARM-RF"


def test_stock_price_parses_stooq_and_reports_failures():
    csv_text = "Date,Open,High,Low,Close,Volume\n2026-10-08,1,1,1,99.5,1\n2026-10-09,1,1,1,101.25,1\n"
    assert get_stock_price("msft", fetch=lambda url: csv_text) == (
        "Ticker: MSFT\nPrice: $101.25\nAs of: 2026-10-09 (daily close, Stooq)"
    )

    def offline(url):
        raise OSError("network is off")

    with pytest.raises(MarketError, match="unavailable for MSFT"):
        get_stock_price("MSFT", fetch=offline)
    with pytest.raises(MarketError, match="unavailable"):
        get_stock_price("MSFT", fetch=lambda url: "<html>blocked</html>")
    with pytest.raises(MarketError, match="Missing ticker"):
        get_stock_price("  ")


def test_stock_price_keeps_index_names_and_does_not_guess_the_currency():
    seen = []

    def fetch(url):
        seen.append(url)
        return "Date,Open,High,Low,Close,Volume\n2026-10-09,1,1,1,85.20,1\n"

    # ^DJT is an index, DJT is a company: do not ask for djt.us.
    assert "$" not in get_stock_price("^DJT", fetch=fetch)
    assert "s=%5Edjt&" in seen[0]
    assert "Price: 85.20\n" in get_stock_price("BMW.DE", fetch=fetch)


class _FakeColumn:
    """The few pandas calls that the stock price tool uses."""

    def __init__(self, rows):
        self.rows = rows
        self.index = [day for day, _ in rows]

    def __iter__(self):
        return iter([price for _, price in self.rows])

    def dropna(self):
        return _FakeColumn([row for row in self.rows if row[1] is not None])


def _fake_yfinance(monkeypatch, rows, currency, closes_at=None):
    class Ticker:
        history_metadata = {"currency": currency, "currentTradingPeriod": {"regular": {"end": closes_at}}}

        def __init__(self, symbol):
            pass

        def history(self, **kwargs):
            return {"Close": _FakeColumn(rows)}

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=Ticker))


def test_stock_price_from_yfinance_uses_price_and_date_of_the_same_row(monkeypatch):
    days = [datetime(2026, 10, 8), datetime(2026, 10, 9)]
    _fake_yfinance(monkeypatch, [(days[0], 99.5), (days[1], None)], "USD")
    assert get_stock_price("msft") == "Ticker: MSFT\nPrice: $99.50\nAs of: 2026-10-08 (daily close, yfinance)"
    _fake_yfinance(monkeypatch, [(days[0], 85.2)], "EUR")
    assert "Price: 85.20 EUR" in get_stock_price("BMW.DE")


def test_stock_price_skips_a_day_that_is_still_trading(monkeypatch):
    now = datetime.now(timezone.utc)
    rows = [(now - timedelta(days=1), 99.5), (now, 101.25)]
    end_of_day = now.replace(hour=23, minute=59, second=59, microsecond=999999)
    for closes_at in (end_of_day, end_of_day.timestamp()):
        _fake_yfinance(monkeypatch, rows, "USD", closes_at)
        assert "Price: $99.50" in get_stock_price("MSFT")
    _fake_yfinance(monkeypatch, rows, "USD", now.replace(hour=0, minute=0, second=0, microsecond=0))
    assert "Price: $101.25" in get_stock_price("MSFT")


def test_stock_price_without_yfinance_says_what_to_install(monkeypatch):
    def offline(url):
        raise OSError("network is off")

    monkeypatch.setitem(sys.modules, "yfinance", None)  # makes the import fail
    monkeypatch.setattr("peakwhale_helm.market._http_get", offline)
    with pytest.raises(MarketError, match="uv sync --extra market"):
        get_stock_price("MSFT")


def test_large_numbers_keep_their_cents():
    assert format_value(123456789.25) == "123456789.25"
    assert format_value(12345678901.55) == "12345678901.55"
    assert format_value(0.1 + 0.2) == "0.3"


def test_sentiment_with_injected_classifier():
    analyzer = SentimentAnalyzer(classifier=lambda text: {"label": "negative", "score": 0.875})
    assert analyzer.analyze("Losses widen") == "Sentiment: negative (confidence 0.88, model ProsusAI/finbert)"


def test_sources_summary_and_citations():
    query = Source("S1", "query", {"sql": "SELECT * FROM t"}, "| a |\n|---|\n| 1 |\n\nRows: 1")
    search = Source(
        "S2",
        "search_documents",
        {"query": "terms", "source_filter": "acme"},
        'Found 1 passage for "terms".\n\n[1] contracts/acme.md, chunk 2, score 1.50\nPayment terms are 45 days.',
    )
    failed = Source("S3", "query", {"sql": "DROP TABLE t"}, "Blocked: only SELECT", error=True)
    text = format_sources([query, search, failed])
    assert "- [S1] query `SELECT * FROM t` -> 1 row" in text
    assert '- [S2] search_documents "terms" in files matching "acme" -> contracts/acme.md, chunk 2' in text
    assert "- [S3] query `DROP TABLE t` -> error: Blocked: only SELECT" in text
    assert unknown_citations("A [S1], B [S7], C [S12]", [query, search]) == ["S7", "S12"]
