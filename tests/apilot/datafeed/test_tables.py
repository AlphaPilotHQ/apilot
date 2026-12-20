"""读股票整表：按代码取行、按年分的文件拼起来。"""

from __future__ import annotations

import io
from datetime import datetime
from types import SimpleNamespace

import polars as pl
import pytest
from apilot.datafeed import store, tables


def _parquet(**columns: list) -> bytes:
    buffer = io.BytesIO()
    pl.DataFrame(columns).write_parquet(buffer)
    return buffer.getvalue()


@pytest.fixture
def objects(monkeypatch) -> dict[str, bytes]:
    objects = {
        "profile/us.parquet": _parquet(symbol=["AAPL", "MSFT"], sector=["T", "T"]),
        "earnings/us.parquet": _parquet(
            date=[datetime(2025, 1, 30).date(), datetime(2025, 4, 30).date()],
            symbol=["AAPL", "MSFT"],
            eps=[2.40, 3.10],
            eps_consensus=[2.36, 3.05],
            analysts=[30, 28],
        ),
        "financials/cn/2023.parquet": _parquet(
            symbol=["600519.SS", "000001.SZ"], value=[1.0, 2.0]
        ),
        "financials/cn/2024.parquet": _parquet(symbol=["600519.SS"], value=[3.0]),
    }

    def get_bytes(key: str) -> bytes:
        if key not in objects:
            raise FileNotFoundError(key)
        return objects[key]

    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=get_bytes)
    )
    return objects


def test_yearly_files_are_joined_and_years_without_a_file_are_skipped(objects):
    """报表底层表一年一个文件：默认读到明年，还没有公告的年份没有文件，不能因此读不出来。
    A 股的按代码存，没有代码对应表。"""
    rows = tables.load_table("cn", "financials", symbols=["600519.SS"])
    assert rows.rows() == [("600519.SS", 1.0), ("600519.SS", 3.0)]
    assert tables.load_table("cn", "financials", years=[2023]).height == 2
    with pytest.raises(FileNotFoundError, match="financials"):
        tables.load_table("cn", "financials", years=[2010])


def test_insider_trades_are_read_by_ticker_and_filing_year(objects):
    """内部人交易按公司编号存、按披露年份分文件：表里自带的代码是申报里写的（改名前是 FB），
    读出来按对应表换成现在的 META。"""
    objects["ciks/us.parquet"] = _parquet(
        symbol=["META", "MSFT"],
        cik=["0001326801", "0000789019"],
        **{"from": [datetime(2016, 1, 4)] * 2, "to": [datetime(2026, 12, 7)] * 2},
    )
    objects["insider/us/2021.parquet"] = _parquet(
        cik=["0001326801"], symbol=["FB"], price=[330.0]
    )
    objects["insider/us/2025.parquet"] = _parquet(
        cik=["0000789019", "0001326801"], symbol=["MSFT", "META"], price=[420.0, 700.0]
    )

    trades = tables.load_table("us", "insider", symbols=["META"], years=[2021])
    assert trades.rows() == [("META", "0001326801", 330.0)]
    assert tables.load_table("us", "insider", symbols=["META"]).height == 2


def test_single_file_table_filters_symbols_and_reports_a_missing_table(objects):
    assert tables.load_table("us", "profile", symbols=["MSFT"]).rows() == [
        ("MSFT", "T")
    ]
    assert tables.load_table("us", "profile").height == 2
    # 参照股数只有美股：A 股没有这张表，要报出来而不是返回空表
    with pytest.raises(FileNotFoundError):
        tables.load_table("cn", "shares")
    with pytest.raises(ValueError, match="not split by year"):
        tables.load_table("us", "profile", years=[2024])


def test_earnings_get_an_available_time_after_the_announcement_date(objects):
    """财报日历只有日期：盘后才公布的财报不能当天用，可用时刻取次日 00:00 UTC。"""
    rows = tables.load_earnings("us", symbols=["AAPL"])
    assert rows.columns == ["date", "symbol", "eps", "eps_consensus", "analysts", "available"]
    assert rows.row(0, named=True)["available"] == datetime(2025, 1, 31)
    assert rows.height == 1

    # 上游补了 available 列就用上游的，不再往后推一天
    objects["earnings/us.parquet"] = _parquet(
        date=[datetime(2025, 1, 30).date()],
        symbol=["AAPL"],
        available=[datetime(2025, 1, 30, 21, 30)],
    )
    rows = tables.load_earnings("us")
    assert rows.row(0, named=True)["available"] == datetime(2025, 1, 30, 21, 30)


def test_financials_are_read_by_ticker_through_the_cik_mapping(objects):
    """报表底层表按公司编号存：XOM 2026-11 换了控股公司，两个编号的行都要按 XOM 取出来；
    不给代码时每家公司标最近一段的代码。"""
    objects["ciks/us.parquet"] = _parquet(
        symbol=["XOM", "XOM", "BBBY"],
        cik=["0000034088", "0002115436", "0000886158"],
        **{
            "from": [datetime(2016, 1, 4), datetime(2026, 11, 2), datetime(2016, 1, 4)],
            "to": [datetime(2026, 11, 1), datetime(2026, 12, 7), datetime(2023, 5, 2)],
        },
    )
    objects["financials/us/2025.parquet"] = _parquet(
        cik=["0000034088", "0000886158"], value=[1.0, 2.0]
    )
    objects["financials/us/2026.parquet"] = _parquet(cik=["0002115436"], value=[3.0])

    xom = tables.load_table("us", "financials", symbols=["XOM"])
    assert sorted(xom.rows()) == [
        ("XOM", "0000034088", 1.0),
        ("XOM", "0002115436", 3.0),
    ]
    assert tables.load_table("us", "financials", years=[2025]).sort("cik").rows() == [
        ("XOM", "0000034088", 1.0),
        ("BBBY", "0000886158", 2.0),
    ]
