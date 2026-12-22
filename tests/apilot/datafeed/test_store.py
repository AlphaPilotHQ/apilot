"""读端合同：period 切分、按 coin 与窗口读、公开地址的续传与本机缓存。"""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
import requests
from apilot.constant import InstrumentKind, Interval
from apilot.datafeed import store
from apilot.datafeed.store import (
    INDEX_KEY,
    MarketSpec,
    Series,
    period_labels,
    read_series,
)

PERP = MarketSpec(InstrumentKind.PERP, "USDC")
PATH = "kline/1h/hyperliquid"
T0 = datetime(2024, 1, 31, 22)


def _rows(coin: str, start: datetime, n: int, *, close: float = 1.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "datetime": [start + timedelta(hours=i) for i in range(n)],
            "coin": [coin] * n,
            **dict.fromkeys(("open", "high", "low"), [1.0] * n),
            "close": [close] * n,
            "volume": [1.0] * n,
        }
    )


def test_period_labels_month_and_year_boundaries():
    assert period_labels("month", datetime(2023, 11, 5), datetime(2024, 2, 1)) == [
        "2023-11",
        "2023-12",
        "2024-01",
    ]
    # end_exclusive 正好落在边界上，不触及下一个 period
    assert period_labels("year", datetime(2023, 6, 1), datetime(2024, 1, 1)) == ["2023"]
    assert period_labels("month", datetime(2024, 1, 1), datetime(2024, 1, 1)) == []


def _bucket(files: dict[str, pl.DataFrame]) -> SimpleNamespace:
    """只有这几个文件的桶，取别的 key 抛 KeyError。"""

    def get_bytes(key: str) -> bytes:
        buffer = io.BytesIO()
        files[key].write_parquet(buffer)
        return buffer.getvalue()

    return SimpleNamespace(get_bytes=get_bytes)


def test_read_filters_coins_window_and_columns_across_periods():
    """跨两个月文件读一个 coin、半开窗口、只要 close；index 没有的 period 不去取。"""
    rows = pl.concat([_rows("BTC", T0, 4), _rows("ETH", T0, 4)])
    february = pl.col("datetime") >= datetime(2024, 2, 1)
    reader = _bucket(
        {
            f"{PATH}/2024-01.parquet": rows.filter(~february),
            f"{PATH}/2024-02.parquet": rows.filter(february),
        }
    )
    series = Series(PATH, PERP, Interval.HOUR, "month", periods=("2024-01", "2024-02"))

    out = read_series(
        series,
        coins=["BTC"],
        start=T0 + timedelta(hours=1),
        end_exclusive=T0 + timedelta(hours=3),
        reader=reader,
        columns=["close"],
    )
    assert out.columns == ["datetime", "coin", "close"]
    assert out["coin"].to_list() == ["BTC", "BTC"]
    assert out["datetime"].to_list() == [T0 + timedelta(hours=h) for h in (1, 2)]

    empty = read_series(
        series,
        coins=["BTC"],
        start=datetime(2023, 1, 1),
        end_exclusive=datetime(2023, 2, 1),
        reader=reader,
    )
    assert empty.is_empty()


def test_read_series_fills_null_for_columns_added_in_later_periods():
    """扩展表在新一年加了列后不重写旧年份文件：从头读到旧分区时该列补为空，不能报错。"""
    path = "metrics/1d/us"
    old = {"datetime": [datetime(2024, 6, 1)], "coin": ["AAA"], "pe": [10.0]}
    new = {"datetime": [datetime(2025, 1, 6)], "coin": ["AAA"], "pe": [20.0]}
    reader = _bucket(
        {
            f"{path}/2024.parquet": pl.DataFrame(old),
            f"{path}/2025.parquet": pl.DataFrame({**new, "pb": [3.0]}),
        }
    )
    stocks = MarketSpec(InstrumentKind.STOCK, "USD")
    series = Series(path, stocks, Interval.DAILY, "year", periods=("2024", "2025"))

    def pb(end: datetime, columns: list[str] | None) -> list[float | None]:
        return read_series(
            series,
            coins=["AAA"],
            start=datetime(2024, 1, 1),
            end_exclusive=end,
            reader=reader,
            columns=columns,
        )["pb"].to_list()

    assert pb(datetime(2026, 1, 1), ["pe", "pb"]) == [None, 3.0]
    # 只读还没有 pb 的旧年份，列也在、全为空
    assert pb(datetime(2025, 1, 1), ["pb"]) == [None]
    # 不挑列
    assert pb(datetime(2026, 1, 1), None) == [None, 3.0]


class _Response:
    """一次响应：先给出这些块，再按 ``broken`` 断开。"""

    def __init__(self, status, chunks=(), etag="", broken=None):
        self.status_code = status
        self.headers = {"ETag": etag}
        self._chunks, self._broken = chunks, broken

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, _size):
        yield from self._chunks
        if self._broken:
            raise self._broken


def _serve(monkeypatch, cache: str, *responses) -> tuple[store.PublicStore, list]:
    """按顺序回这些响应（异常就是还没收到响应头就断了），记下每次请求带的头。"""
    monkeypatch.setenv("APILOT_CACHE_DIR", cache)
    reader = store.PublicStore()
    queue, sent = list(responses), []

    def get(url, *, headers, **_):
        sent.append(headers)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(reader._session, "get", get)
    monkeypatch.setattr(store.time, "sleep", lambda _: None)
    return reader, sent


def test_public_store_resumes_where_the_body_broke_off(monkeypatch):
    """连接池只重试到收到响应头，读响应体时断开要自己接着下：从断开处续，不从头重下。"""
    broken = requests.exceptions.ChunkedEncodingError("IncompleteRead")
    reader, sent = _serve(
        monkeypatch,
        "",
        _Response(200, [b"fu"], etag='"v1"', broken=broken),
        requests.ConnectionError("Read timed out"),
        _Response(206, [b"l"], broken=broken),
        _Response(206, [b"l"]),
    )

    assert reader.get_bytes(INDEX_KEY) == b"full"
    assert sent[1:] == [
        {"Range": "bytes=2-", "If-Range": '"v1"'},
        {"Range": "bytes=2-", "If-Range": '"v1"'},
        {"Range": "bytes=3-", "If-Range": '"v1"'},
    ]


def test_public_store_does_not_validate_with_a_download_it_never_received(monkeypatch):
    """收到 200 的响应头、第一块还没到就断了：下一次不能拿这次的 ETag 去问「变了没」，
    服务器回 304 时手里没有这份内容，会把空内容（或缓存里的旧行情）当成结果。"""
    reader, sent = _serve(
        monkeypatch,
        "",
        _Response(200, [], etag='"v1"', broken=requests.ConnectionError()),
        _Response(200, [b"full"], etag='"v1"'),
    )

    assert reader.get_bytes(INDEX_KEY) == b"full"
    assert sent == [{}, {}]


def test_public_store_starts_over_when_the_object_changed_mid_download(monkeypatch):
    """续传时文件已经被采集器重写：服务器整份重发新内容，不能接在旧的半截后面。"""
    reader, _ = _serve(
        monkeypatch,
        "",
        _Response(200, [b"old"], etag='"v1"', broken=requests.ConnectionError()),
        _Response(200, [b"new"], etag='"v2"'),
    )

    assert reader.get_bytes(INDEX_KEY) == b"new"


def test_public_store_gives_up_after_three_attempts_without_progress(monkeypatch):
    reader, sent = _serve(monkeypatch, "", *[requests.ConnectionError()] * 4)

    with pytest.raises(requests.ConnectionError):
        reader.get_bytes(INDEX_KEY)
    assert len(sent) == 3


def test_public_store_reuses_the_cache_only_while_the_object_is_unchanged(
    monkeypatch, tmp_path
):
    """存着的带 ETag 问一遍：没变（304）用存着的，变了用新下的并换掉存着的。"""
    reader, sent = _serve(
        monkeypatch,
        str(tmp_path),
        _Response(200, [b"a"], etag='"v1"'),
        _Response(304),
        _Response(200, [b"b"], etag='"v2"'),
        _Response(304),
    )

    assert [reader.get_bytes("kline/1d/us/2025.parquet") for _ in range(4)] == [
        b"a",
        b"a",
        b"b",
        b"b",
    ]
    assert sent == [
        {},
        {"If-None-Match": '"v1"'},
        {"If-None-Match": '"v1"'},
        {"If-None-Match": '"v2"'},
    ]


def test_public_store_keeps_nothing_when_the_cache_is_turned_off(monkeypatch, tmp_path):
    """平台的沙箱设成空：用完即弃的磁盘上不能攒下几个 GB 的行情。"""
    monkeypatch.chdir(tmp_path)
    reader, sent = _serve(
        monkeypatch,
        "",
        _Response(200, [b"a"], etag='"v1"'),
        _Response(200, [b"a"], etag='"v1"'),
    )

    reader.get_bytes(INDEX_KEY)
    reader.get_bytes(INDEX_KEY)
    assert sent == [{}, {}]
    assert list(tmp_path.iterdir()) == []


def test_public_store_reports_a_missing_object_as_file_not_found(monkeypatch):
    """读端按 FileNotFoundError 认「没有这个文件」：没有这张表、还没写过 index。"""
    reader, _ = _serve(monkeypatch, "", _Response(404))

    with pytest.raises(FileNotFoundError, match=r"profile/hk\.parquet"):
        reader.get_bytes("profile/hk.parquet")
