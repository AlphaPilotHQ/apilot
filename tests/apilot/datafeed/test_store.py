"""v1 存储合同：period 切分、写端合并与 index 折叠、按 coin 与窗口读。"""

from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
import requests
from apilot.constant import InstrumentKind, Interval
from apilot.datafeed import store
from apilot.datafeed.store import (
    INDEX_KEY,
    MarketSpec,
    MemoryStore,
    SeriesWriter,
    available_from,
    load_index,
    load_tables,
    normalize_rows,
    object_key,
    period_labels,
    read_series,
    register_table,
    write_factor_table,
)
from botocore.exceptions import ClientError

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


def _writer(st: MemoryStore) -> SeriesWriter:
    return SeriesWriter(
        st, PATH, market=PERP, interval=Interval.HOUR, partition="month"
    )


# ---------- period ----------


def test_period_labels_month_and_year_boundaries():
    assert period_labels("month", datetime(2023, 11, 5), datetime(2024, 2, 1)) == [
        "2023-11",
        "2023-12",
        "2024-01",
    ]
    # end_exclusive 正好落在边界上，不触及下一个 period
    assert period_labels("year", datetime(2023, 6, 1), datetime(2024, 1, 1)) == ["2023"]
    assert period_labels("month", datetime(2024, 1, 1), datetime(2024, 1, 1)) == []


# ---------- 写 ----------


def test_normalize_rows_contract():
    aware = _rows("BTC", T0, 2).with_columns(
        pl.col("datetime").dt.replace_time_zone("Asia/Shanghai")
    )
    out = normalize_rows(aware)
    assert out.schema["datetime"] == pl.Datetime("us")
    assert out["datetime"][0] == T0 - timedelta(hours=8)

    with pytest.raises(ValueError, match="numeric"):
        normalize_rows(_rows("BTC", T0, 1).with_columns(pl.lit("1").alias("close")))


def test_upsert_splits_periods_merges_and_folds_index():
    """跨月的一批行落到两个文件；重叠的 (coin, datetime) 以新行为准；index 只会扩大。"""
    st = MemoryStore()
    w = _writer(st)

    w.upsert(pl.concat([_rows("BTC", T0, 4), _rows("ETH", T0, 1)]))
    # 第二批：BTC 覆盖已有的最后一根并续 2 根，新增 SOL
    w.upsert(
        pl.concat(
            [_rows("BTC", T0 + timedelta(hours=3), 3, close=9.0), _rows("SOL", T0, 1)]
        )
    )

    feb = pl.read_parquet(io.BytesIO(st.objects[object_key(PATH, "2024-02")]))
    btc_feb = feb.filter(pl.col("coin") == "BTC").sort("datetime")
    assert btc_feb["datetime"].to_list() == [
        T0 + timedelta(hours=i) for i in range(2, 6)
    ]
    assert btc_feb["close"].to_list() == [1.0, 9.0, 9.0, 9.0]

    series = load_index(st)[PATH]
    assert series.periods == ("2024-01", "2024-02")
    assert series.columns == ("open", "high", "low", "close", "volume")
    assert series.coins == {
        "BTC": (T0, T0 + timedelta(hours=5)),
        "ETH": (T0, T0),
        "SOL": (T0, T0),
    }
    assert series.market == PERP
    assert series.interval is Interval.HOUR


def test_move_relabels_rows_across_periods_and_refolds_spans():
    """改挂跨月的行：OLD 整段并进 NEW，OLD 从 index 去掉；APC 前两根改名 APC-202401，APC
    的区间缩到剩下的两根。别的 coin 不动。"""
    st = MemoryStore()
    w = _writer(st)
    w.upsert(
        pl.concat(
            [
                _rows("OLD", T0, 4, close=2.0),
                _rows("NEW", T0 + timedelta(hours=4), 2, close=3.0),
                _rows("APC", T0, 4),
                _rows("ETH", T0, 4),
            ]
        )
    )

    w.move(
        pl.concat(
            [
                _rows("OLD", T0, 4).select("coin", "datetime", to=pl.lit("NEW")),
                _rows("APC", T0, 2).select("coin", "datetime", to=pl.lit("APC-202401")),
            ]
        )
    )

    hours = [T0 + timedelta(hours=i) for i in range(6)]
    assert load_index(st)[PATH].coins == {
        "NEW": (hours[0], hours[5]),
        "APC": (hours[2], hours[3]),
        "APC-202401": (hours[0], hours[1]),
        "ETH": (hours[0], hours[3]),
    }
    rows = read_series(
        load_index(st)[PATH],
        coins=["NEW", "OLD", "APC", "APC-202401", "ETH"],
        start=T0,
        end_exclusive=hours[5] + timedelta(hours=1),
        reader=st,
    ).sort("coin", "datetime")
    assert rows.group_by("coin", maintain_order=True).agg("datetime").rows() == [
        ("APC", hours[2:4]),
        ("APC-202401", hours[:2]),
        ("ETH", hours[:4]),
        ("NEW", hours),
    ]
    assert (
        rows.filter(pl.col("coin") == "NEW")["close"].to_list() == [2.0] * 4 + [3.0] * 2
    )


def test_a_move_cut_off_midway_leaves_every_row_readable():
    """OLD 改挂 OLD-202402，跨两个月，写第二个月的文件时断了：一月已改挂的行按 index 读得到，
    二月还在 OLD 下；再改挂一次剩下的，OLD 从 index 去掉。"""

    class _Broken(MemoryStore):
        broken = False

        def put_bytes(self, key: str, data: bytes, *, content_type: str) -> None:
            if self.broken and key == object_key(PATH, "2024-02"):
                raise OSError("写断了")
            super().put_bytes(key, data, content_type=content_type)

    st = _Broken()
    w = _writer(st)
    w.upsert(_rows("OLD", T0, 4))
    moved = _rows("OLD", T0, 4).select("coin", "datetime", to=pl.lit("OLD-202402"))
    st.broken = True
    with pytest.raises(OSError, match="写断了"):
        w.move(moved)

    def readable() -> list[tuple[str, list[datetime]]]:
        series = load_index(st)[PATH]
        rows = read_series(
            series,
            coins=list(series.coins),
            start=T0,
            end_exclusive=T0 + timedelta(hours=4),
            reader=st,
            columns=(),
        ).sort("coin", "datetime")
        return rows.group_by("coin", maintain_order=True).agg("datetime").rows()

    hours = [T0 + timedelta(hours=i) for i in range(4)]
    assert readable() == [("OLD", hours[2:]), ("OLD-202402", hours[:2])]

    st.broken = False
    w.move(moved.filter(pl.col("datetime") >= hours[2]))
    assert readable() == [("OLD-202402", hours)]
    assert set(load_index(st)[PATH].coins) == {"OLD-202402"}


def test_retain_drops_rows_outside_each_span_across_periods():
    """APC 只留后两根（前两根是另一家公司的，跨月），FB 一根不留、从 index 去掉；不在
    spans 里的 ETH 不动。"""
    st = MemoryStore()
    w = _writer(st)
    w.upsert(pl.concat([_rows(c, T0, 4) for c in ("APC", "FB", "ETH")]))
    hours = [T0 + timedelta(hours=i) for i in range(4)]

    w.retain({"APC": (hours[2], datetime.max), "FB": (datetime.max, datetime.max)})

    series = load_index(st)[PATH]
    assert series.coins == {"APC": (hours[2], hours[3]), "ETH": (hours[0], hours[3])}
    rows = read_series(
        series,
        coins=["APC", "FB", "ETH"],
        start=T0,
        end_exclusive=hours[3] + timedelta(hours=1),
        reader=st,
    )
    assert rows.group_by("coin").agg("datetime").sort("coin").rows() == [
        ("APC", hours[2:]),
        ("ETH", hours),
    ]


def test_table_writer_keeps_coins_out_of_the_index():
    """扩展因子表几千只股票，index 记 coin 区间会撑大所有人都要读的根 index；不记 coin
    也要能按 coin 读回。"""
    st = MemoryStore()
    path = "metrics/1d/us"
    SeriesWriter(
        st,
        path,
        market=MarketSpec(InstrumentKind.STOCK, "USD"),
        interval=Interval.DAILY,
        partition="year",
        track_coins=False,
    ).upsert(
        pl.DataFrame({"datetime": [T0, T0], "coin": ["AAA", "BBB"], "pe": [1.0, 2.0]})
    )

    series = load_index(st)[path]
    assert series.coins == {}
    assert series.columns == ("pe",)
    rows = read_series(
        series,
        coins=["AAA"],
        start=T0,
        end_exclusive=T0 + timedelta(days=1),
        reader=st,
    )
    assert rows["pe"].to_list() == [1.0]


def test_factor_table_rewrite_drops_removed_columns_from_the_index():
    """扩展因子表每次整份重算：删掉的列（events 的 revenue_surprise）文件里没了，index 里也要
    去掉。读端按 index 核对要的列，留着的话核对放行、读文件才出错。"""
    st = MemoryStore()
    path = "events/1d/us"
    spec = MarketSpec(InstrumentKind.STOCK, "USD")
    before = {"datetime": [T0], "coin": ["AAA"], "eps_surprise": [0.1]}
    write_factor_table(
        st, path, spec, pl.DataFrame(before | {"revenue_surprise": [0.2]})
    )
    write_factor_table(st, path, spec, pl.DataFrame(before))

    assert load_index(st)[path].columns == ("eps_surprise",)


def test_a_date_column_is_stored_but_is_not_a_factor():
    """指数的交易日（``trade_date``）是说明：下载的人按它对齐日线，所以文件里要有；登记进
    index 的值列的话，读端会把它当因子列给出去、接到 bar 上。"""
    st = MemoryStore()
    path = "index/1d/cn"
    day = date(2026, 12, 11)
    at = datetime(2026, 12, 12)
    write_factor_table(
        st,
        path,
        None,
        pl.DataFrame(
            {"datetime": [at], "coin": ["global"], "trade_date": [day], "csi300": [1.0]}
        ),
    )

    series = load_index(st)[path]
    assert series.columns == ("csi300",)
    rows = read_series(
        series,
        coins=["global"],
        start=at,
        end_exclusive=at + timedelta(days=1),
        reader=st,
    )
    assert rows["trade_date"].to_list() == [day]


def test_read_series_fills_null_for_columns_added_in_later_periods():
    """扩展表在新一年加了列后不重写旧年份文件：从头读到旧分区时该列补为空，不能报错。"""
    st = MemoryStore()
    path = "metrics/1d/us"
    writer = SeriesWriter(
        st,
        path,
        market=MarketSpec(InstrumentKind.STOCK, "USD"),
        interval=Interval.DAILY,
        partition="year",
        track_coins=False,
    )
    writer.upsert(
        pl.DataFrame(
            {"datetime": [datetime(2024, 6, 1)], "coin": ["AAA"], "pe": [10.0]}
        )
    )
    writer.upsert(
        pl.DataFrame(
            {
                "datetime": [datetime(2025, 1, 6)],
                "coin": ["AAA"],
                "pe": [20.0],
                "pb": [3.0],
            }
        )
    )
    series = load_index(st)[path]

    both = read_series(
        series,
        coins=["AAA"],
        start=datetime(1970, 1, 1),
        end_exclusive=datetime(2026, 1, 1),
        reader=st,
        columns=["pe", "pb"],
    )
    assert both.columns == ["datetime", "coin", "pe", "pb"]
    assert both["pe"].to_list() == [10.0, 20.0]
    assert both["pb"].to_list() == [None, 3.0]

    # 只读还没有 pb 的旧年份窗口，列也存在且全为空
    old_only = read_series(
        series,
        coins=["AAA"],
        start=datetime(1970, 1, 1),
        end_exclusive=datetime(2025, 1, 1),
        reader=st,
        columns=["pb"],
    )
    assert old_only.columns == ["datetime", "coin", "pb"]
    assert old_only["pb"].to_list() == [None]

    all_cols = read_series(
        series,
        coins=["AAA"],
        start=datetime(1970, 1, 1),
        end_exclusive=datetime(2026, 1, 1),
        reader=st,
    )
    assert all_cols["pb"].to_list() == [None, 3.0]


def test_concurrent_series_keep_their_index_entries():
    """不同 series 的任务会重叠：同时改 index 不能覆盖对方的条目。"""

    class SlowRead(MemoryStore):
        def get_bytes(self, key):
            try:
                return super().get_bytes(key)
            finally:
                if key == INDEX_KEY:
                    time.sleep(0.05)  # 撑开读和写之间的窗口，没有锁时两边都读到旧 index

    st = SlowRead()
    paths = [PATH, "funding/1h/hyperliquid"]
    writers = [
        SeriesWriter(st, p, market=PERP, interval=Interval.HOUR, partition="month")
        for p in paths
    ]
    with ThreadPoolExecutor(len(writers)) as pool:
        list(pool.map(lambda w: w.upsert(_rows("BTC", T0, 1)), writers))
    assert set(load_index(st)) == set(paths)


def test_a_table_registered_under_contention_keeps_its_new_year():
    """登记 2026 年那份时另一个进程刚写过 index，要在新的 index 上重来一次：漏掉 2026 年的话，
    那份文件写了也没人读。采集器传的年份是 ``map``，只能读一遍。"""

    class _Contended(MemoryStore):
        def update_bytes(self, key, change, *, content_type):
            change(self.objects.get(key))
            super().update_bytes(key, change, content_type=content_type)

    st = _Contended()
    register_table(st, "insider/us", ["cik"], map(str, [2025]))
    register_table(st, "insider/us", ["cik"], map(str, [2026]))
    assert load_tables(st)["insider/us"].periods == ("2025", "2026")


# ---------- 读 ----------


def test_series_and_tables_share_one_index():
    """参考表和 series 登记在同一份 index：写一边不能冲掉另一边；参考表再登记时列换成
    新的，年份并进已有的。"""
    st = MemoryStore()
    register_table(st, "income/us", ["symbol", "revenue"], ["2024"])
    _writer(st).upsert(_rows("BTC", datetime(2024, 1, 1), 2))
    register_table(st, "income/us", ["symbol", "netIncome"], ["2023"])

    assert list(load_index(st)) == [PATH]
    table = load_tables(st)["income/us"]
    assert table.columns == ("symbol", "netIncome")
    assert table.periods == ("2023", "2024")


def test_read_filters_coins_window_and_columns_across_periods():
    """跨两个月文件读一个 coin、半开窗口、只要 close；index 没有的 period 不去取
    （MemoryStore 取不存在的 key 会抛 FileNotFoundError）。"""
    st = MemoryStore()
    _writer(st).upsert(pl.concat([_rows("BTC", T0, 4), _rows("ETH", T0, 4)]))
    series = load_index(st)[PATH]

    out = read_series(
        series,
        coins=["BTC"],
        start=T0 + timedelta(hours=1),
        end_exclusive=T0 + timedelta(hours=3),
        reader=st,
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
        reader=st,
    )
    assert empty.is_empty()


def test_index_roundtrip_is_naive_utc():
    st = MemoryStore()
    aware = _rows("BTC", T0, 1).with_columns(
        pl.col("datetime").dt.replace_time_zone("UTC")
    )
    _writer(st).upsert(aware)
    raw = json.loads(st.objects[INDEX_KEY])
    assert raw["series"][PATH]["coins"]["BTC"] == [
        "2024-01-31T22:00:00",
        "2024-01-31T22:00:00",
    ]
    assert load_index(st)[PATH].coins["BTC"][0].tzinfo is None


@pytest.fixture
def r2_env(monkeypatch):
    monkeypatch.setenv("OPENDATA_R2_BUCKET", "opendata")
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "key-id")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "secret")


def test_r2_store_redownloads_when_the_body_breaks_off(r2_env, monkeypatch):
    """读响应体时断开 boto3 不重试：两种断法各来一次，第三次拿到完整内容。"""
    from botocore.exceptions import IncompleteReadError, ResponseStreamingError

    breaks = [
        IncompleteReadError(actual_bytes=300, expected_bytes=900),
        ResponseStreamingError(error="Connection broken"),
    ]

    def read():
        if breaks:
            raise breaks.pop(0)
        return b"full"

    reader = store.R2Store()
    monkeypatch.setattr(
        reader._client,
        "get_object",
        lambda **_: {"Body": SimpleNamespace(read=read), "ETag": "v1"},
    )
    monkeypatch.setattr(store.time, "sleep", lambda _: None)
    assert reader.get_bytes(INDEX_KEY) == b"full"
    assert breaks == []


@pytest.mark.parametrize("first", [None, b"a"])
def test_r2_update_keeps_what_another_process_wrote_in_between(
    r2_env, monkeypatch, first
):
    """读出 index 之后、写回之前，另一个进程写了一份（头一次连 index 都还没有）：在它的内容上
    重改，不盖掉。"""
    r2 = store.R2Store()
    objects = [first]  # 写过几次当 ETag

    def get_object(**_):
        if objects[-1] is None:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        body = SimpleNamespace(read=lambda: objects[-1])
        return {"Body": body, "ETag": str(len(objects))}

    def put_object(**request):
        if len(objects) == 1:
            objects.append(b"other")
        current = None if objects[-1] is None else str(len(objects))
        if request.get("IfMatch") != current:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        objects.append(request["Body"])

    monkeypatch.setattr(r2._client, "get_object", get_object)
    monkeypatch.setattr(r2._client, "put_object", put_object)
    r2.update_bytes(INDEX_KEY, lambda old: (old or b"") + b"+mine", content_type="")

    assert objects == [first, b"other", b"other+mine"]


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


def test_r2_store_rejects_blank_credentials(r2_env, monkeypatch):
    """部署把没配的 secret 传成空串：不拦的话采集器照常启动，要写的时候才全被 R2 拒掉。"""
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", " ")

    with pytest.raises(RuntimeError, match="R2_SECRET_ACCESS_KEY"):
        store.R2Store()


def test_a_row_written_too_close_to_the_hour_shows_an_hour_later() -> None:
    """留不出 5 分钟写文件的，记到再下一个整点：记在眼前这个整点而到点还没写完，回测在这个
    整点读得到、实盘读不到。"""
    assert available_from(datetime(2026, 12, 18, 7, 50)) == datetime(2026, 12, 18, 8)
    assert available_from(datetime(2026, 12, 18, 7, 55)) == datetime(2026, 12, 18, 8)
    assert available_from(datetime(2026, 12, 18, 7, 56)) == datetime(2026, 12, 18, 9)
    assert available_from(datetime(2026, 12, 31, 23, 58)) == datetime(2027, 1, 1, 1)
