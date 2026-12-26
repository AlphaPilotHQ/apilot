"""bar 加载：K 线来源解析、其余列按可用时刻对齐、实盘接交易所尾巴。"""

from __future__ import annotations

import dataclasses
import io
from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
from apilot.constant import InstrumentKind, Interval
from apilot.datafeed import bars, store
from apilot.datafeed.bars import (
    Bars,
    DataNotReadyError,
    bars_span,
    klines_synced,
    load_bars,
    load_bars_window,
    resample,
)
from apilot.datafeed.store import MarketSpec, Series
from apilot.datafeed.universe import Universe

PERP = MarketSpec(InstrumentKind.PERP, "USDC")
UNIFIED = MarketSpec(InstrumentKind.PERP, "USD")
SPOT = MarketSpec(InstrumentKind.SPOT, "USDC")
US_STOCK = MarketSpec(InstrumentKind.STOCK, "USD")
BTC, ETH, UBTC = "BTC-USDC-PERP", "ETH-USDC-PERP", "UBTC-USDC-SPOT"
TSLA = "xyz:TSLA-USDC-PERP"
START = datetime(2024, 1, 1)
END = START + timedelta(days=2)


def _series(
    path: str,
    interval: Interval,
    market: MarketSpec,
    *coins: str,
    delisted: tuple[str, ...] = (),
) -> Series:
    partition = "year" if interval is Interval.DAILY else "month"
    return Series(
        path,
        market,
        interval,
        partition,
        ("open", "high", "low", "close", "volume"),
        ("2024",) if partition == "year" else ("2024-01",),
        {c: (START, END + timedelta(days=30)) for c in coins},
        frozenset(delisted),
        dict.fromkeys(coins, 1 if market is SPOT else 5),
    )


def _bars(coin: str, step: timedelta, n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "datetime": [START + step * i for i in range(n)],
            "coin": [coin] * n,
            "open": [100.0 + i for i in range(n)],
            "high": [101.0 + i for i in range(n)],
            "low": [99.0 + i for i in range(n)],
            "close": [100.5 + i for i in range(n)],
            "volume": [1.0] * n,
        }
    )


@pytest.fixture
def picked(monkeypatch) -> list[Interval]:
    """两个 perps 来源（1d/1h，ETH 已退市，SOL 只有 1d）、只有 1h 的 spot、只有 1d
    的 xyz（行读美股日线）；记录被选中的粒度。"""
    index = {
        s.path: s
        for s in (
            _series(
                "kline/1d/hyperliquid",
                Interval.DAILY,
                PERP,
                "BTC",
                "ETH",
                "SOL",
                delisted=("ETH",),
            ),
            _series(
                "kline/1h/hyperliquid",
                Interval.HOUR,
                PERP,
                "BTC",
                "ETH",
                delisted=("ETH",),
            ),
            _series("kline/1h/hyperliquid-spot", Interval.HOUR, SPOT, "UBTC"),
            _series("kline/1d/xyz", Interval.DAILY, PERP, "xyz:TSLA"),
            _series("kline/1d/us", Interval.DAILY, US_STOCK, "TSLA"),
            _series("kline/1d/crypto", Interval.DAILY, UNIFIED, "BTC", "ETH"),
            _series("kline/1h/crypto", Interval.HOUR, UNIFIED, "BTC", "ETH"),
        )
    }
    picked: list[Interval] = []

    def read_series(
        series, *, coins, start, end_exclusive, reader, columns=None, clean=None
    ):
        picked.append(series.interval)
        return pl.concat([_bars(c, series.interval.step, 48) for c in coins]).filter(
            (pl.col("datetime") >= start) & (pl.col("datetime") < end_exclusive)
        )

    no_splits = pl.DataFrame(
        schema={
            "date": pl.Date,
            "symbol": pl.String,
            "numerator": pl.Float64,
            "denominator": pl.Float64,
        }
    )
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "read_series", read_series)
    monkeypatch.setattr(
        store,
        "PublicStore",
        lambda: SimpleNamespace(get_bytes=lambda key: _parquet(no_splits)),
    )
    return picked


def test_dynamic_pool_keeps_history_of_past_members(picked, monkeypatch):
    members = Universe(
        {
            START.date(): frozenset({BTC}),
            (START + timedelta(days=1)).date(): frozenset({ETH}),
        }
    )
    monkeypatch.setattr(bars, "resolve_universe", lambda *args: members)

    loaded = load_bars(["top20pct"], Interval.HOUR, start=START, end_exclusive=END)
    assert set(loaded.frame["instrument_id"]) == {BTC, ETH}
    assert loaded.universe is members
    # 日线还没写到末根 bar 所在日：空成分不能当成空池继续跑。
    stale = Universe({START.date(): frozenset({BTC, ETH})})
    monkeypatch.setattr(bars, "resolve_universe", lambda *args: stale)
    with pytest.raises(ValueError, match="not reached"):
        load_bars(["top20pct"], Interval.HOUR, start=START, end_exclusive=END)


def test_pool_factors_use_full_history_but_keep_only_members(picked, monkeypatch):
    """ETH 第二天才进池：它进池那根的涨跌幅接着进池前的价格算，进池前的行不给。原始的表
    含池外的行，直接取要报错。END 那天才进池的标的不载入。"""
    first, second = START.date(), (START + timedelta(days=1)).date()
    asked = []

    def resolve(name, start, end, index):
        asked.append(end.date())
        return Universe({first: frozenset({BTC}), second: frozenset({ETH})})

    monkeypatch.setattr(bars, "resolve_universe", resolve)
    loaded = load_bars("top20pct", Interval.HOUR, start=START, end_exclusive=END)

    rows = loaded.members({"ret": "close / delay(close, 1) - 1"})
    assert rows["instrument_id"].to_list() == [BTC] * 24 + [ETH] * 24
    assert rows["ret"][24] == pytest.approx(124.5 / 123.5 - 1)
    with pytest.raises(TypeError, match="members"):
        _ = loaded.df
    assert asked == [second]


def test_several_pools_join_day_by_day(picked, monkeypatch):
    """几个池合在一起用，每天的成分是它们当天的并集；别的市场的池、单个标的不能混进来。"""
    first, second = START.date(), (START + timedelta(days=1)).date()
    pools = {
        "top20pct": Universe({first: frozenset({BTC}), second: frozenset({BTC})}),
        "top50pct": Universe({first: frozenset({BTC, ETH}), second: frozenset()}),
    }
    monkeypatch.setattr(bars, "resolve_universe", lambda name, *_: pools[name])

    def load(*instruments: str):
        return load_bars(
            ", ".join(instruments), Interval.HOUR, start=START, end_exclusive=END
        )

    loaded = load("top20pct", "top50pct")
    assert loaded.universe.members == {
        first: frozenset({BTC, ETH}),
        second: frozenset({BTC}),
    }
    assert set(loaded.frame["instrument_id"]) == {BTC, ETH}
    with pytest.raises(ValueError, match="same market"):
        load("top20pct", "xyz")
    with pytest.raises(ValueError, match="mixture"):
        load("top20pct", ETH)


def _load(instruments: list[str], interval: Interval):
    return load_bars(instruments, interval, start=START, end_exclusive=END)


def test_coarsest_divisible_source_when_no_native(picked):
    # 4h 没有原生来源，1d 除不尽，从 1h 合成；重采样在这里完成
    bars = _load([BTC], Interval.HOUR4)
    assert picked == [Interval.HOUR]
    assert bars.df.height == 12
    assert bars.df["datetime"].to_list()[:2] == [START, START + timedelta(hours=4)]


def test_default_end_leaves_out_the_bar_still_open(picked, monkeypatch):
    """不给结束时间就读到现在：4h 由 1h 合成，13:30 时 12:00 那根只有两小时，不能当整根给。"""

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2024, 1, 1, 13, 30, tzinfo=tz)

    monkeypatch.setattr(bars, "datetime", Now)
    loaded = load_bars(BTC, "4h", start="2024-01-01")
    assert loaded.df["datetime"].to_list() == [
        START + timedelta(hours=h) for h in (0, 4, 8)
    ]


def test_every_instrument_must_get_the_interval(picked):
    # SOL 只有 1d → 只有 SOL 给不了 4h，报错只点名 SOL
    with pytest.raises(ValueError, match="4h for 'SOL-USDC-PERP'"):
        _load([BTC, "SOL-USDC-PERP"], Interval.HOUR4)
    # 4h 两个币都从 1h 合成：同一来源只读一次
    _load([BTC, ETH], Interval.HOUR4)
    assert picked == [Interval.HOUR]


def test_spot_and_perp_each_from_their_own_source(picked):
    """现货配永续：BTC 用原生 1d，UBTC 只有 1h 就从 1h 合成；拼成一张表、各自的末根，
    杠杆按标的 id 取各自来源记的。"""
    bars = _load([UBTC, BTC], Interval.DAILY)
    assert picked == [Interval.HOUR, Interval.DAILY]
    assert bars.leverage == {UBTC: 1, BTC: 5}
    # 与实盘 bar 同五列行情；来源多出的列不进回测
    assert bars.df.columns == [
        "datetime",
        "instrument_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert bars.df.select("datetime", "instrument_id").rows() == [
        (START, BTC),
        (START, UBTC),
        (START + timedelta(days=1), BTC),
        (START + timedelta(days=1), UBTC),
    ]
    ubtc = bars.df.filter(pl.col("instrument_id") == UBTC)
    assert ubtc["high"].to_list() == [101.0 + 23, 101.0 + 47]  # 24 根 1h 合成一根
    assert bars.delisted_at == {}


def test_unknown_instrument_is_rejected(picked):
    # 裸 coin、错 kind 都不是任何来源里的 id；报错只点名没来源的那个
    with pytest.raises(ValueError, match="covers instrument 'BTC'"):
        _load([ETH, "BTC"], Interval.DAILY)
    with pytest.raises(ValueError, match="no series covers instrument"):
        _load(["UBTC-USDC-PERP"], Interval.HOUR)
    assert picked == []


def test_empty_window_is_an_error(monkeypatch, picked):
    monkeypatch.setattr(
        store,
        "read_series",
        lambda *_a, columns, **_k: pl.DataFrame(
            schema={
                "datetime": pl.Datetime("us"),
                "coin": pl.String,
                **dict.fromkeys(columns, pl.Float64),
            }
        ),
    )
    with pytest.raises(ValueError, match="no bars for"):
        _load([BTC], Interval.DAILY)


def test_bars_carry_requested_ids_and_delisted_at(picked):
    """返回的 instrument_id 是请求的 canonical id，不是 coin；只有 index 标记退市的
    标的带末根时间，没标记的（冷门币停更也一样）不算退市。"""
    bars = _load([BTC, ETH], Interval.HOUR)
    assert set(bars.df["instrument_id"].unique().to_list()) == {BTC, ETH}
    assert bars.delisted_at == {ETH: END + timedelta(days=30)}


def test_pool_member_delisted_before_the_window_is_not_reported(picked, monkeypatch):
    """池子按 D−2 数据算成分，下架后还挂一两天；窗口从下架之后开始时它没有任何 bar，
    登记成退市会让引擎去找一个不存在的标的（KeyError），用该池的实盘停摆两天多。
    本粒度数据起点前就退市的成员（SOL 只有 1d）同样没有 bar，不能让整池报无来源。"""
    days = (START.date(), (START + timedelta(days=1)).date())
    members = Universe(dict.fromkeys(days, frozenset({BTC, ETH, "SOL-USDC-PERP"})))
    monkeypatch.setattr(bars, "resolve_universe", lambda *args: members)
    read = store.read_series
    monkeypatch.setattr(
        store,
        "read_series",
        lambda series, **kwargs: read(series, **kwargs).filter(pl.col("coin") != "ETH"),
    )
    loaded = load_bars(["top20pct"], Interval.HOUR, start=START, end_exclusive=END)
    assert set(loaded.frame["instrument_id"]) == {BTC}
    assert loaded.delisted_at == {}


def test_xyz_only_daily_and_never_mixed_with_crypto(picked):
    """美股没有小时线时 HIP-3 只有日线；按股票日历出 bar，不能和 24/7 的 BTC 混在一个
    回测里。"""
    _load([TSLA], Interval.DAILY)
    assert picked == [Interval.DAILY]
    with pytest.raises(ValueError, match="available intervals: 1d"):
        _load([TSLA], Interval.HOUR4)
    with pytest.raises(ValueError, match="different calendars"):
        _load([TSLA, BTC], Interval.DAILY)
    assert picked == [Interval.DAILY]  # 混用在读任何数据之前就被拒


def _window_probe(monkeypatch, first_bar: datetime) -> dict:
    """替身 load_bars：记下扩窗后的请求区间，回一段从 first_bar 起的小时线。"""
    captured: dict = {}

    def fake_load(instruments, interval, *, start, end_exclusive, columns):
        captured.update(start=start, end_exclusive=end_exclusive)
        frame = _bars("BTC", timedelta(hours=1), 48).with_columns(
            (pl.col("datetime") + (first_bar - START)).alias("datetime"),
            pl.lit(BTC).alias("instrument_id"),
        )
        return Bars(frame, {})

    monkeypatch.setattr(bars, "load_bars", fake_load)
    return captured


def test_window_extends_by_bars_on_both_sides(monkeypatch):
    """小时线也按 bar 扩窗：按"天"扩会多拉几十倍数据，按 bar 不足则 start 处因子全 NaN。"""
    captured = _window_probe(monkeypatch, START)
    end = START + timedelta(hours=10)

    load_bars_window(
        [BTC],
        Interval.HOUR,
        start=START,
        end=end + timedelta(minutes=30),
        warmup_bars=200,
        forward_bars=24,
    )

    assert captured["start"] == START - bars_span(Interval.HOUR, 200)
    # 含 end 的桶整根载入，end 落在桶中间也不带上下一根；再加 24 根前向收益
    assert captured["end_exclusive"] == end + timedelta(hours=1) + bars_span(
        Interval.HOUR, 24
    )


def test_window_refuses_data_that_starts_after_start(monkeypatch):
    """请求起点早于可用数据时必须报错，不能静默把起点后移。"""
    _window_probe(monkeypatch, START + timedelta(hours=5))

    with pytest.raises(ValueError, match="move start into"):
        load_bars_window(
            [BTC],
            Interval.HOUR,
            start=START,
            end=START + timedelta(hours=10),
            warmup_bars=0,
        )


# ---------- 重采样 ----------


def _hourly(start: datetime, n: int) -> pl.DataFrame:
    """n 根连续 1h bar，价格随根数递增便于断言聚合。"""
    return pl.DataFrame(
        {
            "datetime": [start + timedelta(hours=i) for i in range(n)],
            "instrument_id": [BTC] * n,
            "open": [100.0 + i for i in range(n)],
            "high": [100.5 + i for i in range(n)],
            "low": [99.5 + i for i in range(n)],
            "close": [100.1 + i for i in range(n)],
            "volume": [1.0] * n,
        }
    )


def test_resample_weights_vwap_by_volume_and_keeps_missing_null():
    """vwap 按成交量加权；来源没有 vwap 时合成后仍为空，不能变成 0 喂给因子。"""
    df = _hourly(START, 2).with_columns(
        vwap=pl.Series([100.0, 103.0]), volume=pl.Series([1.0, 2.0])
    )
    missing = df.with_columns(vwap=pl.lit(None, pl.Float64))

    assert resample(df, Interval.HOUR, Interval.DAILY)["vwap"].to_list() == [102.0]
    assert resample(missing, Interval.HOUR, Interval.DAILY)["vwap"].to_list() == [None]


def test_resample_keeps_buckets_with_gaps():
    """源数据的洞只让桶变成近似值，不能让 bar 消失：桶内缺一根、末桶缺最后一根都一样。

    曾经要求桶内根数齐全（1h 缺一小时就丢一整天，稀疏月份日线全空）；后来又把
    "末桶最后一根缺失"当成"尚未闭合"丢掉。收没收盘是时间属性，这里不判断。
    """
    df = _hourly(START, 48).filter(
        ~pl.col("datetime").is_in(
            [START + timedelta(hours=10), START + timedelta(hours=47)]
        )
    )
    out = resample(df, Interval.HOUR, Interval.DAILY).sort("datetime")

    assert out["datetime"].to_list() == [START, START + timedelta(days=1)]
    assert out["volume"].to_list() == [23.0, 23.0]  # 只累计实际存在的根数
    assert out["close"].to_list() == [123.1, 146.1]  # 第二天最后一根是 22:00（i=46）


def test_resample_anchors_to_utc_boundary_not_first_bar():
    # 桶必须锚到绝对 UTC 边界（8h→0/8/16），而非数据首根的时刻。
    df = _hourly(START + timedelta(hours=3), 14)
    out = resample(df, Interval.HOUR, Interval.HOUR8).sort("datetime")

    # 03:00 起的首桶锚在 00:00；08:00 桶完整；16:00 桶只有一根，照样保留
    assert out["datetime"].to_list() == [
        START,
        START + timedelta(hours=8),
        START + timedelta(hours=16),
    ]
    bucket = out.row(1, named=True)
    assert bucket["open"] == 105.0  # 08:00 那根（i=5）
    assert bucket["close"] == 112.1  # 15:00 那根（i=12）
    assert bucket["high"] == 112.5
    assert bucket["low"] == 104.5
    assert bucket["volume"] == 8.0
    assert out.row(2, named=True)["volume"] == 1.0


# ---------- K 线之外的列：按可用时刻对齐；实盘等采集器采到决策 bar ----------

DAY = START + timedelta(days=1)


def _rows(coin: str, step: timedelta, n: int, **columns) -> pl.DataFrame:
    """n 行原始数据，每列取 f(i)，便于断言哪一行进了哪根 bar。"""
    return pl.DataFrame(
        {
            "datetime": [START + step * i for i in range(n)],
            "coin": [coin] * n,
            **{name: [float(f(i)) for i in range(n)] for name, f in columns.items()},
        }
    )


def _od(
    monkeypatch,
    data: dict[str, pl.DataFrame],
    synced: dict[str, datetime | None] | None = None,
):
    """内存里的 OD：``data`` 是各 series 的全部原始行；``synced`` 是采集器记下采到的
    时刻，默认都采到了一天的末尾。Hyperliquid 永续读的统一行情没单独给时与它同一份行。"""
    data = {
        **{u: data[p] for p, u in bars.UNIFIED.items() if p in data},
        **data,
    }
    index = {
        path: Series(
            path,
            UNIFIED
            if path.endswith("/crypto")
            else SPOT
            if path.endswith("-spot")
            else PERP,
            Interval(path.split("/")[1]),
            "month",
            tuple(c for c in frame.columns if c not in ("datetime", "coin")),
            ("2024-01",),
            {c: (START, DAY) for c in frame["coin"].unique()},
            frozenset(),
            dict.fromkeys(frame["coin"].unique(), 5),
            (synced or {}).get(path, DAY),
        )
        for path, frame in data.items()
    }

    def read_series(
        series, *, coins, start, end_exclusive, reader, columns=None, clean=None
    ):
        frame = data[series.path].filter(
            pl.col("coin").is_in(list(coins))
            & (pl.col("datetime") >= start)
            & (pl.col("datetime") < end_exclusive)
        )
        return frame if columns is None else frame.select("datetime", "coin", *columns)

    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "PublicStore", lambda: None)
    monkeypatch.setattr(store, "read_series", read_series)


@pytest.fixture
def market_data() -> dict[str, pl.DataFrame]:
    """BTC 一天的 1h K 线；资金费率在 01:00 起每个整点结算（值 = 小时数），缺 03:00
    那次；OI 每小时一格（值 = 小时数），缺 02:00 那格；UBTC 现货只有 1h K 线。永续的
    资金费与 OI 都在统一行情里。"""
    hour = timedelta(hours=1)
    return {
        "kline/1h/hyperliquid": _bars("BTC", hour, 24),
        "funding/1h/crypto": _rows("BTC", hour, 25, funding_rate=lambda i: i).filter(
            pl.col("datetime") != START + timedelta(hours=3)
        ),
        "oi/1h/crypto": _rows("BTC", hour, 24, open_interest=lambda i: i).filter(
            pl.col("datetime") != START + timedelta(hours=2)
        ),
        "kline/1h/hyperliquid-spot": _bars("UBTC", hour, 24),
    }


def _load_columns(interval: Interval, **kwargs) -> pl.DataFrame:
    return load_bars(
        [BTC, UBTC] if interval is Interval.HOUR else [BTC],
        interval,
        start=START,
        end_exclusive=DAY,
        columns=["funding_rate", "open_interest"],
        **kwargs,
    ).df


def _column(df: pl.DataFrame, name: str, *hours_minutes: tuple[int, int]) -> list:
    at = [START + timedelta(hours=h, minutes=m) for h, m in hours_minutes]
    row = df.filter((pl.col("instrument_id") == BTC) & pl.col("datetime").is_in(at))
    return row.sort("datetime")[name].to_list()


def test_columns_join_the_bar_they_are_available_at_close(monkeypatch, market_data):
    """一根 bar 只收收盘前（含收盘时刻）可用的数据：07:00 那根 1h bar 用 08:00 结算的
    费率、07:00 那格 OI（08:00 收盘）；缺的那次结算、那格 OI 就是 NaN，不沿用上一个；
    日线是当天 01:00 到次日 00:00 这 24 次结算的平均。

    归错一根就是读到未来（或者整体滞后一根），回测与实盘都不会报错。
    """
    _od(monkeypatch, market_data)
    hourly = _load_columns(Interval.HOUR)
    assert _column(hourly, "funding_rate", (0, 0), (2, 0), (7, 0)) == [1.0, None, 8.0]
    assert _column(hourly, "open_interest", (0, 0), (2, 0), (7, 0)) == [0.0, None, 7.0]
    # 现货没有资金费率与 OI
    ubtc = hourly.filter(pl.col("instrument_id") == UBTC)
    assert ubtc["funding_rate"].is_null().all()
    assert ubtc["open_interest"].is_null().all()

    daily = _load_columns(Interval.DAILY)
    settled = [h for h in range(1, 25) if h != 3]
    assert daily["funding_rate"].to_list() == [sum(settled) / len(settled)]


def test_chunked_loading_matches_one_pass(monkeypatch, market_data):
    """分块合成不改结果：块边界前那根 bar 的资金费在边界那一刻结算，那一行要从下一块
    的时段里读进来；4h 的桶也不能被块切开。"""
    _od(monkeypatch, market_data)
    whole = {i: _load_columns(i) for i in (Interval.HOUR, Interval.HOUR4)}
    noon = START + timedelta(hours=12)
    monkeypatch.setattr(
        bars, "_chunks", lambda start, end: [(start, noon), (noon, end)]
    )
    for interval, expected in whole.items():
        assert _load_columns(interval).equals(expected)


def test_live_waits_until_every_series_it_reads_is_synced(monkeypatch, market_data):
    """实盘只读 OD：要读的 series 里有一条还没采到决策 bar 收盘，这一轮就不决策。
    K 线不是每格都有行，读到的最新一根是旧的也看不出来；拿去算的话，回测日后读到的
    是采全以后的数据，两边对不上。都采到了，读出来的与回测是同一份。"""
    _od(monkeypatch, market_data)
    backtest = _load_columns(Interval.HOUR4)
    # 永续的行情都读统一行情，看的是它
    for path in ("kline/1h/crypto", "funding/1h/crypto", "oi/1h/crypto"):
        for behind in (DAY - timedelta(hours=1), None):
            _od(monkeypatch, market_data, {path: behind})
            with pytest.raises(DataNotReadyError, match=path):
                _load_columns(Interval.HOUR4, live=True)
            # 回测读历史，不看采到哪
            _load_columns(Interval.HOUR4)
    # 策略没用到的 series 落后不碍事：现货 K 线没采到，只读永续的照常
    _od(monkeypatch, market_data, {"kline/1h/hyperliquid-spot": None})
    assert _load_columns(Interval.HOUR4, live=True).equals(backtest)


def test_poller_checks_the_kline_source_each_instrument_will_read(picked, monkeypatch):
    """轮询端开沙箱前只看 index：标的要读的那条 K 线采到了才算到了。4h 读 1h 的来源、
    1d 读 1d 的；池子看永续、不被现货拖住。行在别处的看行所在的那条：永续读统一行情，
    Hyperliquid 那条采到了、统一行情还没合成不算到了；xyz 读美股日线，同理。"""
    index = store.load_index(None)

    def synced(path: str) -> dict[str, Series]:
        """只有 ``path`` 这一条采到了 END。"""
        return {
            p: dataclasses.replace(s, synced_until=END if p == path else None)
            for p, s in index.items()
        }

    assert not klines_synced(synced("kline/1h/hyperliquid"), [BTC], Interval.HOUR, END)
    hourly = synced("kline/1h/crypto")
    assert klines_synced(hourly, [BTC], Interval.HOUR4, END)
    assert klines_synced(hourly, ["top20pct"], Interval.HOUR, END)
    assert not klines_synced(hourly, [BTC], Interval.HOUR4, END + timedelta(hours=4))
    assert not klines_synced(hourly, [BTC], Interval.DAILY, END)
    assert not klines_synced(hourly, [BTC, UBTC], Interval.HOUR, END)
    assert not klines_synced(hourly, [TSLA], Interval.DAILY, END)
    xyz = synced("kline/1d/xyz")
    assert not klines_synced(xyz, [TSLA], Interval.DAILY, END)
    stocks = synced("kline/1d/us")
    assert klines_synced(stocks, [TSLA], Interval.DAILY, END)
    assert klines_synced(stocks, ["xyz"], Interval.DAILY, END)
    daily = synced("kline/1d/crypto")
    assert klines_synced(daily, ["top20pct", "top50pct"], Interval.DAILY, END)


def test_next_poll_uses_the_new_listing_for_the_same_series_path():
    """同一路径更新挂牌表后，不能拿上一轮的标的映射开沙箱。"""
    path = "kline/1h/hyperliquid-spot"
    spot = _series(path, Interval.HOUR, SPOT, "UBTC")
    index = {path: dataclasses.replace(spot, synced_until=END)}
    assert klines_synced(index, [UBTC], Interval.HOUR, END)

    index[path] = dataclasses.replace(index[path], coins={"UETH": (START, END)})
    assert klines_synced(index, ["UETH-USDC-SPOT"], Interval.HOUR, END)
    with pytest.raises(ValueError, match="no series covers"):
        klines_synced(index, [UBTC], Interval.HOUR, END)


@pytest.mark.parametrize(
    ("venue", "quote", "pepe"),
    [("hyperliquid", "USDC", "kPEPE"), ("binance", "USDT", "1000PEPE")],
)
def test_exchange_perps_read_the_unified_series_in_their_own_units(
    monkeypatch, venue, quote, pepe
):
    """交易所永续的 K 线行读统一行情（Binance 优先，历史比哪一家都长），持仓量、多空比与
    现货读统一行情里同一个币的。统一行情按 1 枚币记：Hyperliquid 的 kPEPE、Binance 的
    1000PEPE 都是 1000 枚 PEPE，价格（含现货价）要乘回 1000、数量（含持仓量、现货成交量）
    除以 1000，不然下单数量差一千倍、永续对现货的价差差一千倍；比值不变。
    这家已下架而别家还在交易的币，之后的行不能读进来，不然回测不会在下架时平仓。"""
    pepe_id, ftt_id = f"{pepe}-{quote}-PERP", f"FTT-{quote}-PERP"
    hour = timedelta(hours=1)
    gone = START + 5 * hour
    unified = pl.concat(
        _rows(
            coin,
            hour,
            10,
            **{c: lambda i: 0.001 + i for c in ("open", "high", "low", "close")},
            volume=lambda i: 5000.0,
            vwap=lambda i: 0.002,
            taker_buy_volume=lambda i: 2000.0,
        )
        for coin in ("PEPE", "FTT")
    )
    positioning = pl.concat(
        _rows(
            coin, hour, 10, open_interest=lambda i: 5000.0, account_ratio=lambda i: 1.5
        )
        for coin in ("PEPE", "FTT")
    )
    spot = pl.concat(
        _rows(
            coin,
            hour,
            10,
            spot_close=lambda i: 0.003,
            spot_volume=lambda i: 7000.0,
            spot_taker_buy_volume=lambda i: 3000.0,
        )
        for coin in ("PEPE", "FTT")
    )
    data = {
        "kline/1h/crypto": unified,
        "oi/1h/crypto": positioning,
        "spot/1h/crypto": spot,
    }
    index = {
        f"kline/1h/{venue}": Series(
            f"kline/1h/{venue}",
            MarketSpec(InstrumentKind.PERP, quote),
            Interval.HOUR,
            "month",
            coins={pepe: (START, DAY), "FTT": (START, gone)},
            delisted=frozenset({"FTT"}),
            leverage={pepe: 5, "FTT": 3},
        ),
        "kline/1h/crypto": Series(
            "kline/1h/crypto",
            UNIFIED,
            Interval.HOUR,
            "month",
            tuple(c for c in unified.columns if c not in ("datetime", "coin")),
            ("2024-01",),
            {"PEPE": (START, DAY), "FTT": (START, DAY)},
        ),
        "oi/1h/crypto": Series(
            "oi/1h/crypto",
            UNIFIED,
            Interval.HOUR,
            "month",
            ("open_interest", "account_ratio"),
            ("2024-01",),
            {"PEPE": (START, DAY), "FTT": (START, DAY)},
        ),
        "spot/1h/crypto": Series(
            "spot/1h/crypto",
            UNIFIED,
            Interval.HOUR,
            "month",
            ("spot_close", "spot_volume", "spot_taker_buy_volume"),
            ("2024-01",),
            {"PEPE": (START, DAY), "FTT": (START, DAY)},
        ),
    }

    def read_series(
        series, *, coins, start, end_exclusive, reader, columns=None, clean=None
    ):
        return data[series.path].filter(
            pl.col("coin").is_in(list(coins))
            & (pl.col("datetime") >= start)
            & (pl.col("datetime") < end_exclusive)
        )

    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "PublicStore", lambda: None)
    monkeypatch.setattr(store, "read_series", read_series)
    loaded = load_bars(
        [pepe_id, ftt_id],
        Interval.HOUR,
        start=START,
        end_exclusive=START + 10 * hour,
        columns=[
            "vwap",
            "taker_buy_volume",
            "open_interest",
            "account_ratio",
            "spot_close",
            "spot_volume",
            "spot_taker_buy_volume",
        ],
    )
    first = loaded.df.filter(pl.col("instrument_id") == pepe_id)
    assert first.row(0, named=True) | {"datetime": None} == {
        "datetime": None,
        "instrument_id": pepe_id,
        **{c: pytest.approx(1.0) for c in ("open", "high", "low", "close")},
        "volume": pytest.approx(5.0),
        "vwap": pytest.approx(2.0),
        "taker_buy_volume": pytest.approx(2.0),
        "open_interest": pytest.approx(5.0),
        "account_ratio": pytest.approx(1.5),
        "spot_close": pytest.approx(3.0),
        "spot_volume": pytest.approx(7.0),
        "spot_taker_buy_volume": pytest.approx(3.0),
    }
    ftt = loaded.df.filter(pl.col("instrument_id") == ftt_id)
    assert ftt["datetime"].max() == gone
    assert loaded.delisted_at == {ftt_id: gone}
    assert loaded.leverage == {pepe_id: 5, ftt_id: 3}


def test_flow_column_missing_at_the_source_stays_missing_when_resampled() -> None:
    """Hyperliquid 补位的时段没有主动买入量：合成 4h 后也要是空，不能变成 0，不然
    「主动买入占比」读成 0。有值的照常相加。"""
    hour = timedelta(hours=1)
    rows = pl.DataFrame(
        {
            "datetime": [START + hour * i for i in range(8)],
            "instrument_id": [BTC] * 8,
            "volume": [1.0] * 8,
            "taker_buy_volume": [None] * 4 + [0.5] * 4,
        },
        schema_overrides={"taker_buy_volume": pl.Float64},
    )
    four = resample(rows, Interval.HOUR, Interval.HOUR4)
    assert four["volume"].to_list() == [4.0, 4.0]
    assert four["taker_buy_volume"].to_list() == [None, 2.0]


def test_delisted_perp_keeps_the_settlement_at_its_last_bar_close(monkeypatch):
    """资金费的时间戳是结算时刻：末根 bar 收盘那次结算属于末根，按 K 线的末根开盘截断
    会把它丢掉，最后一根还持有的仓位少付资金费。之后 Binance 的结算不要。"""
    hour = timedelta(hours=1)
    gone = START + 2 * hour
    kline = _bars("FTT", hour, 6)
    funding = _rows(
        "FTT", hour, 6, funding_rate=lambda i: i, binance_funding_rate=lambda i: i
    )
    data = {"kline/1h/crypto": kline, "funding/1h/crypto": funding}

    def series(path, market, coins, columns=()):
        return Series(
            path,
            market,
            Interval.HOUR,
            "month",
            columns,
            ("2024-01",),
            dict.fromkeys(coins, (START, gone)),
            frozenset(c for c in coins if market is PERP),
            dict.fromkeys(coins, 3),
        )

    index = {
        s.path: s
        for s in (
            series("kline/1h/hyperliquid", PERP, ["FTT"]),
            series("kline/1h/crypto", UNIFIED, ["FTT"], tuple(kline.columns[2:])),
            series("funding/1h/crypto", UNIFIED, ["FTT"], tuple(funding.columns[2:])),
        )
    }

    def read_series(
        series, *, coins, start, end_exclusive, reader, columns=None, clean=None
    ):
        return data[series.path].filter(
            pl.col("coin").is_in(list(coins))
            & (pl.col("datetime") >= start)
            & (pl.col("datetime") < end_exclusive)
        )

    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "PublicStore", lambda: None)
    monkeypatch.setattr(store, "read_series", read_series)
    loaded = load_bars(
        ["FTT-USDC-PERP"],
        Interval.HOUR,
        start=START,
        end_exclusive=START + 6 * hour,
        columns=["funding_rate", "binance_funding_rate"],
    ).df
    assert loaded["datetime"].to_list() == [START + i * hour for i in range(3)]
    # 每根 bar 收的是它收盘那次结算：末根 02:00 收 03:00 的
    assert loaded["funding_rate"].to_list() == [1.0, 2.0, 3.0]
    assert loaded["binance_funding_rate"].to_list() == [1.0, 2.0, 3.0]


def test_composite_perp_reads_the_unified_rows_with_its_own_funding(monkeypatch):
    """综合标的（``-USD-PERP``）就是统一行情：K 线和资金费读它自己的行；杠杆用统一行情
    记的平台上限。"""
    hour = timedelta(hours=1)
    data = {
        "kline/1h/crypto": _bars("PEPE", hour, 4),
        "funding/1h/crypto": _rows("PEPE", hour, 5, binance_funding_rate=lambda i: i),
    }
    index = {
        path: Series(
            path,
            UNIFIED,
            Interval.HOUR,
            "month",
            tuple(c for c in frame.columns if c not in ("datetime", "coin")),
            ("2024-01",),
            {"PEPE": (START, START + 4 * hour)},
            frozenset(),
            {"PEPE": 5} if "kline" in path else {},
        )
        for path, frame in data.items()
    }

    def read_series(
        series, *, coins, start, end_exclusive, reader, columns=None, clean=None
    ):
        return data[series.path].filter(
            pl.col("coin").is_in(list(coins))
            & (pl.col("datetime") >= start)
            & (pl.col("datetime") < end_exclusive)
        )

    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "PublicStore", lambda: None)
    monkeypatch.setattr(store, "read_series", read_series)
    loaded = load_bars(
        ["PEPE-USD-PERP"],
        Interval.HOUR,
        start=START,
        end_exclusive=START + 4 * hour,
        columns=["binance_funding_rate"],
    )
    assert loaded.df["binance_funding_rate"].to_list() == [1.0, 2.0, 3.0, 4.0]
    assert loaded.leverage == {"PEPE-USD-PERP": 5}


def test_binance_funding_sums_within_the_bar_however_many_rows_it_has() -> None:
    """Binance 的资金费从首次结算才有行：首根 4h bar 只有那一行时，取均值再乘 4 小时
    会把这笔结算放大 4 倍。按 bar 求和，有几行都是这根 bar 里的结算合计。"""
    rows = pl.DataFrame(
        {
            "datetime": [START + timedelta(hours=h) for h in (4, 5, 6, 7, 8)],
            "instrument_id": [BTC] * 5,
            "binance_funding_rate": [8e-4, 0.0, 0.0, 0.0, 1e-4],
        }
    )
    four = resample(rows, Interval.HOUR, Interval.HOUR4, point=True)
    # 04:00 那笔落在 [00:00, 04:00) 收盘，它是这根 bar 里唯一的一行
    assert four["binance_funding_rate"].to_list() == [8e-4, 1e-4]


def test_live_runs_trade_the_exchange_counterparts_of_composite_data() -> None:
    """综合行情的池换成这家交易所同一档的池，综合标的换成这家同一个币的永续（Hyperliquid 的
    kPEPE、Binance 的 1000PEPE 都是 1000 枚 PEPE）；这家已下架或从没上过的没有可交易的，
    开实盘时就要拒绝。"""
    hyperliquid = Series(
        "kline/1d/hyperliquid",
        PERP,
        Interval.DAILY,
        "year",
        coins={c: (START, END) for c in ("BTC", "kPEPE", "FTT", "HYPE")},
        delisted=frozenset({"FTT"}),
    )
    binance = Series(
        "kline/1d/binance",
        MarketSpec(InstrumentKind.PERP, "USDT"),
        Interval.DAILY,
        "year",
        coins={c: (START, END) for c in ("BTC", "1000PEPE", "FTT", "LUNA")},
        delisted=frozenset({"LUNA"}),
    )
    index = {hyperliquid.path: hyperliquid, binance.path: binance}
    assert bars.to_exchange(
        ["PEPE-USD-PERP", "BTC-USD-PERP", "ETH-USDC-PERP"], "hyperliquid", index
    ) == ["kPEPE-USDC-PERP", "BTC-USDC-PERP", "ETH-USDC-PERP"]
    assert bars.to_exchange(["all_top20pct"], "hyperliquid", index) == ["top20pct"]
    assert bars.to_exchange(["xyz"], "hyperliquid", index) == ["xyz"]
    # 美股的池实盘时都交易 xyz 上的美股永续，合在一起用也只是一个池
    assert bars.to_exchange(["sp500", "us_top1000"], "hyperliquid", index) == ["xyz"]
    # A 股的池没有能交易的永续；旧回测里还有已经删掉的池（us_top500），放行的话开了实盘
    # 每一轮都报错
    for gone in ("FTT-USD-PERP", "CVX-USD-PERP", "csi300", "us_top500"):
        with pytest.raises(LookupError, match=gone):
            bars.to_exchange([gone], "hyperliquid", index)
    # 同一个币的综合标的和永续是同一个合约，放行的话其中一条腿会悄悄丢掉
    with pytest.raises(ValueError, match="BTC-USD-PERP, BTC-USDC-PERP trade the same"):
        bars.to_exchange(
            ["BTC-USD-PERP", "ETH-USDC-PERP", "BTC-USDC-PERP"], "hyperliquid", index
        )

    assert bars.to_exchange(["all_top20pct"], "binance", index) == ["binance_top20pct"]
    assert bars.to_exchange(["binance_top20pct"], "binance", index) == [
        "binance_top20pct"
    ]
    # 在 Hyperliquid 的永续上回测的固定标的，按币换成 Binance 的合约；反过来也一样
    assert bars.to_exchange(
        ["PEPE-USD-PERP", "BTC-USDC-PERP", "FTT-USDC-PERP"], "binance", index
    ) == ["1000PEPE-USDT-PERP", "BTC-USDT-PERP", "FTT-USDT-PERP"]
    assert bars.to_exchange(["1000PEPE-USDT-PERP"], "hyperliquid", index) == [
        "kPEPE-USDC-PERP"
    ]
    # Binance 没上的、已下架的，美股，按另一家交易所排名的池，和 Hyperliquid 的现货：
    # 现货放行的话，开了实盘每一轮都因为挂牌表里没有它报错
    for gone in (
        "HYPE-USDC-PERP",
        "LUNA-USD-PERP",
        "sp500",
        "xyz",
        "top20pct",
        "HYPE-USDC-SPOT",
    ):
        with pytest.raises(LookupError, match=gone):
            bars.to_exchange([gone], "binance", index)
    assert bars.to_exchange(["HYPE-USDC-SPOT"], "hyperliquid", index) == [
        "HYPE-USDC-SPOT"
    ]
    with pytest.raises(LookupError, match="binance_top20pct"):
        bars.to_exchange(["binance_top20pct"], "hyperliquid", index)


def test_live_runs_trade_the_xyz_perp_of_a_us_stock() -> None:
    """美股实盘时换成 xyz 上以它为标的的永续（SPY 换成标普 500 指数的）：xyz 的挂牌表里
    没有的、A 股不能实盘。"""
    xyz = Series(
        "kline/1d/xyz",
        PERP,
        Interval.DAILY,
        "year",
        leverage={"xyz:AAPL": 10, "xyz:SP500": 50},
    )
    stocks = Series(
        "kline/1d/us",
        US_STOCK,
        Interval.DAILY,
        "year",
        coins=dict.fromkeys(("AAPL", "MSFT", "SPY"), (START, END)),
    )
    index = bars.load_index({xyz.path: xyz, stocks.path: stocks})
    # 回测里美股不受挂牌约束，xyz 按挂牌的来
    assert index[stocks.path].leverage == dict.fromkeys(stocks.coins, 5)
    assert index[xyz.path].leverage == xyz.leverage
    assert bars.to_exchange(
        ["AAPL-USD-STOCK", "SPY-USD-STOCK"], "hyperliquid", index
    ) == ["xyz:AAPL-USDC-PERP", "xyz:SP500-USDC-PERP"]
    with pytest.raises(LookupError, match="MSFT-USD-STOCK"):
        bars.to_exchange(["MSFT-USD-STOCK"], "hyperliquid", index)
    with pytest.raises(LookupError, match="600519"):
        bars.to_exchange(["600519.SH-CNY-STOCK"], "hyperliquid", index)


def _parquet(df: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.write_parquet(buffer)
    return buffer.getvalue()


def test_stock_bars_are_split_adjusted_and_skip_non_trading_days(monkeypatch):
    """股票日线存未复权价：读出来按之后各次拆股换算（除权日当天那根已是拆股后的价，
    不能再除一次），成交量反向。休市日只有零星代码有行，那天整天不要。不同市场的日历
    不同，不能混。"""
    days = [datetime(2024, 1, d) for d in (2, 3, 4, 5, 8)]
    holiday = days[2]
    # AAA 在 01-05 一拆二、01-08 一拆三；01-04 休市，只有它有一行
    raw = pl.DataFrame(
        [
            (day, coin, price, price, price, price, 10.0)
            for coin, prices in {
                "AAA": (120.0, 120.0, 120.0, 60.0, 20.0),
                "BBB": (50.0, 51.0, None, 52.0, 53.0),
                "CCC": (7.0, 7.0, None, 7.0, 7.0),
            }.items()
            for day, price in zip(days, prices, strict=True)
            if price is not None
        ],
        schema=["datetime", "coin", "open", "high", "low", "close", "volume"],
        orient="row",
    )
    splits = pl.DataFrame(
        {
            "date": [days[3].date(), days[4].date()],
            "symbol": ["AAA", "AAA"],
            "numerator": [2.0, 3.0],
            "denominator": [1.0, 1.0],
        }
    )
    objects = {
        "kline/1d/us/2024.parquet": _parquet(raw),
        "splits/us.parquet": _parquet(splits),
    }
    span = (days[0], days[-1])
    index = {
        f"kline/1d/{name}": Series(
            f"kline/1d/{name}",
            MarketSpec(InstrumentKind.STOCK, quote),
            Interval.DAILY,
            "year",
            ("open", "high", "low", "close", "volume"),
            ("2024",),
            dict.fromkeys(coins, span),
            frozenset(),
            dict.fromkeys(coins, 1),
        )
        for name, quote, coins in (
            ("us", "USD", ("AAA", "BBB", "CCC")),
            ("cn", "CNY", ("600519.SH",)),
        )
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    loaded = load_bars(
        ["AAA-USD-STOCK", "BBB-USD-STOCK"],
        Interval.DAILY,
        start=days[0],
        end_exclusive=days[-1] + timedelta(days=1),
    ).df
    aaa = loaded.filter(pl.col("instrument_id") == "AAA-USD-STOCK")
    assert aaa["datetime"].to_list() == [d for d in days if d != holiday]
    assert aaa["close"].to_list() == [20.0, 20.0, 20.0, 20.0]
    assert aaa["volume"].to_list() == [60.0, 60.0, 30.0, 10.0]
    bbb = loaded.filter(pl.col("instrument_id") == "BBB-USD-STOCK")
    assert bbb["close"].to_list() == [50.0, 51.0, 52.0, 53.0]

    with pytest.raises(ValueError, match="different calendars"):
        load_bars(
            ["AAA-USD-STOCK", "600519.SH-CNY-STOCK"],
            Interval.DAILY,
            start=days[0],
            end_exclusive=days[-1],
        )


def _us_hourly(rows: list[tuple[datetime, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(at, coin, p, p, p, p, 10.0) for at, coin, p in rows],
        schema=["datetime", "coin", "open", "high", "low", "close", "volume"],
        orient="row",
    )


def _stock_series(path: str, interval: Interval, coins: dict) -> Series:
    return Series(
        path,
        US_STOCK,
        interval,
        "year" if interval is Interval.DAILY else "month",
        ("open", "high", "low", "close", "volume"),
        ("2024",) if interval is Interval.DAILY else ("2024-01",),
        coins,
        frozenset(),
        dict.fromkeys(coins, 1),
    )


def test_us_hourly_bars_split_by_trading_day_and_keep_thin_hours(monkeypatch):
    """美股小时线标的是 UTC 时刻：AAA 01-05 一拆二，冬令时 01-04 美东 19 点盘后那根标在
    01-05 的 UTC 零点，还是拆前的价，要换算；01-05 美东 4 点盘前那根已是拆后的价。只有
    AAA 成交的盘前、盘后钟点不是休市，不能按「代码数不到常态一半」去掉。"""
    jan4, jan5 = datetime(2024, 1, 4), datetime(2024, 1, 5)
    regular = [jan4 + timedelta(hours=15), jan4 + timedelta(hours=16)]
    after, pre = jan5, jan5 + timedelta(hours=9)
    raw = _us_hourly(
        [
            (at, c, p)
            for at in regular
            for c, p in (("AAA", 120.0), ("BBB", 50.0), ("CCC", 7.0))
        ]
        + [(after, "AAA", 120.0), (pre, "AAA", 60.0)]
        + [
            (jan5 + timedelta(hours=15), c, p)
            for c, p in (("AAA", 60.0), ("BBB", 50.0), ("CCC", 7.0))
        ]
    )
    objects = {
        "kline/1h/us/2024-01.parquet": _parquet(raw),
        "splits/us.parquet": _parquet(
            pl.DataFrame(
                {
                    "date": [jan5.date()],
                    "symbol": ["AAA"],
                    "numerator": [2.0],
                    "denominator": [1.0],
                }
            )
        ),
        "dividends/us.parquet": _parquet(
            pl.DataFrame({"date": [jan5.date()], "symbol": ["AAA"], "dividend": [1.0]})
        ),
    }
    span = (regular[0], jan5 + timedelta(hours=15))
    index = {
        "kline/1h/us": _stock_series(
            "kline/1h/us", Interval.HOUR, dict.fromkeys(("AAA", "BBB", "CCC"), span)
        )
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    def load(start: datetime) -> pl.DataFrame:
        return load_bars(
            ["AAA-USD-STOCK"],
            Interval.HOUR,
            start=start,
            end_exclusive=jan5 + timedelta(days=1),
            columns=["cash_dividend"],
        ).df

    aaa = load(jan4)
    assert aaa["datetime"].to_list() == [
        *regular,
        after,
        pre,
        jan5 + timedelta(hours=15),
    ]
    assert aaa["close"].to_list() == [60.0] * 5
    assert aaa["volume"].to_list() == [20.0, 20.0, 20.0, 10.0, 10.0]
    # 01-05 除息：盘后那根还是 01-04 的，记在盘前第一根上，只记一次
    assert aaa["cash_dividend"].to_list() == [0.0, 0.0, 0.0, 0.5, 0.0]
    # 窗口从哪开始都一样：01-05 的 UTC 零点在它开盘前，盘中开始的不再记一次
    assert load(jan5)["cash_dividend"].to_list() == [0.0, 0.5, 0.0]
    assert load(jan5 + timedelta(hours=15))["cash_dividend"].to_list() == [0.0]


def test_dividends_reach_the_stock_but_not_its_perp(monkeypatch):
    """分红按除息前的股数派：之后（含当天）拆过股的要除以比例，同一天的常规、特别分红合计，
    除息日停牌的复牌那天收到，窗口之前和还没除息的不算。``xyz:AAA`` 读的是同一份美股行情，
    但永续的持有人分不到红。"""
    days = [datetime(2024, 1, d) for d in (2, 3, 4, 5)]
    prices = {
        # 01-04 停牌、01-05 一拆二
        "AAA": (120.0, 120.0, None, 60.0),
        **{c: (50.0,) * 4 for c in ("BBB", "CCC")},
    }
    raw = _us_hourly(
        [
            (day, coin, price)
            for coin, row in prices.items()
            for day, price in zip(days, row, strict=True)
            if price is not None
        ]
    )
    dividends = [
        (datetime(2023, 12, 1), "AAA", 9.0),
        (days[1], "AAA", 1.0),
        (days[1], "AAA", 0.5),
        (days[2], "AAA", 2.0),
        (days[3], "AAA", 4.0),
        (days[2], "BBB", 0.3),
        (datetime(2024, 1, 30), "BBB", 9.0),
    ]
    objects = {
        "kline/1d/us/2024.parquet": _parquet(raw),
        "splits/us.parquet": _parquet(
            pl.DataFrame(
                {
                    "date": [days[3].date()],
                    "symbol": ["AAA"],
                    "numerator": [2.0],
                    "denominator": [1.0],
                }
            )
        ),
        "dividends/us.parquet": _parquet(
            pl.DataFrame(
                dividends, schema=["date", "symbol", "dividend"], orient="row"
            ).cast({"date": pl.Date})
        ),
    }
    coins = dict.fromkeys(prices, (days[0], days[-1]))
    index = {
        "kline/1d/us": _stock_series("kline/1d/us", Interval.DAILY, coins),
        "kline/1d/xyz": Series(
            "kline/1d/xyz", PERP, Interval.DAILY, "year", leverage={"xyz:AAA": 10}
        ),
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    def paid_from(start: datetime) -> dict[str, list[float | None]]:
        loaded = load_bars(
            ["AAA-USD-STOCK", "BBB-USD-STOCK", "xyz:AAA-USDC-PERP"],
            Interval.DAILY,
            start=start,
            end_exclusive=days[-1] + timedelta(days=1),
            columns=["cash_dividend"],
        ).df
        return dict(loaded.group_by("instrument_id").agg("cash_dividend").iter_rows())

    paid = paid_from(days[0])
    assert paid["AAA-USD-STOCK"] == pytest.approx([0, 0.75, 3.0])
    assert paid["BBB-USD-STOCK"] == pytest.approx([0, 0, 0.3, 0])
    assert paid["xyz:AAA-USDC-PERP"] == [None] * 3
    # 窗口正好从除息日开始，首根照样有那天的
    assert paid_from(days[1])["AAA-USD-STOCK"] == pytest.approx([0.75, 3.0])


def test_xyz_perps_read_the_us_stock_bars_of_their_interval(monkeypatch):
    """xyz 永续的 1 小时 bar 读美股小时线（index 里 xyz 只有日线的挂牌表），换成合约单位：
    ``xyz:SP500`` 是 10 份 SPY。实盘按它是否采到决策 bar 判断能不能开沙箱。"""
    hours = [datetime(2024, 1, 3, 15), datetime(2024, 1, 3, 16)]
    objects = {
        "kline/1h/us/2024-01.parquet": _parquet(
            _us_hourly(
                [(at, "SPY", p) for at, p in zip(hours, (470.0, 471.0), strict=True)]
            )
        ),
        "splits/us.parquet": _parquet(
            pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "symbol": pl.String,
                    "numerator": pl.Float64,
                    "denominator": pl.Float64,
                }
            )
        ),
    }
    day = datetime(2024, 1, 3)
    hourly = dataclasses.replace(
        _stock_series("kline/1h/us", Interval.HOUR, {"SPY": (hours[0], hours[1])}),
        synced_until=hours[1] + timedelta(hours=1),
    )
    index = {
        s.path: s
        for s in (
            _stock_series("kline/1d/us", Interval.DAILY, {"SPY": (day, day)}),
            hourly,
            Series(
                "kline/1d/xyz", PERP, Interval.DAILY, "year", leverage={"xyz:SP500": 50}
            ),
        )
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )
    sp500 = "xyz:SP500-USDC-PERP"

    loaded = load_bars(
        [sp500], Interval.HOUR, start=day, end_exclusive=day + timedelta(days=1)
    )

    assert loaded.df["close"].to_list() == [4700.0, 4710.0]
    assert loaded.leverage == {sp500: 50}
    full = bars.load_index(index)
    assert klines_synced(full, [sp500], Interval.HOUR, hours[1] + timedelta(hours=1))
    assert not klines_synced(
        full, [sp500], Interval.HOUR, hours[1] + timedelta(hours=2)
    )


def test_xyz_perps_of_us_stocks_read_the_us_stock_bars(monkeypatch):
    """xyz 永续没有自己的行，index 里只有挂牌表：读美股日线里同名代码的，从那只股票
    有日线起，按拆股换算，杠杆是 xyz 的。指数永续读 ETF，换成它的合约单位：实盘按这个
    价格算下单数量，``xyz:SP500`` 标价是 SPY 的十倍，不换的话仓位大十倍。"""
    days = [datetime(2024, 1, d) for d in (2, 3, 4)]

    def rows(prices: dict[str, tuple[float, ...]]) -> bytes:
        return _parquet(
            pl.DataFrame(
                [
                    (day, coin, price, price, price, price, 10.0)
                    for coin, series in prices.items()
                    for day, price in zip(days, series, strict=True)
                ],
                schema=["datetime", "coin", "open", "high", "low", "close", "volume"],
                orient="row",
            )
        )

    objects = {
        # AAA 在 01-04 一拆二
        "kline/1d/us/2024.parquet": rows(
            {"AAA": (120.0, 120.0, 60.0), "SPY": (470.0, 472.0, 468.0)}
        ),
        "splits/us.parquet": _parquet(
            pl.DataFrame(
                {
                    "date": [days[2].date()],
                    "symbol": ["AAA"],
                    "numerator": [2.0],
                    "denominator": [1.0],
                }
            )
        ),
    }
    index = {
        s.path: s
        for s in (
            Series(
                "kline/1d/us",
                US_STOCK,
                Interval.DAILY,
                "year",
                ("open", "high", "low", "close", "volume"),
                ("2024",),
                dict.fromkeys(("AAA", "SPY"), (days[0], days[-1])),
                frozenset(),
                {"AAA": 1, "SPY": 1},
            ),
            Series(
                "kline/1d/xyz",
                PERP,
                Interval.DAILY,
                "year",
                leverage={"xyz:AAA": 10, "xyz:SP500": 50},
            ),
        )
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    loaded = load_bars(
        ["xyz:AAA-USDC-PERP", "xyz:SP500-USDC-PERP"],
        Interval.DAILY,
        start=days[0],
        end_exclusive=days[-1] + timedelta(days=1),
    )
    df = loaded.df.sort("instrument_id", "datetime")
    assert df["close"].to_list() == [60.0, 60.0, 60.0, 4700.0, 4720.0, 4680.0]
    assert df["volume"].to_list() == [20.0, 20.0, 10.0, 1.0, 1.0, 1.0]
    assert loaded.leverage == {"xyz:AAA-USDC-PERP": 10, "xyz:SP500-USDC-PERP": 50}


TABLE_DAYS = [datetime(2025, 1, d) for d in (6, 7, 8)]


@pytest.fixture
def metrics_table(monkeypatch) -> None:
    """美股 AAA 三个交易日的日线，xyz 上挂着 ``xyz:AAA``；美股的扩展因子表
    ``metrics``：AAA 的 pe 在 2023 年记过 10，01-06 盘后 21:05 改成 20，01-07 收盘前 20:55
    改成 30，01-08 收盘那一刻 21:00 改成 40。表从没记过采到哪。"""

    def metrics(rows: list[tuple[datetime, str, float]]) -> bytes:
        return _parquet(
            pl.DataFrame(rows, schema=["datetime", "coin", "pe"], orient="row")
        )

    objects = {
        "kline/1d/us/2025.parquet": _parquet(
            pl.DataFrame(
                [(d, "AAA", 1.0, 1.0, 1.0, 1.0, 1.0) for d in TABLE_DAYS],
                schema=["datetime", "coin", "open", "high", "low", "close", "volume"],
                orient="row",
            )
        ),
        "splits/us.parquet": _parquet(
            pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "symbol": pl.String,
                    "numerator": pl.Float64,
                    "denominator": pl.Float64,
                }
            )
        ),
        "metrics/1d/us/2023.parquet": metrics([(datetime(2023, 3, 1), "AAA", 10.0)]),
        "metrics/1d/us/2025.parquet": metrics(
            [
                (datetime(2025, 1, 6, 21, 5), "AAA", 20.0),
                (datetime(2025, 1, 7, 20, 55), "AAA", 30.0),
                (datetime(2025, 1, 8, 21), "AAA", 40.0),
            ]
        ),
    }
    synced = TABLE_DAYS[-1] + timedelta(days=1)
    index = {
        s.path: s
        for s in (
            Series(
                "kline/1d/us",
                US_STOCK,
                Interval.DAILY,
                "year",
                ("open", "high", "low", "close", "volume"),
                ("2025",),
                {"AAA": (TABLE_DAYS[0], TABLE_DAYS[-1])},
                frozenset(),
                {"AAA": 1},
                synced,
            ),
            Series(
                "kline/1d/xyz", PERP, Interval.DAILY, "year", leverage={"xyz:AAA": 10}
            ),
            Series(
                "metrics/1d/us",
                US_STOCK,
                Interval.DAILY,
                "year",
                ("pe",),
                ("2023", "2025"),
            ),
        )
    }
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )


def _pe(instruments: list[str], **kwargs) -> dict[str, list[float | None]]:
    df = load_bars(
        instruments,
        Interval.DAILY,
        start=TABLE_DAYS[0],
        end_exclusive=TABLE_DAYS[-1] + timedelta(days=1),
        columns=["metrics.pe"],
        **kwargs,
    ).df
    return {
        iid: frame.sort("datetime")["metrics.pe"].to_list()
        for (iid,), frame in df.partition_by("instrument_id", as_dict=True).items()
    }


@pytest.mark.parametrize("live", [False, True])
def test_table_rows_join_bars_that_close_after_them(metrics_table, live):
    """日线 bar 标在零点、策略在当天美东 16 点（冬令时 21:00 UTC）收盘时决策：01-06 盘后 21:05
    才有的数据进 01-06 那根就是读到未来；01-07 收盘前 5 分钟有的，01-07 那根就用，等到 01-08
    白晚一天；正好在收盘那一刻有的也用，末根也一样。只存变化：2023 年记的状态在 2025 年的窗口
    里仍是当时的值；实盘不因为表没记采到哪就不决策。"""
    assert _pe(["AAA-USD-STOCK"], live=live) == {"AAA-USD-STOCK": [10.0, 30.0, 40.0]}


def test_a_bar_cut_off_by_the_window_joins_rows_up_to_the_window_end(metrics_table):
    """窗口在末根收盘前结束（只读到 01-08 12:00，那根 21:00 才收盘；4 小时线读到 10:00 也
    一样）：末根只接到窗口结束那一刻，收盘时才有的 40 不能接进来。"""
    df = load_bars(
        ["AAA-USD-STOCK"],
        Interval.DAILY,
        start=TABLE_DAYS[0],
        end_exclusive=TABLE_DAYS[-1] + timedelta(hours=12),
        columns=["metrics.pe"],
    ).df
    assert df.sort("datetime")["metrics.pe"].to_list() == [10.0, 30.0, 30.0]


@pytest.mark.parametrize(
    ("venue", "interval", "opened", "closes"),
    [
        # 美东 16 点：冬令时 21:00 UTC、夏令时 20:00 UTC
        ("us", Interval.DAILY, datetime(2025, 1, 6), datetime(2025, 1, 6, 21)),
        ("xyz", Interval.DAILY, datetime(2025, 7, 1), datetime(2025, 7, 1, 20)),
        # 北京 15 点
        ("cn", Interval.DAILY, datetime(2025, 1, 6), datetime(2025, 1, 6, 7)),
        ("crypto", Interval.DAILY, datetime(2025, 1, 6), datetime(2025, 1, 7)),
        ("us", Interval.HOUR, datetime(2025, 1, 6, 14), datetime(2025, 1, 6, 15)),
        ("crypto", Interval.HOUR4, datetime(2025, 1, 6, 4), datetime(2025, 1, 6, 8)),
    ],
)
def test_a_bar_closes_when_its_market_does(venue, interval, opened, closes):
    """扩展因子表按 bar 收盘那一刻接：股票日线的收盘记早了，盘后的数据进当天那根；记成次日
    零点，当天盘中公布的 CPI 要到第二天才用上。"""
    frame = pl.DataFrame({"datetime": [opened]})
    assert frame.select(bars._close(venue, interval)).item() == closes


def test_table_is_read_from_the_market_the_bars_come_from(metrics_table):
    """xyz 永续读美股的表。"""
    assert _pe(["xyz:AAA-USDC-PERP"]) == {"xyz:AAA-USDC-PERP": [10.0, 30.0, 40.0]}


@pytest.mark.parametrize(
    ("column", "message"),
    [
        # K 线按开盘标时间，按状态接会读到还没收盘的 bar
        ("kline.close", "not a table column"),
        ("metric.pe", "no table 'metric'"),
        ("metrics.pb", r"no columns \['pb'\]"),
    ],
)
def test_table_columns_are_checked(metrics_table, column, message):
    """拼错的表名、列名报错，不当成整列为空的因子跑下去。"""
    with pytest.raises(ValueError, match=message):
        load_bars(
            ["AAA-USD-STOCK"],
            Interval.DAILY,
            start=TABLE_DAYS[0],
            end_exclusive=TABLE_DAYS[-1] + timedelta(days=1),
            columns=[column],
        )
