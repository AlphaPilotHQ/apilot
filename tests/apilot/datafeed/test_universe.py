"""动态池：历史截止日、分层和加载窗口不能改变同一天的成分。"""

import io
from dataclasses import replace
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
from apilot.constant import InstrumentKind, Interval
from apilot.datafeed import store
from apilot.datafeed.universe import (
    UNIVERSES,
    US_STOCKS,
    Pool,
    calculate_members,
    resolve_universe,
)
from polars.testing import assert_frame_equal

START = datetime(2025, 1, 1)


def daily_rows():
    rows = []
    for day in range(65):
        for i in range(20):
            close = 100 + (i + 1) * (day % 2)
            rows.append(
                {
                    "datetime": START + timedelta(days=day),
                    "coin": f"C{i:02}",
                    "close": float(close),
                    "volume": (20 - i) * 100.0 / close,
                }
            )
    return pl.DataFrame(rows)


def test_layers_and_lag_ignore_future_and_input_order():
    daily = daily_rows()
    effective = (START + timedelta(days=60)).date()
    expected = {80: range(16), 50: range(10), 20: range(4)}
    ranked = {name: pool for name, pool in UNIVERSES.items() if pool.top in expected}
    assert len(ranked) == 6
    for name, pool in ranked.items():
        members = calculate_members(daily, name).filter(pl.col("date") == effective)
        assert set(members["coin"]) == {f"C{i:02}" for i in expected[pool.top]}
        # 生效日前一天及之后的成交额暴增不许影响当日排名。
        changed = daily.with_columns(
            pl.when(pl.col("datetime") >= START + timedelta(days=59))
            .then(pl.col("volume") * (1000 - pl.col("close")))
            .otherwise(pl.col("volume"))
            .alias("volume")
        )
        shuffled = changed.sample(fraction=1, shuffle=True, seed=3)
        assert_frame_equal(
            members.sort("coin"),
            calculate_members(shuffled, name)
            .filter(pl.col("date") == effective)
            .sort("coin"),
        )
        # 截掉未来数据也不能改变过去成分；历史起点保持不变。
        assert_frame_equal(
            members.sort("coin"),
            calculate_members(
                daily.filter(pl.col("datetime") <= START + timedelta(days=58)), name
            )
            .filter(pl.col("date") == effective)
            .sort("coin"),
        )


def test_new_listing_needs_thirty_daily_bars():
    daily = daily_rows()
    fresh = daily.filter(
        (pl.col("coin") == "C00") & (pl.col("datetime") >= START + timedelta(days=55))
    )
    daily = pl.concat([daily, fresh.with_columns(pl.lit("NEW").alias("coin"))])
    result = calculate_members(daily, "top20pct")
    assert "NEW" not in result["coin"]
    assert result["date"].min() == (START + timedelta(days=31)).date()


def _liquidity_path(ranks, start=START):
    """100 个币，让 TARGET 的 30 天成交额排名沿指定路径移动。"""
    notionals = [1100.5 - ranks[0]] * 30
    for rank in ranks:
        notionals.append(30 * (1100.5 - rank) - sum(notionals[-29:]))
    rows = []
    for day, notional in enumerate(notionals):
        dt = start + timedelta(days=day)
        rows.extend(
            {"datetime": dt, "coin": f"C{i:02}", "close": 1.0, "volume": 1099.0 - i}
            for i in range(99)
        )
        rows.append(
            {"datetime": dt, "coin": "TARGET", "close": 1.0, "volume": notional}
        )
    return pl.DataFrame(rows)


def test_entry_and_exit_use_distinct_two_point_boundaries():
    ranks = [20, 21, 22, 23, 19, 18]
    result = calculate_members(_liquidity_path(ranks), "top20pct")
    assert [
        "TARGET"
        in result.filter(pl.col("date") == (START + timedelta(days=32 + i)).date())[
            "coin"
        ]
        for i in range(len(ranks))
    ] == [True, True, True, False, False, True]


def test_count_pool_takes_n_and_buffers_ten_percent(monkeypatch):
    """前 20 只的池：首次取前 20，之后新进要排进前 18，已在池里的排到 22 以内都留着。"""
    monkeypatch.setitem(UNIVERSES, "top20", Pool(20, US_STOCKS, by_count=True))
    ranks = [20, 21, 22, 23, 19, 18]
    result = calculate_members(_liquidity_path(ranks), "top20")
    assert [
        "TARGET"
        in result.filter(pl.col("date") == (START + timedelta(days=32 + i)).date())[
            "coin"
        ]
        for i in range(len(ranks))
    ] == [True, True, True, False, False, True]


def test_us_pool_ranks_stocks_on_trading_days(monkeypatch):
    """美股的池：ETF 不进；休市的周六数据源给的零星一行不能当成一个只有一只股票的交易日
    （会把别的成分全挤出去）；周末和周一没有新算的成分，沿用上周五数据算出的；股票的
    杠杆都是 1，不能照永续的规则全剔掉。"""
    monday = datetime(2025, 1, 6)
    weekdays = [
        d for d in (monday + timedelta(days=i) for i in range(70)) if d.weekday() < 5
    ]
    coins = {"S0": 5.0, "S1": 4.0, "S2": 3.0, "SPY": 100.0}
    rows = [
        {"datetime": d, "coin": c, "close": 1.0, "volume": v}
        for d in weekdays
        for c, v in coins.items()
    ]
    saturday = weekdays[-1] - timedelta(days=6)
    assert saturday.weekday() == 5
    rows.append({"datetime": saturday, "coin": "S2", "close": 1.0, "volume": 1.0})
    daily = pl.DataFrame(rows)
    sink, profile = io.BytesIO(), io.BytesIO()
    daily.write_parquet(sink)
    pl.DataFrame(
        {"symbol": list(coins), "isEtf": [False, False, False, True]}
    ).write_parquet(profile)
    objects = {
        "kline/1d/us/2025.parquet": sink.getvalue(),
        "profile/us.parquet": profile.getvalue(),
    }
    series = store.Series(
        US_STOCKS,
        store.MarketSpec(InstrumentKind.STOCK, "USD"),
        Interval.DAILY,
        "year",
        ("close", "volume"),
        ("2025",),
        dict.fromkeys(coins, (monday, weekdays[-1])),
        frozenset(),
        dict.fromkeys(coins, 1),
    )
    monkeypatch.setattr(store, "load_index", lambda _: {US_STOCKS: series})
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    result = resolve_universe("us_top1000", monday, weekdays[-1])
    stocks = {f"S{i}-USD-STOCK" for i in range(3)}
    # 周六那行在周一生效：周一、周二仍是全部三只
    for day in range(7):
        assert result.at(saturday + timedelta(days=day)) == stocks
    assert set().union(*result.members.values()) == stocks
    # 日线还不满 30 个交易日的窗口没有成分，不报错：由 load_bars 说没有可用的标的
    assert resolve_universe("us_top1000", monday, weekdays[20]).members == {}


def test_resolver_replays_from_history_origin_across_years_and_keeps_delisted(
    monkeypatch,
):
    origin = datetime(2025, 11, 25)
    daily = _liquidity_path([20] + [22] * 45, origin)
    objects = {}
    for year in (2025, 2026):
        sink = io.BytesIO()
        daily.filter(pl.col("datetime").dt.year() == year).write_parquet(sink)
        objects[f"kline/1d/hyperliquid/{year}.parquet"] = sink.getvalue()
    path = "kline/1d/hyperliquid"
    series = store.Series(
        path,
        store.MarketSpec(InstrumentKind.PERP, "USDC"),
        Interval.DAILY,
        "year",
        ("close", "volume"),
        ("2025", "2026"),
        {coin: (origin, daily["datetime"].max()) for coin in daily["coin"].unique()},
        frozenset({"TARGET"}),
        dict.fromkeys(daily["coin"].unique(), 3),
    )
    monkeypatch.setattr(store, "load_index", lambda _: {path: series})
    reads = []

    def get_bytes(key):
        reads.append(key)
        return objects[key]

    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=get_bytes)
    )
    start, end = origin + timedelta(days=65), origin + timedelta(days=66)
    result = resolve_universe("top20pct", start, end)
    assert reads == list(objects)
    # 今天排在 22% 的旧成分（已标记退市）仍应保留；从请求窗口重建会把它漏掉。
    assert "TARGET-USDC-PERP" in result.at(start)
    full = resolve_universe("top20pct", origin, end)
    assert result.members == {
        day: ids for day, ids in full.members.items() if day >= start.date()
    }
    frame = pl.DataFrame(
        {
            "datetime": [start, start],
            "instrument_id": ["TARGET-USDC-PERP", "C98-USDC-PERP"],
        }
    )
    assert result.mask(frame).to_list() == [True, False]
    with pytest.raises(ValueError, match="unknown universe"):
        resolve_universe("TOP20PCT", start, end)
    # 成交额最高的 C00 只能逐仓：押满名义才开得出，进了池会让加了杠杆的策略整次调仓报错。
    # 它照常占一个名次，其他币的成分不变
    isolated = replace(series, leverage={**series.leverage, "C00": 1})
    monkeypatch.setattr(store, "load_index", lambda _: {path: isolated})
    assert resolve_universe("top20pct", start, end).at(start) == result.at(start) - {
        "C00-USDC-PERP"
    }
    assert "C00-USDC-PERP" in result.at(start)


def test_xyz_pool_is_the_us_stocks_with_an_xyz_perp(monkeypatch):
    """xyz 的池是 xyz 挂牌表里的永续，起止看美股里同名那只股票的日线：有日线两天后进，
    停更两天后出；美股有日线、xyz 没挂的不进。日线还没采到的日期沿用还在交易的成分：
    周一的小时线比周一的日线早到一天。"""
    day = timedelta(days=1)
    latest = START + 10 * day
    spans = {
        "OLD": (START - 300 * day, latest),
        "NEW": (START + 3 * day, latest),
        "HALT": (START - 300 * day, START + 4 * day),
    }
    stocks = store.Series(
        "kline/1d/us",
        store.MarketSpec(InstrumentKind.STOCK, "USD"),
        Interval.DAILY,
        "year",
        coins={**spans, "UNLISTED": (START - 300 * day, latest)},
    )
    xyz = store.Series(
        "kline/1d/xyz",
        store.MarketSpec(InstrumentKind.PERP, "USDC"),
        Interval.DAILY,
        "year",
        leverage={f"xyz:{ticker}": 1 for ticker in spans},
    )
    monkeypatch.setattr(
        store, "load_index", lambda _: {xyz.path: xyz, stocks.path: stocks}
    )
    monkeypatch.setattr(store, "PublicStore", lambda: None)

    result = resolve_universe("xyz", START, START + 30 * day)

    def members(offset: int) -> set[str]:
        return {iid.split("-")[0] for iid in result.at(START + offset * day)}

    assert members(0) == {"xyz:OLD", "xyz:HALT"}
    assert members(4) == {"xyz:OLD", "xyz:HALT"}
    assert members(5) == {"xyz:OLD", "xyz:HALT", "xyz:NEW"}
    assert members(6) == {"xyz:OLD", "xyz:HALT", "xyz:NEW"}
    assert members(7) == {"xyz:OLD", "xyz:NEW"}
    assert members(13) == members(30) == {"xyz:OLD", "xyz:NEW"}
    assert max(result.members) == (START + 30 * day).date()


def test_index_pool_follows_the_members_of_each_day(monkeypatch):
    """指数的池取当天的名单：调入当天进、调出当天出，调出后又调回来的中间不算；别的指数的、
    没有日线的成分不进。"""
    listed = (datetime(2015, 1, 5), datetime(2026, 6, 30))
    series = store.Series(
        "kline/1d/cn",
        store.MarketSpec(InstrumentKind.STOCK, "CNY"),
        Interval.DAILY,
        "year",
        coins=dict.fromkeys(("KEPT.SH", "SWAP.SH", "NEW.SZ", "OTHER.SZ"), listed),
    )
    june, july = date(2026, 6, 15), date(2026, 7, 1)
    table = io.BytesIO()
    pl.DataFrame(
        [
            ("csi300", "KEPT.SH", date(2015, 1, 5), None),
            ("csi300", "SWAP.SH", date(2015, 1, 5), june),
            ("csi300", "SWAP.SH", july, None),
            ("csi300", "NEW.SZ", june, None),
            ("csi300", "NOBARS.SZ", june, None),
            ("csi500", "OTHER.SZ", date(2015, 1, 5), None),
        ],
        schema=["index", "symbol", "start", "end"],
        orient="row",
    ).write_parquet(table)
    objects = {"index_members/cn.parquet": table.getvalue()}
    monkeypatch.setattr(store, "load_index", lambda _: {series.path: series})
    monkeypatch.setattr(
        store, "PublicStore", lambda: SimpleNamespace(get_bytes=objects.__getitem__)
    )

    result = resolve_universe("csi300", datetime(2026, 6, 14), datetime(2026, 7, 2))

    def members(day: date) -> set[str]:
        return {iid.split(".")[0] for iid in result.members[day]}

    assert members(june - timedelta(days=1)) == {"KEPT", "SWAP"}
    assert members(june) == members(july - timedelta(days=1)) == {"KEPT", "NEW"}
    assert members(july) == {"KEPT", "NEW", "SWAP"}
    assert min(result.members) == date(2026, 6, 14)
    assert max(result.members) == date(2026, 7, 2)
