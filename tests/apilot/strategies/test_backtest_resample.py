import dataclasses
from datetime import datetime, timedelta

import polars as pl
import pytest
from apilot.constant import InstrumentKind, Interval
from apilot.datafeed import store
from apilot.datafeed.bars import UNIFIED
from apilot.datafeed.store import MarketSpec, Series
from apilot.strategies.backtest import load_backtest_bars
from apilot.strategies.strategy import Strategy

BTC = "BTC-USDC-PERP"


def _bars(symbol: str, start: datetime, n: int, step: timedelta) -> pl.DataFrame:
    rows = []
    for i in range(n):
        price = 100.0 + i
        rows.append(
            {
                "datetime": start + step * i,
                "instrument_id": symbol,
                "open": price,
                "high": price + 0.5,
                "low": price - 0.5,
                "close": price + 0.1,
                "volume": 1.0,
            }
        )
    return pl.DataFrame(rows)


def _hourly_bars(symbol: str, start: datetime, n: int) -> pl.DataFrame:
    return _bars(symbol, start, n, timedelta(hours=1))


def _install(monkeypatch, bars: pl.DataFrame, source: Interval) -> None:
    """唯一的来源是本地数据；来源解析与重采样照常走 load_bars。"""

    # 加载尊重 end_exclusive：若加载窗口按源粒度算会少 load 最后一天的小时线，
    # 末桶只剩半桶 —— 对末桶 close 的断言能卡住这种回归。
    def _read(series, *, coins, start, end_exclusive, reader, columns=None, clean=None):
        return bars.rename({"instrument_id": "coin"}).filter(
            (pl.col("datetime") >= start) & (pl.col("datetime") < end_exclusive)
        )

    series = Series(
        f"kline/{source.value}/hyperliquid",
        MarketSpec(InstrumentKind.PERP, "USDC"),
        source,
        "month",
        ("open", "high", "low", "close", "volume"),
        ("2024-01",),
        {"BTC": (bars["datetime"].min(), bars["datetime"].max())},
        frozenset(),
        {"BTC": 5},
    )
    # Hyperliquid 永续的行从统一行情读，两条给同一份
    unified = dataclasses.replace(series, path=UNIFIED[series.path])
    index = {series.path: series, unified.path: unified}
    monkeypatch.setattr(store, "load_index", lambda reader: index)
    monkeypatch.setattr(store, "read_series", _read)
    monkeypatch.setattr(store, "PublicStore", lambda: None)


class Idle(Strategy):
    def on_data(self, bars) -> None:
        pass


def test_load_resamples_resolved_source_to_target(monkeypatch):
    # Jan-01 00:00 ~ Jan-02 23:00 共 48 根 1h
    _install(monkeypatch, _hourly_bars("BTC", datetime(2024, 1, 1), 48), Interval.HOUR)

    frame = load_backtest_bars(
        [BTC], Interval.DAILY, start=datetime(2024, 1, 1), end=datetime(2024, 1, 2)
    ).df
    # 请求的 Jan-01、Jan-02 两天都应被重采样成日线，末桶含 Jan-02 23:00 那根
    assert frame["datetime"].to_list() == [datetime(2024, 1, d) for d in (1, 2)]
    assert frame["close"][-1] == pytest.approx(147.1)


def test_bars_off_the_interval_grid_are_rejected(run_backtest):
    """bar 时间不在 interval 网格上就报错，而不是回放时静默看不到它。"""
    df = pl.concat(
        [
            _hourly_bars("BTC", datetime(2024, 1, 1), 2),
            _bars("BTC", datetime(2024, 1, 1, 2, 30), 1, timedelta(hours=1)),
        ]
    )
    with pytest.raises(ValueError, match="not on the 1h grid"):
        run_backtest(df, Interval.HOUR, Idle)


def test_load_raises_when_data_ends_before_start(monkeypatch):
    """数据只落在预热窗口、正式区间一根都没有，必须报错而不是跑出空统计。"""
    _install(monkeypatch, _hourly_bars("BTC", datetime(2024, 1, 1), 5), Interval.HOUR)

    with pytest.raises(
        ValueError, match=r"2024-01-01 00:00:00\] but start is 2024-03-01"
    ):
        load_backtest_bars(
            [BTC], Interval.DAILY, start=datetime(2024, 3, 1), end=datetime(2024, 3, 2)
        )
