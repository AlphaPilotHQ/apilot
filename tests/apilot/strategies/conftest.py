from datetime import datetime

import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed import bars
from apilot.datafeed.universe import Universe
from apilot.strategies.backtest import BacktestEngine, load_backtest_bars
from apilot.strategies.engine import MarketGrid
from apilot.strategies.strategy import Strategy, StrategySource


@pytest.fixture
def run_backtest(monkeypatch):
    """把手写的 bars 表当作 R2 数据回测一遍；标的与起止默认取表里的。

    替换的是 ``bars.load_bars``，预热扩窗与起点校验照常走 ``load_bars_window``；
    表里没有的请求列按 ``load_bars`` 的合同补成空列。没给开盘价就等于上一根的收盘价，下一根
    开盘成交的价和信号那根的收盘价相同。杠杆不给就现货 1 倍、永续 3 倍。``params`` 传给
    ``BacktestEngine``。
    """

    def run(
        df: pl.DataFrame,
        interval: Interval,
        strategy: StrategySource | type[Strategy],
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        delisted_at: dict[str, datetime] | None = None,
        universe: Universe | None = None,
        leverage: dict[str, int] | None = None,
        **params: float,
    ) -> BacktestEngine:
        if "open" not in df.columns:
            previous = (
                pl.col("close").shift(1).over("instrument_id", order_by="datetime")
            )
            df = df.with_columns(previous.fill_null(pl.col("close")).alias("open"))
        monkeypatch.setattr(
            bars,
            "load_bars",
            lambda instruments, interval, *, start, end_exclusive, columns: bars.Bars(
                df.filter(
                    (pl.col("datetime") >= start) & (pl.col("datetime") < end_exclusive)
                ).with_columns(
                    pl.lit(None, pl.Float64).alias(c)
                    for c in columns
                    if c not in df.columns
                ),
                delisted_at or {},
                universe,
                leverage or {i: 1 if i.endswith("-SPOT") else 3 for i in instruments},
            ),
        )
        instruments = df["instrument_id"].unique().sort().to_list()
        start = start or df["datetime"].min()
        loaded = load_backtest_bars(
            instruments, interval, start=start, end=end or df["datetime"].max()
        )
        engine = BacktestEngine(
            MarketGrid(loaded, instruments, interval, strategy.factors),
            strategy,
            start=start,
            **params,
        )
        engine.run()
        return engine

    return run
