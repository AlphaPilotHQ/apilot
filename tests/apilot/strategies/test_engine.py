"""策略生命周期合同：源码每根 bar 执行一遍、实例只活一根 bar，回测与实盘同一口径。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import Bars
from apilot.models import BarData
from apilot.strategies.engine import MarketGrid
from apilot.strategies.strategy import Strategy, StrategySource

SYM = "BTC-USDC-PERP"


class CountingStrategy(Strategy):
    """统计实例创建与回调次数。"""

    created: ClassVar[int] = 0
    callbacks: ClassVar[int] = 0

    def __init__(self, context):
        super().__init__(context)
        type(self).created += 1

    def on_data(self, bars: dict[str, BarData]) -> None:
        type(self).callbacks += 1


class HoldCounterStrategy(Strategy):
    """AI 常写的有状态冷却计数：回测第一根 bar 就必须报错。"""

    _hold_counter: int = 0

    def on_data(self, bars: dict[str, BarData]) -> None:
        self._hold_counter += 1


# 只在「第一次被调用」时持仓：状态带得到下一根的话，第二根就平掉
_HOLD_ON_FIRST_CALL = """
from apilot import Strategy

calls = []


class S(Strategy):
    seen = []

    def on_data(self, bars):
        {state}.append(1)
        self.rebalance({{next(iter(bars)): 1.0}} if len({state}) == 1 else {{}})
"""


def _frame(n: int) -> pl.DataFrame:
    base = datetime(2025, 1, 1)
    return pl.DataFrame(
        {
            "datetime": base + timedelta(days=i),
            "instrument_id": SYM,
            "close": 100.0 + i,
        }
        for i in range(n)
    )


def test_backtest_creates_a_fresh_instance_per_bar(run_backtest) -> None:
    cls = type("Counting", (CountingStrategy,), {"created": 0, "callbacks": 0})

    run_backtest(_frame(3), Interval.DAILY, cls)

    assert cls.created == 3
    assert cls.callbacks == 3


def test_stateful_strategy_fails_in_backtest(run_backtest) -> None:
    """有状态策略实盘会静默失效；回测必须先炸并指路，不能等部署后才发现。"""
    with pytest.raises(
        AttributeError,
        match=r"_hold_counter.*does not reach the next bar.*get_values / get_pos",
    ):
        run_backtest(_frame(2), Interval.DAILY, HoldCounterStrategy)


@pytest.mark.parametrize("state", ["self.seen", "calls"])
def test_state_in_strategy_source_does_not_reach_the_next_bar(
    run_backtest, state: str
) -> None:
    """实盘每根 bar 重新执行源码，类属性和模块变量都是新的。回测只执行一次的话，靠它们
    记状态的策略回测里照常交易，实盘每一根都停在第一步。"""
    source = StrategySource(_HOLD_ON_FIRST_CALL.format(state=state))

    engine = run_backtest(_frame(3), Interval.DAILY, source)

    assert len(engine.trades) == 1
    assert engine.positions[SYM] > 0


def test_get_values_refuses_values_the_live_window_cannot_hold() -> None:
    """因子回看 19 根：读回去的最老那个值连同回看要装进实盘加载的 DEFAULT_WARMUP_BARS 根，
    多读一个就报错；否则那个值实盘窗口不全，与回测算出不同的数。"""
    grid = MarketGrid(
        Bars(_frame(1), {}), [SYM], Interval.DAILY, {"ma": "mean(close, 20)"}
    )
    grid.get_values(0, "ma", DEFAULT_WARMUP_BARS - 18, SYM)
    with pytest.raises(ValueError, match=f"reaches {DEFAULT_WARMUP_BARS + 1} bars"):
        grid.get_values(0, "ma", DEFAULT_WARMUP_BARS - 17, SYM)


@pytest.mark.parametrize("name", ["momentum", "funding_rate"])
@pytest.mark.parametrize(
    "read",
    [
        lambda strategy, bar, name: strategy.get_values(name, 1, bar.instrument_id),
        lambda strategy, bar, name: bar.get(name),
    ],
    ids=["get_values", "bar.get"],
)
def test_reading_a_name_the_bars_do_not_carry_raises(run_backtest, read, name) -> None:
    """名字写错若当成没数据返回 NaN / None，照「NaN 就跳过」写的策略回测悄悄一笔不交易。
    资金费率回测为结算总会加载，实盘只在因子用到时加载：回测读得到的话，要到实盘才报错。"""

    class Misnamed(Strategy):
        factors: ClassVar[dict[str, str]] = {"mom": "close / delay(close, 1) - 1"}

        def on_data(self, bars: dict[str, BarData]) -> None:
            read(self, next(iter(bars.values())), name)

    with pytest.raises(KeyError, match=name):
        run_backtest(_frame(2), Interval.DAILY, Misnamed)


def test_get_values_counts_trading_days() -> None:
    """股票周末、节假日没有 bar：get_values 往回数的是交易日，不能混进沿用的周五价。"""
    stock = "AAPL-USD-STOCK"
    # 周四、周五，周末加劳动节，周二、周三
    days = [datetime(2024, 8, 29), datetime(2024, 8, 30)]
    days += [datetime(2024, 9, 3), datetime(2024, 9, 4)]
    frame = pl.DataFrame(
        {"datetime": days, "instrument_id": [stock] * 4, "close": [1.0, 2.0, 3.0, 4.0]}
    )
    grid = MarketGrid(Bars(frame, {}), [stock], Interval.DAILY, {})

    last = len(grid.dts) - 1
    assert grid.get_values(last, "close", 4, stock).tolist() == [1.0, 2.0, 3.0, 4.0]
