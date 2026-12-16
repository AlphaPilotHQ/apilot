"""退市标的：index 标记退市、且末根在回放末根之前，才在最后一根 bar 按 close 强平并移出截面。"""

from datetime import datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest
from apilot.constant import Interval, Side
from apilot.models import BarData
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.strategy import Strategy

AAA = "AAA-USDC-PERP"
BBB = "BBB-USDC-PERP"
DAY0 = datetime(2024, 1, 1)
END = DAY0 + timedelta(days=3)


def _day(n: int) -> datetime:
    return DAY0 + timedelta(days=n)


def _df(aaa_days: int, bbb_days: int) -> pl.DataFrame:
    """AAA 恒为 100、BBB 恒为 10，各自从第 0 天起连续给定天数的日线。"""
    rows = [
        (symbol, day, close)
        for symbol, days, close in ((AAA, aaa_days, 100.0), (BBB, bbb_days, 10.0))
        for day in range(days)
    ]
    return pl.DataFrame(
        {
            "datetime": [_day(day) for _, day, _ in rows],
            "instrument_id": [symbol for symbol, _, _ in rows],
            "close": [close for _, _, close in rows],
        }
    )


class EqualWeightAll(Strategy):
    """每根 bar 对截面里的全部标的各给 0.5 权重，并记录截面成员。"""

    slices: ClassVar[list[list[str]]] = []

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.slices.append(sorted(bars))
        self.rebalance({symbol: 0.5 for symbol in bars})


@pytest.fixture(autouse=True)
def _reset_slices() -> None:
    EqualWeightAll.slices.clear()


def _run(
    run_backtest,
    df: pl.DataFrame,
    delisted_at: dict[str, datetime],
    strategy_class: type = EqualWeightAll,
    *,
    start: datetime = DAY0,
    end: datetime = END,
) -> BacktestEngine:
    return run_backtest(
        df,
        Interval.DAILY,
        strategy_class,
        start=start,
        end=end,
        delisted_at=delisted_at,
        friction_rate=0.0,
    )


def test_delisted_symbol_is_force_closed_and_leaves_slice(run_backtest) -> None:
    """BBB 已标记退市，series 在第 2 天停更：第 2 天按其 close 强平，之后截面里没有它；
    AAA 持到末根。强平的现金流要进当日快照，权益不能掉一截。"""
    engine = _run(run_backtest, _df(4, 2), {BBB: _day(1)})

    assert EqualWeightAll.slices == [[AAA, BBB], [AAA, BBB], [AAA], [AAA]]
    assert engine.positions == pytest.approx({AAA: 50.0})

    trades = engine.trades
    assert [(t.instrument_id, t.side) for t in trades] == [
        (AAA, Side.BUY),
        (BBB, Side.BUY),
        (BBB, Side.SELL),
    ]
    forced = trades[-1]
    assert forced.datetime == _day(1)
    assert float(forced.price) == 10.0
    assert float(forced.quantity) == pytest.approx(500.0)

    assert engine.daily_df["balance"].to_list() == pytest.approx([10_000.0] * 4)


@pytest.mark.parametrize("delisted_at", [{}, {BBB: _day(10)}])
def test_stale_but_listed_is_not_delisting(run_backtest, delisted_at) -> None:
    """BBB 最后两天没有 bar，但交易所没标记退市（冷门币没人成交、窗口尾部缺 bar），
    或退市发生在回放窗口之后：都不是回放里的退市，BBB 沿价留在截面里，持仓不动。"""
    engine = _run(run_backtest, _df(4, 2), delisted_at)

    assert EqualWeightAll.slices == [[AAA, BBB]] * 4
    assert engine.positions[BBB] == pytest.approx(500.0)
    assert [(t.instrument_id, t.side) for t in engine.trades] == [
        (AAA, Side.BUY),
        (BBB, Side.BUY),
    ]


def test_rebalance_into_delisted_symbol_fails(run_backtest) -> None:
    """退市后再声明它的权重必须报错，而不是按冻结价成交。"""

    class HoldBBB(Strategy):
        def on_data(self, bars: dict[str, BarData]) -> None:
            self.rebalance({BBB: 0.5})

    with pytest.raises(ValueError, match="delisted"):
        _run(run_backtest, _df(3, 2), {BBB: _day(1)}, HoldBBB, end=_day(2))


def test_symbol_delisted_during_warmup_never_reaches_strategy(
    run_backtest,
) -> None:
    """预热期内就退市的标的不能以沿价 bar 的形式出现在正式截面里。"""
    engine = _run(run_backtest, _df(4, 1), {BBB: DAY0}, start=_day(2))

    assert EqualWeightAll.slices == [[AAA], [AAA]]
    assert {t.instrument_id for t in engine.trades} == {AAA}
