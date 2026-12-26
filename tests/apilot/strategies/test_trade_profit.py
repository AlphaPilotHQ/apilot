"""单笔成交 profit 归因（多空通用，含加仓 / 部分平仓）。

profit 仅在平仓/减仓时按持仓均价实现；纯开仓 profit=0。
回归点：空头开仓曾被误算成 (price-0)*volume 的巨额假盈利。
"""

from datetime import datetime

import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed.bars import CASH_COLUMNS, Bars
from apilot.models import TradeData
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid
from apilot.strategies.strategy import Strategy

DAY = datetime(2024, 1, 1)


def _engine() -> BacktestEngine:
    frame = pl.DataFrame(
        {
            "datetime": [DAY],
            "instrument_id": ["ETH"],
            "open": [1.0],
            "close": [1.0],
            **dict.fromkeys(CASH_COLUMNS, pl.Series([None], dtype=pl.Float64)),
        }
    )
    grid = MarketGrid(Bars(frame, {}, leverage={"ETH": 1}), ["ETH"], Interval.DAILY, {})
    return BacktestEngine(grid, Strategy, start=DAY)


def _fill(engine: BacktestEngine, price: float, quantity: float) -> TradeData:
    engine._record_fill("ETH", price, quantity, DAY)
    return engine.trades[-1]


class TestTradeProfit:
    @pytest.mark.parametrize(
        ("quantity", "open_price", "close_price", "profit"),
        [
            (1.0, 100.0, 110.0, 10.0),
            (-1.0, 100.0, 90.0, 10.0),
            (-2.0, 100.0, 110.0, -20.0),
        ],
    )
    def test_round_trip_profit(self, quantity, open_price, close_price, profit):
        eng = _engine()
        assert _fill(eng, open_price, quantity).profit == 0.0
        assert _fill(eng, close_price, -quantity).profit == pytest.approx(profit)

    def test_partial_close_keeps_avg(self):
        eng = _engine()
        _fill(eng, 100.0, 2.0)
        assert _fill(eng, 120.0, -1.0).profit == pytest.approx(20.0)
        assert _fill(eng, 90.0, -1.0).profit == pytest.approx(-10.0)

    def test_add_to_position_weighted_avg(self):
        eng = _engine()
        _fill(eng, 100.0, 1.0)
        _fill(eng, 200.0, 1.0)
        # 均价 150，平仓价 150
        assert _fill(eng, 150.0, -2.0).profit == pytest.approx(0.0)
