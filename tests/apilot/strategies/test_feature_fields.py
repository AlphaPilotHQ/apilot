"""bar 字段在回放中的读取：额外列进历史、stale 槽位沿用、close 只由引擎持有。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import ClassVar

import numpy as np
import polars as pl
import pytest
from apilot.constant import Interval
from apilot.models import BarData
from apilot.strategies.strategy import Strategy


class FundingHistoryStrategy(Strategy):
    """记录资金费率时间序列：因子用到了这一列，策略也能直接读它。"""

    factors: ClassVar[dict[str, str]] = {"rate": "funding_rate"}
    latest_rates: ClassVar[list[object]] = []
    rate_windows: ClassVar[list[np.ndarray]] = []

    def on_data(self, bars: dict[str, BarData]) -> None:
        bar = next(iter(bars.values()))
        self.latest_rates.append(bar.get("funding_rate"))
        self.rate_windows.append(self.get_values("funding_rate", 3, bar.instrument_id))


class AlignedHistoryStrategy(Strategy):
    """记录某标的最近三个时间槽收盘价。"""

    windows: ClassVar[list[np.ndarray]] = []

    def on_data(self, bars: dict[str, BarData]) -> None:
        if "BBB" in bars:
            self.windows.append(self.get_values("close", 3, "BBB"))


def test_strategy_reads_extra_feature_history(run_backtest) -> None:
    base = datetime(2024, 1, 1)
    df = pl.DataFrame(
        {
            "datetime": [base + timedelta(hours=i) for i in range(4)],
            "instrument_id": ["BTCUSDT"] * 4,
            "close": [100.5, 101.5, 102.5, 103.5],
            "funding_rate": [0.0001, 0.0002, 0.0003, 0.0004],
        }
    )

    FundingHistoryStrategy.latest_rates.clear()
    FundingHistoryStrategy.rate_windows.clear()
    run_backtest(df, Interval.HOUR, FundingHistoryStrategy)

    assert FundingHistoryStrategy.latest_rates[-1] == pytest.approx(0.0004)
    assert FundingHistoryStrategy.rate_windows[-1].tolist() == pytest.approx(
        [0.0002, 0.0003, 0.0004]
    )


def test_strategy_history_carries_stale_bars_forward(run_backtest) -> None:
    """缺新数据的时间槽在历史里沿用上一根的值，与该槽位的估值/成交价同源；
    只有历史不足的前部才是 NaN。"""
    base = datetime(2024, 1, 1)
    df = pl.DataFrame(
        {
            "datetime": [
                base,
                base,
                base + timedelta(hours=1),
                base + timedelta(hours=2),
                base + timedelta(hours=2),
            ],
            "instrument_id": ["AAA", "BBB", "AAA", "AAA", "BBB"],
            "close": [100.0, 10.0, 101.0, 102.0, 12.0],
        }
    )

    AlignedHistoryStrategy.windows.clear()
    run_backtest(df, Interval.HOUR, AlignedHistoryStrategy)

    assert len(AlignedHistoryStrategy.windows) == 3
    np.testing.assert_allclose(
        AlignedHistoryStrategy.windows,
        np.array([[np.nan, np.nan, 10.0], [np.nan, 10.0, 10.0], [10.0, 10.0, 12.0]]),
        equal_nan=True,
    )


@pytest.mark.parametrize("close", [None, float("nan"), float("inf"), 0.0])
def test_load_rejects_invalid_close(run_backtest, close: float | None) -> None:
    """close 同时用于估值和成交，坏值会让权益静默变成 NaN 或 0。"""
    df = pl.DataFrame(
        {
            "datetime": [datetime(2024, 1, 1), datetime(2024, 1, 2)],
            "instrument_id": ["BTC", "BTC"],
            "close": pl.Series([100.0, close], dtype=pl.Float64),
        }
    )
    with pytest.raises(ValueError, match="must be positive and finite"):
        run_backtest(df, Interval.DAILY, Strategy)


def test_strategy_cannot_override_fill_price(run_backtest) -> None:
    """策略改写行情视图也不能改变目标数量或成交价。"""

    class OverridePriceStrategy(Strategy):
        def on_data(self, bars: dict[str, BarData]) -> None:
            bar = next(iter(bars.values()))
            bar.fields["close"] = bar.get("open")
            self.rebalance({bar.instrument_id: 1.0})

    df = pl.DataFrame(
        {
            "datetime": [datetime(2024, 1, 1), datetime(2024, 1, 2)],
            "instrument_id": ["BTCUSDT"] * 2,
            "open": [10.0, 100.0],
            "close": [100.0, 100.0],
        }
    )
    engine = run_backtest(df, Interval.DAILY, OverridePriceStrategy)

    trade = engine.trades[0]
    assert trade.price == pytest.approx(100.0)
    assert float(trade.quantity) == pytest.approx(100.0)
