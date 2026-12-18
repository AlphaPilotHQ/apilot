"""Backtest a 50-day trend strategy on BTC over 2025 with AlphaPilot's free data.

No account or key: candles and funding are read from https://data.alphapilot.tech.
Run: python examples/quickstart.py
"""

from datetime import datetime
from typing import ClassVar

from apilot import BarData, Strategy
from apilot.constant import Interval
from apilot.strategies.backtest import BacktestEngine, load_backtest_bars
from apilot.strategies.engine import MarketGrid

INSTRUMENT = "BTC-USD-PERP"
START = datetime(2025, 1, 1)
END = datetime(2025, 11, 30)


class Trend(Strategy):
    """Long while BTC is above its 50-day average, short below it."""

    factors: ClassVar[dict[str, str]] = {"trend": "close / mean(close, 50) - 1"}

    def on_data(self, bars: dict[str, BarData]) -> None:
        target = 1.0 if bars[INSTRUMENT].get("trend") > 0 else -1.0
        # Trade only when the direction flips, not to top up drifted weight
        if self.get_pos(INSTRUMENT) * target <= 0:
            self.rebalance({INSTRUMENT: target})


# Loads the history before START that the 50-day average needs, too
bars = load_backtest_bars([INSTRUMENT], Interval.DAILY, start=START, end=END)
grid = MarketGrid(bars, [INSTRUMENT], Interval.DAILY, Trend.factors)
engine = BacktestEngine(grid, Trend, start=START)
engine.run()

for key in ("total_return", "annual_return", "max_drawdown", "sharpe_ratio"):
    print(f"{key:>14}: {engine.stats[key]}")
print(f"{'trades':>14}: {len(engine.trades)}")
print(engine.daily_df.tail())
