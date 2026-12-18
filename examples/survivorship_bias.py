"""Survivorship bias, measured on the S&P 500 from 2016.

Backtests the same equal-weight portfolio twice: once on today's members, as if they had been
picked in 2016, and once on the members of each day, including stocks that were later dropped
or delisted. Prices, costs and the engine are the same; only the member list differs. SPY is
there for reference. Returns are from prices alone, without dividends.

No account or key. Run: python examples/survivorship_bias.py (about two minutes)
"""

from datetime import datetime

from apilot import BarData, Strategy
from apilot.constant import Interval
from apilot.strategies.backtest import BacktestEngine, load_backtest_bars
from apilot.strategies.engine import MarketGrid

START = datetime(2016, 1, 4)
END = datetime(2026, 11, 30)


class EqualWeight(Strategy):
    """Equal weight in every stock that is in the pool, rebalanced on the first Monday of each month."""

    def on_data(self, bars: dict[str, BarData]) -> None:
        day = next(iter(bars.values())).datetime
        if day.day <= 7 and day.weekday() == 0:
            self.rebalance({iid: 1 / len(bars) for iid in bars})


def backtest(instruments: list[str]):
    bars = load_backtest_bars(instruments, Interval.DAILY, start=START, end=END)
    ids = sorted(bars.frame["instrument_id"].unique())
    grid = MarketGrid(bars, ids, Interval.DAILY, EqualWeight.factors)
    # Large enough that no rebalance trade falls under the $10 minimum
    engine = BacktestEngine(grid, EqualWeight, start=START, capital=1_000_000)
    engine.run()
    return bars, engine.stats


# "sp500" is a pool: on each day, on_data gets that day's members
pool, each_day = backtest(["sp500"])
today = sorted(pool.universe.members[max(pool.universe.members)])
_, survivors = backtest(today)
_, spy = backtest(["SPY-USD-STOCK"])

for name, stats in (
    (f"Today's {len(today)} members", survivors),
    ("Members of each day", each_day),
    ("SPY", spy),
):
    print(
        f"{name:>22}: {stats['annual_return']:.1%} a year, {1 + stats['total_return']:.1f}x"
    )
