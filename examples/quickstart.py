"""Backtest a BTC trend strategy on Hyperliquid's public daily candles and funding.

No account or API key: candles and funding come from Hyperliquid's public info API.
Run: python examples/quickstart.py
"""

from datetime import UTC, datetime, timedelta
from typing import ClassVar

import polars as pl
from apilot import BarData, Strategy
from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.gateway.hyperliquid import Hyperliquid
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid

COIN = "BTC"
INSTRUMENT = f"{COIN}-USDC-PERP"
START = datetime(2025, 1, 1)
END = datetime(2025, 12, 1)
# History before START that the 50-day average is computed on
WARMUP = timedelta(days=60)


class Trend(Strategy):
    """Long while BTC is above its 50-day average, short below it."""

    factors: ClassVar[dict[str, str]] = {"trend": "close / mean(close, 50) - 1"}

    def on_data(self, bars: dict[str, BarData]) -> None:
        target = 1.0 if bars[INSTRUMENT].get("trend") > 0 else -1.0
        # Trade only when the direction flips, not to top up drifted weight
        if self.get_pos(INSTRUMENT) * target <= 0:
            self.rebalance({INSTRUMENT: target})


def ms(t: datetime) -> int:
    return int(t.replace(tzinfo=UTC).timestamp() * 1000)


def load(hl: Hyperliquid, coin: str) -> pl.DataFrame:
    """Daily candles joined with the day's mean hourly funding rate."""
    candles = hl.fetch_candle_snapshot(INSTRUMENT, "1d", ms(START - WARMUP), ms(END))
    funding, cursor = [], ms(START - WARMUP)
    while cursor < ms(
        END
    ):  # 500 hours a page; a year stays within the public rate limit
        page = hl.info({"type": "fundingHistory", "coin": coin, "startTime": cursor})
        if not page:
            break
        funding += page
        cursor = page[-1]["time"] + 1
    daily_funding = (
        pl.DataFrame(funding)
        .select(
            pl.from_epoch("time", "ms").dt.truncate("1d").alias("datetime"),
            pl.col("fundingRate").cast(pl.Float64).alias("funding_rate"),
        )
        .group_by("datetime")
        .agg(pl.col("funding_rate").mean())
    )
    return (
        pl.DataFrame(candles)
        .select(
            pl.from_epoch("t", "ms").alias("datetime"),
            pl.lit(INSTRUMENT).alias("instrument_id"),
            *(
                pl.col(c).cast(pl.Float64).alias(n)
                for c, n in zip(
                    "ohlcv", ["open", "high", "low", "close", "volume"], strict=True
                )
            ),
        )
        .filter(pl.col("datetime") < END)
        .join(daily_funding, on="datetime", how="left")
        .with_columns(pl.lit(None, pl.Float64).alias("binance_funding_rate"))
    )


bars = Bars(load(Hyperliquid(), COIN), delisted_at={}, leverage={INSTRUMENT: 3})
grid = MarketGrid(bars, [INSTRUMENT], Interval.DAILY, Trend.factors)
engine = BacktestEngine(grid, Trend, start=START)
engine.run()

for key in ("total_return", "annual_return", "max_drawdown", "sharpe_ratio"):
    print(f"{key:>14}: {engine.stats[key]}")
print(f"{'trades':>14}: {len(engine.trades)}")
print(engine.daily_df.tail())
