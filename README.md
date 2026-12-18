# apilot

English | [中文](https://github.com/AlphaPilotHQ/apilot/blob/main/README.zh-CN.md)

[![SPONSORED BY E2B FOR STARTUPS](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

Free market data for crypto, US stocks and mainland China stocks, delisted ones included, and the strategy, backtest and factor engine that runs on it. The backtests, factor tests and live runs on [AlphaPilot](https://www.alphapilot.tech) use this code and this data.

```python
from datetime import datetime

from apilot.constant import Interval
from apilot.datafeed.bars import load_bars
from apilot.datafeed.tables import load_table

bars = load_bars(
    ["NVDA-USD-STOCK"],
    Interval.DAILY,
    start=datetime(2016, 1, 1),
    end_exclusive=datetime(2026, 1, 1),
)
profile = load_table("us", "profile", symbols=["NVDA"])
```

No account, no key: after `pip install apilot`, the loaders read [AlphaPilot's data](https://www.alphapilot.tech/data) from `https://data.alphapilot.tech`.

| | From | |
| :--- | :--- | :--- |
| Crypto | 2020 | About 700 perpetuals from Binance and Hyperliquid, 180 of them delisted. Hourly and daily candles, funding, open interest, spot volume |
| US stocks and ETFs | 2016 | About 22,900 tickers, 9,600 of them delisted. Daily and hourly candles, splits, dividends, earnings, insider trades, S&P 500 and Nasdaq-100 members by day. Financials from SEC filings since 2009 |
| Mainland China stocks | 2015 | About 5,500 stocks from the Shanghai and Shenzhen exchanges, 260 of them delisted. Daily candles, splits and dividends, margin trading, CSI 300, 500 and 1000 members by day. Financials from periodic reports |
| US macro | 2015 | Treasury yields and economic releases |

Tables other than candles and funding record when each row became available, so a backtest sees only what was known at the time.

## Quickstart

Python 3.12 or later.

```bash
pip install apilot
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
python examples/quickstart.py
```

[`examples/quickstart.py`](examples/quickstart.py) reads BTC daily candles and funding from AlphaPilot's free data (no account, no key) and backtests a 50-day trend strategy over 2025:

```text
  total_return: 0.0925
 annual_return: 0.1019
  max_drawdown: 0.2362
  sharpe_ratio: 0.44
        trades: 53
```

## Writing a strategy

```python
from typing import ClassVar

from apilot import BarData, Strategy


class Trend(Strategy):
    factors: ClassVar[dict[str, str]] = {"trend": "close / mean(close, 50) - 1"}

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.rebalance(
            {iid: 0.5 if bar.get("trend") > 0 else -0.5 for iid, bar in bars.items()}
        )
```

- `factors` are expressions computed over the whole history before the backtest starts; read them with `bar.get(name)` or `self.get_values(name, n, instrument_id)`. `mean`, `std`, `min` and `max` use the bars there are until the window fills: on an instrument's third bar, `mean(close, 50)` averages three. The other window functions are null until then. Rows before `start` only feed factors and `get_values`, so give a backtest the history its windows need. Operators: `delay`, `delta`, `mean`, `std`, `sum`, `min`, `max`, `product`, `quantile`, `rank_ts`, `idxmax`, `idxmin`, `decay_linear`, `slope`, `rsquare`, `resi`, `corr`, `cov`, `rsi`, `atr`, `rank_cs`, `pct_cs`, `mean_cs`, `std_cs`, `scale`, `minimum`, `maximum`, `pow`, `log`, `abs`, `sign`, `where`.
- `on_data` receives every instrument's bar at one time. `rebalance` sets the whole portfolio as weights of equity (notional, negative is short); instruments left out are closed. Call it once per bar.
- The strategy source runs from the top on every bar, so nothing stored on `self`, the class or the module survives to the next bar. Derive state from `get_values` and `get_pos`. Backtest and live trading behave the same way.

## What a backtest assumes

- Orders fill at the bar's close, with no slippage. Every fill pays `friction_rate` of its notional (default `0.0003`, one side) for fees and slippage together; set it to your real cost.
- Perpetuals pay or receive funding every bar: the bar's mean hourly `funding_rate` times the hours held. Longs pay when it is positive.
- Gross exposure is capped at 5× equity, and each leg posts notional ÷ its leverage as margin. A leg at 1× is closed once its margin is lost. Perpetuals above 1× share one cross margin and are all closed when equity falls below maintenance (notional ÷ (2 × leverage)). Only the close is checked.
- Trades smaller than $10 are skipped, as Hyperliquid rejects them; closing a position to zero always goes through.
- Factors and `get_values` can look back at most 366 bars, the history live trading loads.

## Bringing your own data

A backtest reads a `Bars` table: one row per instrument per bar.

| Column | |
| :--- | :--- |
| `datetime` | Bar open time, naive UTC |
| `instrument_id` | `BTC-USDC-PERP`, `ETH-USDC-SPOT`, `AAPL-USD-STOCK` |
| `open`, `high`, `low`, `close`, `volume` | `close` is required |
| `funding_rate` | Hyperliquid hourly funding rate, mean within the bar; null where there is none |
| `binance_funding_rate` | Binance funding, sum within the bar; null where there is none |

Both funding columns must be there, even if all null. Wrap the table as `Bars(df, delisted_at={}, leverage={...})` with a leverage for every instrument (1 for spot and stocks), then build `MarketGrid(bars, instruments, interval, Strategy.factors)` and run `BacktestEngine(grid, Strategy, start=...)`, as the quickstart does.

## Reading the files

`load_bars` adjusts stock prices for splits, not for dividends. To read the files yourself, start from [`index.json`](https://data.alphapilot.tech/index.json): it lists every file, at `https://data.alphapilot.tech/{path}/{period}.parquet`, or `{path}.parquet` for a table without periods. In the files, rows are keyed by `coin`, not `instrument_id`, and stock prices are not adjusted; the split ratios are in `splits/us` and `splits/cn`. For A shares, `splits/cn` also covers bonus shares and rights issues: a rights issue is recorded as the price adjustment ratio at the ex-rights date, not the growth in share count, because the new shares were paid for. In the time-ordered tables other than candles and funding (indices, Treasury yields, fundamentals and the like), `datetime` is when a row becomes usable, not the day it describes: that day is in `trade_date` or `end_date`.

Corrections to published data are listed in the [data changelog](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md) (in Chinese). If something is wrong or missing, [open an issue](https://github.com/AlphaPilotHQ/apilot/issues).

## Development

apilot is developed in our private monorepo and synced here on every merge; pull requests are merged there first.

## Credits

The built-in factor groups are written in apilot's own expression language after published formulas: Bali after *101 Formulaic Alphas* (Kakushadze, 2015), Nara and Namtso after Alpha158 and Alpha360 in [Microsoft Qlib](https://github.com/microsoft/qlib) (MIT).

## License

[Apache-2.0](LICENSE). Releases 0.1.x on PyPI were published under MIT.
