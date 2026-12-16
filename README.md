# apilot

English | [中文](https://github.com/AlphaPilotHQ/apilot/blob/main/README.zh-CN.md)

[![SPONSORED BY E2B FOR STARTUPS](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

The strategy, backtest and factor engine behind [AlphaPilot](https://www.alphapilot.tech). The backtests, factor tests and live runs on AlphaPilot run this code. It is developed in our private monorepo and synced here on every merge; pull requests are merged there first.

## Quickstart

Python 3.13 or later.

```bash
pip install apilot
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
python examples/quickstart.py
```

[`examples/quickstart.py`](examples/quickstart.py) downloads BTC daily candles and hourly funding from Hyperliquid's public API (no account, no key) and backtests a 50-day trend strategy over 2025:

```text
  total_return: 0.072
 annual_return: 0.0792
  max_drawdown: 0.2517
  sharpe_ratio: 0.39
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

- `factors` are expressions computed over the whole history before the backtest starts; read them with `bar.get(name)` or `self.get_values(name, n, instrument_id)`. Operators: `delay`, `delta`, `mean`, `std`, `sum`, `min`, `max`, `product`, `quantile`, `rank_ts`, `idxmax`, `idxmin`, `decay_linear`, `slope`, `rsquare`, `resi`, `corr`, `cov`, `rsi`, `atr`, `rank_cs`, `pct_cs`, `mean_cs`, `std_cs`, `scale`, `minimum`, `maximum`, `pow`, `log`, `abs`, `sign`, `where`.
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

Wrap it as `Bars(df, delisted_at={}, leverage={...})`, then build `MarketGrid(bars, instruments, interval, Strategy.factors)` and run `BacktestEngine(grid, Strategy, start=...)`, as the quickstart does.

`load_backtest_bars` and the other loaders read AlphaPilot's own market data (crypto, US and China stocks, fundamentals), which is not public. To use it, run your research on [AlphaPilot](https://www.alphapilot.tech), or from Claude Code and Codex with the [AlphaPilot plugin](https://github.com/AlphaPilotHQ/alphapilot-plugin).

## Credits

The built-in factor groups are written in apilot's own expression language after published formulas: Bali after *101 Formulaic Alphas* (Kakushadze, 2015), Nara and Namtso after Alpha158 and Alpha360 in [Microsoft Qlib](https://github.com/microsoft/qlib) (MIT).

## License

[Apache-2.0](LICENSE). Releases 0.1.x on PyPI were published under MIT.
