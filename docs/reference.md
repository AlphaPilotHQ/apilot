# apilot reference

[中文](reference.zh-CN.md) · [Back to README](../README.md)

## Strategies

- `on_data` receives bars for one timestamp. For a dynamic universe such as `sp500`, it receives only that day's constituents.
- Call `rebalance` at most once per `on_data` with the target weights for the entire portfolio. A weight is notional divided by equity. Negative weights mean short positions; stocks and spot are long only. Omitted positions are closed. Skip the call to leave positions unchanged.
- In backtests and live trading, the strategy source runs from scratch on every bar. State on `self`, the class or the module does not persist. Use `self.get_pos(instrument_id)` for the net position and `self.get_values(name, n, instrument_id)` for the last n values.

## Factors

Define expressions in `factors`. The engine computes them before the backtest. In `on_data`, use `bar.get(name)` to read the current value.

Rows before `start` supply history for factors and `get_values` but do not trigger trades. Use `load_backtest_bars` to load this history. Until a window fills, `mean`, `std`, `min` and `max` use the available bars; other window functions return null. For example, on the third bar, `mean(close, 50)` averages three closes.

Operators: `delay`, `delta`, `mean`, `std`, `sum`, `min`, `max`, `product`, `quantile`, `rank_ts`, `idxmax`, `idxmin`, `decay_linear`, `slope`, `rsquare`, `resi`, `corr`, `cov`, `rsi`, `atr`, `rank_cs`, `pct_cs`, `mean_cs`, `std_cs`, `scale`, `minimum`, `maximum`, `pow`, `log`, `abs`, `sign`, `where`.

## What a backtest assumes

- Orders fill at the signal bar's close. Every fill pays `friction_rate` of its notional (default `0.0003`, one side) for fees and slippage together; set it to your real cost.
- Perpetuals pay or receive funding every bar: the bar's mean hourly `funding_rate` times the hours held. Longs pay when it is positive.
- Gross exposure is capped at 5× equity, and each leg posts notional ÷ its leverage as margin. A leg at 1× is closed once its margin is lost. Perpetuals above 1× share one cross margin and are all closed when equity falls below maintenance (notional ÷ (2 × leverage)). Only the close is checked.
- Trades smaller than $10 are skipped, as Hyperliquid rejects them; closing a position to zero always goes through.
- Factors and `get_values` can look back at most 366 bars, the history live trading loads.

## Bringing your own data

A backtest reads a `Bars` table: one row per instrument per bar.

| Column | Meaning |
| :--- | :--- |
| `datetime` | Bar open time, naive UTC |
| `instrument_id` | `BTC-USD-PERP`, `UBTC-USDC-SPOT`, `AAPL-USD-STOCK` |
| `open`, `high`, `low`, `close`, `volume` | `close` is required |
| `funding_rate` | Hyperliquid hourly funding rate, mean within the bar; null where there is none |
| `binance_funding_rate` | Binance funding, sum within the bar; null where there is none |

Both funding columns must be there, even if all null. Wrap the table in `Bars(df, delisted_at={}, leverage=leverage)`, where `leverage` maps each instrument ID to its leverage (1 for spot and stocks). Use these bars instead of `load_backtest_bars(...)` in the [S&P 500 example](../examples/survivorship_bias.py).

## Data

The [file index](https://data.alphapilot.tech/index.json) lists paths and partitions under `series` and `tables`. Download files by path:

- Partitioned: `https://data.alphapilot.tech/{path}/{period}.parquet`, e.g. [US daily prices for 2025](https://data.alphapilot.tech/kline/1d/us/2025.parquet).
- Unpartitioned: `https://data.alphapilot.tech/{path}.parquet`, e.g. [US stock splits](https://data.alphapilot.tech/splits/us.parquet).

**Symbols and prices.** Raw price files use `coin` and contain unadjusted stock prices. `load_bars` returns `instrument_id` and adjusts prices using `splits/us` or `splits/cn`, excluding cash dividends. For A-shares, `splits/cn` also covers bonus shares and rights issues. Since shareholders pay for new shares in a rights issue, the ratio describes the price adjustment on the ex-rights date, not the increase in share count.

**Time.** For indices, Treasury yields, fundamentals and other supplemental series, `datetime` marks when a row becomes usable. The observation date is in `trade_date` or `end_date`. In the raw US financials table (`financials/us`), filter by filing time (`available`), not just the reporting period end (`end`).

**Earnings calendar.** The raw US earnings table (`earnings/us`) has only the announcement date (`date`), without the time of day or whether the report came before or after the open. Filtering by `date <= as_of` therefore sees an after-close report during that day's session. Use `ap.load_earnings("us")`: it keeps `date` and adds `available`, the next day at 00:00 UTC, which is when `events/1d/us` starts using the new `eps_surprise`. Filter by `available`, not `date`.

**Local cache.** Files are cached in `~/.cache/apilot`. Each read checks with the server and downloads only changed files. Set `APILOT_CACHE_DIR` to move the cache or set it to an empty string to disable caching.
