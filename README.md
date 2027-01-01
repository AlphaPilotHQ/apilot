<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-dark.svg">
  <img alt="AlphaPilot" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-light.svg" width="150">
</picture>

**Open-source quant trading engine with free financial data.**<br>
Crypto, US and China stocks, delisted ones included, from research to live trading.

[![PyPI](https://img.shields.io/pypi/v/apilot)](https://pypi.org/project/apilot/)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-blue)](https://pypi.org/project/apilot/)
[![Tests](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml/badge.svg)](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml)
[![License](https://img.shields.io/pypi/l/apilot)](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)
[![Discord](https://img.shields.io/badge/Discord-join%20chat-5865F2?logo=discord&logoColor=white)](https://discord.gg/XjJPFvp2eU)

[Backtest with AI](https://www.alphapilot.tech?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [Data catalog](https://www.alphapilot.tech/data?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [MCP setup](https://www.alphapilot.tech/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [中文](https://github.com/AlphaPilotHQ/apilot/blob/main/README.zh-CN.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-dark.png">
  <img alt="Equal-weight S&P 500 from 2016: 17.8% a year on today's members, 12.3% on the members of each day" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-light.png">
</picture>

An equal-weight S&P 500 portfolio starting in 2016 returned **17.8% a year** using today's constituents. With the constituents at each rebalance, including stocks later dropped or delisted, it returned **12.3%**. Both figures include dividends. [Reproduce the comparison](https://github.com/AlphaPilotHQ/apilot/blob/main/research/survivorship_bias.py)

## Free financial data

**No account or API key required.** Download the same data AlphaPilot uses for backtests and live trading.

- **Delisted assets included.** About 9,600 delisted US stock and ETF tickers, 390 delisted Chinese stocks and ETFs, and 180 delisted perpetual contracts.
- **Historical index constituents.** Look up the members of the S&P 500, Nasdaq-100, CSI 300, CSI 500 and CSI 1000 on any trading day in the dataset.
- **Filing dates alongside reporting periods.** NVIDIA's quarter ended on April 27, 2025, but it filed its 10-Q on May 28. Filter by filing time to keep that report out of an April backtest.

| Market | Approx. coverage | From | Highlights |
| :--- | ---: | :--- | :--- |
| US stocks and ETFs | 22,900 tickers | 2016 | Daily and hourly prices, splits, dividends, earnings, insider trades. SEC financials go back to 2009 |
| China A-shares and ETFs | 7,400 tickers | 2015 | Shanghai and Shenzhen daily prices, dividends and splits, plus financials and margin trading for stocks |
| Crypto | 700 perpetuals | 2020 | Daily and hourly prices from Binance and Hyperliquid, funding, open interest, spot volume |
| US macro | — | 2015 | Treasury yields and economic releases |

```bash
pip install apilot
```

```python
import apilot as ap

# NVIDIA daily prices, adjusted for splits
bars = ap.load_bars("NVDA-USD-STOCK", "1d", start="2025-01-01").df

# NVIDIA filings from 2025, with period end (end) and filing time (available)
financials = ap.load_table("us", "financials", symbols=["NVDA"], years=[2025])
```

`load_bars` takes an instrument id: symbol, quote currency and type.

| Market | Instrument id |
| :--- | :--- |
| US stocks and ETFs | `NVDA-USD-STOCK` |
| China A-shares | `600519.SH-CNY-STOCK` (Shanghai), `000858.SZ-CNY-STOCK` (Shenzhen) |
| Crypto perpetuals | `BTC-USD-PERP` |

`load_table` takes the symbol alone, such as `NVDA` or `600519.SH`. To find a stock's symbol by company name (Chinese names for A-shares):

```python
import polars as pl

stocks = ap.load_table("us", "profile")  # "cn" for A-shares
stocks.filter(pl.col("companyName").str.contains("NVIDIA"))
```

**You can also download Parquet files without apilot** and analyze them with DuckDB, Polars or R. Try [US daily prices for 2025](https://data.alphapilot.tech/kline/1d/us/2025.parquet) (unadjusted).

[Data catalog](https://www.alphapilot.tech/data?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [File index](https://data.alphapilot.tech/index.json) · [File format](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.md#data) · [Known data gaps (Chinese)](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_KNOWN_ISSUES.zh-CN.md) · [Data changelog](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md) · [Report a data issue](https://github.com/AlphaPilotHQ/apilot/issues)

## Crypto: build a long/short portfolio with LightGBM

Test a breakout signal, use LightGBM to predict how perpetual contracts will rank by return over the next 7 days, then backtest a weekly long/short portfolio.

[Full Python example](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/crypto_ml.py) · [Strategy and backtest reference](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.md)

```bash
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
pip install "apilot[training]"
python examples/crypto_ml.py
```

apilot does not include charts. Click any screenshot to explore the interactive report on AlphaPilot, or [connect your AI agent via MCP](https://www.alphapilot.tech/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) to run your own research.

### 1. Test a breakout factor

Each day, select the top half of perpetual contracts by trailing 30-day average dollar volume (`all_top50pct`). From 2021 through 2024, the close relative to the previous 20-day high had a mean **Rank IC of 0.031** with returns over the next 7 days.

```python
breakout = "close / delay(max(high, 20), 1) - 1"
(signal,) = factor_test(
    **research, factors={"breakout": breakout}, periods=[1, 3, 7, 14], models={}
)
```

[![Breakout Rank IC, quantile returns and long-short NAV after costs](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/breakout.png)](https://www.alphapilot.tech/factor/2mrxsc3iqg?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

[View the full factor report ↗](https://www.alphapilot.tech/factor/2mrxsc3iqg?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

### 2. Combine 11 factors with LightGBM

Trading volume can rise because there are more trades or because each trade is larger. Divide total dollar volume over the past 7 days by the number of trades. Combine this average trade size with breakout, taker buying, changes in open interest, funding rates and other signals.

Use the last 20% of dates for validation and early stopping. The model achieved a mean validation Rank IC of **0.084**. Freeze the model and wait until the final 7-day return is known before starting the backtest.

```python
trained = train_model(
    **research, algorithm="lightgbm", horizon=7, groups=[], factors=features
)
```

[![LightGBM training window, importance of all 11 features and validation Rank IC](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/lightgbm.png)](https://www.alphapilot.tech/factor/y2ppy0s06k?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

[View the full model training report ↗](https://www.alphapilot.tech/factor/y2ppy0s06k?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

### 3. Backtest the portfolio

Each week, keep contracts at or below the median 20-day volatility. Buy the top fifth by model score and short the bottom fifth.

```python
factors = {"score": "predict('m_crypto')", "risk": features["risk"]}
models = {"m_crypto": model}
```

Each side targets 100% of equity (2× gross exposure). Weight each side by inverse volatility, flooring daily volatility at 2% for sizing.

From January 8, 2025 through November 30, 2026, the Monday portfolio returned **117.42%** with an **18.51%** maximum drawdown, including funding and 3 bps per trade. The rebalance day matters a lot: across the seven weekdays, returns ran from **−4%** (Wednesday) to **+201%** (Sunday), with a median of +108%.

[![Monday backtest with returns, exposure, monthly returns and trades](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/portfolio.png)](https://www.alphapilot.tech/backtest/h6er8cykmf?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

[View the full backtest report ↗](https://www.alphapilot.tech/backtest/h6er8cykmf?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en)

## Trade live from your own account

One more function call trades a backtested strategy class on Hyperliquid or Binance perpetuals. The process stays up and rebalances after each bar closes. Prices come from the same free data, and your keys never leave your machine.

```bash
pip install "apilot[hyperliquid]"
```

```python
import logging
import os

import apilot as ap

logging.basicConfig(level=logging.INFO)  # print every decision and fill


class Momentum(ap.Strategy):
    factors = {"mom": "close / delay(close, 20) - 1"}

    def on_data(self, bars):
        ranked = sorted(bars, key=lambda i: bars[i].get("mom"))
        self.rebalance({ranked[-1]: 1.0})  # all in on the best 20-day return


key = ap.HyperliquidKey(os.environ["HYPERLIQUID_KEY"])  # private key of an API wallet
# key = ap.BinanceKey(os.environ["BINANCE_KEY"], os.environ["BINANCE_SECRET"])
ap.trade(Momentum, "BTC-USD-PERP,ETH-USD-PERP,SOL-USD-PERP", "1d", key)
```

- **Give the strategy its own account.** A rebalance closes every position the strategy does not target. `trade` refuses to start on an account that already holds positions; pass `resume=True` to pick up after a restart.
- **Both venues need a unified account** (Portfolio Margin on Binance). Give the Binance API key Portfolio Margin trading permission, restrict it to your IP, and leave withdrawals off.
- **It rebalances on the last closed bar as soon as it starts, restarts included.** Strategies that set target weights are unaffected; one that adds to its current position every bar adds once more.
- **Stopping the process leaves positions open.**

## More examples

- **[Risk parity & volatility targeting (SPY + Gold)](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/risk_parity.ipynb)** ([Open in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/risk_parity.ipynb)) — A 2017–2026 comparison of 100% SPY (+275.1%, -33.8% drawdown), 60/40 SPY + TLT (+119.9%, 0.75 Sharpe), SPY + GLD 1.0× risk parity (+247.4%, -19.2% drawdown), and 15% target volatility (**+394.0%** after 3M Treasury + 1% financing cost, 17.5% volatility, -29.4% drawdown).
- **[US insider purchases with a 20% position cap](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/insider_buying.ipynb)** ([Open in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/insider_buying.ipynb)) — Use Form 4 filings to identify consecutive purchases by multiple insiders, including at least one opportunistic buyer. Invest the balance in SPY. The backtest covers 2018-01-03 to 2026-12-18, including dividends and trading costs of 3 bps per side.

  | Portfolio | CAGR | Max drawdown | Sharpe ratio |
  | --- | ---: | ---: | ---: |
  | Insider buying strategy | **40.09%** | -47.34% | **1.13** |
  | Buy and hold SPY (benchmark) | 13.21% | -32.05% | 0.77 |

- **[Turtle trading on crypto](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb)** ([Open in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb)) — The 1983 rules from 2020 to 2026 on Bitcoin alone (+179%) versus the 50 most traded coins (+552%).

## Research

Original studies and replications with public data and runnable code.

- **[Calm continues, wild reverses](https://github.com/AlphaPilotHQ/apilot/blob/main/research/team_coin.ipynb)** ([Open in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/research/team_coin.ipynb)) — A Chinese broker's stock factor reported at 39.7% a year: 38.5% in our rerun, 28.1% since publication. The same rule is almost as accurate in crypto and fails in the S&P 500. Added to four classic factors, it lifts the Sharpe ratio from 0.98 to 1.12 after costs.
- **[China consumer & tech rotation](https://github.com/AlphaPilotHQ/apilot/blob/main/research/consumer_tech.ipynb)** ([Open in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/research/consumer_tech.ipynb)) — From 2016 to 2026, 18× on 20 hindsight-picked leaders versus 1.7× on the daily CSI 300 constituents.

## Research with AI and trade live

[AlphaPilot](https://www.alphapilot.tech?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) is an AI trading platform built on apilot. Describe a strategy in plain language:

> Use LightGBM to rank crypto returns over the next 7 days. Go long the highest scores and short the lowest. Test every weekly rebalance day. Are returns consistent after trading costs and funding?

The AI loads the data, writes the strategy, runs the backtest and analyzes the results. Ask follow-up questions, test a factor, train a model or change the rules and run it again.

For supported strategies, start automated trading on Hyperliquid directly from the backtest report. You can also publish your strategy or choose others to follow based on their live performance.

You can also connect Claude Code, Codex or another agent to the MCP server at `https://api.alphapilot.tech/mcp`.

[Try AlphaPilot](https://www.alphapilot.tech?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [Setup guide](https://www.alphapilot.tech/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_en) · [Agent plugin](https://github.com/AlphaPilotHQ/alphapilot-plugin)

## Community and contributing

Ask questions and discuss strategies on [Discord](https://discord.gg/XjJPFvp2eU). Report data errors and bugs in [GitHub issues](https://github.com/AlphaPilotHQ/apilot/issues). To contribute code, see [CONTRIBUTING.md](https://github.com/AlphaPilotHQ/apilot/blob/main/CONTRIBUTING.md).

## Credits

The built-in factor groups are written in apilot's own expression language after published formulas: Bali after *101 Formulaic Alphas* (Kakushadze, 2015), Nara and Namtso after Alpha158 and Alpha360 in [Microsoft Qlib](https://github.com/microsoft/qlib) (MIT).

[![Sponsored by E2B for Startups](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

## License

[Apache-2.0](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE).
