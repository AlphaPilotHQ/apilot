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

[Website](https://www.alphapilot.tech) · [Data catalog](https://www.alphapilot.tech/data) · [中文](https://github.com/AlphaPilotHQ/apilot/blob/main/README.zh-CN.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-dark.png">
  <img alt="Equal-weight S&P 500 from 2016: 15.7% a year on today's members, 10.1% on the members of each day" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-light.png">
</picture>

An equal-weight S&P 500 portfolio starting in 2016 returned **15.7% a year** using today's constituents. With the constituents at each rebalance, including stocks later dropped or delisted, it returned **10.1%**. Both figures exclude dividends. [Reproduce the comparison](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/survivorship_bias.py)

## Free financial data

**No account or API key required.** Download the same data AlphaPilot uses for backtests and live trading.

- **Delisted assets included.** About 9,600 delisted US stock and ETF tickers, 260 delisted Chinese stocks and 180 delisted perpetual contracts.
- **Historical index constituents.** Look up the members of the S&P 500, Nasdaq-100, CSI 300, CSI 500 and CSI 1000 on any trading day in the dataset.
- **Filing dates alongside reporting periods.** NVIDIA's quarter ended on April 27, 2025, but it filed its 10-Q on May 28. Filter by filing time to keep that report out of an April backtest.

| Market | Approx. coverage | From | Highlights |
| :--- | ---: | :--- | :--- |
| US stocks and ETFs | 22,900 tickers | 2016 | Daily and hourly prices, splits, dividends, earnings, insider trades. SEC financials go back to 2009 |
| China A-shares | 5,500 stocks | 2015 | Shanghai and Shenzhen daily prices, financials, dividends, splits, margin trading |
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

**You can also download Parquet files without apilot** and analyze them with DuckDB, Polars or R. Try [US daily prices for 2025](https://data.alphapilot.tech/kline/1d/us/2025.parquet) (unadjusted).

[Data catalog](https://www.alphapilot.tech/data) · [File index](https://data.alphapilot.tech/index.json) · [File format](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.md#data) · [Data changelog](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md) · [Report a data issue](https://github.com/AlphaPilotHQ/apilot/issues)

## Backtest a strategy

[Start with Bitcoin](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/quickstart.py): go long when the close is above the 50-day moving average and short otherwise. After entry, trade only when the signal changes direction.

```python
from typing import ClassVar

from apilot import BarData, Strategy

INSTRUMENT = "BTC-USD-PERP"


class Trend(Strategy):
    factors: ClassVar[dict[str, str]] = {"trend": "close / mean(close, 50) - 1"}

    def on_data(self, bars: dict[str, BarData]) -> None:
        target = 1.0 if bars[INSTRUMENT].get("trend") > 0 else -1.0
        if self.get_pos(INSTRUMENT) * target <= 0:
            self.rebalance({INSTRUMENT: target})
```

```bash
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
python examples/quickstart.py
```

[Writing strategies, factor operators and backtest assumptions](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.md)

### Turtle trading: Bitcoin alone or the 50 most traded coins?

From August 2020 to December 2026, the Turtle rules returned **179%** on Bitcoin alone. The same rules returned **542%** on the top 50 coins by trailing 30-day trading volume, ranked daily. The 50-coin portfolio had about 2.7 times the average exposure of the Bitcoin-only portfolio.

![Turtle strategy returns and drawdowns on Bitcoin and the 50 most traded coins](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/turtle.png)

[Notebook](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb) · [Run in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb) · [Bitcoin report](https://www.alphapilot.tech/backtest/x5xziurv31) · [Top 50 report](https://www.alphapilot.tech/backtest/umn7vsduer)

### A 26-fold return on Chinese stocks: how much was hindsight?

A weekly rotation starting in 2016 turned 1 yuan into **26 yuan** on 20 consumer and tech leaders picked in 2026. With the CSI 300 constituents at each rebalance, the same rules turned 1 yuan into **1.18 yuan**.

![Weekly rotation: 1 yuan grew to 26 on handpicked stocks and 1.18 on historical CSI 300 constituents](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/consumer_tech.png)

[Notebook](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/consumer_tech.ipynb) · [Run in Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/consumer_tech.ipynb) · [20-stock report](https://www.alphapilot.tech/backtest/xekjdkann5)

## Research with AI and trade live

[AlphaPilot](https://www.alphapilot.tech) is an AI trading platform built on apilot. Describe a strategy in plain language:

> Every week, buy equal weights of the 10 coins with the lowest average funding rates over the past 30 days. After trading costs and funding payments, does this beat holding Bitcoin?

The AI loads the data, writes the strategy, runs the backtest and analyzes the results. Ask follow-up questions, test a factor, train a model or change the rules and run it again.

For supported strategies, start automated trading on Hyperliquid directly from the backtest report. You can also publish your strategy or choose others to follow based on their live performance.

[Try AlphaPilot](https://www.alphapilot.tech) · [Connect Claude Code, Codex or another AI agent](https://www.alphapilot.tech/agent-setup)

## Contributing

See [CONTRIBUTING.md](https://github.com/AlphaPilotHQ/apilot/blob/main/CONTRIBUTING.md).

## Credits

The built-in factor groups are written in apilot's own expression language after published formulas: Bali after *101 Formulaic Alphas* (Kakushadze, 2015), Nara and Namtso after Alpha158 and Alpha360 in [Microsoft Qlib](https://github.com/microsoft/qlib) (MIT).

[![Sponsored by E2B for Startups](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

## License

[Apache-2.0](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE).
