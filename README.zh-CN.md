<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-dark.svg">
  <img alt="AlphaPilot" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-light.svg" width="150">
</picture>

**免费金融数据，开源量化引擎，从研究到实盘。**<br>
加密货币、美股、A 股，含退市标的。

[![PyPI](https://img.shields.io/pypi/v/apilot)](https://pypi.org/project/apilot/)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-blue)](https://pypi.org/project/apilot/)
[![Tests](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml/badge.svg)](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml)
[![License](https://img.shields.io/pypi/l/apilot)](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)

[官网](https://www.alphapilot.tech) · [数据目录](https://www.alphapilot.tech/zh-CN/data) · [English](https://github.com/AlphaPilotHQ/apilot/blob/main/README.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-dark.png">
  <img alt="标普 500 等权，2016 年起：用今天的成分股年化 15.7%，用当天的成分股年化 10.1%" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-light.png">
</picture>

用今天的标普 500 名单回测 2016 年以来的等权组合，年化收益是 **15.7%**。改用每次调仓时的成分股，算上后来被剔除或退市的股票，年化降到 **10.1%**。两组都不含分红。[复现这组回测](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/survivorship_bias.py)

## 免费金融数据

**无需注册，无需 API Key。** AlphaPilot 用于回测和实盘的数据，你也可以免费下载。

- **退市标的也能查。** 包含约 9,600 个已退市的美股和 ETF 代码、260 只退市 A 股、180 个已下架的永续合约。
- **按历史成分选股。** 查询任意交易日的标普 500、纳斯达克 100、沪深 300、中证 500 和中证 1000 成分股。
- **财报区分报告期和披露时间。** 英伟达的财季在 2025 年 4 月 27 日结束，季报却到 5 月 28 日才提交给 SEC。按披露时间筛选，4 月的回测就不会提前用到这份季报。

| 市场 | 覆盖规模 | 数据起始 | 主要数据 |
| :--- | ---: | :--- | :--- |
| 美股及 ETF | 约 22,900 个代码 | 2016 | 日线、小时线、拆股、分红、业绩公告、内部人交易，SEC 财报可追溯至 2009 年 |
| A 股 | 约 5,500 只 | 2015 | 沪深日线、财报、分红送转、融资融券 |
| 加密货币 | 约 700 个永续合约 | 2020 | Binance、Hyperliquid 行情（日线、小时线）、资金费率、持仓量、现货成交量 |
| 美国宏观 | — | 2015 | 国债收益率、经济指标 |

```bash
pip install apilot
```

```python
import apilot as ap

# 英伟达日线，已按拆股调整
bars = ap.load_bars("NVDA-USD-STOCK", "1d", start="2025-01-01").df

# 英伟达 2025 年提交的 SEC 财报，含报告期末（end）和披露时间（available）
financials = ap.load_table("us", "financials", symbols=["NVDA"], years=[2025])
```

**不用 apilot 也能直接下载 Parquet 文件**，用 DuckDB、Polars 或 R 分析。例如：[2025 年美股日线](https://data.alphapilot.tech/kline/1d/us/2025.parquet)（未复权）。

[数据目录](https://www.alphapilot.tech/zh-CN/data) · [文件索引](https://data.alphapilot.tech/index.json) · [文件格式](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.zh-CN.md#data) · [数据更新记录](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md) · [反馈数据问题](https://github.com/AlphaPilotHQ/apilot/issues)

## 策略回测

[第一个策略](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/quickstart.py)：BTC 收盘价高于 50 日均线时做多，否则做空。建仓后只在方向改变时交易。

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

[策略写法、因子算子与回测规则](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.zh-CN.md)

### 海龟交易法则：只做 BTC，还是交易 50 个币？

2020 年 8 月至 2026 年 12 月，只做 BTC 的累计收益为 **179%**。每天按过去 30 天成交额选出前 50 个币，沿用同一套规则，累计收益为 **542%**。后者的平均敞口约为前者的 2.7 倍。

![海龟策略在 BTC 和成交额前 50 个币上的净值与回撤](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/turtle.png)

[源码](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb) · [在 Colab 运行](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb) · [BTC 回测报告](https://www.alphapilot.tech/backtest/x5xziurv31) · [前 50 币种回测报告](https://www.alphapilot.tech/backtest/umn7vsduer)

### A 股轮动：1 元变 26 元，有多少靠的是事后选股？

用 2026 年挑出的 20 只消费和科技龙头股，从 2016 年起每周轮动，1 元变成了 **26 元**。换成每个调仓日的沪深 300 成分股，同样的规则让 1 元变成了 **1.18 元**。

![周轮动策略期末净值：事后挑选的龙头股为 26，历史沪深 300 成分股为 1.18](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/consumer_tech.png)

[源码](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/consumer_tech.ipynb) · [在 Colab 运行](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/consumer_tech.ipynb) · [龙头股回测报告](https://www.alphapilot.tech/backtest/xekjdkann5)

## 用 AI 研究策略，实盘交易

[AlphaPilot](https://www.alphapilot.tech/zh-CN) 是基于 apilot 构建的 AI 量化交易平台。直接用自然语言描述交易想法：

> 每周选出过去 30 天平均资金费率最低的 10 个币，等权做多。扣除交易成本、计入资金费后，能跑赢持有比特币吗？

AI 会获取数据、编写策略、执行回测并分析结果。你可以继续追问、检验因子、训练模型，或让 AI 修改策略再跑一次。

对支持实盘的策略，你可以从回测报告直接在 Hyperliquid 上启动自动交易。你也可以公开策略，或在策略广场根据实盘收益选择跟单。

[访问 AlphaPilot](https://www.alphapilot.tech/zh-CN) · [接入 Claude Code、Codex 等 AI 助手](https://www.alphapilot.tech/zh-CN/agent-setup)

## 参与贡献

见 [CONTRIBUTING.md](https://github.com/AlphaPilotHQ/apilot/blob/main/CONTRIBUTING.md)。

## 致谢

内置因子组按公开发表的公式，用 apilot 自己的表达式语言写成：Bali 源自《101 Formulaic Alphas》（Kakushadze，2015），Nara 和 Namtso 源自 [Microsoft Qlib](https://github.com/microsoft/qlib)（MIT）的 Alpha158 和 Alpha360。

[![Sponsored by E2B for Startups](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

## 许可证

[Apache-2.0](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)。
