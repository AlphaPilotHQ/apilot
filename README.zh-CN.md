<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-dark.svg">
  <img alt="AlphaPilot" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/logo-light.svg" width="150">
</picture>

**免费金融数据，开源量化引擎，从研究到实盘。**<br>
加密货币、美股、A 股，含退市标的。

[![PyPI](https://img.shields.io/pypi/v/apilot)](https://pypi.org/project/apilot/)
[![Python](https://img.shields.io/pypi/pyversions/apilot)](https://pypi.org/project/apilot/)
[![Tests](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml/badge.svg)](https://github.com/AlphaPilotHQ/apilot/actions/workflows/tests.yml)
[![License](https://img.shields.io/pypi/l/apilot)](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)

[官网](https://www.alphapilot.tech) · [数据目录](https://www.alphapilot.tech/zh-CN/data) · [English](https://github.com/AlphaPilotHQ/apilot/blob/main/README.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-dark.png">
  <img alt="标普 500 等权，2016 年起：用今天的成分股年化 15.7%，用当天的成分股年化 10.1%" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-light.png">
</picture>

拿今天的标普 500 从 2016 年回测，等于在 2016 年就挑中了后来胜出的公司。只有用当天的成分股、算上后来退市的，得到的才是当时真能赚到的收益。[`examples/survivorship_bias.py`](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/survivorship_bias.py) 大约两分钟就能复现图里的数字。

## 免费数据

```bash
pip install apilot
```

```python
import apilot as ap

# 日线，按拆股调整，读到昨天
bars = ap.load_bars("NVDA-USD-STOCK", "1d", start="2016-01-01").df

# 英伟达 SEC 申报文件里的每个数字，带公开的时间
financials = ap.load_table("us", "financials", symbols=["NVDA"])
```

不用注册，不用 key：加载函数直接从 `https://data.alphapilot.tech` 读 Parquet 文件，和 AlphaPilot 自己的回测、实盘用的是同一份数据。读过的文件存在 `~/.cache/apilot`，每次读都和服务器核对一遍，再跑只下载变了的；`APILOT_CACHE_DIR` 换位置，设成空就不存。

| | 起始 | |
| :--- | :--- | :--- |
| 加密货币 | 2020 | Binance、Hyperliquid 约 700 个永续合约，其中约 180 个已退市。小时线和日线、资金费、未平仓量、现货成交量 |
| 美股和 ETF | 2016 | 约 22,900 个代码，其中约 9,600 个已退市。日线和小时线、拆股、分红、业绩公告、内部人交易、按天的标普 500 和纳斯达克 100 成分。财报从 2009 年起取自 SEC 申报文件 |
| A 股 | 2015 | 沪深两所约 5,500 只股票，其中约 260 只已退市。日线、送转和分红、融资融券、按天的沪深 300、中证 500、中证 1000 成分。财报取自定期报告 |
| 美国宏观 | 2015 | 国债收益率和经济数据 |

K 线、资金费之外的表都记着每一行是什么时候可以拿到的，回测只看得到当时已经知道的东西。全部的表列在[数据目录](https://www.alphapilot.tech/zh-CN/data)里。

## 回测策略

```bash
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
python examples/quickstart.py
```

[`examples/quickstart.py`](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/quickstart.py) 回测一个 BTC 50 日均线趋势策略在 2025 年的表现。策略写成一个类：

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

- `factors` 是因子表达式，回测开始前在整段历史上算好，用 `bar.get(name)` 或 `self.get_values(name, n, instrument_id)` 读取。窗口还没填满时，`mean`、`std`、`min`、`max` 用已有的几根算：标的的第三根 bar 上，`mean(close, 50)` 是三根的均值；其余窗口函数在填满之前为空。`start` 之前的行只用来算因子和 `get_values`，回测要在前面留够窗口需要的历史。可用算子：`delay`、`delta`、`mean`、`std`、`sum`、`min`、`max`、`product`、`quantile`、`rank_ts`、`idxmax`、`idxmin`、`decay_linear`、`slope`、`rsquare`、`resi`、`corr`、`cov`、`rsi`、`atr`、`rank_cs`、`pct_cs`、`mean_cs`、`std_cs`、`scale`、`minimum`、`maximum`、`pow`、`log`、`abs`、`sign`、`where`。
- `on_data` 一次收到同一时刻全部标的的 bar；用 `sp500` 这类池子时，是当天的成分股。`rebalance` 用占权益的权重声明整个组合（按名义额，负数做空），没写进去的标的会被平掉。每根 bar 只调用一次。
- 每根 bar 都把策略源码从头执行一遍，存在 `self`、类或模块上的值带不到下一根 bar。跨 bar 的状态从 `get_values` 和 `get_pos` 推出来。回测和实盘的行为一致。

[`examples/turtle.ipynb`](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb) 用 1983 年海龟交易法的原版规则，从 2020 年跑到 2026 年，一次只做 BTC，一次做每天成交额最大的 50 个币：规则一样，只换市场。

[`examples/consumer_tech.ipynb`](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/consumer_tech.ipynb) 在今天挑出的 20 只消费、科技龙头里每周轮动，再把同一套规则用在每天的沪深 300 成分股上：看一个回测里有多少是事后挑出来的。

### 回测的假设

- 按 bar 的收盘价成交，不单独模拟滑点。每笔成交按名义额扣 `friction_rate`（默认 `0.0003`，单边），手续费和滑点都算在里面，请按你的真实成本设置。
- 永续合约每根 bar 结算资金费：bar 内每小时 `funding_rate` 的均值乘以持有的小时数。费率为正时多头付钱。
- 总仓位不超过权益的 5 倍，每条腿押的保证金是名义额 ÷ 杠杆。1 倍杠杆的腿亏完自己的保证金就平仓。杠杆大于 1 的永续合约共用一份全仓保证金，权益低于维持保证金（名义额 ÷ (2 × 杠杆)）时全部平仓。只看收盘价。
- 不到 10 美元的调仓会跳过，因为 Hyperliquid 会拒单；平仓到零不受此限。
- 因子和 `get_values` 最多回看 366 根 bar，和实盘加载的历史一样长。

### 接自己的数据

回测读一张 `Bars` 表，每个标的每根 bar 一行。

| 列 | |
| :--- | :--- |
| `datetime` | bar 的开始时间，不带时区的 UTC |
| `instrument_id` | `BTC-USDC-PERP`、`ETH-USDC-SPOT`、`AAPL-USD-STOCK` |
| `open`、`high`、`low`、`close`、`volume` | `close` 必填 |
| `funding_rate` | Hyperliquid 每小时资金费率在 bar 内的均值，没有就留空 |
| `binance_funding_rate` | Binance 资金费在 bar 内的合计，没有就留空 |

两个资金费列都要有，可以全空。用 `Bars(df, delisted_at={}, leverage={...})` 包起来，每个标的都要给杠杆（现货和股票填 1），再建 `MarketGrid(bars, instruments, interval, Strategy.factors)`，运行 `BacktestEngine(grid, Strategy, start=...)`，写法见快速开始的示例。

## 直接读文件

`load_bars` 读出的股票价格按拆股、送转调整过，没按分红调整。要自己读文件，从 [`index.json`](https://data.alphapilot.tech/index.json) 开始：它列出了每个文件，地址是 `https://data.alphapilot.tech/{path}/{period}.parquet`，不分期的表是 `{path}.parquet`。文件里每行按 `coin` 标，不是 `instrument_id`；股票价格未复权，拆股、送转比例在 `splits/us`、`splits/cn` 里。A 股的配股也记在 `splits/cn`：记的是除权日价格的复权比例，不是股数的倍数，因为配到的股是股东另外掏钱买的。K 线、资金费之外按时间排的表（指数、国债、财报指标等），`datetime` 是这一行从什么时候起可以用，不是它说的那一天：说的是哪一天看 `trade_date`、`end_date`。

已发布的数据有更正时，记在[数据改动记录](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md)里。数据错了或缺了，请[提 issue](https://github.com/AlphaPilotHQ/apilot/issues)。

## 在 AlphaPilot 上运行

[AlphaPilot](https://www.alphapilot.tech) 用这套引擎和这份数据替你跑：

- **让你的 agent 做研究。** 把 Claude Code、Codex 等 agent 接上 AlphaPilot（[接入](https://www.alphapilot.tech/zh-CN/agent-setup)），它就能在 AlphaPilot 的沙箱里检验因子、训练模型、回测策略。
- **开实盘。** 在回测报告页把它作为策略在 Hyperliquid 上开实盘，跑的是同一份代码。
- **公开。** 把策略公开，别人可以用自己的资金跟单。

## 参与贡献

见 [CONTRIBUTING.md](https://github.com/AlphaPilotHQ/apilot/blob/main/CONTRIBUTING.md)。

## 致谢

内置因子组按公开发表的公式，用 apilot 自己的表达式语言写成：Bali 源自《101 Formulaic Alphas》（Kakushadze，2015），Nara 和 Namtso 源自 [Microsoft Qlib](https://github.com/microsoft/qlib)（MIT）的 Alpha158 和 Alpha360。

[![Sponsored by E2B for Startups](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

## 许可证

[Apache-2.0](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)。PyPI 上的 0.1.x 版本以 MIT 发布。
