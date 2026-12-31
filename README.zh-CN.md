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
[![Discord](https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5%E8%AE%A8%E8%AE%BA-5865F2?logo=discord&logoColor=white)](https://discord.gg/XjJPFvp2eU)
[![微信](https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1-alin__ap-07C160?logo=wechat&logoColor=white)](#交流与贡献)

[AI 回测](https://www.alphapilot.tech/zh-CN?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [数据目录](https://www.alphapilot.tech/zh-CN/data?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [MCP 接入](https://www.alphapilot.tech/zh-CN/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [English](https://github.com/AlphaPilotHQ/apilot/blob/main/README.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-dark.png">
  <img alt="标普 500 等权，2016 年起：用今天的成分股年化 17.8%，用当天的成分股年化 12.3%" src="https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/survivorship-zh-light.png">
</picture>

用今天的标普 500 名单回测 2016 年以来的等权组合，年化收益是 **17.8%**。改用每次调仓时的成分股，算上后来被剔除或退市的股票，年化降到 **12.3%**。两组都含分红。[复现这组回测](https://github.com/AlphaPilotHQ/apilot/blob/main/research/survivorship_bias.py)

## 免费金融数据

**无需注册，无需 API Key。** AlphaPilot 用于回测和实盘的数据，你也可以免费下载。

- **退市标的也能查。** 包含约 9,600 个已退市的美股和 ETF 代码、390 只已退市的 A 股和 ETF、180 个已下架的永续合约。
- **按历史成分选股。** 查询任意交易日的标普 500、纳斯达克 100、沪深 300、中证 500 和中证 1000 成分股。
- **财报区分报告期和披露时间。** 英伟达的财季在 2025 年 4 月 27 日结束，季报却到 5 月 28 日才提交给 SEC。按披露时间筛选，4 月的回测就不会提前用到这份季报。

| 市场 | 覆盖规模 | 数据起始 | 主要数据 |
| :--- | ---: | :--- | :--- |
| 美股及 ETF | 约 22,900 个代码 | 2016 | 日线、小时线、拆股、分红、业绩公告、内部人交易，SEC 财报可追溯至 2009 年 |
| A 股及 ETF | 约 7,400 个代码 | 2015 | 沪深日线、分红、送转和份额拆分，股票另有财报、融资融券 |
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

`load_bars` 用标的 ID，写法是「代码-计价货币-类型」。

| 市场 | 标的 ID |
| :--- | :--- |
| 美股及 ETF | `NVDA-USD-STOCK` |
| A 股 | `600519.SH-CNY-STOCK`（沪市）、`000858.SZ-CNY-STOCK`（深市） |
| 加密永续合约 | `BTC-USD-PERP` |

`load_table` 只写代码，如 `NVDA`、`600519.SH`。不知道股票代码时，按公司名查：

```python
import polars as pl

stocks = ap.load_table("cn", "profile")  # 美股用 "us"，公司名是英文
stocks.filter(pl.col("companyName").str.contains("茅台"))
```

**不用 apilot 也能直接下载 Parquet 文件**，用 DuckDB、Polars 或 R 分析。例如：[2025 年美股日线](https://data.alphapilot.tech/kline/1d/us/2025.parquet)（未复权）。

[数据目录](https://www.alphapilot.tech/zh-CN/data?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [文件索引](https://data.alphapilot.tech/index.json) · [文件格式](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.zh-CN.md#data) · [已知缺口和口径](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_KNOWN_ISSUES.zh-CN.md) · [数据更新记录](https://github.com/AlphaPilotHQ/apilot/blob/main/DATA_CHANGELOG.md) · [源头数据里的错误](https://github.com/AlphaPilotHQ/apilot/blob/main/SOURCE_ERRORS.zh-CN.md) · [反馈数据问题](https://github.com/AlphaPilotHQ/apilot/issues)

## 加密货币多因子选币：用 LightGBM 构建多空组合

先检验突破因子，再用 LightGBM 预测永续合约未来 7 天的收益排名，最后回测一个每周调仓的多空组合。

[完整 Python 示例](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/crypto_ml.py) · [策略与回测参考](https://github.com/AlphaPilotHQ/apilot/blob/main/docs/reference.zh-CN.md)

```bash
git clone https://github.com/AlphaPilotHQ/apilot && cd apilot
pip install "apilot[training]"
python examples/crypto_ml.py
```

apilot 不内置图表。点击下方截图可在 AlphaPilot 查看交互式报告，也可以[通过 MCP 连接 AlphaPilot](https://www.alphapilot.tech/zh-CN/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)，让 AI 助手帮你检验策略。

### 1. 检验突破因子

每天按过去 30 天的日均成交额选取前 50% 的永续合约（`all_top50pct`）。2021–2024 年，收盘价相对前 20 天最高价的位置，与未来 7 天收益的平均 Rank IC 为 **0.031**。

```python
breakout = "close / delay(max(high, 20), 1) - 1"
(signal,) = factor_test(
    **research, factors={"breakout": breakout}, periods=[1, 3, 7, 14], models={}
)
```

[![突破因子的 Rank IC、分组收益和扣费后多空净值](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/breakout.png)](https://www.alphapilot.tech/zh-CN/factor/2mrxsc3iqg?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

[查看完整因子检验报告 ↗](https://www.alphapilot.tech/zh-CN/factor/2mrxsc3iqg?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

### 2. 用 LightGBM 合成 11 个因子

成交量放大，可能是交易笔数增加，也可能是每笔交易金额变大。用过去 7 天的总成交额除以成交笔数，把平均每笔成交额与突破、主动买入、持仓量变化、资金费率等信号一起交给模型。

按时间顺序留出最后 20% 的日期做验证和早停，模型在验证集上的平均 Rank IC 为 **0.084**。等最后一笔 7 天收益确定后，再用冻结的模型回测。

```python
trained = train_model(
    **research, algorithm="lightgbm", horizon=7, groups=[], factors=features
)
```

[![LightGBM 训练区间、11 个特征的重要性和验证集 Rank IC](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/lightgbm.png)](https://www.alphapilot.tech/zh-CN/factor/y2ppy0s06k?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

[查看完整模型训练报告 ↗](https://www.alphapilot.tech/zh-CN/factor/y2ppy0s06k?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

### 3. 回测多空组合

每周只交易 20 日波动率不高于币池中位数的合约。用冻结模型打分，做多其中得分最高的 20%，做空最低的 20%。

```python
factors = {"score": "predict('m_crypto')", "risk": features["risk"]}
models = {"m_crypto": model}
```

多空两侧的目标名义金额各为账户权益的 100%（总敞口 2 倍）。每侧按波动率的倒数分配仓位，计算权重时波动率最低按 2% 计。

2025 年 1 月 8 日至 2026 年 11 月 30 日，周一调仓，计入资金费和单边万三交易成本，累计收益 **117.42%**，最大回撤 **18.51%**。结果很依赖调仓日：七天各跑一遍，累计收益从 **−4%**（周三）到 **+201%**（周日），中位数 +108%。

[![周一调仓的收益曲线、多空敞口、月度收益和成交记录](https://raw.githubusercontent.com/AlphaPilotHQ/apilot/main/.github/assets/portfolio.png)](https://www.alphapilot.tech/zh-CN/backtest/h6er8cykmf?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

[查看完整回测报告 ↗](https://www.alphapilot.tech/zh-CN/backtest/h6er8cykmf?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh)

## 用自己的账户实盘

回测过的策略类，加一个函数就能在 Hyperliquid 或 Binance 永续合约上自动交易。程序一直开着，每根 K 线收盘后调一次仓。行情仍然用上面的免费数据，私钥和 API Key 只留在你的机器上。

```bash
pip install "apilot[hyperliquid]"
```

```python
import logging
import os

import apilot as ap

logging.basicConfig(level=logging.INFO)  # 打印每次决策和成交


class Momentum(ap.Strategy):
    factors = {"mom": "close / delay(close, 20) - 1"}

    def on_data(self, bars):
        ranked = sorted(bars, key=lambda i: bars[i].get("mom"))
        self.rebalance({ranked[-1]: 1.0})  # 满仓过去 20 天涨得最多的


key = ap.HyperliquidKey(os.environ["HYPERLIQUID_KEY"])  # API 钱包的私钥
# key = ap.BinanceKey(os.environ["BINANCE_KEY"], os.environ["BINANCE_SECRET"])
ap.trade(Momentum, "BTC-USD-PERP,ETH-USD-PERP,SOL-USD-PERP", "1d", key)
```

- **单独用一个账户。** 调仓时会平掉策略目标之外的所有仓位。账户里已有仓位时不会启动；重启后接着跑，传 `resume=True`。
- **两家都要先切成统一账户。** Binance 的 API Key 开统一账户交易权限，绑定你的 IP，不要开提现。
- **启动时马上按最近一根收盘的 K 线调仓，重启也一样。** 直接给目标权重的策略不受影响；每次在现有仓位上加一点的策略，重启会多加一次。
- **停掉程序不会平仓。**

## 更多示例

- **[风险平价与目标波动率（SPY + 黄金）](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/risk_parity.zh-CN.ipynb)**（[Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/risk_parity.zh-CN.ipynb)）：2017–2026 十年对比 100% SPY（+275.1%，回撤 -33.8%）、60/40 股债（+119.9%，夏普 0.75）、SPY + GLD 风险平价 1.0×（+247.4%，回撤 -19.2%）与目标波动 15%（扣真实 3M 美债 + 1% 融资利息后 **+394.4%**，波动 17.5%，回撤 -29.4%）。
- **[美股高管连续增持策略](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/insider_buying.zh-CN.ipynb)**（[Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/insider_buying.zh-CN.ipynb)）筛选 Form 4 中多人连续买入且至少一人为机会型买家的股票。单股上限 20%，剩余资金买入 SPY。回测区间为 2018-01-03 至 2026-12-18，含分红，单边交易成本万三。

  | 组合 | 年化收益 | 最大回撤 | 夏普比率 |
  | --- | ---: | ---: | ---: |
  | 高管增持策略 | **40.09%** | -47.34% | **1.13** |
  | 持有 SPY（基准） | 13.21% | -32.05% | 0.77 |

- **[加密货币海龟交易](https://github.com/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb)**（[Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/examples/turtle.ipynb)）：经典 1983 规则在 2020–2026 年单做比特币（+179%）与做成交额前 50 币（+552%）的对比。

## 研究

用公开数据做原创研究、复现研报，每篇都附可运行的代码。

- **[静的延续，动的反转：「静延动反」因子](https://github.com/AlphaPilotHQ/apilot/blob/main/research/team_coin.ipynb)**（[Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/research/team_coin.ipynb)，英文）：研报多空年化 39.7%，我们重算是 38.5%，发表后 28.1%。同一条规则在加密市场几乎一样准，在标普 500 失灵；加进四个老因子，扣费后夏普从 0.98 升到 1.12。
- **[A 股消费科技轮动](https://github.com/AlphaPilotHQ/apilot/blob/main/research/consumer_tech.ipynb)**（[Colab](https://colab.research.google.com/github/AlphaPilotHQ/apilot/blob/main/research/consumer_tech.ipynb)）：2016–2026 年，在事后选出的 20 只龙头上跑出 18 倍，换成每天真实的沪深 300 成分股只有 1.7 倍。

## 用 AI 研究策略，实盘交易

[AlphaPilot](https://www.alphapilot.tech/zh-CN?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) 是基于 apilot 构建的 AI 量化交易平台。直接用自然语言描述交易想法：

> 用 LightGBM 预测加密货币未来 7 天的收益排名，做多高分币、做空低分币。把一周七个调仓日都测一遍，扣掉交易成本和资金费后，结果还稳定吗？

AI 会获取数据、编写策略、执行回测并分析结果。你可以继续追问、检验因子、训练模型，或让 AI 修改策略再跑一次。

对支持实盘的策略，你可以从回测报告直接在 Hyperliquid 上启动自动交易。你也可以公开策略，或在策略广场根据实盘收益选择跟投。

也可以在 Claude Code、Codex 等 AI 助手里提问。MCP 服务地址：`https://api.alphapilot.tech/mcp`。

[访问 AlphaPilot](https://www.alphapilot.tech/zh-CN?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [接入指南](https://www.alphapilot.tech/zh-CN/agent-setup?utm_source=github&utm_medium=referral&utm_campaign=apilot&utm_content=readme_zh) · [插件仓库](https://github.com/AlphaPilotHQ/alphapilot-plugin)

## 交流与贡献

提问、聊策略来 [Discord](https://discord.gg/XjJPFvp2eU)，有中文频道；也可以加微信 `alin_ap`，备注 apilot。数据错误和 bug 请提 [issue](https://github.com/AlphaPilotHQ/apilot/issues)，方便跟踪。贡献代码见 [CONTRIBUTING.md](https://github.com/AlphaPilotHQ/apilot/blob/main/CONTRIBUTING.md)。

## 致谢

内置因子组按公开发表的公式，用 apilot 自己的表达式语言写成：Bali 源自《101 Formulaic Alphas》（Kakushadze，2015），Nara 和 Namtso 源自 [Microsoft Qlib](https://github.com/microsoft/qlib)（MIT）的 Alpha158 和 Alpha360。

[![Sponsored by E2B for Startups](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

## 许可证

[Apache-2.0](https://github.com/AlphaPilotHQ/apilot/blob/main/LICENSE)。
