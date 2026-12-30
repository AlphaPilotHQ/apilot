# apilot 技术参考

[English](reference.md) · [返回 README](../README.zh-CN.md)

## 策略

- `on_data` 每次收到同一时刻各标的的行情。用 `sp500` 这样的动态池时，只收到当天成分股的行情。
- 每次 `on_data` 最多调用一次 `rebalance`，传入整个组合的目标权重。权重是名义金额占账户权益的比例，负数表示做空，现货和 A 股只能做多。没列出的持仓会平掉；不调用则不调仓。
- 回测和实盘每根 K 线都重新执行策略源码，不保留 `self`、类或模块上的状态。用 `self.get_pos(instrument_id)` 查净持仓，`self.get_values(name, n, instrument_id)` 读最近 n 根的值。

## 因子

在 `factors` 中定义表达式。引擎在回测前算好因子，在 `on_data` 中用 `bar.get(name)` 读取当前值。

`start` 之前的数据只用于预热因子和查询历史，不产生交易。用 `load_backtest_bars` 加载预热数据。窗口尚未填满时，`mean`、`std`、`min`、`max` 用已有数据计算，其余窗口函数返回空值。例如，只有 3 根 K 线时，`mean(close, 50)` 返回这 3 根的收盘价均值。

可用算子：`delay`、`delta`、`mean`、`std`、`sum`、`min`、`max`、`product`、`quantile`、`rank_ts`、`idxmax`、`idxmin`、`decay_linear`、`slope`、`rsquare`、`resi`、`corr`、`cov`、`rsi`、`atr`、`rank_cs`、`pct_cs`、`mean_cs`、`std_cs`、`scale`、`minimum`、`maximum`、`pow`、`log`、`abs`、`sign`、`where`。

## 回测的假设

- 收盘后产生的信号，按下一根 bar 的开盘价成交，不单独模拟滑点；最后一根的信号不成交。因子检验的收益和模型的训练标签也从这个开盘价算起。每笔成交按名义额扣 `friction_rate`（默认 `0.0003`，单边），手续费和滑点都算在里面，请按你的真实成本设置。
- 永续合约每根 bar 结算资金费：bar 内每小时 `funding_rate` 的均值乘以持有的小时数。费率为正时多头付钱。
- 股票在除息那根 bar 收到现金分红，不扣红利税；除息当天开盘才买入的收不到，空头要付。`xyz:` 永续没有分红。基准、因子检验的收益和模型的训练标签也都计入分红。
- 美股（`-USD-STOCK`）是研究用的综合数据，不受交易所限制：最高 5 倍杠杆，可以做空，不计融资融券成本。实盘换成 `xyz:` 永续，按它挂牌的杠杆来，很多只有 1 倍，放不下的仓位等比例缩小。
- 总仓位不超过权益的 5 倍，每笔持仓占用的保证金为名义额 ÷ 杠杆。1 倍杠杆的持仓亏完保证金就平仓。杠杆大于 1 的持仓共用一份全仓保证金，权益低于维持保证金（名义额 ÷ (2 × 杠杆)）时全部平仓。只看开盘价和收盘价。
- 不到 10 美元的调仓会跳过，因为 Hyperliquid 会拒单；平仓到零不受此限。
- 因子和 `get_values` 最多回看 366 根 bar，和实盘加载的历史一样长。

## 实盘

- Hyperliquid 的成交带 0.05% 的 builder fee，填主钱包私钥时自动授权；`HyperliquidKey(..., builder_fee=False)` 关闭。

## 接自己的数据

回测读一张 `Bars` 表，每个标的每根 bar 一行。

| 列 | 含义 |
| :--- | :--- |
| `datetime` | bar 的开始时间，不带时区的 UTC |
| `instrument_id` | `BTC-USD-PERP`、`UBTC-USDC-SPOT`、`AAPL-USD-STOCK` |
| `open`、`high`、`low`、`close`、`volume` | `open`、`close` 必填 |
| `funding_rate` | Hyperliquid 每小时资金费率在 bar 内的均值，没有就留空 |
| `binance_funding_rate` | Binance 资金费在 bar 内的合计，没有就留空 |
| `cash_dividend` | 每股现金分配，含美股基金的资本利得分配，和 `close` 同一个股数口径。除息日第一根可用的 bar 计入持有权益，停牌时顺延到复牌，实际派发日可更晚 |

两个资金费列和分红列都要有，可以全空。把[标普 500 等权回测](../research/survivorship_bias.py)中的 `load_backtest_bars(...)` 换成 `Bars(df, delisted_at={}, leverage=leverage)`。`leverage` 是从标的 ID 到杠杆倍数的字典，现货和 A 股填 1。

<a name="data"></a>

## 数据文件

[文件索引](https://data.alphapilot.tech/index.json) 的 `series` 和 `tables` 列出了数据路径和分区。按路径下载：

- 分区文件：`https://data.alphapilot.tech/{path}/{period}.parquet`，如 [2025 年美股日线](https://data.alphapilot.tech/kline/1d/us/2025.parquet)。
- 不分区的表：`https://data.alphapilot.tech/{path}.parquet`，如 [美股拆股记录](https://data.alphapilot.tech/splits/us.parquet)。

**标的与价格。** 原始行情文件用 `coin` 标识标的，股票价格未复权。`load_bars` 返回 `instrument_id`，按 `splits/us` 或 `splits/cn` 调整股票价格。现金分红不并进价格，要用就传 `columns=["cash_dividend"]`，单独多一列。A 股送转、配股也在 `splits/cn` 中。配股需要股东另行出资，因此记录的是除权日价格调整比例，不是股数倍数。A 股停牌或全天没有成交的日子没有日线。

**美股代码。** 历史一般挂在公司最新的代码下：`META` 从 2016 年开始，那时它的代码是 `FB`，现在的 `FB` 是另一只证券。代码被别的公司重新用了的，前一家加上最后交易的年月，如 `RDUS-202208`。少数公司的历史断成几段，见[已知缺口](../DATA_KNOWN_ISSUES.zh-CN.md)。

**加密永续代码。** 合约下架后又用同一个代码重新上市的，旧合约也加上最后交易的年月，如 `LIT-202501`；`LIT` 只有新合约的历史。

**时间。** 指数、国债、基本面等扩展数据的 `datetime` 表示该行何时可用，`trade_date` 或 `end_date` 表示所属日期。读取美股财报原表 `financials/us` 时，用 `available` 筛选当时已经披露的数据，不能只看报告期末 `end`。

**A 股财报。** 财报原表 `financials/cn` 里，利润表和现金流量表的数是年初到期末的累计值，不是单季：三季报的营收是 1–9 月合计。要单季数，用本期减去同一年的上一期。

**本地缓存。** 文件默认保存在 `~/.cache/apilot`。再次读取时会向服务器核对，只下载有变化的文件。设置 `APILOT_CACHE_DIR` 可更改目录，设为空字符串可关闭缓存。
