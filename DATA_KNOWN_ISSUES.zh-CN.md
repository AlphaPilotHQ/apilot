# 数据的已知缺口和口径

下载数据前先看一眼：哪里缺、影响多大、怎么绕开，哪些数和常见数据商的算法不一样。数量是 2026 年 12 月查的，之后可能有小变化。

- 影响小、暂时不打算修的，记在这里。
- 影响大、但现在没有数据源或能力修的，issue 开着，标了 [on hold](https://github.com/AlphaPilotHQ/apilot/issues?q=is%3Aopen+label%3A%22on+hold%22)（暂不处理）。
- 其他还没修的见 [issue](https://github.com/AlphaPilotHQ/apilot/issues)，已经改过的见[数据改动记录](DATA_CHANGELOG.md)，公司原文就印错的见[源头数据里的错误](SOURCE_ERRORS.zh-CN.md)。

## 美股缺口

**缺 16 只当过指数成分的股票**（`kline/1d/us`、`kline/1h/us`，[#4](https://github.com/AlphaPilotHQ/apilot/issues/4)）
`YHOO`、`TSO`、`BHI`、`ESV`、`BCR`、`BXLT`、`FTR`、`GAS`、`HAR`、`SBNY`、`SNI`、`TWC`、`TYC`、`LMCA`、`LMCK`、`QVCA`。`index_members/us` 里有它们，`sp500`、`nasdaq100` 池里取不到，回测会漏掉 `SBNY` 2023 年的暴跌。对整个池影响很小：标普 500 每日等权，2016-01 至 2026-12-15 累计 +185.2%，补上以后是 +184.6%。

**几家改名、换证券编号（CUSIP）的公司历史断成几段**（`kline/1d/us`、`kline/1h/us`，[#16](https://github.com/AlphaPilotHQ/apilot/issues/16)）
断开那天，前一段在回测里按退市处理，后一段像新上市，动量、均线要重新攒够天数。要连续的历史，自己把这几段接起来：

| 公司 | 几段 | 接的时候 |
|---|---|---|
| CBS → ViacomCBS → Paramount Global | `CBS` 至 2019-12-04，`VIAC` 至 2022-02-16，`PARA-202508` 至 2025-08-06 | 首尾相接 |
| Pain Therapeutics → Cassava → Filana | `PTIE` 至 2017-05-09，之后 `FLNA` | 2017-05 的合股不在 `splits/us` |
| Rayliant 新兴市场 ETF | `RAYE` 至 2025-12-19，之后 `RWEM` | 2025-12-19 两个代码都有 |
| BURU | `BURU-202607` 至 2026-07-17，2026-09-14 起 `BURU` | 停牌期间 40 合 1，不在 `splits/us` |

**分拆前的成交量偏大，个别拆股比例有小误差**（`splits/us`，[#18](https://github.com/AlphaPilotHQ/apilot/issues/18)）
`load_bars` 遇到子公司分拆，价格和成交量一起按比例调，分拆前的成交量因此偏大：141 次，中位数 1.23 倍，最大 8.5 倍（AIV 2020-12）。成交额不受影响，算流动性用成交额更稳。分拆改过日子的，比例差几个百分点（SOAR 2025-12-29 记 1.146，应为 1.203）；个别情况会漏记，完整清单在 issue 里。用小时线时还要留意两点：分拆前一晚盘后的最后一两根，股价已经折算、`shares_out` 却已经是分拆后的，算出的市值偏低；比例按当天收盘价折算，分拆当天盘中的涨跌不准。

**2016–2021 年初的分拆没有收全**（`splits/us`，[#51](https://github.com/AlphaPilotHQ/apilot/issues/51)）
数据源里 2016–2020 年的分拆只有 5 次，之后每年 10–29 次。漏掉的，`load_bars` 会把分拆那天算成一次暴跌。2026-12-22 按公司提交给 SEC 的文件补了 11 次（`RTX`、`EQT`、`YUM` 等，见[数据改动记录](DATA_CHANGELOG.md)），还没补全。已经知道还缺的：`FTI` 2021-02-16、`MTW` 2016-03-04，没有子公司当天的行情，折不出比例。用到这几年价格的策略，先查一下单日大跌的股票是不是分拆；上面补的这些，当天显示的跌幅多在 20%–60%。

**退市股没有转到场外之后的行情，破产股的亏损会被低估**（`kline/1d/us`、`kline/1h/us`，[#52](https://github.com/AlphaPilotHQ/apilot/issues/52)）
行情停在交易所的最后一个成交日。持仓的股票退市后，回测按它最后一根 K 线的收盘价平仓，之后在场外的下跌不算。硅谷银行（`SIVBQ`）停在 2023-03-09 的 106.04 美元，第二天就停牌，那个价格卖不掉，2023-03-28 在场外恢复交易时开盘只有 0.53 美元；第一共和银行（`FRC`）停在 2023-04-28 的 3.51 美元。`SIVBQ` 是它转到场外后的代码，但里面只有在交易所时的行情。专挑低价、高负债公司的策略，结果会偏乐观。被收购的公司也是按最后收盘价平仓，不按收购给的现金或换股结算。回测没有设退市收益的参数，要更准得自己在结果里改。

**成交量的零星小缺口**（`kline/1d/us`，[#19](https://github.com/AlphaPilotHQ/apilot/issues/19)）
价格没错。周日晚上的夜盘不算进任何一天；拆合股、换 CUSIP 前一天的盘后量，以及不活跃的权证、SPAC 的零星成交，有少量偏差。停牌一周以上、复牌当天就下市的股票，缺最后一根日线。

**少数小公司的历史股数差了上千倍**（`shares/us`、`fundamentals/1d/us` 的 `shares_out`，[#39](https://github.com/AlphaPilotHQ/apilot/issues/39)）
参照股数里有少数不可能的值：超过 300 亿股的有 209 行、59 个代码，`shares_out` 跟着错的有 220 行，多是小公司、SPAC、优先股和权证。其中 208 行来自 2026-12-10 之前的第三方数据源，多数是单位错了，也有外国公司的普通股股数配上了存托股份的价格（Enel Américas `ENIA` 的 6 行，一份存托股份是 50 股）；1 行是之后的（权证 `SVREW`，1,080 亿股）。算市值前先去掉超过 300 亿股的行。这些行都不在成交额前 1000 的股票里；前 1000 里 `shares_out` 比自己前后一年的水平差 50 倍以上的只有 5 个代码、94 个股日。`shares/us` 里 `shares` 为空的 322 行是有意留的，表示从那时起没有可用的股数。

**公司重组、借壳前后，股数可能错位**（`fundamentals/1d/us` 的 `shares_out`）
同一个代码换了申报公司的有 233 次，其中 28 个代码的股数在切换前后跳了一倍以上：多数是切换后还沿用旧的股数，到新公司交出第一份报表才改过来，最长约三个半月（德希尼布 `FTI` 2017-01-17 到 05-05，`PRMB` 2024-12-17 到 2025-02-28）；少数是提前变了，`ARNC` 在 2020-03-31 已经是第二天才分拆出来的新公司的股数。进过成交额前 1000 的有 5 个（另外两个是 `QBTS`、`HUT`），其余多是 SPAC 合并的公司和它们的权证。用市值选股时，这几个月的市值不可靠。

**按代码读报表原始行，会带出同代码另一家公司的**（`load_table("us", "financials")`、`load_table("us", "insider")`）
有 233 个代码先后对应两个公司编号。给了 `symbols` 时，两边的行都会返回，也不按代码换手的日子截断，例如 `AA` 里既有老 Alcoa 也有 2016-11 分拆出来的新 Alcoa。用结果里的 `cik` 区分，哪家公司在哪段时间用这个代码见 `ciks/us` 的 `from`、`to`。`fundamentals/1d/us` 已经按时间截断，不受影响。

**优先股、债券、权证的市值和估值不能用**（`fundamentals/1d/us`、`metrics_ttm/us`）
这两张表按公司接到代码上，一家公司的优先股、债券、权证拿到的也是普通股的股数，乘上它们自己的价格，市值和估值就没有意义：美国银行的优先股 `BAC-PL` 市值算出 7.79 万亿美元，排在苹果前面，普通股 `BAC` 是 3,213 亿美元。`metrics_ttm/us` 约 7,000 个代码里，优先股、债券约 600 个，权证另有几百个；市值超过 1,000 亿美元的 185 个代码里，27 个是这样来的。按市值、估值排序前先去掉它们：代码以 `-P` 加一个字母结尾的（`BAC-PL`），或 `profile/us` 的 `companyName` 里写着 Preferred、Preference、Notes、Debenture、Warrant、Corporate Units 的。这样能去掉上面那 27 个，但按名字筛不干净：写得不规范的还会剩下，名字里带这些词的普通股也会被去掉（`PFBC` 是 Preferred Bank）。营收、利润沿用所属公司的。

**同一天派两笔一样的分红，只记了一笔**（`dividends/us`，[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）
数据源常把同一笔分红记两遍，所以同一只股票同一天、金额和标记都一样的两条只留一条。真派了两笔一样的就少记一笔：PennantPark Investment（PNNT）每月常规、补充各 0.04，有的月份只记到 0.04。2026 年 11 月以前的已经补上，之后的月份要等发现了才补。

**影响较大、暂时修不了的**
- 财报日历 `earnings/us`：还在交易的公司里，Nasdaq 没有的约两成财报缺了，多是小公司和外国公司；公司改代码前的财报留在旧代码下。`events/1d/us` 的 `eps_surprise` 跟着缺（[#20](https://github.com/AlphaPilotHQ/apilot/issues/20)）。
- 外国公司基本面 `fundamentals/1d/us`、`metrics_ttm/us`：市值前 1000 里约 173 家，92 家只有年报；107 家在 2026-12-10 之前没有股数，算不出历史市值。别把它们和美国公司一起按估值排名（[#21](https://github.com/AlphaPilotHQ/apilot/issues/21)）。
- 外国公司的分红 `dividends/us`：成交额前 1000 里的 131 只外国公司，约三成记的是扣掉预提税后的金额，比公司公布的低 15%–30%（台积电 `TSM` 低 21%、阿斯麦 `ASML` 低 15%），其余是税前的；2016–2019 年还缺一到两成。外国公司的股息率不可靠，别把它们和美国公司一起按股息率排名（[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）。
- 退市公司的基本面 `fundamentals/1d/us`：2026-12-21 补了 580 个退市、被收购公司的代码（见[数据改动记录](DATA_CHANGELOG.md)），还没补完。每年成交额前 1000 的股票里，年中看不到总资产的：2016 年 96 家，2017 年 79 家，2018 年 33 家，2019 年起每年不到 20 家；其中一部分是上市当年还没出第一份报表的新股，这不算缺。还缺的主要是：外国公司 2018 年以前的报表（[#21](https://github.com/AlphaPilotHQ/apilot/issues/21)）；不向 SEC 交报表的银行，如 First Republic（`FRC`）；福克斯（`FOX`、`FOXA`）2019-03 以前、雅虎改名后的 `AABA`、`SW` 2024 年以前（原 WestRock）；另有约 2,600 个代码在对应表 `ciks/us` 里还没有公司，多是小公司，也有权证和优先股，进过成交额前 1000 的有 22 个。这次新补的公司没有内部人交易，`events/1d/us` 的 `insider_buy_90d`、`insider_sell_90d` 对它们为空。用基本面选股的历史回测仍有幸存者偏差，2018 年以前明显；只用价格的回测不受这个缺口影响（[#44](https://github.com/AlphaPilotHQ/apilot/issues/44)）。

## A 股缺口

**约 308 期报表没读出净利润**（`financials/cn`，[#22](https://github.com/AlphaPilotHQ/apilot/issues/22)）
约占全部的 0.16%，多是扫描件和特殊版面，包括中国人保、洛阳钼业、北京银行的 2025 年报。营收、利润、估值会沿用上一期或为空，直到下一期报表出来。

**撤回重发的报告，公告日记的是更正那天**（`financials/cn`，[#46](https://github.com/AlphaPilotHQ/apilot/issues/46)）
公司发完定期报告又撤回重发的，表里只有更正后的那份，`announced` 是更正的日子。2014 年末以来的 196,353 家·期里有 3,220 期（1.6%）因此比第一次披露晚，中位数晚 35 天，几乎都是 2021 年以前的报告期。回测里这些财报要等到更正那天才用得上，偏保守，不会提前看到未来的数；更正前那一版的数没有记录。

**个别分红、送转的公告读不出**（`dividends/cn`、`splits/cn`，[#28](https://github.com/AlphaPilotHQ/apilot/issues/28)）
公司把日期印错、整份是扫描件、文字乱码，或者标题写法少见的实施公告，程序读不出。2026-12-21 拿巨潮 2014-12 以来的公告清单逐份对过，因此漏掉的 27 笔分红、2 次送转已经按原文补上。以后新出的要等发现了才补；和别的数据源逐笔对出缺的，请提 issue。

**冷门深市 ETF 的成交均价不准、个别日线缺**（`kline/1d/cn`）
深交所公布的成交量只精确到百份、成交额只到百元，一天只成交几百份的 ETF，除出来的均价会明显偏离。例如 `159965.SZ` 在 2025-11-28 只有一个成交价 1.597，算出来是 1.0。2025-06 至 2026-12 深市 23.9 万根 ETF 日线里，有 100 根超出当天最高、最低价 1% 以上。2026 年 12 月中旬以前的已经夹回当天最高、最低价之间，之后新采的没有。成交额小于 1 万元的日子不要用均价。
当天成交不到 50 份的，成交量显示为 0，按没有成交处理，没有这根日线。2015 年以来有 26 天这样、收盘价却变了，例如 `159911.SZ` 在 2017-06-06 跌 5%，算进了下一根。

**银华日利的除息日早一个交易日**（`dividends/cn`）
来源给的是场外的除息日。`511880.SH` 每年年末分一次红，场内除息比它晚一个交易日。2025 年及以前的 11 笔已经按交易所参考价变的那天改正，`511220.SH` 2015 年的 2 笔也是；以后每年新出的那笔要等我们手动改。

## 和常见数据商不一样的地方

**`financials/cn`：每个数都有版本**（[#34](https://github.com/AlphaPilotHQ/apilot/issues/34)、[#37](https://github.com/AlphaPilotHQ/apilot/issues/37)）
- 下一年的报告会重印上年的数。和之前不一样的记一个新版本，一样的不记，所以晚出的版本常常只有几个科目。要某天能看到的数：先留 `announced` 早于那天的行，再按 `symbol`、`item`、`start`、`end` 各取最新的一行，不要按整份公告取。
- 利润表、现金流量表的数是年初到期末的累计，不是单季。
- `net_income` 是归母净利润，`revenue` 是营业总收入，`stockholders_equity` 是归母股东权益。

**`dividends/cn`：大股东少拿时，记普通流通股股东每股派的**（[#28](https://github.com/AlphaPilotHQ/apilot/issues/28)）
有的公司大股东少拿或不拿分红，每股金额因股东而异。这里记普通流通股股东每股派的含税金额；同花顺记的是按总股本摊下来的平均数，和交易所算除权参考价用的基本一致。宝丰能源 2022–2026 年的 5 笔、长江电力 2017 年的 1 笔因此不同：宝丰能源 2022-05-12 这里是 0.321，同花顺是 0.28。算持股收到的税前现金用这里的数；要和除权日的价格缺口对上，这几笔会差一点。

**`splits/cn`：不含破产重整的转增**（[#29](https://github.com/AlphaPilotHQ/apilot/issues/29)、[#37](https://github.com/AlphaPilotHQ/apilot/issues/37)）
重整转增的股票大多给了债权人和投资人，原股东基本分不到，按拆股调整会把真实亏损抹掉，所以不收。2015 年以来约 49 次，除权日价格会跳空 20%–60%，和行情软件的复权价不同；动量、波动率因子会受影响。这张表没有公告日，不能用来判断方案哪天公布。

**`kline/1d/cn`：深市成交量含盘后定价交易，沪市不含**（[#30](https://github.com/AlphaPilotHQ/apilot/issues/30)）
2026-12-07 至 12-18，深市约一成的股票日因此偏大 0.1% 以上，0.2% 偏大 1% 以上，个别日子超过一倍。比较两市的成交量、换手率时要留意。

**`margin/1d/cn`：空值有含义**（[#36](https://github.com/AlphaPilotHQ/apilot/issues/36)）
三列全空，表示这只股票从这天起不在融资融券名单里（420 行）。只有 `short_balance` 为空，是没有收盘价可以乘（1,691 行）。都不要当成 0。

**`index_members/*`：`end` 那天已经不是成分**（[#37](https://github.com/AlphaPilotHQ/apilot/issues/37)）
某天的成分是 `start` ≤ 那天，并且 `end` 为空或晚于那天。

**美股的历史一般挂在公司最新的代码下**（[#53](https://github.com/AlphaPilotHQ/apilot/issues/53)）
行情、拆股、分红都是这样：`META` 从 2016 年开始，那时它的代码还是 `FB`；现在的 `FB` 是 2025-06-26 上市的一只 ETF。一个代码先后给过两家公司的，前一家加上最后交易的年月，如 `RDUS-202208`。少数公司的历史断成几段，见上面的 #16。用当时的代码去查，可能查不到，也可能取到另一只证券而不报错。和新闻、成交记录这些按当时代码记的数据合并前，先换成最新的代码。现在没有新旧代码对照表，`ciks/us` 也查不出 `META` 以前叫 `FB`。财报日历 `earnings/us` 里，有的公司改代码前的财报还留在旧代码下（[#20](https://github.com/AlphaPilotHQ/apilot/issues/20)）。

**美股的历史股数都按后来的拆股折算过**（[#42](https://github.com/AlphaPilotHQ/apilot/issues/42)）
英伟达 2014-05-22 记 223.6 亿股，是当时申报的 40 倍，因为后来拆了两次股。算历史市值要乘 `load_bars` 调整过的价格；乘原始日线的收盘价会错几十倍。
- `fundamentals/1d/us` 的 `shares_out` 折算到今天，可以直接乘。
- 原表 `shares/us` 的 `shares` 只折算到同一行 `counted` 那天，那天之后又拆过股的，要自己再乘拆股比例。

**`earnings/us`：只有日期，没有盘前盘后**（[#43](https://github.com/AlphaPilotHQ/apilot/issues/43)）
很多公司盘后才公布。用这张原表，从 `date` 的下一天起才算看得到，不然会用到未来数据。`events/1d/us` 的 `eps_surprise` 已经这样处理。

**`events/1d/us`：`datetime` 可以晚于 `synced_until`**（[#38](https://github.com/AlphaPilotHQ/apilot/issues/38)）
`datetime` 是这一行从什么时候起可以用，已经知道的除息等事件会提前写进来。取某一刻的状态，按 `datetime` 截，不要按 `synced_until` 截。

**`share_classes/us`：照申报原样记，很多行没有代码**（[#41](https://github.com/AlphaPilotHQ/apilot/issues/41)）
`symbol` 为空，是那份申报没给这个类别标代码（约 71%）；`class` 是申报里的原名。`shares` 和 `eps` 都空的行只说明这个代码属于哪个类别，多是优先股、债券。

发现新的，或者这里写错了，请[提 issue](https://github.com/AlphaPilotHQ/apilot/issues)。
