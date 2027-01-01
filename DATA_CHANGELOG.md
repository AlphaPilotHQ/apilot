# 数据改动记录

AlphaPilot 行情数据里，已经发布的历史数据改了什么、要不要重新下载。新增的数据集也记在这里，每天的例行更新不记。日期按 UTC，从 2026-12-13 记起。

数据错了或缺了，请[提 issue](https://github.com/AlphaPilotHQ/apilot/issues)。

## 2027-01-02

- **美股股数只留 `fundamentals/1d/us` 的 `shares_out` 一处**。同一家公司的股数以前在四张表里都有，口径各不相同。`shares_out` 的值没变，回测和因子检验不用重跑。
  - **删掉 `share_classes/us`**（财报首页分类别的股数），**`shares/us` 不再提供**（2026-12-10 起 Nasdaq 每天的股数，和更早的参照股数）。两张表的内容只用来算 `shares_out`。
  - **`financials/us`** 删掉 `shares_outstanding`（财报首页的总股数）。`shares_basic`、`shares_diluted` 是算每股收益用的平均股数，还在。
  - **怎么代替**：总股数用 `shares_out`，已经换算到和 `load_bars` 的价格同一口径，可以直接相乘算市值。
  - **手动下载的用户**请更新 `financials/us` 的全部年份和 `index.json`。

## 2027-01-01

- **删掉最新指标表 `metrics_ttm/us`、`metrics_ttm/cn`，新增 A 股事件表 `events/1d/cn`**。市值、估值和比率都能由别的表一行算出，不再另存一份。
  - **`events/1d/cn`**：只有 `dividend_ttm`，近一年每股分红合计，口径同 `events/1d/us`：一笔分红在下一年同期那笔除息时换掉。分红从 2015 年采起，2015 年的合计不满一年，偏小。
  - **怎么代替 `metrics_ttm`**：用 `load_bars` 现算，历史上每一天都有。市值是 `close * fundamentals.shares_out`，市盈率再除以 `fundamentals.net_income_ttm`，市净率除以 `fundamentals.stockholders_equity`，股息率是 `events.dividend_ttm / close`，两个市场一样。
  - 其他表不变，回测和因子检验不用重跑。

- **美股内部人交易改了时间和金额的记法**（[#95](https://github.com/AlphaPilotHQ/apilot/issues/95)、[#117](https://github.com/AlphaPilotHQ/apilot/issues/117)）。用到这两张表的因子和回测要改写、重跑。
  - **`insider/us`**：只有日期的 `filing_date` 换成两个精确到秒的时刻（UTC），`accepted` 是 SEC 受理的时刻，`collected` 是我们第一次采到的时刻。这次上线以前的没有记过采集时刻，按受理之后的下一个整点估算。原来的披露日是 `accepted` 换成美东时间的日期，60.7 万份里 36 份不同，是 SEC 事后调整过披露日的。年文件改按 `accepted`（UTC）的年份分。
  - **`events/1d/us`**：删掉 `insider_buy_90d`、`insider_sell_90d`，换成 2015 年以来的累计金额 `insider_buy_cumulative`、`insider_sell_cumulative`。要看多长时间，用 `delta` 相减：`delta(events.insider_buy_cumulative, 21)` 是近 21 根 K 线的买入额，原来的 90 天大约是 63 根日线。
  - **从什么时候起能用**：原来一律是披露日次日 UTC 零点，小时线回测会提前看到还没提交的申报，例如 `ACHR` 2026-12-29 01:02 受理的一份，00:00 就读到了。现在从 `collected` 起。日线上约 24% 的申报会早一个交易日用上，多数是美股盘前、盘中提交的。
  - 新申报改为每小时采一次，原来一天两次。
  - **手动下载的用户**请更新 `insider/us`、`events/1d/us` 的全部年份和 `index.json`。`eps_surprise`、`dividend_ttm` 不变。

- **美股财报数据按采到的时刻起用**（[#95](https://github.com/AlphaPilotHQ/apilot/issues/95)）。用到 `fundamentals`、`events.eps_surprise` 的美股小时线回测要重跑，日线有约 0.4% 的股票日看到的数不同。
  - **`financials/us`、`share_classes/us`**：`available` 改名 `accepted`，还是 SEC 受理的时刻，值没变；加一列 `collected`，是我们第一次采到的时刻（都是 UTC）。这次上线以前的没有记过采集时刻，按公开之后的下一个整点估算：美东 17:30 以后受理的（约 9%），SEC 下一个工作日早上 6 点才公开。
  - **`earnings/us`**：加一列 `collected`，第一次采到这个每股收益实际值的时刻；以前的按发布次日 17:00 UTC 估算。
  - **`fundamentals/1d/us`**：原来一律从受理后的下一个 UTC 零点起能用，现在从 `collected` 起。盘前、盘中受理的当天就用得上，例如 `AAPL` 2026-11-03 13:05 受理的年报，原来 11-04 00:00 起，现在 11-03 14:00 起；晚间受理的不再提前看到，例如 `WPM` 2026-08-06 22:47 受理的，原来 08-07 00:00 起，现在 11:00 起。营收、利润、资产、股数的数值不变。
  - **`events/1d/us`** 的 `eps_surprise`：原来从发布次日零点起能用，现在从 `collected` 起，日线不受影响。
  - 新的年报、季报改为每小时采一次，原来一天两次。
  - **手动下载的用户**请更新 `financials/us`、`fundamentals/1d/us`、`events/1d/us` 的全部年份，`share_classes/us`、`earnings/us`、`shares/us` 和 `index.json`。

## 2026-12-30

- **股票历史数据已更新**。用到下列股票或字段的选股、因子和回测需要重跑。原始日线、小时线和成交量不变。
  - **美股基金分配和更名前分红**（[#101](https://github.com/AlphaPilotHQ/apilot/issues/101)、[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）。补了 503 组基金资本利得分配，同日现金分红已经包含的部分不重复计入。再补 151 组改名前的分红，两个问题合计补了 658 行。近一年股息率包含一次性分配，不能据此推算经常性股息。
  - **标普 500 成分、公司行动、业绩日**（[#102](https://github.com/AlphaPilotHQ/apilot/issues/102)、[#62](https://github.com/AlphaPilotHQ/apilot/issues/62)、[#20](https://github.com/AlphaPilotHQ/apilot/issues/20)）。OKTA 换入、KVUE 换出按 2026-11-04 开盘生效，消除提前 3 个交易日换股的问题。JAGX 的 2018-06-01 合股由 5 合 1 改为 15 合 1，另补 18 次公司行动、5 个业绩公告日。只有 WMB 补入了同口径的每股收益和预期。
  - **美股内部人交易**（[#106](https://github.com/AlphaPilotHQ/apilot/issues/106)）。补 512 个申报主体的 23,819 份申报、44,195 行来源记录，重算披露后的 90 天买卖金额。
  - **美股财报**（[#107](https://github.com/AlphaPilotHQ/apilot/issues/107)）。按原件修正财报金额和股数的单位、税费符号、归母利润以及部分封面股数的统计日。保留原受理时间，去掉更正后重复的比较期版本。例如 REG 在 2017-05-11 可见的股数从 81,453,017 股改为 170,077,581 股。
  - **A 股财报和分红**（[#103](https://github.com/AlphaPilotHQ/apilot/issues/103)、[#104](https://github.com/AlphaPilotHQ/apilot/issues/104)、[#99](https://github.com/AlphaPilotHQ/apilot/issues/99)、[#28](https://github.com/AlphaPilotHQ/apilot/issues/28)）。修正把三季度单季记成累计的错误，去掉 83 条从下一行误读的资本开支，补录漏读科目。工行 2024-11-01 可见的近一年归母净利润由 1,935.26 亿元改为 3,643.45 亿元。航天晨光 2015 年和美达股份 2021 年分别补每股 0.07 元、0.02 元现金分红。
  - **手动下载的用户**请按需更新以下文件和 `index.json`。使用 `apilot` 默认数据源的用户下次读取时会检查文件是否已更新。
    - 美股更新 `index_members/us`、`dividends/us`、`splits/us`、`earnings/us`、`metrics_ttm/us`，以及 `insider/us` 2016–2026 年、`financials/us` 2010–2026 年、`fundamentals/1d/us` 和 `events/1d/us` 2015–2026 年。
    - A 股更新 `dividends/cn`、`metrics_ttm/cn`，以及 `financials/cn` 和 `fundamentals/1d/cn` 2014–2026 年。

- **加密永续下架后又重新上市的，新旧合约分开了**（[#89](https://github.com/AlphaPilotHQ/apilot/issues/89)）：Binance 会把下架合约的代码再给新合约用，有的还换了项目：`LIT` 原来是 Litentry，现在是 Lighter；`PUMP` 原来是 PumpBTC，现在是 Pump.fun。两段历史原来接在一个代码下，持仓会从旧合约的最后价跳到新合约的开盘价，成交额、动量的回看窗口也混进了旧合约。例如旧 `LIT` 停在 0.592，原来接着的下一根从 3.734 开始，回测里算成涨了 531%。
  - 旧合约改名成代码加最后交易的年月，记为已退市，共 12 个：`AERGO-202503`、`AIA-202512`、`BNX-202302`、`CTK-202404`、`CVC-202211`、`CVX-202405`、`FTT-202211`、`ICP-202206`、`LIT-202501`、`PUMP-202506`、`SLP-202405`、`TLM-202206`。原来的代码只剩新合约。小时线、日线、资金费和持仓量一起改，协议手续费里改了 `CVX`、`SLP`。
  - 现货 `spot/1h/crypto` 按永续的末根分开，之后的现货仍在原来的代码下；换了项目的 `LIT`、换了面额的 `BNX`，旧现货全部归旧代码。
  - Hyperliquid 也没有行情的才分开。`MAVIA` 在 Binance 停的那 100 天，Hyperliquid 一直在交易，还是一个代码；那段的小时线从 2025-03-23 起才有，更早只有日线。
  - 新合约要有 30 根自己的日线才进 `all_top80pct` 这些池，不再沿用旧合约的成交额。例如 `PUMP` 2025-07-10 上市，2025-08-10 才进池。
- **加密永续补上缺的行情**：Binance 按月的归档漏了几天，`BNX`、`LIT` 旧合约补 484 根小时线（[#88](https://github.com/AlphaPilotHQ/apilot/issues/88)）。综合行情 `kline/1h/crypto` 在 Binance 停牌、上市前那段没有用上 Hyperliquid 的，补 119 根小时线：`MAVIA` 89、`LIT` 26、`PUMP` 4（[#90](https://github.com/AlphaPilotHQ/apilot/issues/90)）；`MAVIA` 更早的 96 天只有日线，补进 `kline/1d/crypto`。
- **Binance 资金费**：旧合约结算以后归档里还有费率，那时已经没有持仓，去掉 8 个合约的 36 次（[#91](https://github.com/AlphaPilotHQ/apilot/issues/91)）。`TLM`、`ICP`、`BNX` 旧合约原来几乎没有资金费，补上 3,203 次，2021-05 至 2023-02；`LIT` 旧合约 2022 年缺的 11 次也补了。停牌期间留下的 446 行持仓量也去掉了。
- **综合行情用 Hyperliquid 价格补的那 119 根，资金费也用 Hyperliquid 的**：`funding/1h/crypto` 里 `LIT` 26 小时、`PUMP` 4 小时、`MAVIA` 停牌那段的 `binance_funding_rate` 原来不是空的，会盖住 Hyperliquid 的费率，现在留空。只改了每小时的数；跨过切换时刻的 4 小时线和日线，`load_bars` 仍会少算一部分 Hyperliquid 的资金费。
- **`PREDICT` 补上头 46 天 23 小时**（[#80](https://github.com/AlphaPilotHQ/apilot/issues/80)、[#84](https://github.com/AlphaPilotHQ/apilot/issues/84)）：它 2026-10-25 在 Binance 上的是盘前合约，还没有现货，2026-12-11 才转成普通永续，原来转正以后才采。现在综合行情从 2026-10-25 起，补 1,127 根小时线、47 根日线、282 次资金费和 629 小时的持仓量（到 11-20；2026-10-29 23:00 那一行没有准确的快照，空着）。
  - 从 2026-11-25 起它进了 `all_top80pct`。
  - 以后加密的盘前合约从上市起就采。没上市公司的盘前合约（如 `OPENAIUSDT`）仍然不采。
- 重新下载：需要。自己下载文件的，`index.json` 也要一起更新，里面有新加的 12 个代码。
  - 2020–2025 年：`kline/1h/crypto`、`kline/1d/crypto`、`kline/1h/binance`、`kline/1d/binance`、`spot/1h/crypto`、`funding/1h/binance`、`funding/1h/crypto`，`oi/1h/crypto` 从 2021 年起，`fundamentals/1d/crypto` 2021–2024 年。
  - 2026 年：`kline/1d/crypto`，`kline/1h/crypto`、`funding/1h/binance`、`funding/1h/crypto` 10–12 月，`oi/1h/crypto` 1 月、10–11 月，`funding/1h/crypto` 1 月。
  - 用到上面这些币或者动态池的加密回测要重跑。

## 2026-12-29

- **美股 `BOLD` 改叫 `AATD`，历史接上了**（[#69](https://github.com/AlphaPilotHQ/apilot/issues/69)）：Boundless Bio 2026-12-22 做 30 合 1，同一天改名 Serapha Bio、代码换成 `AATD`，历史断成了两截。现在都在 `AATD` 下，日线从 2024-03-28 开始，不再有 `BOLD`。
  - `splits/us` 补上这次合股，复权后 2026-12-22 涨 8.6%。2026-12-21 每股 2.25 美元的特别分红，还有财报日历、股数、公司编号，一起挪到 `AATD`。
  - `shares/us` 里 `BOLD` 2016–2019 年的 8 行是 Audentes 的，它以前也用这个代码，改挂到 `BOLD-202001`。
  - 重新下载：用到这只股票的才需要，`kline/1d/us`、`fundamentals/1d/us`、`events/1d/us` 2024–2026 年，`kline/1h/us` 2024 年 3 月起，以及 `splits/us`、`dividends/us`、`shares/us`、`ciks/us`、`earnings/us`、`profile/us`、`metrics_ttm/us`。

## 2026-12-26

- **美股合伙企业补上净资产**（[#66](https://github.com/AlphaPilotHQ/apilot/issues/66)）：油气管道等合伙企业报的是「合伙人权益」，原来只认「股东权益」，`stockholders_equity` 就空着，`pb`、`roe` 跟着空；没直接报总负债的，`total_liabilities` 也算不出来。
  - 报表原始行 `financials/us` 加 4,574 行，已有的行没有动：净资产 118 家公司、3,463 个期末，总负债 42 家、1,096 个期末。每行从那份申报的 SEC 受理时刻起可用；晚间受理的，SEC 有时下一个工作日才公开。
  - `fundamentals/1d/us` 补上净资产的有 132 个代码，补上总负债的有 41 个。例如 `EPD` 2026 年三季度末净资产 303.79 亿美元、总负债 524.29 亿美元，市净率 2.7。`metrics_ttm/us` 的 `pb`、`roe` 各补 37 个代码，`liabilities_to_assets` 补 10 个。
  - 24 个代码有 114 处原来不是空的，沿用着更早的数，现在换成了更新一期的。例如 `ET` 2026-08-07 起的净资产由 497.37 亿改为 353.31 亿美元。这些代码是 `ARES`、`ARES-PA`、`CCLP`、`DMLP`、`EEP`、`ET`、`ET-PI`、`EVA`、`FUN`、`IEP`、`MEMP`、`MPLX`、`NS`、`NS-PA`、`NS-PB`、`NS-PC`、`NSS`、`PAA`、`PAGP`、`PBFX`、`RMP`、`RTLR`、`VNOM`、`WMLP`。
  - 净资产取归属母公司的。只报了含少数股东的合计、分不出来的不补，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 补上净资产的代码：`AB`、`AHGP`、`AM`、`AM-201903`、`AMID-201907`、`ANDX`、`APLP`、`APU`、`ARES`、`ARES-PA`、`ARLP`、`AZUR`、`BKEP`、`BKEPP`、`BPL`、`BSM`、`BWP`、`BX`、`CAPL`、`CCEC`、`CCLP`、`CELP`、`CEQP`、`CEQP-P`、`CLMT`、`CNXC-201711`、`CNXM`、`CQP`、`CVRR`、`DCP`、`DCP-PB`、`DCP-PC`、`DKL`、`DLNG`、`DLNG-PA`、`DLNG-PB`、`DM-201901`、`DMLP`、`ECOR`、`EEP`、`EMES-201905`、`ENBL`、`ENLK`、`EPD`、`EQM`、`ESBA`、`ET`、`ET-PI`、`EVA`、`EVEP`、`FISK`、`FUN`、`GEL`、`GHI`、`GLP`、`GLP-PA`、`GLP-PB`、`GPP`、`GRNT`、`GRNT-WT`、`HESM`、`IEP`、`KKR`、`KNOP`、`KRP`、`LGCY-201906`、`LMRK`、`LMRKN`、`LMRKO`、`LMRKP`、`MCEP`、`MEMP`、`MEP`、`MMLP`、`MMP`、`MNR`、`MPLX`、`NBLX`、`NEN`、`NGL`、`NGL-PB`、`NGL-PC`、`NKA`、`NMM`、`NRP`、`NS`、`NS-PA`、`NS-PB`、`NS-PC`、`NSS`、`OCIP`、`OGCP`、`OMP`、`PAA`、`PAGP`、`PBFX`、`POPE`、`PS`、`PSXP`、`PTXP`、`RANI`、`RMP`、`RTLR`、`RVLP`、`SEAL-PA`、`SEAL-PB`、`SEP`、`SGU`、`SMC`、`SNMP`、`SPH`、`SPLP`、`SPLP-PA`、`SRLP`、`STON`、`SUN`、`TCP`、`TEP`、`TGE-202004`、`TGP`、`TLP`、`TNH`、`TXO`、`UAN`、`USAC`、`VLP`、`VNOM`、`WES`、`WES-201902`、`WLKP`、`WNRL`、`WPZ`。
  - 重新下载：需要，`financials/us`、`fundamentals/1d/us` 全部年份，`metrics_ttm/us`。用到市净率、净资产收益率、负债率的选股要重跑。
- **美股股数两份申报之间也更新**（[#75](https://github.com/AlphaPilotHQ/apilot/issues/75)）：`fundamentals/1d/us` 的 `shares_out` 原来只取申报封面上的，发新股并购、增发以后要等下一份申报才变，市值少算几个月。现在从 2026-12-10 起，封面之后 Nasdaq 又给了新股数的用 Nasdaq 的，到下一份申报再换回封面的。
  - 例如 `KMB` 2026-11-02 收购 Kenvue 后，3.33 亿股改为 6.14 亿股，市值由 344 亿改为 634 亿美元；`HZN` 0.77 亿 → 1.37 亿股，`RIG` 11.2 亿 → 21.7 亿股，`AVRX` 153 万 → 1.47 亿股。
  - 现在差 1% 以上的 191 只，差 10% 以上的 113 只：`AATD`、`ABEO`、`ACHR`、`ADCT`、`ADVB`、`AGLT`、`AIRE`、`ALXO`、`AMOD`、`ANTX`、`AOMC`、`APUS`、`APVO`、`ASPN`、`ASTH`、`ATEN`、`AUID`、`AVRX`、`AVZO`、`BFC`、`BLKB`、`BNGO`、`BV`、`CENN`、`CETX`、`CHRN`、`CJMB`、`CLDX`、`CLRO`、`CLYD`、`CMCT`、`CNXU`、`CODX`、`CTSO`、`CVI`、`CVM`、`CYAB`、`DCGO`、`DJT`、`DMAC`、`DTIL`、`EVI`、`FOXX`、`GOVX`、`GRDX`、`GUER`、`HZN`、`INN`、`ISPC`、`JUNS`、`KAPA`、`KMB`、`KYMR`、`LIMN`、`LOOP`、`LYEL`、`MDBH`、`MDCX`、`MIRA`、`MTRI`、`MTVA`、`MVIS`、`MXCT`、`NG`、`NHP`、`NNBR`、`NSPR`、`NSTR`、`NXGL`、`NXL`、`NXTT`、`OBAI`、`OLOX`、`OPTT`、`ORKA`、`OSS`、`PDSB`、`PEPG`、`PFSA`、`PLAG`、`PTN`、`QCLS`、`QNME`、`RIG`、`RIME`、`RMTX`、`RZLT`、`SEV`、`SKYA`、`SLTE`、`SLXN`、`SMTK`、`SPWR`、`SRTM`、`STIM`、`SUNE`、`SUPA`、`SUPN`、`SWRD`、`TARA`、`TE`、`TPST`、`TRLN`、`TRNR`、`VESI`、`VIVK`、`VMAR`、`VWAV`、`XCUR`、`XHLD`、`XTIA`、`XXII`、`YCBD`。
  - 封面分几类股报的公司不变：Nasdaq 会把没上市的合伙份额也算进去。2026-12-10 之前没有每天的股数，历史也不变，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - `shares/us` 删 5 行、改 1 行：`CBOE`、`DH`、`OPTU`、`SNDK` 的 Nasdaq 股数不对，以后不再取，见[源头数据里的错误](docs/source-errors/us-filings.zh-CN.md#nasdaq-给的市值)；`BURU` 是退市前的旧数；`AIFC` 2026-12-10 那行已经是合股后的，日期改到当天。
  - 重新下载：需要，`shares/us`、`fundamentals/1d/us` 2026 年、`metrics_ttm/us`。

## 2026-12-25

- **美股拆股 `splits/us`、分红 `dividends/us`**：补上 144 行漏掉的拆股、合股、送股、换股和分拆（[#62](https://github.com/AlphaPilotHQ/apilot/issues/62)、[#51](https://github.com/AlphaPilotHQ/apilot/issues/51)）。数据源 2016、2017 年一次送股都没有，2019 年以前的分拆几乎没有；公司拿新股换自己旧股的记在并购里，原来没有取。
  - 原来 `load_bars` 在这些日子会给出假的涨跌：阿斯利康（`AZN`）2026-02-02 两份存托凭证换一股，原来当天显示涨 103%，现在是涨 1.5%；`UHAL` 2022-11-10 一股送九股，原来是跌 89.9%，现在是涨 1.3%。
  - 拆股、合股、送股、换股 109 行：`TR` 2016-03-04、2017-03-03、2018-03-05、2020-03-02、`UAA` 2016-04-08、`BBD` 2016-04-18、2017-05-02、2018-04-02、2019-04-01、2020-04-14、`BBDO` 2016-04-18、2017-05-02、2018-04-02、2019-04-01、2020-04-14、`CX` 2016-04-29、2017-05-03、`IHG` 2016-05-09、2017-05-08、2019-01-14、`CHTR` 2016-05-18、`ARGO` 2016-05-27、2018-03-06、`WCN` 2016-06-01、`BCH` 2016-07-06、`UNTY` 2016-09-13、`VGR` 2016-09-19、2017-09-19、2018-09-17、2019-09-16、`RRD` 2016-10-03、`ATRO` 2016-10-06、2018-10-11、2026-06-15、`ITUB` 2016-10-18、`CVLY` 2016-10-21、`IMOS` 2016-11-01、`MDC` 2016-12-02、2017-12-04、2019-02-13、`QGEN` 2017-01-25、2025-01-29、2026-01-08、`VIIX` 2017-03-16、`PKBK` 2017-05-03、2020-02-14、`SBSI` 2017-05-25、`IBN` 2017-06-19、`AROW` 2017-09-19、2018-09-18、2019-09-16、`SBSW` 2017-10-05、`SPLB` 2017-10-16、`SPMD` 2017-10-16、`SPSM` 2017-10-16、`SPTM` 2017-10-16、`SPYM` 2017-10-16、`LEN` 2017-11-09、`LEN-B` 2017-11-09、`PEBK` 2017-12-01、`CASS` 2017-12-04、2018-12-03、`FGBI` 2017-12-07、2019-12-06、`SNFCA` 2018-01-11、2019-01-10、`BF-A` 2018-03-01、`BH` 2018-05-01、`DWSN` 2018-05-11、`HWBK` 2018-06-14、`IGIB` 2018-08-08、`IGSB` 2018-08-08、`TRI` 2018-11-27、`CBSH` 2018-11-29、`USHY` 2019-04-22、`MFGP` 2019-04-30、`CMCT` 2019-09-03、`SPTI` 2019-09-23、`LARK` 2019-11-29、`FNGO` 2021-02-12、`ARCO` 2021-07-13、`BCOW` 2021-07-15、`MGYR` 2021-07-15、`PDLB` 2022-01-28、`PRE` 2022-05-18、`GSK` 2022-07-22、`UHAL` 2022-11-10、`NRGD-202407` 2022-12-02、`OILD` 2022-12-02、`GHI` 2022-12-29、2023-12-28、`PYPD` 2023-09-21、`IXHL` 2023-11-30、`CENTA` 2024-02-09、`LINK` 2024-03-25、`GGB` 2024-04-18、`SCMB` 2024-10-11、`WIMI` 2025-04-03、`LSBK` 2025-07-21、`UNIT` 2025-08-04、`CANG` 2025-11-17、`AZN` 2026-02-02、`NVRI` 2026-06-02、`QH` 2026-07-17、`CLBK` 2026-07-21、`RBKB` 2026-07-22、`AVZO` 2026-11-23、`AVRX` 2026-12-14、`FMND` 2026-12-14。
  - 分拆 35 行：`GB-201606` 2016-03-14、`ENIA` 2016-04-27、`CYH` 2016-05-02、`HOT` 2016-05-13、`LBTYA` 2016-06-21、`LBTYB` 2016-06-21、2024-11-13、`LBTYK` 2016-06-21、`RSPF` 2016-09-19、`XLF` 2016-09-19、`RRD` 2016-10-03、`HWM` 2016-11-01、2020-04-01、`NC` 2017-10-02、`APTV` 2017-12-05、`ECHO` 2019-09-11、`JEF` 2019-09-27、`PDLI` 2020-05-14、`PPLI` 2020-07-01、2021-05-25、`QVCAQ` 2020-09-15、`QVCGB` 2020-09-15、`PRG` 2020-12-01、`FTI` 2021-02-16、`STLA` 2021-03-15、`ITUB` 2021-10-04、`DSX` 2021-11-30、`CNH` 2022-01-03、`GSK` 2022-07-22、`ABB` 2022-10-03、`NVS` 2023-10-04、`LEN` 2025-01-21、`LEN-B` 2025-01-21、`SONY` 2025-09-29、`HAFN` 2026-12-18。
  - 换股、合股时另外付的现金记进分红，加 8 笔：`IHG` 2016-05-09、2019-01-14，`IMOS` 2016-11-01，`TRI` 2018-11-27、2023-06-23、2026-05-04，`MFGP` 2019-04-30，`NVRI` 2026-06-02。把送股、分拆的股份折成美元记成现金的删 10 笔：`ARCO`、`BBD`、`BBDO`、`CYN`、`GHI`（2 笔）、`QVCAQ`、`QVCGB`、`TR`、`XLF`。
  - 每次都用除权前后的价格核对过。多数查到了公司公告、监管文件或交易所、清算所的通知；`CHTR`、`ABB`、`SONY`、`STLA`、`CANG`、`GSK`、`CNH`、`IHG` 2017、`QGEN` 2025 和 2026 没有读到原文，`BBD` 2016 用的是另一家数据商的记录。
- **美股里挂错公司的历史改挂了**（[#62](https://github.com/AlphaPilotHQ/apilot/issues/62)、[#69](https://github.com/AlphaPilotHQ/apilot/issues/69)）：老公司分拆、被收购以后代码给了新公司，数据源把两家连在一个代码下；还有几只合股同一天换代码，历史断成了两段。日线、小时线和各参考表一起改，只改代码，价格和成交量没动。
  - 老公司的历史挪走：`AA`（2016-11-01 前）和 `ARNC`（2020-04-01 前）→ `HWM`，`DLPH`（2017-12-05 前）→ `APTV`，`AAN`（2020-12-01 前）→ `PRG`，`BHVN`（2022-10-04 前）→ `BHVN-202210`，`RNA`（2026-02-27 前）→ `RNAM`，`FOXA`、`FOX`（2019-03-19 前，21 世纪福克斯）→ `TFCFA`、`TFCF`，`PKY`（2016-10-07 前）→ `PKY-201610`。`AA` 2016-11-08 那笔 0.09 美元分红是老公司付的，也归 `HWM`；`FOX`、`FOXA` 2019-04-05 的 0.18 美元，老福克斯以收购没完成为前提宣布，没有派，删掉。
  - `UA` 和 `UAA` 对换：2016 年两类股票改名时，数据源把两边的历史接反了。
  - 断开的接上：`RYET` → `FMND`、`NXTC` → `AVRX`、`JATT` → `TLWR`、`OMEX` → `AOMC`。旧代码不再有行情，策略、因子里写了的要换成新代码。
  - 删掉改名后留在旧代码下的零星行情，日线共 82 行：`ARKB`（现在是 `TBIT`）、`FULC`（`SLTE`）、`LAB`（`TRLN`）、`XPON`（`ENGY`）、`OMH-202607`（`OMSW`）。数据源事后改过 2026 年 7–9 月的均价，那些天没认出是同一家公司。新代码下的行情是全的。
  - `ciks/us` 改正 `LAC`、`PNK`、`NVRI` 换公司编号的日期，分别是 2023-10-04、2016-04-29、2026-06-02。
- **美股分红 `dividends/us`**：改金额 411 笔，删 108 笔，改除息日 1 笔。
  - 39 家加拿大公司的 411 笔，存的是加元，改成美元（[#63](https://github.com/AlphaPilotHQ/apilot/issues/63)）。原来的数大 23%–38%。例如 BCE 2018-03-14 由 0.755 改为 0.583。
  - 同一笔记了两遍的删 84 笔（[#64](https://github.com/AlphaPilotHQ/apilot/issues/64)），挂到别的证券上的删 24 笔、改除息日 1 笔（`FF` 改为 2024-04-10，[#70](https://github.com/AlphaPilotHQ/apilot/issues/70)）。
  - 以后标着外币的分红，等派发后数据源换成美元再收，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
- **美股参照股数 `shares/us`**：改正 39 个代码、约 180 行（[#68](https://github.com/AlphaPilotHQ/apilot/issues/68)）。多是一份存托凭证抵几股折错了，或者没跟着后来的拆股调：`TAL` 小了 9 倍，`WMB`、`BEPC`、`BIP` 是 Nasdaq 给的市值不对。
  - 39 个代码：`AIRI`、`AMBO`、`AZI`、`BBUC`、`BEPC`、`BIP`、`BWAY`、`COE`、`CX`、`FRGT`、`HCM`、`HDL`、`HKD`、`IPX`、`JDZG`、`JMIA`、`LEN`、`LEN-B`、`LINK`、`MREO`、`MSC`、`PRTC`、`PUK`、`PYPD`、`QGEN`、`QNME`、`RUBI`、`SIMO`、`SLN`、`SNN`、`TAL`、`TKLF`、`UCL`、`WCN`、`WMB`、`XNET`、`ZBAO`、`ZEPP`、`ZLAB`。
  - `AMBO`、`HKD`、`WMB` 以后不再取 Nasdaq 的，见[源头数据里的错误](docs/source-errors/us-filings.zh-CN.md#nasdaq-给的市值)。
- 上面几项一起影响 `fundamentals/1d/us` 的 117 个代码、`events/1d/us` 的 227 个代码。
- 重新下载：需要，`kline/1d/us`、`kline/1h/us` 全部年份，`splits/us`、`dividends/us`、`earnings/us`、`shares/us`、`ciks/us`、`index_members/us`、`profile/us`，以及 `fundamentals/1d/us`、`events/1d/us`、`metrics_ttm/us`。用到这些股票的回测和因子检验要重跑。
- **新增 Binance 永续的日线 `kline/1d/binance`**：由 `kline/1h/binance` 合成，2020 年起，每天更新。这两条在 `index.json` 里记上了各合约的杠杆。
  - Binance 的合约从此是可以回测的标的：`BTC-USDT-PERP`、`1000PEPE-USDT-PERP`，池是 `binance_top80pct`、`binance_top50pct`、`binance_top20pct`。价格和 Hyperliquid 的永续一样读综合行情，只换合约单位；下架时间、杠杆、池的成分按 Binance 自己的。
  - 重新下载：不需要。
- **A 股风险警示 `st/cn`**：3 只沪市股票的 `*ST` 开始日提前一个交易日，改为复牌当天（[#72](https://github.com/AlphaPilotHQ/apilot/issues/72)）：`600581.SH` 2026-03-31，`600476.SH`、`600537.SH` 2026-04-29。它们停牌一天，复牌当天就戴帽，原来记成了下一个交易日。都和公司公告原文对过。
  - 影响共 3 个股票日：按 `st/cn` 剔除风险警示股时，原来会在复牌当天漏掉它们。
  - 重新下载：需要，`st/cn`。

## 2026-12-24

- **深市 ETF 份额里代码带空格的行删掉了**（[#71](https://github.com/AlphaPilotHQ/apilot/issues/71)）：`shares/cn` 删 1,566 行，是 783 只深市 ETF 2026-12-22、12-23 两天的份额，代码写成了 `159915  .SZ` 这样。深交所一天的份额先出参考版、次日早间换成正式版，参考版的代码末尾带空格；原来取早了，现在等正式版出来再取。
  - 正常代码 2026-12-23 的份额，在 12-25 的例行更新里补上；`fundamentals/1d/cn` 里同样的错行也在那次重算时去掉。
  - 股票、沪市 ETF 和行情不受影响。
  - 重新下载：用到深市 ETF 份额的才需要，2026-12-25 以后下 `shares/cn`、`fundamentals/1d/cn` 2026 年。
- **美股换了申报主体的公司，近一年的数补上了**（[#56](https://github.com/AlphaPilotHQ/apilot/issues/56)）：换控股公司、换注册地以后 SEC 的公司编号跟着变，新主体的季报里没有上年全年，`fundamentals/1d/us` 的近一年营收、净利润、现金流就空着，一直空到它交出第一份年报。现在用旧主体的上年全年接上，补了 55 个代码，已有的数没有改。
  - 例如 `XOM` 2026-11-03 起：近一年营收 3,966 亿美元，净利润 406 亿美元，原来是空的。
  - 两个主体至少有两个科目的上年数对得上才接，借壳、分拆出来的不接。从换主体那天起才用，不会提前看到。
  - 55 个代码：`AAMI`、`ABTS`、`ADEA`、`AIOT`、`AMST`、`APA`、`ARCT`、`ASRT`、`AVGO`、`BH`、`BH-A`、`BLK`、`CATM`、`CBAT`、`CLB`、`CLBK`、`CLMT`、`CPHC`、`CPLG`、`CR`、`DD`、`DINO`、`DIS`、`DK`、`DKNG`、`DMRC`、`ECOL`、`ECOLW`、`FUN`、`GEG`、`HHH`、`HONE`、`INBX`、`JSM`、`LGCY-201906`、`LSBK`、`MAA-PI`、`MPU`、`MRVL`、`NAVI`、`NVRI`、`NWE`、`PFSI`、`PVBC`、`RCM`、`REAX`、`SMC`、`VWAV`、`VWAVW`、`XERS`、`XOM`、`XPRO`、`XRX`、`ZNB`、`ZYME`。
  - `SYY` 的切换日定早了五个多月，`ciks/us` 由 2026-07-01 改为真正接替的 2026-12-16。中间的营收、利润、资产、负债补上了；`events/1d/us` 补上了这段时间旧主体名下的内部人交易。
  - 新主体交出第一份报表之前仍然是空的，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`ciks/us`、`fundamentals/1d/us`、`events/1d/us`、`metrics_ttm/us`。用到这些股票基本面的回测和因子检验要重跑。
- **六家外国公司的股数改正**（[#61](https://github.com/AlphaPilotHQ/apilot/issues/61)）：`shares/us` 从 2026-12-10 起用 Nasdaq 的市值 ÷ 价格，这六家 Nasdaq 给的不对，改回公司年报、半年报的股数，以后也不再取 Nasdaq 的。
  - 改后的股数：`KOF` 16.81 亿 → 2.10 亿，`RACE` 2.34 亿 → 1.77 亿，`EMBJ` 5.42 亿 → 7.23 亿，`RIO` 12.56 亿 → 16.26 亿，`KLAR` 7.06 亿 → 3.78 亿，`ONON` 6.03 亿 → 3.31 亿。各自错在哪见[源头数据里的错误](docs/source-errors/us-filings.zh-CN.md#nasdaq-给的市值)。
  - `ONON` 原来 2026-12-10 之前没有股数，现在从 2026-03-04 起就有。其余五家只改 2026-12-11 以后的。
  - 重新下载：用到这六家的才需要，`shares/us`、`fundamentals/1d/us`、`metrics_ttm/us`。
- **美股里外国公司的历史股数补上了**（[#21](https://github.com/AlphaPilotHQ/apilot/issues/21)）：`shares/us` 新增 1,789 行、251 个代码，多数从 2018 年起。原来 TSM、BABA、TM、ASML、NVO、SAP 这些在 2026-12-11 以前没有股数，算不出市值、市盈率。
  - 例如 `TSM` 2024-06-28：收盘 173.81 美元，股数 51.86 亿份（折成存托股份），市值约 9,015 亿美元。
  - 数取自各公司当年的年报：各类普通股的总数，扣掉库存股，再除以年报写明的一份存托股份折几股。从年报受理那天起才用得上，不会提前看到。
  - 其中 63 行股数为空：那段时间算不出，或者刚合并、大笔增发，旧的股数已经不对，不沿用更早的数。
  - 只新增，原来有股数的日子不变。
  - 还有些小误差和没补的，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`shares/us`、`fundamentals/1d/us`、`metrics_ttm/us`。按市值、估值选美股的回测和因子检验要重跑，可选的股票变多了。
- **美股分红 `dividends/us`**：补上 LianBio（`LIAN`）2024-03-15 除息的特别分红，每股 4.80 美元，其他行没动。原来当天显示跌 93%，算上分红是涨 3.2%。
  - 重新下载：用到 `LIAN` 的才需要，`dividends/us`，以及下一次例行更新后的 `events/1d/us`。
- **美股改名断开的历史接上了**：110 个改过的旧代码并到现在的代码下，日线、小时线和各参考表一起改（[#16](https://github.com/AlphaPilotHQ/apilot/issues/16)）。原来旧代码在改名那天被回测当成退市卖掉，新代码像刚上市，动量、均线要重新攒够天数。
  - 例如 Dayforce（`DAY`）原来从 2024-02-01 才有行情，现在从 2018-04-26 开始，之前那段原来在 `CDAY` 下。标普 500 成分里有 4 家：`COG` → `CTRA`，`CDAY` → `DAY`，`LB-202108` → `BBWI`，`CBS` → `VIAC` → `PARA-202508`。
  - **旧代码不再有行情**：策略、因子里写了旧代码的，要换成新代码。110 对是（改过两次的列两对）：`ADRO` → `KDNY`、`AFIN` → `RTL`、`AGII-201805` → `ARGO`、`AHC` → `DALN`、`AI-202010` → `AAIC`、`AMSWA` → `LGTY`、`ANPC` → `FRES`、`AONE` → `MKFG`、`APSG` → `GBTG`、`ATMR` → `FATH`、`AXON-201709` → `SIOX`、`BCEI` → `CIVI`、`BHG` → `NEUE`、`BLI` → `CELL`、`BNRE` → `BNT`、`BRPM` → `FAZE`、`BTN` → `FGH`、`BYN` → `PNST`、`CAPN-201705` → `SLNO`、`CATB` → `ATXS`、`CBAH` → `AMPS`、`CBS` → `VIAC`、`CBS-A` → `VIACA`、`CBTX` → `STEL`、`CDAY` → `DAY`、`CINR` → `SIRE`、`CLI` → `VRE`、`CLNS` → `CLNY`、`CLNY` → `DBRG`、`COG` → `CTRA`、`CPG` → `VRN`、`CPSI` → `TBRG`、`CPTA` → `LRFC`、`CRSA` → `LVOX`、`CUI` → `OEG`、`DAVE-201909` → `BBQ`、`DGNS` → `CVT`、`DRAD` → `STRR-202508`、`DYNX` → `ETHM`、`EBR` → `AXIA`、`ENNV` → `FSRD`、`ENVI` → `GRNA`、`ERYP` → `PHXM`、`EVLV-201907` → `IMBI`、`FCAC` → `SHCR`、`FDEF` → `PFC`、`FEYE` → `MNDT`、`FSII` → `PRDS`、`FVE` → `ALR`、`FWBI` → `GRDX`、`GHVI` → `MTTR`、`GRAF` → `VLDR`、`GRAY` → `CALC`、`GRIF` → `INDT`、`HIIQ` → `BFYT`、`HOL` → `ASTR`、`HSC` → `NVRI`、`HTBX` → `NHWK`、`HWAY-201701` → `TVTY`、`INCR-201801` → `SYNH`、`INS` → `CCRD`、`IVAN` → `SES`、`KIRK` → `TBHC`、`LAWS` → `DSGR`、`LAZY` → `GORV`、`LB-202108` → `BBWI`、`LNFA` → `ZFOX`、`LPI` → `VTLE`、`LSAQ` → `SNCE`、`MACQ` → `ADTH`、`MCG` → `SHCO`、`MCMJ` → `LFLY`、`MDGS` → `XYLO`、`MLNK-201802` → `STCN`、`MOTV` → `FRGE`、`NAYA` → `IVF`、`NETE` → `MULN`、`NILE` → `GPUS`、`ONE` → `AIU`、`OPHT` → `ISEE`、`OSMT` → `RVLP`、`PBTS` → `XTKG`、`PCPL` → `ETWO`、`PFMT` → `PHLT`、`PICO` → `VWTR`、`PRSC` → `MODV`、`PUB` → `ALTA`、`PVAC` → `ROCC`、`RAAC` → `BGRY`、`RACA` → `PNT`、`REPH` → `SCTL`、`RLGY` → `HOUS`、`RMG` → `RMO`、`ROCR` → `QTEK`、`SCHN` → `RDUS`、`SNPR` → `VLTA`、`SPAR` → `SHYF`、`SSS-201608` → `LSI`、`SVMK` → `MNTV`、`SVOK` → `BOXD`、`TRMR` → `NEXN`、`TRMR-201709` → `TLRA`、`TRWH` → `BALY`、`TRXC` → `ASXC`、`UHALB` → `UHAL-B`、`VACC` → `BRNS`、`VIAC` → `PARA-202508`、`VIACA` → `PARAA`、`WTW-201904` → `WW`、`XON` → `PGEN`。
  - `kline/1d/us` 改了 100,138 行，`kline/1h/us` 改了 824,213 行，只改代码，价格和成交量没动。改名当天的涨跌现在算得出来，开盘相对前收的涨跌幅中位数是 2.2%。
  - `splits/us`、`dividends/us`、`ciks/us`、`index_members/us` 的行跟着改；`profile/us` 去掉旧代码的行。`earnings/us`、`shares/us` 每段时间用当时那个代码下的行，两个代码重复存的去掉。
  - `events/1d/us` 的 `dividend_ttm` 现在跨过改名日累计，改名后一年里原来只有新代码下的那几次；`eps_surprise` 在改名前补上了一部分。`fundamentals/1d/us` 的 `shares_out` 按改名之后的拆股、合股折算。营收、利润、资产、内部人交易不变。
  - 标普 500 每日等权，2016-01 至 2026-12-23 累计 +195.8%，接上前后差不到 0.1 个百分点。
  - 有些没有接，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`kline/1d/us`、`kline/1h/us` 全部年份，`splits/us`、`dividends/us`、`earnings/us`、`shares/us`、`ciks/us`、`index_members/us`、`profile/us`，以及 `fundamentals/1d/us`、`events/1d/us`、`metrics_ttm/us`。用到这些股票的回测和因子检验要重跑。
- **美股拆股 `splits/us`、分红 `dividends/us`**：补上 75 次漏掉的拆股、合股、换股和分拆，原来 `load_bars` 在这些日子会给出假的暴涨、暴跌。例如 Riot（`RIOT`）2016-03-31 是 8 合 1，原来当天显示涨 8 倍左右。
  - 补上的：`SINT` 2016-01-25、`MTW` 2016-03-04、`EIGR` 2016-03-23、`RIOT` 2016-03-31、`PNK` 2016-04-29、`OSG-202407` 2016-06-13、`ERNA` 2016-06-17、`SNOA` 2016-06-27、`MDGL` 2016-07-25、`LKFN` 2016-08-08、`SEEL` 2016-10-24、`VRDN` 2016-11-07、`SLS` 2016-11-14、`IMMP` 2016-12-28、`BTI` 2017-02-14、`XTIA` 2017-03-01、`ARMP` 2017-04-25、`CIVI` 2017-05-01、`ETP` 2017-05-01、`ALT` 2017-05-05、`IRD` 2017-05-05、`ELDN` 2017-05-11、`SBSW` 2017-05-19、`SLGN` 2017-05-30、`SRL` 2017-07-14、`DARE` 2017-07-20、`MTEM` 2017-08-02、`QUIT` 2017-08-03、`RMGN` 2017-08-15、`COHN` 2017-09-05、`ACER` 2017-09-21、`MLNT` 2017-11-06、`SINT` 2017-11-10、`ARCT` 2017-11-16、`SES-202005` 2017-12-04、`SLS` 2018-01-02、`RCKT` 2018-01-05、`FABC` 2018-01-31、`DHCP` 2018-02-12、`UAVS` 2018-03-27、`SDRL-202006` 2018-07-03、`SPB` 2018-07-16、`YVR` 2018-10-15、`TPST` 2018-12-10、`SEEL` 2019-01-24、`PULM` 2019-02-06、`XFOR` 2019-03-14、`CCEC` 2019-03-28、`YDKG` 2019-04-11、`IRD` 2019-04-12、`IMUX` 2019-04-15、`TST` 2019-04-26、`ARMP` 2019-05-10、`CEI` 2019-07-08、`PALI` 2019-07-18、`DCOY` 2019-07-22、`SES-202005` 2019-07-22、`HIND` 2019-07-25、`GPUS` 2019-08-06、`IGLD-201911` 2019-08-16、`OCGN` 2019-09-30、`FABC` 2020-05-29、`WLL` 2020-09-02、`USWS` 2022-08-05、`IMTE` 2023-10-17、`NEXR` 2023-11-03、`SCPX` 2024-07-18、`JBIO` 2025-04-29、`AIFU` 2025-05-21、`KG` 2025-05-28、`WW` 2025-07-07、`WOLF` 2025-09-29、`QH` 2026-04-27、`RITR` 2026-11-12、`SLTE` 2026-12-15。其中 `CCEC` 那天 7 合 1，又分拆出油轮业务，记成两行。
  - 破产重组换新股的按老股东换到的股数记，例如 Wolfspeed（`WOLF`）2025-09-29 每股换 0.008352 股，`WW`、`WLL`、`CIVI` 也是。`SBSW` 2017-05-19 是配股，按除权参考价折算。
  - 有一半左右有公司或监管文件，其余按另一家数据商的拆股记录，并核对过除权前后的价格。
  - `SPLP-PA` 2020-05-29 的送股比例由 1.00375 改为 1.015。
  - 分红删掉 10 笔、改 1 笔。付的是股票、拆股表里已经记过的，不再记成现金：`CMCT` 2024-09-25，`METC` 2024-12-02、2025-02-28，`METCB` 2024-12-02、2025-09-05、2025-12-05，`SAN` 2020-11-12，`SPLP-PA` 2020-05-29。`FSK` 2020-06-16 同一笔记了两遍，`BTI` 2017-02-14 那天没有分红。`SLGN` 2017-05-30 由 0.09 改为 0.18：除息当天又拆股的，一律记拆股前每股的金额。
  - `events/1d/us` 的 `dividend_ttm`：除息当天又拆股、合股的，那笔分红现在一起折算，和 `load_bars` 一致，原来漏了当天的比例。2016 年以来 53 笔、约 20 只。多数是 1%–5% 的送股，影响很小；差得多的例如 `JBIO` 2025-04-29 的 2.4 美元，折到 35 合 1 之后是 84 美元。`metrics_ttm/us` 的股息率跟着变。
  - 重组、并购的几十次，除权后到下一份申报之前市值偏小，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`splits/us`、`dividends/us`、`fundamentals/1d/us`、`events/1d/us`、`metrics_ttm/us`。用到这些股票的回测和因子检验要重跑。
- **A 股送转 `splits/cn`、分红 `dividends/cn`**：改正 61 行送转、5 笔分红（[#58](https://github.com/AlphaPilotHQ/apilot/issues/58)）。
  - 误把历年的送股读成这次的，删掉 8 行：`300272.SZ` 2021-06-07、2022-06-01、2023-05-31、2024-05-28、2024-09-04、2024-12-24，`003041.SZ` 2024-06-05，`000899.SZ` 2016-06-07。开能健康（`300272.SZ`）原来这 6 天每次都显示假涨约 20%。
  - 比例错的 2 行：`600611.SH` 2016-06-13 由 1.3 改为 1.5，`600884.SH` 2016-06-20 由 1.8 改为 2.0。漏记的补 3 行：`301106.SZ` 2024-05-24 是 1.4，`300453.SZ` 2021-04-29 是 1.5，`301097.SZ` 2026-06-08 是 1.384445。
  - 有回购股份的，回购的不参与送转，比例改成公告写明的折算后的数，共 48 行，中位数差 0.24%，最大差 2.6%（`300234.SZ` 2020-04-21 由 1.8125392 改为 1.766366）：`000926.SZ` 2024-07-08、`002393.SZ` 2026-04-28、`002768.SZ` 2026-06-18、`300067.SZ` 2019-05-14、`300234.SZ` 2020-04-21、`300421.SZ` 2019-04-24、`300459.SZ` 2019-07-01、`300492.SZ` 2020-06-23、`300605.SZ` 2018-07-06、`300639.SZ` 2019-04-30、`300655.SZ` 2023-07-10、`300702.SZ` 2018-06-12、`300732.SZ` 2020-06-09、`300732.SZ` 2021-04-30、`300751.SZ` 2023-05-25、`300806.SZ` 2026-07-27、`300818.SZ` 2024-04-29、`300822.SZ` 2024-06-07、`300826.SZ` 2026-06-10、`300861.SZ` 2025-07-08、`300896.SZ` 2024-04-29、`300938.SZ` 2024-05-27、`300938.SZ` 2025-05-29、`300985.SZ` 2024-06-12、`301158.SZ` 2026-05-28、`301230.SZ` 2026-07-16、`301330.SZ` 2025-06-04、`301382.SZ` 2024-05-31、`600570.SH` 2021-07-16、`600580.SH` 2025-06-27、`600694.SH` 2024-06-11、`600732.SH` 2023-06-16、`600826.SH` 2024-06-28、`603052.SH` 2025-06-23、`603100.SH` 2024-07-15、`603158.SH` 2021-06-22、`603237.SH` 2024-07-08、`603278.SH` 2019-04-16、`603303.SH` 2019-05-28、`603319.SH` 2019-04-16、`603393.SH` 2021-05-27、`603499.SH` 2019-06-19、`603819.SH` 2019-06-13、`603819.SH` 2020-06-24、`605009.SH` 2025-06-12、`605128.SH` 2025-05-22、`605128.SH` 2026-06-02、`688169.SH` 2024-08-08。
  - 分红：删 `002873.SZ` 2021-11-10（那次只转增），补 `300441.SZ` 2021-08-20 的 0.15，`301097.SZ` 的除息日由 2026-06-02 改为 06-08、金额 0.5004425，`159922.SZ` 2024-12-02 由 0.1292 改为 0.323（原来是拆分后每份的）。
  - 重新下载：需要，`splits/cn`、`dividends/cn`、`fundamentals/1d/cn`、`metrics_ttm/cn`。用到这些股票的回测和因子检验要重跑。

## 2026-12-23

- **美股总股数 `fundamentals/1d/us` 的 `shares_out`**：重算了 2016 年以来的历史，变了一倍以上的有 1,424 个代码，占有股数的股日的 3.5%（[#39](https://github.com/AlphaPilotHQ/apilot/issues/39)）。营收、利润、资产等其他列不变。
  - 原来拿申报封面上的股数和第三方的加权平均股数比，差一倍以上就用第三方的。但第三方的数自己常错：有的没按后来的拆股调过，有的把破产换股的比例算了进去，刚并购完的还停在并购前。例如沃尔玛（`WMT`）2016-06 到 2017-03 只有实际的三分之一，华纳兄弟探索（`WBD`）2022-04 到 2022-08 是 5.9 亿股、实际 24.3 亿，普莱克斯（`PX`）2016-01 到 2017-04 只有实际的 6%。
  - 现在和公司自己最近一次报的加权平均股数比，对不上的才用第三方的。名称写明是存托股份（ADS）的代码，封面的数和第三方的差一半以上时，当作普通股数，不用。
  - 封面日之后、申报之前拆过股的，封面上写的多数已经是拆后的数，原来又乘了一遍，例如百富门（`BF-B`）2016-09 到 2016-12 多算一倍。
  - 用公司年报里的公众持股市值筛过一遍：成交额前 1000 的股票里，股数明显对不上的从 17,896 个股日降到 8,901 个（9,667 个不再对不上，672 个变得对不上）。剩下的里有一部分是那个市值自己的口径不同，例如跟踪股 `FWONK`。
  - 成交额前 1000 里变了一倍以上的有 200 个代码、14,924 个股日，标普 500 成分里有 15 个：`PX`、`DD`、`WMT`、`WTW`、`CTRA`、`WBD`、`BF-B`、`MET`、`COTY`、`IFF`、`UA`、`KDP`、`NKE`、`AMTM`、`ARNC`。
  - 原来有数、现在变空的有 4,218 个股日、48 个代码，都是封面的数用不了、又没有第三方股数可用的。成交额前 1000 里有 115 个，其中 80 个原来是上市前空壳公司的 100 股、1,000 股。
  - 少数公司变差了，主要是并购、SPAC 合并和刚上市的几周到几个月，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，下一次例行更新后的 `fundamentals/1d/us`；最新的市值、估值 `metrics_ttm/us` 有 68 个代码变 2% 以上（普通股票 42 个），另有 6 个变空。用到市值或 `shares_out` 的美股回测、因子检验要重跑，只用价格的不受影响。
- **美股标的表 `profile/us`**：补上 8,158 个原来没有的代码，加一列证券类型 `securityType`（[#60](https://github.com/AlphaPilotHQ/apilot/issues/60)）。原来只有今天在市的和退市的基金，拿它当股票池会有幸存者偏差。
  - 现在 `kline/1d/us` 里的每个代码都有一行，共 22,933 行。补的几乎都是退市的，`isActivelyTrading` 为假，例如推特（`TWTR`）、Celgene（`CELG`）。之后退市的也会留着。
  - `securityType`：`stock` 股票、`etf` 基金（和 `isEtf` 一致，含 ETN）、`preferred` 优先股、`warrant` 权证、`unit` 单位、`right` 配股权、`debt` 债券。从代码后缀和名称认出来的，口径见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 补的里面有 3,969 只股票、475 只基金，其余多是 SPAC 的单位和权证。
  - 原来标成基金的退市证券里，17 只其实是债券、权证或股票，改过来了，例如 `CTZ` 是 Qwest 的债券，`GSD` 是 Global Systems Dynamics 的股票。
  - 名称主要取自网上存档的当年的 Nasdaq 代码目录，少数取自 SEC、Alpaca 和发行人公告。362 个没有名称，其中 113 个类型也为空，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - UTC 03:20 又补了 206 个名称，这之前下载的要重新下载：35 只股票原来类型为空，只筛 `stock` 会漏掉，例如破产的 Yellow（`YELLQ`）；77 只基金原来 `isEtf` 为假。
  - `isEtf` 为假的不再等于今天在市的：只要在市的筛 `isActivelyTrading`，只要股票的筛 `securityType`。
  - 内置股票池 `us_top1000` 重算后，2016 年以来有 3 天各多 1 只成分（都在 2019 年 1 月），其余不变。标普 500、纳斯达克 100 不受影响。
  - 重新下载：需要，`profile/us`。
- **美股代码和公司的对应表 `ciks/us`**：删掉 5 行，是把旧基金挂到了后来用同一个代码的公司上，例如 `FIG-202505` 是 Simplify 的一只 ETF，原来挂的是 Figma。另外 4 个是 `FIEE-202306`、`JAMF-202001`、`PPLC-202009`、`RTL-202005`。
  - 重新下载：用到这 5 个代码的才需要，`ciks/us`，以及下一次例行更新后的 `fundamentals/1d/us`。
- **美股拆股 `splits/us`**：再补 34 次漏掉的分拆，改正 1 次，其他行没动（[#51](https://github.com/AlphaPilotHQ/apilot/issues/51)）。原来 `load_bars` 在这些日子会给出假的下跌，例如 SolarWinds（`SWI`）2021-07-20 分出 N-able，当天显示跌 39.7%，补上后是跌 2.8%。
  - 补上的和改正的：`GRA` 2016-02-04、`AWI` 2016-04-04、`SW` 2016-05-16、`IDT` 2016-06-02、`HRI` 2016-07-01、`EBS` 2016-08-01、`JCI` 2016-10-31、`OSG-202407` 2016-12-01、`TGNA` 2017-06-01、`CKH` 2017-06-02、`FNF` 2017-10-02、`CNX` 2017-11-29、`FLNT` 2018-03-27、`IDT` 2018-03-27、`SRC` 2018-06-01、`KLXI` 2018-09-17、`TMX` 2018-10-01、`SIR` 2018-12-28、`IRWD` 2019-04-02、`NVS` 2019-04-09、`ENSG` 2019-10-01、`NUAN` 2019-10-02、`REPH` 2019-11-22、`BIP` 2020-03-31、`MSGK` 2020-04-20、`BEP` 2020-07-30、`SWBI` 2020-08-25、`PDLI` 2020-10-02、`SNX` 2020-12-01、`MRK` 2021-06-03、`SWI` 2021-07-20、`XPO` 2021-08-02、`LB-202108` 2021-08-03、`IBM` 2021-11-04、`ADEA` 2022-10-03。
  - 改正的是 `CKH`：原来把每股分到的 1.005 股直接当成了拆股比例，现在是 1.553。
  - `HRI` 分出赫兹的同一天 15 合 1，两件事各记一行；原来当天显示涨 198.6%，合股前的市值也只有实际的 1/15。
  - 每股分到多少股子公司，24 次按公司文件，11 次用另一家数据商的调整比例核对过。比例和其他分拆一样，按当天两边的收盘价折算。
  - 已知还缺 10 次，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - `fundamentals/1d/us` 的 `shares_out`、`events/1d/us` 的 `dividend_ttm` 在下一次例行更新里按新表重算。
  - 重新下载：需要，`splits/us`，以及下一次例行更新后的 `fundamentals/1d/us`、`events/1d/us`。用到这些股票分拆前后价格的回测要重跑；标普 500 等权 2016 年以来的年化收益不变，仍是 12.3%。

## 2026-12-22

- **新增 A 股热度排名 `popularity/cn`**：东方财富个股人气榜，沪深每只股票每天的名次，列为 `date`、`symbol`、`eastmoney_rank`，1 是最热（[#49](https://github.com/AlphaPilotHQ/apilot/issues/49)）。
  - 从 2025-12-22 起，来源只给最近一年，更早的取不到；之后每天加一天，周末和节假日也有。
  - 名次是北京时间当天最后一次的，**从次日起才能用**，拿它在当天收盘时选股等于偷看未来。
  - 北交所的股票也占名次但不在表里，所以名次有空档；个别日子两只股票名次相同。
  - 停牌等摘牌的股票照样有名次（28 只，566 行），按热度选股要先排除当天没有日线的。
  - 是参考表，还不能在因子表达式里用。读法：`ap.load_table("cn", "popularity")`。
- **新增 A 股风险警示表 `st/cn`**：每只股票哪天到哪天带 ST、*ST，或处在退市整理期（[#10](https://github.com/AlphaPilotHQ/apilot/issues/10)）。一行一段，列为 `type`、`symbol`、`start`、`end`，2015 年起，之后每天更新。
  - `type`：`ST` 是其他风险警示，`*ST` 是退市风险警示，`delisting` 是退市整理期。`*ST` 换成 `ST` 会记成两段。同时有两种警示的按简称记 `*ST`。
  - 某天带不带：`start` ≤ 那天，并且 `end` 为空或晚于那天。戴帽、摘帽都提前公告，当天开盘前就知道，可以直接用在当天。2015 年之前就带着的，`start` 一律记 2015-01-05。
  - 共 837 只、1,517 段。从全市场自己选股的建议先剔除：2015 年以来 3.0% 的股票日带着 ST、*ST 或在退市整理期，股价最低的一成股票里占 16%。沪深 300、中证 500、中证 1000 成分里不到 0.2%，用这些池的回测基本不受影响。
  - 深市的历史取自深交所的简称变更表。上交所没有这张表，是从每家公司历年公告上的简称和停牌日推出来的：今天在册的全部对得上；同样的推法拿深市 391 次戴帽试过，389 次和官方日期同一天，2 次早一天。
  - 是参考表，还不能在因子表达式里用。读法：`ap.load_table("cn", "st")`。
- **A 股收进 ETF**：沪深两所的 ETF 和股票放在同样的四份数据里，2015 年起，含已退市的（[#14](https://github.com/AlphaPilotHQ/apilot/issues/14)）。原有的股票行不变。
  - 标的表 `profile/cn` 加 1,885 只，`isEtf` 为真：在交易的 1,755 只，已退市的 130 只。标的 id 和股票一样写，如沪深 300 ETF 是 `510300.SH-CNY-STOCK`。
  - 日线 `kline/1d/cn` 加约 164 万行：沪市 1,054 只、深市 831 只。价格未复权，成交量不含大宗交易，和股票一致。
  - 拆分 `splits/cn` 加 179 行，166 只拆过或合过份额；分红 `dividends/cn` 加 1,022 行。这些行的 `announcement`、`announce_date` 为空，因为来自基金清单，不是公告。
  - 和交易所每天公布的涨跌幅逐根对过：164 万根里，按这里的拆分和分红算出来差 0.5% 以上的有 41 根：21 根在拆分当天，交易所按基金净值定参考价，和拆分前的收盘价差几个百分点；19 根在深市冷门 ETF 几乎没成交的日子之后，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)；`510810.SH` 在 2019-08-28 的 1 根，是停牌期间并入了 `510820.SH`，当天恢复交易。
  - 场外基金、LOF、分级基金不收。
  - 从标的表或日线里取全部代码当股票池的，现在会带上 ETF，只要股票就先筛掉 `isEtf` 为真的。
  - 重新下载：需要，`profile/cn`、`splits/cn`、`dividends/cn` 和 `kline/1d/cn` 全部年份。只用股票的回测结果不变，不用重跑。
- **A 股 ETF 加每日总份额**：放在基本面 `fundamentals/1d/cn` 的 `shares_out` 列，和股票的总股数同一列（[#14](https://github.com/AlphaPilotHQ/apilot/issues/14)）。股票的行不变。
  - 约 83 万行、1,860 只，沪市 2015-01 起，深市 2016-12-23 起。ETF 只有这一列，营收、资产等都为空。
  - 是交易所公布的当天收盘后的总份额，**从下一个交易日起才能用**。拆分前的已经折算到今天的口径，和 `load_bars` 的价格相乘，就是按上一个交易日的份额、当天价格算的规模；份额的增减基本就是净申购、净赎回，基金合并等少数情况除外。
  - 新增原表 `shares/cn`：交易所公布的原数，拆分前的没有折算，列和 `shares/us` 一样。拆分时份额在除权日的前一个交易日（`counted`）就变了，自己折算要按可用日 `available` 算：只乘这一天之后除权的拆分。
  - 最新指标 `metrics_ttm/cn` 跟着多出约 1,730 只近期有成交的 ETF，只有收盘价、规模（`market_cap`），分过红的还有股息率，其他为空。只要股票的，用 `profile/cn` 的 `isEtf` 筛掉。
  - 沪市在市的货币 ETF 没有份额，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：要用 ETF 份额的才需要，`fundamentals/1d/cn` 全部年份、`shares/cn`、`metrics_ttm/cn`。只用股票的回测结果不变，不用重跑。
- **美股分红 `dividends/us`**：删掉 90 笔把送股记成现金的，涉及 38 只股票，2020 年起，约占全部的 0.03%（[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）。
  - 按比例送股，来源另记一笔现金分红，金额就是送股比例。例如南方铜业（`SCCO`）2024-08-09 每股派 0.6 美元、送 0.56% 的股，原来还多一条 1.0056 美元。真派的现金没有动。
  - 送股本身一直在 `splits/us` 里，价格的换算不变。`events/1d/us` 的 `dividend_ttm`、`metrics_ttm/us` 的 `dividend_yield` 跟着重算，这 38 只原来偏高。
  - 重新下载：需要，`dividends/us`、`events/1d/us` 全部年份、`metrics_ttm/us`，等采集器更新后的下一次例行更新。
- **美股基本面 `fundamentals/1d/us`**：近一年的营收、净利润、经营现金流、自由现金流，不再被季报里的错数带偏。影响 288 个代码、823 行，约占全部的 0.07%，进过成交额前 1000 的有 45 个。
  - 有的公司在季报附注里列上一全年的数，其实只是一块业务的，却标成了全公司的。原来拿它盖掉年报的数，要到下一份年报才恢复。例如 Church & Dwight（`CHD`）2023-04-28 起的近一年营收，原来是 3.1 亿美元，改成 55.1 亿；艾默生（`EMR`）2023-05-04 起，从 23.4 亿改成 203.1 亿；Plug Power（`PLUG`）2018-05-11 起的近一年净利润，从赚 1.34 亿改成亏 1.23 亿。
  - 现在季报里的全年数和年报差一倍以上的不用；差得不多的多是分拆、会计准则变更后的重述，照用。真的重述了一倍以上的公司（如 2024 年停掉卖车业务的 `VRM`）要到下一份年报才改过来。
  - 其中 22 只还在交易的股票，最新的值也变，`metrics_ttm/us` 的 `pe`、`ps` 等跟着变。例如 Comfort Systems（`FIX`）的近一年营收从 52.7 亿改成 125.4 亿。
  - `financials/us` 是申报原样，没有改。
  - 重新下载：需要，`fundamentals/1d/us` 全部年份和 `metrics_ttm/us`，等采集器更新后的下一次例行更新按新规则整份重算。涉及这些公司、用到这几列的回测要重跑。
- **美股报表 `financials/us`、基本面 `fundamentals/1d/us`**：一季 12 周或 16 周的公司，近一年的营收、净利润、经营现金流、自由现金流不再每年空一段或晚一季更新（[#54](https://github.com/AlphaPilotHQ/apilot/issues/54)）。
  - 原来只收长度接近 13、26、39、52 周的期间，这些公司的半年报、一季报归不进，整行没收。现在 80 到 380 天的都收，近一年的数按起止日期配对来算。
  - `financials/us` 补 27,900 行，涉及 1,633 家公司，2009–2026 年的文件都有新增，原有的行没动。补的行 `span` 是新值 `other`：按 `span` 挑单季、半年、全年的不受影响，不看 `span`、直接按期末取数的要留意。
  - `fundamentals/1d/us` 有 193 个代码的数变了，进过成交额前 1000 的有 37 个。
    - 补上的：好市多（`COST`）、百事（`PEP`）、`AZO`、`DPZ` 从 2016 年起每年都空一段。例如近一年营收，`COST` 2026-03-12 到 10-07 原来是空的，现在 03-12 是 2,862.7 亿美元；`PEP` 2026-07-09 起原来一直是空的，现在 07-09 是 969.0 亿。
    - 不再晚一季的：克罗格（`KR`）2026-06-27 从 1,476.4 亿改成 1,486.5 亿。
    - 变空的：近一年营收有 42 个代码的 70 个时点从有变空，多数是破产重整、借壳、清算的公司。新期间凑不满一年，原来一直沿用之前的旧数。`AUR` 2022-08 起的 82 天、`INTR` 2023 年初的三个月（净利润）是误伤，只在历史上。
  - 联邦快递（`FDX`）2026-10-29 起的近一年营收从空变成 984.7 亿美元，**偏高约 10%**：它分拆了货运业务，新旧报表口径不同，和 [#55](https://github.com/AlphaPilotHQ/apilot/issues/55) 是同一个问题，还没修。
  - `metrics_ttm/us` 的 `pe`、`ps` 等跟着变，共 9 个代码，如 `PEP`、`DPZ` 的市盈率、市销率原来是空的。
  - 重新下载：需要，`financials/us`、`fundamentals/1d/us` 全部年份和 `metrics_ttm/us`。用到这些公司近一年数的回测要重跑。
- **美股拆股 `splits/us`**：补 11 次漏掉的分拆和 1 次合股，其他行没动（[#51](https://github.com/AlphaPilotHQ/apilot/issues/51)）。原来 `load_bars` 在这些日子会给出假的暴跌，例如联合技术（合并后改名雷神，`RTX`）2020-04-03 分出开利和奥的斯，当天显示跌 41.9%，补上后是涨 5.2%。
  - 分拆：`YUM` 2016-11-01、`ASH` 2017-05-15、`PNR` 2018-05-01、`TNL` 2018-06-01、`ALV` 2018-07-02、`TRN` 2018-11-01、`EQT` 2018-11-13、`BGC` 2018-12-03、`NTGR` 2019-01-02、`OPLN` 2019-06-28、`RTX` 2020-04-03。每股分到多少股子公司，按公司提交给 SEC 的文件；比例和其他分拆一样，按当天两边的收盘价折算。
  - 合股：`PLUR` 2019-07-25 的 10 合 1，原来当天显示涨 963%，补上后是涨 6.3%。
  - 2016–2020 年的分拆还没补全，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - `fundamentals/1d/us` 的 `shares_out` 在下一次例行更新里按新表重算。11 只分拆的，分拆前的股数按同样的比例变，乘上调整后的价格，市值不变。`PLUR` 的股数原来大多已经按合股后算，这次只多 0.3%–28%；2019-07-25 以前的市值原来只有实际的十分之一左右，现在对了。
  - `events/1d/us` 的 `dividend_ttm` 也会变：分拆前派的现金按新的比例折算，和调整后的价格一致。除 `NTGR`、`PLUR` 外的 10 只有变化，一直到分拆后约一年，最晚的是 `RTX`，到 2021-02。
  - 重新下载：需要，`splits/us`，以及重算后的 `fundamentals/1d/us`、`events/1d/us`。用到这 12 只股票 2016 年到 2021 年初价格、市值或股息率的回测要重跑。
- **美股分红 `dividends/us`**：删掉 9 行多记的，其他行没动（[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）。
  - AMC 院线（`AMC`）2023-08-23 的 1.1333：那是和解诉讼时每 7.5 股送 1 股，不是现金，`splits/us` 里已经有这一笔。
  - 巴里克（`B`）2025-05-30：公司公布的是 0.10，多记了一条 0.085。
  - Brookfield Infrastructure（`BIP`）2026-05-29、2026-08-31：每季派 0.455，另外多记了 4 条和 3 条。这两天的合计分别从 1.229、0.849 改成 0.455。2026-11-30 那次也多记了一条 0.34125，现在删了，例行更新会写回来，要等到 2027 年 1 月中旬再删；在那之前 `BIP` 的 `dividend_ttm`、`dividend_yield` 还会偏高约 19%。
  - 重新下载：需要，`dividends/us`。`events/1d/us` 的 `dividend_ttm`、`metrics_ttm/us` 的 `dividend_yield` 在下一次例行更新里按新表重算，之后也要重新下载。用到这三只股票分红的回测要重跑。

## 2026-12-21

- **美股代码和公司的对应表 `ciks/us`**：补 Acorda Therapeutics（`ACOR-202404`，公司编号 `0001008848`）一行，2016-01-04 至 2024-04-11（[#44](https://github.com/AlphaPilotHQ/apilot/issues/44)）。它的报表原来就在 `financials/us` 里，只是对不上代码。
  - 重新下载：用到它的需要，`ciks/us`，以及下一次例行更新按新表重算后的 `fundamentals/1d/us`。
- **美股代码和公司的对应表 `ciks/us`、报表 `financials/us`、基本面 `fundamentals/1d/us`**：补上一批退市、被收购公司的对应关系和全部历史报表，改正一批挂错公司的（[#44](https://github.com/AlphaPilotHQ/apilot/issues/44)）。原来这些公司没有基本面，用基本面选股的历史回测选不到它们。
  - `ciks/us` 从 12,546 行变成 13,141 行。
    - 新增 580 个代码，都是后来退市、被收购或破产的公司，原来表里没有。例如 Celgene（`CELG`）、Allergan（`AGN`）、Red Hat（`RHT`）、E*Trade（`ETFC`）、Tiffany（`TIF`）、硅谷银行（`SIVBQ`）。
    - 16 个旧代码原来挂在后来用了同一个代码的另一家公司上。例如 `RDUS-202208` 是 Radius Health，原来挂的是 Schnitzer Steel；`SE-201702` 是 Spectra Energy，原来挂的是 Sea。
    - 4 个代码整段换成正确的公司：`AIRC`、`DS`、`GCI`、`PRMW`。
    - 11 个代码中途换过申报主体，原来整段挂在后一个主体上，现在前一段接回原来的公司：`AA`、`ARNC`、`APO`、`XRX`、`CR`、`MTCH`、`MSGE`、`SAFE`、`FTI`、`NWN`、`CADE`。例如 `AA` 在 2016-11-01 分拆前是老 Alcoa，原来这一段没有数据；`MTCH` 在 2020-07-01 前原来显示的是母公司 IAC 的合并报表，现在是 Match Group 自己的。
    - `RNA` 在 2026-02-25 前换成正确的公司；2026-02-26 到 2026-05-14 之间是哪家还没核清，先留空。
  - `financials/us` 补这批公司里 528 家的全部历史报表，共 55.6 万行，2009–2026 年的文件都有新增，原有的行没动。`share_classes/us` 跟着加了约 2,500 行。
  - `fundamentals/1d/us` 按新的对应表整份重算，有基本面的代码从 13,278 个增加到 13,842 个，没动过的代码数值不变。每年成交额前 1000 的股票里，年中看不到总资产的：2016 年从 173 家降到 96 家，2017 年 166 到 79，2018 年 104 到 33，2019 年 80 到 16，2020 年 59 到 17，2021 年 31 到 15。标普 500 成分里有日线、年中看不到总资产的：2016 年从 38 家降到 4 家，2018 年 34 到 5，2020 年 12 到 2。
  - 还没补上的见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`ciks/us`、`financials/us`、`share_classes/us`、`fundamentals/1d/us` 的全部文件，以及按对应表重算的 `events/1d/us`。用美股基本面选股、区间早于 2022 年的回测要重跑，原来选不到的退市公司现在能选到，结果会变。
- **美股财报日历 `earnings/us`、事件 `events/1d/us`**：补上 2026 年 1–2 月缺的实际 EPS，改正存成去年同期的 EPS，删掉日期不对的行。`eps_surprise` 有 489 家公司跟着变，都在 2026 年。
  - 缺实际值的是 2026-01-08、01-12、01-20、02-10、02-12、02-13、02-17、02-19 这八天，共 750 行。Nasdaq 按日期的财报日历这几天一直停在发布前的样子，改从它按公司的财报页取：
    - 463 行补上实际值，一致预期也换成同一页的（64 行因此改了，多数只差一两分）。沃尔玛 2026-02-19 是 0.74，预期 0.73。
    - 116 行是没删掉的旧排期，财报实际在别的日子发布，删掉；其中 11 行的真实日期原来没有记录，补在真实日期。
    - 171 行查不到实际值，仍是空的；其中 114 行没有一致预期，本来就算不出超预期。
  - 2026-01-30 存的是去年同期的 EPS：28 行改成真实值，4 行查不到真实值、清空，3 行日期不对、删掉。美国运通从 3.04 改成 3.53，超预期从 −14.4% 改成 −0.3%。
  - 2026-12-11 的 AXR，12-18 的 CCL、DRI、WGO，同样从去年同期改成真实值；12-18 另删 7 行当天没有发布的。WGO 从 0.38 改成 0.22，超预期从 +26.7% 改成 −26.7%。
  - 重新下载：需要，`earnings/us` 和 2026 年的 `events/1d/us`。用到 `events.eps_surprise`、又跑了 2026 年 1 月以后的回测要重跑。
- **美股分红 `dividends/us`**：按公司公告补 9 笔漏掉的分红，其他行没动（[#17](https://github.com/AlphaPilotHQ/apilot/issues/17)）。都是常规和补充分红同一天派、表里只记了一笔的。
  - PennantPark Investment（PNNT）2026 年 4、7、8、9、10、11 月各补一笔补充分红 0.04。每月实际派 0.08，原来只有 0.04；2026 年全年合计从 0.72 改成 0.96。
  - 福特（F）补三笔：2016-01-27 补 0.25（那天合计从 0.15 改成 0.40），2017-01-18 补 0.15（合计 0.20），2018-01-29 补 0.13（合计 0.28）。
  - PNNT 之后的月份还可能少记，原因见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`dividends/us`。`events/1d/us` 的 `dividend_ttm`、`metrics_ttm/us` 的 `dividend_yield` 在下一次例行更新里按新表重算，之后也要重新下载。用到这两只股票分红的回测要重跑。
- **A 股全部数据：沪市代码的后缀从 `.SS` 改成 `.SH`**，如 `600519.SS` 改成 `600519.SH`，和国内通行的写法一致。深市的 `.SZ` 不变，其他列的值都不变。
  - 涉及日线、基本面、融资融券、报表、分红、送转配股、财报日历、最新指标、标的表和指数成分。下面更早的记录里仍是当时的写法。
  - 重新下载：用到 A 股的都需要，自己代码里写的 `.SS` 也要改成 `.SH`。
- **A 股报表 `financials/cn`、基本面 `fundamentals/1d/cn`**：改正 80 份记错报告期、漏收或读反两列的公告，涉及 64 家公司（[#47](https://github.com/AlphaPilotHQ/apilot/issues/47)）。`financials/cn` 删 2,416 行、加 997 行；41 家公司的历史基本面跟着变，最新的值都没变。
  - 53 份定期报告记错了报告期，约占全部的 0.02%：公司把标题的年份写错（多是照抄上一年的），或者巨潮归错了类。例如雪峰科技 603227 从 2016-06-05 起的近一年营收，原来是 1.15 亿元（其实是一个季度的），改成 8.69 亿元。
  - 19 份业绩快报的标题前面带公告号（「临2023-001」），公告号被当成了年份：1 份记错一年，18 份没收进来，这次补上。
  - 兰花科创 600123 在 2015、2016 年有 9 份报告（其中 1 份也在上面的 53 份里）的资产负债表把年初排在期末前面，两列读反了：2015-09-30 总资产从 218.3 亿元改成 224.7 亿元。
  - 以后报告期末不早于公告日的报告不收；其余写错标题的，发现了单独改。
  - 重新下载：需要。`financials/cn` 除 2017 年外都有改动；`fundamentals/1d/cn` 是 2015、2016、2018、2019 和 2021 年起。用 A 股基本面又涉及这些公司的回测要重跑。
- **A 股分红 `dividends/cn`、送转 `splits/cn`**：按公告原文补 38 笔漏掉的分红、2 次漏掉的送转，改 2 笔分红的金额、4 次送转的比例（[#28](https://github.com/AlphaPilotHQ/apilot/issues/28)、[#35](https://github.com/AlphaPilotHQ/apilot/issues/35)）。其他行没动。
  - 补的 38 笔分红涉及 30 家公司，约占全部 3.86 万笔的 0.1%。
    - 11 笔是读公告的规则不认这几种写法，规则已经改了，新规则上线后这些写法会自动收：九号公司 689009 从 2024 年起的 4 笔（存托凭证，公告按「每份」写）、柳工 000528 从 2025 年起的 3 笔、泰胜风能 300129 在 2026 年的 2 笔，标题写成「权益派发」的四川路桥 600039 的 2025-07-11、西藏天路 600326 的 2021-07-30。
    - 其余 27 笔逐份看原文补：公司把日期印错（「10 年 31 日」「除权出息日」），表头、金额或标题的写法只出现过一次，扫描件，文字乱码。例如大族激光 002008 的 2019-05-30（日期印成「5 月.30 日」）、长城汽车 601633 的 2021-03-09（表头少一个字）、兖矿能源 600188 的 2019-11-19（金额写成「特别股利」）。
  - 补的 2 次送转都是 10 转 10：国瓷材料 300285 的 2017-06-06、回天新材 300041 的 2016-05-11。原来复权价在除权日凭空跌一半（国瓷材料前收盘 37.24、当天开盘 18.87）。
  - 改的 4 次送转都不是全体股东按同一比例转增（定向转增，或回购的股份不参与）。原来记的是参与的股东的比例，改成交易所算除权参考价用的、按总股本折算的：000409 的 2017-04-24 从 1.1129822 改成 1.0808569，002326 的 2019-09-30 从 1.1206188 改成 1.075274，600691 的 2015-07-09 从 1.32 改成 1.1968，600699 的 2019-07-29 从 1.4 改成 1.36968。
  - 改的 2 笔分红：宝丰能源 600989 的 2021-05-20 从 0.26472 改成 0.32091（原来记成了限售股东拿的），海峡创新 300300 的 2016-07-05 从 0.072 改成 0.0600912（原来记成了股本变动前的方案）。
  - 宝丰能源另外 5 笔、长江电力 1 笔和同花顺不同，是口径不同，没改，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`dividends/cn`、`splits/cn`。`fundamentals/1d/cn`、`metrics_ttm/cn` 在 12-22 的例行更新里按新表重算，之后也要重新下载。用到这 6 次送转之前的价格，或上面 32 家公司（补分红的 30 家，加宝丰能源、海峡创新）分红的回测要重跑。

## 2026-12-20

- **美股分红 `dividends/us`、事件 `events/1d/us`**：删掉交易所测试代码 `CBO-201907` 的行，分红 5 行（2016-02 至 2016-06），事件里由它们算出的 10 行。12-17 从日线、小时线里删测试代码时漏了这两张表（[#5](https://github.com/AlphaPilotHQ/apilot/issues/5)）。
  - 重新下载：不需要。日线里已经没有这个代码，回测、因子和动态池都用不到它。
- **美股分红 `dividends/us`**：改正重复和错误的分红，删改的逐笔对过公司公告或基金的分红记录（[#40](https://github.com/AlphaPilotHQ/apilot/issues/40)）。数据源把同一笔分红记了两条，一条标特别、一条标常规，原来当成两笔都收了。
  - 删了 10 行：
    - 9 行是重复的：TDG 2025-09-02、FIZZ 2026-07-13、PPSI 2024-12-17、MYND 2023-12-13、CURI 2025-06-13、GECC 2024-12-31、WETH 2026-08-17、MKTW 2026-03-18、XLF 2016-03-18。
    - LDRS 2020-09-29 那天没有分红，原来的 200929 是把日期填进了金额。
  - 改了 3 行：BCIC 2025-08-18 两行原来都记成合计 0.49，改成常规 0.47、补充 0.02；PPSI 2024-12-17 的派发日从 2025-01-05 改成 01-07。
  - 同一天、同金额的两笔不都是重复：福特 2025-02-18、MKTW 2025-08-15 和 2025-11-14、PNNT 2026-05-15 和 2026-12-15、USDX 2025-11-26 是真的两笔，没动。
  - 美股事件 `events/1d/us` 的 `dividend_ttm`、最新指标 `metrics_ttm/us` 的 `dividend_yield` 按新表重算：TDG 2025-09-02 的近一年分红从 255 改成 165，FIZZ 现在的股息率从 18.5% 改成 9.3%。
  - 重新下载：需要，`dividends/us`、`metrics_ttm/us`，`events/1d/us` 从 2020 年起。用 `events.dividend_ttm` 又涉及这些股票的回测要重跑。
- **A 股财报日历 `earnings/cn`**：补上 258 家已退市公司的实际披露日，8,003 行，报告期从 2014-12-31 到退市前（[#23](https://github.com/AlphaPilotHQ/apilot/issues/23)）。原来这些公司一行都没有，按财报日期选股的研究会漏掉它们；2016 年 3 月在交易的 2,816 只里，2015 年报没有披露日的从 233 只降到 0。原有的行没动。
  - `date` 取那期报告第一次在巨潮公告的日子，后来撤回重发的也算第一次的。同样的办法拿 200 家在市公司和预约披露里的实际披露日对，查到的 7,745 期全部是同一天。
  - 退市公司的预约日、改期日补不回来，`scheduled`、`rescheduled` 为空。回测里别拿 `scheduled` 是否为空当条件，那等于提前知道哪家会退市。
  - `date` 是第一次披露的日子，之后更正过的报告，更正后的数当时还没有；报表的数以 `financials/cn` 的 `announced` 为准。
  - 仍可能有遗漏：有些公司退市前最后一两期没找到报告，分不清是没发还是巨潮没归类。
  - 重新下载：用到 `earnings/cn` 的需要。平台的回测、因子检验不读这张表，不受影响。

## 2026-12-19

- **A 股报表 `financials/cn`**：2014 年以来的定期报告、业绩预告和快报用新的读法全部重读了一遍（[#31](https://github.com/AlphaPilotHQ/apilot/issues/31)、[#12](https://github.com/AlphaPilotHQ/apilot/issues/12)）。按同一家公司、同一期、同一科目最后的值算，改了 4,311 个（761 家），补了 14,089 个（2,101 家），删了 57 个。
  - 改的多是读错了列、表或正负号：
    - 上年数读成了母公司的：美的集团 2021 年报里的 2020 年营收从 18.5 亿元改成 2,857 亿元，中国银行 2025 年净利润从 2,378 亿元改成 2,430 亿元。
    - 三季报读成了第三季度单季，或者把上年同期当成了本期。
    - 读成了公司债担保人的报表、追溯调整前的对照表：徐工机械 2016 年半年报营收从 102.1 亿元改成 81.4 亿元。
    - 金额折成两行只读到一截：柳工 2024 年报营收从 2 元改成 300.6 亿元。
    - 业绩预告盈亏读反：鞍钢股份 2015 年从盈利改成亏损 43.76 亿元。
  - 补的：2025 年净利润缺 53 家，补回 36 家，农业银行、紫金矿业、格力电器在内；中兴通讯历年、广发证券三季报、万科 2026 年半年报和三季报的利润表原来整张没读出来；其余多是业绩预告、扣非净利润和 2013 年年报的科目。
  - 公司自己印错的数不收，见[源头数据里的错误](SOURCE_ERRORS.zh-CN.md)。
  - 还缺的：有总资产、没有归母净利润的从 614 期减到 308 期，多是扫描件，见 [#22](https://github.com/AlphaPilotHQ/apilot/issues/22)。
  - A 股基本面 `fundamentals/1d/cn`、最新指标 `metrics_ttm/cn` 按新表重算。
  - 重新下载：需要，`financials/cn`、`fundamentals/1d/cn` 全部年份和 `metrics_ttm/cn`。用到 A 股营收、利润、资产、估值的回测要重跑。
- **A 股分红 `dividends/cn`**：改正派发日、公告日，已有的金额都没变（[#13](https://github.com/AlphaPilotHQ/apilot/issues/13)）。
  - 派发日 `pay_date` 改了 511 行，现在一律等于除息日。原来 454 行是空的；52 行早于除息日，是公司在公告里印错了，44 行印成了股权登记日；5 行晚于除息日。A 股的现金红利在除息日当天派发：沪市公告写的全是这样，深市 2.1 万份里 99.7% 是。
  - 公告日 `announce_date` 和公告编号改了 116 行，多是科创板公司。原来记成了除息日前后才发的「实施结果公告」、券商的「受托管理报告」，现在换回公布这次分红的实施公告，公告日提前 4–27 天，多为 6–7 天。
  - 浙江东方 2016 年的除息日从 06-02 改成 06-03（原来读成了股权登记日）。补了建发股份 2018-07-20 的每股 0.2 元。
  - 重新下载：用到派发日、公告日的需要，`dividends/cn`。

## 2026-12-18

- **A 股送转 `splits/cn`、分红 `dividends/cn`**：补上漏掉的送转，改一批送转比例和分红（[#15](https://github.com/AlphaPilotHQ/apilot/issues/15)）。原因是读权益分派实施公告的规则漏了几种写法：标题里没有「实施」的公告没搜到；送股、转增、送转前后总股本、没写年份的日期没认出；PDF 页脚的「3 / 5」页码没去掉，插进了跨页的日期和金额中间。
  - 送转补了 22 次，和通达信 2015 年起的送转逐次对过：海尔智家 2015-07-16 的 10 转 10、新澳股份 2015、2016 年的两次、中央商场 2015-06-12 的 10 送 10 等。还缺 5 次，原因写在 issue 里。
  - 送转改了 36 行的比例。5 行原来漏读了送股或转增：国海证券 2016-05-31、中材节能 2015-05-21 从 1.3 改成 1.5，恒瑞医药 2015-06-15、凌钢股份 2016-05-10、中交地产 2020-06-18 各大了 0.1。昆仑万维 2015-11-11 从 4.0 改成 3.9245（读成了股东大会通过的比例，没读按新股本调整后的）。27 行是 2019 年起有回购股份不参加分派的，原来记的是每股送转多少股，现在按交易所算除权参考价的口径、按总股本折算，多数小 0.1%–0.4%，中一科技 2024-05-14 从 1.4 改成 1.3792。另有 17 行只差不到百万分之一（总股本取整）。
  - 2018 年有回购股份的 3 次（旋极信息 2018-05-25、鹏翎股份 2018-05-07、柏堡龙 2018-07-18）按总股本折算，比交易所当时的口径小 0.2%–0.8%，没修。
  - 分红补了 17 行，原来现金读成 0 或整份没读出来：时代出版 2015、2016 年，物产中大 2015、2016 年，中兴通讯 2015-07-17，蓝思科技 2018-07-02，三元生物 2025 年的两次等。
  - 分红改了 3 行：东莞控股 2026-09-29 从 0.3 改成 0.15；朗科科技 2023 年的除息日从 06-02 改成 06-16，众兴菌业 2017 年的从 02-20 改成 03-31（原来读成了公告里别的日子）。补了 11 行派发日。
  - A 股基本面 `fundamentals/1d/cn`、最新指标 `metrics_ttm/cn` 按新的两张表重算。
  - 重新下载：需要，`splits/cn`、`dividends/cn`；用到 A 股基本面、股息率的也要重新下载 `fundamentals/1d/cn`、`metrics_ttm/cn`。
- **A 股配股 `splits/cn`**：按交易所算除权参考价的口径重算（[#6](https://github.com/AlphaPilotHQ/apilot/issues/6)）。2015 年起的配股共 87 次，和通达信、东方财富的名单逐条对过，2020–2024 年是 37 次。
  - 沪市改了 31 行的比例：原来按实际认购的股数算，上交所按配股方案算（每 10 股配 3 股就是 0.3），多数大了 0.05%–0.7%，陕西黑猫 2021-07-08 大了 2.0%。深市按实际认购的股数算，原来就对。
  - 深市改了 4 行：公告里两类股东的认购数和合计都写了，原来三个加在一起，比例偏大。龙洲股份 2015-07-03 从 1.426 改成 1.224，长春高新 2016-04-27 从 1.261 改成 1.146，中国武夷 2016-02-05、文科股份 2018-04-03 小了约 5%。
  - 补了 8 行：天风证券 2020-03-19、新疆众和 2021-04-21、隆基绿能 2019-04-17 等，原来公告里除权日、配股价的写法没读出来。黑猫股份 2015-01-09 那次之前没有日线，不收。
  - 配股记的是除权日价格的复权比例，不是股数的倍数：配到的股是股东另外掏钱买的。
  - A 股基本面 `fundamentals/1d/cn`、最新指标 `metrics_ttm/cn` 按新的表重算。
  - 重新下载：需要，`splits/cn`；用到 A 股基本面的也要重新下载 `fundamentals/1d/cn`、`metrics_ttm/cn`。
- **A 股分红 `dividends/cn`、送转 `splits/cn`**：读权益分派实施公告的规则改了，历史按新规则重读。
  - 分红改了 121 行的金额：63 行记成了扣税后的（少 5% 或 10%，多是 2015–2016 年的沪市公司）；46 行记成了按含回购股份的总股本折算的金额，或股东大会之后调整前的金额（少 0.1%–4%，多是深市公司）；一并派特别分红的只记了常规的那部分（青岛啤酒 2023-07-14 从 1.30 改成 1.80，中国平安 2018-06-07 从 1.00 改成 1.20，[#2](https://github.com/AlphaPilotHQ/apilot/issues/2)）；还有几行读成了往年的金额。
  - 分红补了 103 行：68 行是标题原来不认（中国神华 2015–2024 年的分红全缺，[#1](https://github.com/AlphaPilotHQ/apilot/issues/1)），35 行是现金读成了 0 或整份没读出来。补了 4 行派发日。
  - 送转改了 136 行的比例，多是有回购股份或差异化送转的：原来记的是每股送转多少股（如 1.4），现在按交易所算除权参考价的折算比例（如 1.3954），多数差 0.1%–0.3%；福蓉科技 2024-06-26 从 1.2 改成 1.0999（原来把送股和转增算重了）。
  - 送转补了 11 行：科创板同一次送转发了实施公告和实施结果公告、两份的比例略有不同（1.3975 和 1.4）的，原来当成两次乘起来、价格对不上就整次没收（瑞联新材、芯海科技、禾迈股份、华勤技术、中自科技）；乐凯新材 2019-08-16 的 1.5 倍等 6 次原来没读出来。
  - A 股基本面 `fundamentals/1d/cn`（股数随送转比例换算）、最新指标 `metrics_ttm/cn` 按新的两张表重算。
  - 重新下载：需要，`dividends/cn`、`splits/cn`；用到 A 股基本面、股息率的也要重新下载 `fundamentals/1d/cn`、`metrics_ttm/cn`。
- **美股事件 `events/1d/us` 的 `dividend_ttm`、最新指标 `metrics_ttm/us`、`metrics_ttm/cn` 的 `dividend_yield`**：近一年分红的算法改了。原来按除息日在最近 365 天内合计，除息日每年差一两天，季度分红的公司每季有几天多算或少算一笔（苹果 2026-08-10 是 1.32，次日 1.06；11-10 是 0.80，11-12 回到 1.07）。现在一笔分红在下一年同期那笔（日历上的周年前后 15 天内，分得密的取到间隔的一半）除息时换掉，一笔新的只换掉一笔旧的，没有下一笔的过了周年 15 天移出。2024 年以来这样的短暂跳变从 20,755 次降到 94 次。停止分红的公司，合计归零比原来晚 15 天。
  - 重新下载：需要，`events/1d/us` 全部年份。用 `events.dividend_ttm` 的回测要重跑。
- **指数点位 `index/1d/cn`、国债收益率 `treasury/1d/us`、融资融券 `margin/1d/cn`**：加一列 `trade_date`，记这一行是哪个交易日的数。`datetime` 没变，仍是这一行从什么时候起可以用（指数、国债是交易日之后的下一个 UTC 零点，融资融券是下一个交易日零点）。和日线对同一天，用 `trade_date`（[#3](https://github.com/AlphaPilotHQ/apilot/issues/3)）。
- **协议手续费 `fundamentals/1d/crypto`**：加一列 `end_date`，记 30 天合计算到哪一天。
  - 重新下载：要用新列才需要，原有的列没变。
- **指数点位 `index/1d/cn`、国债收益率 `treasury/1d/us`**：`datetime` 从「交易日之后的下一个 UTC 零点」改成实际拿到的时刻：以后每小时取一次，取到新的一天就记在下一个整点。国债历史的行按同一规则重记在当天美东 18:00；指数历史的行不动，仍在交易日之后的下一个 UTC 零点。值和 `trade_date` 没变。
  - 重新下载：国债需要，全部年份；按 `datetime` 用它的，现在同一天晚些时候就能用上，不用等到第二天。指数不用。
- **经济数据 `macro/1d/us`**：每个指标加一列所属期：`cpi_yoy_period`、`core_cpi_yoy_period`、`unemployment_period`、`nonfarm_payrolls_period` 是那个月的月末，`jobless_claims_period` 是那一周的周六，`fed_rate_period` 是新利率的生效日。`datetime` 从「公布后的下一个 UTC 零点」改成公布后的下一个整点（历史的行：CPI、就业、初请是公布日美东 9:00，利率是决议日美东 15:00，2020-03-03 上午的紧急降息是 11:00）。以前数值没变就不存一行，现在有指标出了新的一期就存，历史上补了 32 行（多是和上周相同的初请，还有 6 次两个同比都和上月相同的 CPI 公布）。改了一处值：2024-08-21 BLS 公布的年度基准修订（−818，说的是 2024 年 3 月的就业总数）被当成了 7 月的非农，2024-08-22 到 09-06 的 `nonfarm_payrolls` 从 −818 改回 7 月的 114；其余的值没变。
  - 重新下载：需要，全部年份。
- **回测和实盘怎么用这些表**：每根 bar 取 `datetime` 不晚于它**收盘**那一刻的最后一行，原来是不晚于开盘。日内的 bar 和加密日线收盘是开盘加一个周期，A 股日线是北京 15:00，美股日线是美东 16:00。美东早上公布的 CPI，当天的美股日线和加密日线收盘时就用上，原来要等到第二天。
- **协议手续费 `fundamentals/1d/crypto`**：`datetime` 从次日 UTC 00:00 改成 01:00：零点过 5 分才采得到，记在零点的话，零点收盘的那根 bar 会读到当时还没有的数。值没变。
  - 重新下载：需要，全部年份。
- **美股基本面 `fundamentals/1d/us`**：`datetime` 从 SEC 受理的时刻改成受理之后的下一个 UTC 零点：申报一天采两轮，盘中受理的要到收盘后才采到。按日线用，和原来一样从下一个交易日起；按小时线用，比原来晚、更接近实盘。
  - 重新下载：需要，全部年份。

## 2026-12-17

- **A 股旧报表 `income/cn`、`balance/cn`、`cashflow/cn`**：删除。这三张 12 月中已停更，报表科目改读 `financials/cn`。
- **美股指数成分 `index_members/us`**：标普 500、纳斯达克 100、道琼斯补上 2016 年起的历史成分。原来只有 `index`、`symbol` 两列、只列当天的成分，拿它回测以前的年份有幸存者偏差；现在一行是一只股票在成分里的一段，加 `start`、`end` 两列。
  - 某天的成分是 `start` ≤ 那天，并且 `end` 为空或晚于那天。表里现在也有早就调出的股票，直接取全部 `symbol` 当今天的成分会多，要今天的只留 `end` 为空的行。
  - 2016 年之前就在成分里的，`start` 一律记 2016-01-04。
  - 有 16 只当过成分的股票没有日线，见[已知缺口和口径](DATA_KNOWN_ISSUES.zh-CN.md)。
  - 重新下载：需要，`index_members/us`。用旧名单做的历史回测要重跑。
- **美股参照股数 `shares/us`**：去掉 `source` 列，股数不变。2026-12-10 12:00 UTC 起的行来自 Nasdaq，更早的来自第三方。
  - 重新下载：不需要。
- **美股日线 `kline/1d/us`、小时线 `kline/1h/us`**：删掉交易所的测试代码：`ZXZZT`、`CBX`、`CBO`、`IGZ` 的全部行情，和 `IBO-201804`。它们不是公司，价格是随意填的，2016–2018 年进过 `us_top100`、`us_top500`、`us_top1000` 的成分。
  - 重新下载：需要，日线从 2016 年起，小时线从 2016-01 起。这段时间用这几个池做的回测要重跑。

## 2026-12-16

- **港股全部下线**：删除所有 `*/hk` 表，以后不再更新。

## 2026-12-15

- **美股小时线 `kline/1h/us`**：补上三段退市股票的小时线：`ACOR-202404`、`JHMC-202210`、`NYV-202104`。
  - 重新下载：用到这三只才需要，从 2016-01 到各自退市的月份。

## 2026-12-14

- **索引 `index.json`**：补登记上面三段退市股票的日线。日线文件里本来就有，只是索引漏了。
  - 重新下载：只需要 `index.json`。

## 2026-12-13

- **A 股分红 `dividends/cn`、送转配股 `splits/cn`**：按公告原文重建。约 350 笔分红的金额有更正，多数是原来误记成了税后金额；61 笔除息日更正了年份。
  - 重新下载：需要。
- **A 股报表 `financials/cn`**：加入业绩快报和业绩预告（预告的净利润区间是 `net_income_low`、`net_income_high`）；重读总股数 `shares_outstanding` 和股东户数 `shareholders`；删掉误记在中国平安、金隅集团名下的 53 份子公司报告。
  - 重新下载：需要。由它算出的 `fundamentals/1d/cn` 也要。
- **A 股换过代码的公司**：旧代码的历史并到现在的代码下，涉及日线、报表、分红、送转配股、财报日历和指数成分。共 6 家：`000022.SZ` 并入 `001872.SZ`，`000043.SZ` 并入 `001914.SZ`，`300114.SZ` 并入 `302132.SZ`，`601313.SS` 并入 `601360.SS`，`601268.SS` 并入 `601399.SS`，`600087.SS` 并入 `601975.SS`。
  - 重新下载：用到这几家才需要。
- **A 股最新指标 `metrics_ttm/cn`**：改由上面的报表和日线自己算，不再用第三方的数。
  - 重新下载：需要。
- **新增**：指数点位 `index/1d/cn`、指数成分 `index_members/cn`、融资融券 `margin/1d/cn`，都从 2015 年起。
