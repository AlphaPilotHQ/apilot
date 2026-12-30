# 美股数据里的错误

每一类怎么查、收录标准见[总览](../../SOURCE_ERRORS.zh-CN.md)。SEC 结构化数据包括 XBRL 和 Form 4。下文注明「报告原文」的案例核对了对应申报的网页版。

## 股数的单位

| 公司 | 申报 | 填的 | 应该是 |
|---|---|---|---|
| 麦当劳 MCD | [10-K 2024-02-22](https://www.sec.gov/Archives/edgar/data/63908/0000063908-24-000072-index.htm) | 2023 年加权平均股数 727.9 | 7.279 亿股。从这份起到 2026-11 的 12 份都少乘一百万；2022 年的数[上一年报的是](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000063908/us-gaap/WeightedAverageNumberOfSharesOutstandingBasic.json>) 736,500,000，这份成了 736.5 |
| 淡水河谷 VALE | [20-F 2026-03-27](https://www.sec.gov/Archives/edgar/data/917851/0001292814-26-001844-index.htm) | 2025 年加权平均股数 4,268,775 | 42.69 亿股，同一份申报的期末股数是 4,268,780,153。2018 年起的 15 份[都按千股填](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000917851/ifrs-full/WeightedAverageShares.json>) |
| 拼多多 PDD | [20-F 2025-04-28](https://www.sec.gov/Archives/edgar/data/1737806/0001410578-25-000951-index.htm) | 2024 年加权平均股数 5,536,049 | 55.36 亿股，[下一年报的是](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001737806/us-gaap/WeightedAverageNumberOfSharesOutstandingBasic.json>) 5,536,049,000 |
| Affiliated Managers AMG | [10-Q 2010-08-09](https://www.sec.gov/Archives/edgar/data/1004434/0001047469-10-007257-index.htm)、[10-Q 2010-11-09](https://www.sec.gov/Archives/edgar/data/1004434/0001047469-10-009488-index.htm) | 二季度加权平均股数 44,610,506,000，三季度 51,154,863,000 | 4,461 万、5,115 万股，多乘了一千；[下一年报的是](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001004434/us-gaap/WeightedAverageNumberOfSharesOutstandingBasic.json>) 44,600,000、51,200,000 |
| Rave Restaurant RAVE | [10-Q 2015-05-13](https://www.sec.gov/Archives/edgar/data/718332/0001010549-15-000172-index.htm) | 季度加权平均股数 10,086 | 1,008.6 万股，[下一年报的是](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000718332/us-gaap/WeightedAverageNumberOfSharesOutstandingBasic.json>) 10,086,000。2011-11 到 2018-11 有 14 份这样 |
| Amtech Systems ASYS | [10-Q 2025-05-12](https://www.sec.gov/Archives/edgar/data/720500/0000950170-25-069135-index.htm) | 半年加权平均股数 14,284 | 1,428.4 万股，[下一年报的是](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000720500/us-gaap/WeightedAverageNumberOfSharesOutstandingBasic.json>) 14,284,000 |
| Amtech Systems ASYS | [10-Q 2011-08-09](https://www.sec.gov/Archives/edgar/data/720500/0000720500-11-000003-index.htm)、[10-Q 2012-02-09](https://www.sec.gov/Archives/edgar/data/720500/0000720500-12-000007-index.htm) | 封面流通股数 9,579,561,000、9,478,757,000 | 958 万、948 万股，多乘了一千；[前后几份](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000720500/dei/EntityCommonStockSharesOutstanding.json>)是 9,431,393、9,479,007 |
| Stratus Properties STRS | [10-Q 2011-08-15](https://www.sec.gov/Archives/edgar/data/885508/0000885508-11-000006-index.htm)、[10-Q 2011-11-14](https://www.sec.gov/Archives/edgar/data/885508/0000885508-11-000010-index.htm) | 封面流通股数 7,494,086,000、7,446,586,000 | 749 万、745 万股，多乘了一千；[下一份](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000885508/dei/EntityCommonStockSharesOutstanding.json>)是 8,093,167 |

## 结构化数据和报告原文不一致

下表每行对照同一份申报的机器标签和报告原文。金额或股数看起来相差千倍时，先确认单位、日期和股份类别。

| 公司 | SEC 结构化数据 | 报告原文 |
|---|---|---|
| Regency Centers REG | 2011-05-04 的股数为 81,867,549,000 股 | [一季报封面](https://www.sec.gov/Archives/edgar/data/910606/000091060611000006/reg10-q033111.htm)列明 2011-05-05 有 89,897,365 股有投票权的普通股。仅除以 1,000 仍会少算 8,029,816 股。 |
| Pizza Inn（现 RAVE） | 2012-05-03 的股数为 8,010,919 股 | [季报封面](https://www.sec.gov/Archives/edgar/data/718332/000101054912000504/pizza10q032512.htm)同日为 8,020,919 股，相差 10,000 股。 |
| Great Southern Bancorp GSBC | 2020-09-30 的总资产为 5,443,010 美元 | [三季报资产负债表](https://www.sec.gov/Archives/edgar/data/854560/000092708920000515/gsbc-20200930.htm)以千美元列报，总资产为 5,443,010,000 美元，等于总负债 4,818,367,000 美元加股东权益 624,643,000 美元。 |

## Form 4：价格栏填了总额

2016 年以来的内部人交易里，这样查出 174 份申报、50 家公司，其中 InnSuites（IHT）一家 66 份、Castellum（CTM）29 份。金额大的几份：

| 公司 | 申报 | 填的 | 每股价格应该是 |
|---|---|---|---|
| AMD | [2017-08-04](https://www.sec.gov/Archives/edgar/data/2488/0000947871-17-000614-index.htm) | Mubadala 卖出 4,000 万股，价格 525,600,000 | 13.14（当天收盘 13.12）。照填的算，成交额 2.1 亿亿美元 |
| 美高梅 MGM | [2016-09-01](https://www.sec.gov/Archives/edgar/data/789570/0000899243-16-028330-index.htm) | Tracinda 卖出 400 万股，价格 100,000,000 | 25.00（收盘 24.65） |
| BrightSpring BTSG | [2024-09-13](https://www.sec.gov/Archives/edgar/data/1865782/0000950170-24-106535-index.htm) | Walgreen 卖出 11,619,998 股，价格 129,330,577.74 | 11.13（收盘 13.52） |
| Theravance TBPH | [2016-03-15](https://www.sec.gov/Archives/edgar/data/1583107/0000903423-16-000925-index.htm) | 葛兰素史克买入 1,301,015 股，价格 23,027,965.50 | 17.70（收盘 17.69） |
| Houlihan Lokey HLI | [2018-05-18](https://www.sec.gov/Archives/edgar/data/1302215/0000950103-18-006309-index.htm) | ORIX 卖出 110,665 股，价格 5,415,514 | 48.94（收盘 48.86） |
| 家乐氏 K | [2017-12-13](https://www.sec.gov/Archives/edgar/data/55067/0001209191-17-065458-index.htm) | 家乐氏基金会卖出 50,000 股，价格 3,303,340 | 66.07（收盘 65.83） |

## Nasdaq 给的市值

[Nasdaq 股票筛选器](https://www.nasdaq.com/market-activity/stocks/screener)给的市值除以价格，应该等于整家公司的股数。2026-12-24 拿 241 个有年报股数可比的外国公司代码核过，折算拆股以后差 20% 以上的是下面前三家，其余是另外查出来的。表里 Nasdaq 的股数是 2026-12-10 取的。

| 公司 | Nasdaq 市值 ÷ 价格 | 应该是 |
|---|---|---|
| 可口可乐凡萨 KOF | 1,680,665,810 | 210,083,226 份存托股份。一份是 10 个单位，每个单位 8 股，[普通股](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000910631/ifrs-full/NumberOfSharesOutstanding.json>)共 16,806,658,096 股，要除以 80，Nasdaq 除的是 10 |
| 法拉利 RACE | 233,944,534 | 177,278,893。[2025 年年报](https://www.sec.gov/Archives/edgar/data/1648416/000164841626000024/race-20251231.htm)里另有 56,665,641 股只有投票权的特别股，两个数加起来正好是 Nasdaq 的 |
| 巴西航空工业 EMBJ | 542,075,146 | 722,766,139，[年报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001355444/dei/EntityCommonStockSharesOutstanding.json>)的普通股数，2026-11-16 起一份存托股份从 4 股改成 1 股。Nasdaq 的约是原来 180,691,535 份的 3 倍，推断是把「每股再送 3 股」当成了乘 3 |
| 力拓 RIO | 1,256,038,584 | 约 16.24 亿，[年报](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000863064/ifrs-full/WeightedAverageShares.json>)算每股收益用的整个集团的股数。Nasdaq 的和伦敦上市那家的封面股数（1,256,010,314）几乎一样，不含澳大利亚上市的；报表里的营收、利润都是整个集团的，两个配在一起，估值会偏低 |
| Klarna KLAR | 705,644,499 | 377,507,910，[2025 年年报](https://www.sec.gov/Archives/edgar/data/2003292/000200329226000007/klar-20251231.htm)的普通股。另有 328,136,589 股 B 类股只有投票权、没有分红权，两个数加起来正好是 Nasdaq 的 |
| 昂跑 ONON | 603,431,070 | 约 3.31 亿，[2025 年年报](https://www.sec.gov/Archives/edgar/data/1858985/000185898526000008/onholdingag-20251231.htm)的 A 类股 296,873,353 股，加上 B 类股 341,241,680 股的十分之一：B 类股面值是 A 类的十分之一，[分红也按面值分](https://www.sec.gov/Archives/edgar/data/1858985/000185898524000012/exhibit21_descriptionofsec.htm)。Nasdaq 的接近两类直接相加的 6.38 亿，推断是没有折 |
| 威廉姆斯 WMB | 2,539,753,027 | 1,250,202,516，[季报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000107263/dei/EntityCommonStockSharesOutstanding.json>)的普通股数。多出的 1,289,550,511 约等于已发行股数（含库存股），推断是两个数加在了一起 |
| 尚乘数科 HKD | 126,163,971 | 315,409,927 份存托股份。[年报](https://www.stocktitan.net/sec-filings/HKD/20-f-amtd-digital-inc-files-annual-report-foreign-issuer-2b0b211c83fc.html)写 5 份抵 2 股，两类普通股共 126,163,971 股，Nasdaq 的是没有折的普通股数 |
| 安博教育 AMBO | 57,127,524 | 2,856,376 份存托股份。[三季报](https://finviz.com/news/420455/ambow-education-holding-ltd-nyse-american-ambo-announces-third-quarter-and-first-nine-months-of-2026-financial-results)每股亏 0.0135 美元、每份亏 0.27 美元，一份是 20 股，Nasdaq 的是没有折的普通股数 |
| 闪迪 SNDK | 1,280,605,566 | 1,138,314,920，[季报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0002023554/dei/EntityCommonStockSharesOutstanding.json>)的 142,289,365 股，2026-11-20 一股拆八股。Nasdaq 的是 9 倍，推断是把一股拆八股当成了每股再送 8 股 |
| 芝加哥期权交易所 CBOE | 111,818,750 | 104,330,235，[季报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001374310/dei/EntityCommonStockSharesOutstanding.json>)的股数。之后没有增发、并购的申报，2019 年的股数是 1.11 亿到 1.12 亿，推断是旧数 |
| Definitive Healthcare DH | 145,502,329 | 107,163,253，[季报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001861795/dei/EntityCommonStockSharesOutstanding.json>)的 A 类股。多出的 38,339,076 正好是季报里的 B 类股数，对应没上市的合伙份额 |
| Optimum OPTU | 456,597,308 | 273,578,000，[季报封面](<https://data.sec.gov/api/xbrl/companyconcept/CIK0001702780/dei/EntityCommonStockSharesOutstanding.json>)的股数，三季度加权平均是 281,714,000。多出的 183,019,308 正好是更早一期报表里的 B 类股数 |

## 没有填错、但机器容易读错的

| 来源 | 情况 |
|---|---|
| SEC 的 companyfacts、companyconcept 接口 | 收得不全：到 2026-12-20，花旗 2026 年的三份 10-Q、索尼、本田、必和必拓 2026 年的 20-F 都查不到，台积电 2026 年的 20-F 只有封面。要读申报自己的 XBRL 文件 |
| 同上 | 个别期间的起始日和申报里的不一样：[夏威夷电力 2013 年三季度 10-Q](<https://data.sec.gov/api/xbrl/companyconcept/CIK0000354707/us-gaap/EarningsPerShareBasic.json>)（0000354707-13-000053）前三季度的起始日，接口给 2012-12-30，申报里是 2013-01-01 |
| 交易所的测试代码 | `ZXZZT`、`CBX`、`CBO`、`IGZ`，还有 2018 年 4 月以前的 `IBO`，在行情里有价格和成交量，但不是公司，价格是随意填的。按成交额选股会选进去 |
