"""bar 加载：回测、因子检验与实盘只说"哪些标的、什么粒度、哪段时间、要哪些列"，
来源与对齐由这里解析。

列登记在 ``COLUMNS``：来自 index 里哪类 series（``Series.name``）、合成更粗粒度时怎么
聚合、给模型看的说明。OD 里有但没登记的列不进 bar。

来源：K 线列每个标的各自选——能整除目标粒度的来源里取最粗的一个（原生粒度天然最粗），
不上采样；其余列取与 K 线行所在（``rows_of``）同市场（``venue/market``）的那条 series，
市场里没有这类数据的标的（现货没有资金费率）这些列为空。交易日历不同的市场
（``_CALENDARS``）时间轴对不上，不能混在一起。

股票行情存的是未复权价，读的时候按拆股表换算到今天的股数口径；现金分红不并进价格，单独一列
``cash_dividend``。数据源在非交易日给的零星日线在这里去掉。美股另有小时线，含盘前、盘后与
夜盘（``session_day``）。

交易所的永续（Hyperliquid、Binance）行情都读统一行情（K 线 Binance 优先、Hyperliquid
补位，历史比哪一家都长；资金费两家各一列；持仓量、多空比与现货是 Binance 的），按真实币名读、
换算回这家的合约单位；挂牌、退市和杠杆按这家自己的。这家已下架的，统一行情里之后的行不要。

对齐只有一条规则（防未来函数）：每行数据有"可用时刻"——区间型 series（K 线、OI）的
时间戳是区间开盘，收盘才可用；时点型 series（资金费率）的时间戳就是结算时刻。目标粒度的
一根 bar ``[t, t+粒度)`` 只收可用时刻落在 ``(t, t+粒度]`` 的行，按登记的方式聚合。K 线行
是 bar 的骨架，其余列按标的与时间接上去。

扩展因子表（``store`` 里的约定）的列写成 ``表名.列名``，读行情所在市场（``rows_of``）的
那张表；市场里没有这张表的标的这些列为空。表的行是状态、只存变化，整段历史从头读起，
每根 bar 取 ``datetime`` 不晚于它收盘那一刻（``_close``）的最后一行：策略在收盘时决策、
下一根开盘成交，收盘那一刻已经拿到的数据都用得上，之后才有的要等下一根。各表的 ``datetime`` 由
采集器按实盘拿得到的时刻记，实盘在同一根 bar 上读到的才和回测一样。

实盘与回测读同一份 OD，采集器是唯一写端。实盘多一个前提：要读的每条行情 series 都已经
采到决策 bar 收盘（``Series.synced_until``），没采到就抛 ``DataNotReadyError`` 等下一轮；
扩展因子表不看采到哪，用采集器最近一轮算出的。
"""

from __future__ import annotations

import io
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import reduce
from math import ceil
from operator import or_

import numpy as np
import polars as pl

from apilot.constant import MAX_LEVERAGE, InstrumentKind, Interval
from apilot.datafeed import store
from apilot.datafeed.universe import (
    BINANCE_MARKET,
    LISTINGS,
    RESEARCH_MARKET,
    RESEARCH_SUFFIX,
    US_STOCK_MARKET,
    US_STOCKS,
    XYZ_PERPS,
    Universe,
    pools_of,
    resolve_universe,
    trading_days,
    xyz_stock,
)
from apilot.factor.dsl import calculate_expressions

#: series 的 venue → 它按哪个交易所的日历出 bar；不在表里的全年无休
_CALENDARS = {"xyz": "us", "us": "us", "cn": "cn"}
#: 股票日线收盘的当地时刻：交易日历 → (时区, 几点)。美股提前到 13 点收盘的半天市（一年两三
#: 天）也按 16 点算
_DAILY_CLOSES = {"us": ("America/New_York", 16), "cn": ("Asia/Shanghai", 15)}
# 时间戳就是可用时刻的 series；其余 series 的时间戳是区间开盘，收盘才可用
_POINT_SERIES = frozenset({"funding"})
#: 交易所永续的 K 线 → 它的行实际读的统一行情；其余各类行情读统一行情那个市场的
UNIFIED = {
    "kline/1h/hyperliquid": "kline/1h/crypto",
    "kline/1d/hyperliquid": "kline/1d/crypto",
    "kline/1h/binance": "kline/1h/crypto",
    "kline/1d/binance": "kline/1d/crypto",
}
#: xyz 永续没有自己的行，K 线读美股里同名代码的（``xyz_stock``）。index 里只有日线这条
#: 记着挂牌表，小时线这条由 ``load_index`` 照它补上
XYZ_ROWS = {XYZ_PERPS: US_STOCKS, "kline/1h/xyz": "kline/1h/us"}
#: 美股一个交易日的成交从前一天美东 20 点起：SIP 2026-12-06 起有夜盘（21 点到次日 4 点），
#: 之前 20 点到 4 点没有成交
US_EASTERN = "America/New_York"
US_OVERNIGHT = timedelta(hours=4)
#: 结算永续持仓的费率列。Hyperliquid 永续按这个顺序取第一个有值的：它自己的，还没有
#: 资金费的年份（2023-05 之前）用 Binance 的；Binance 永续和综合标的反过来：Binance 的，
#: 没有的（还没上 Binance）用 Hyperliquid 的。见 ``funding_flows``
FUNDING_COLUMNS = ("funding_rate", "binance_funding_rate")
#: 先取 Binance 费率的标的，id 的结尾
_BINANCE_FUNDING_FIRST = (RESEARCH_SUFFIX, BINANCE_MARKET.instrument("").id)
#: 持仓期间收付的现金由这几列算，回测、因子检验和训练总要加载：永续的资金费，股票的分红
CASH_COLUMNS = (*FUNDING_COLUMNS, "cash_dividend")
#: 换算合约单位时，价格类的列乘以一个合约是多少枚币，数量类的除以它
PRICE_COLUMNS = ("open", "high", "low", "close", "vwap", "spot_close")
AMOUNT_COLUMNS = (
    "volume",
    "taker_buy_volume",
    "open_interest",
    "spot_volume",
    "spot_taker_buy_volume",
)
_TICK = timedelta(microseconds=1)
_EPOCH = datetime(1970, 1, 1)

_AGGREGATIONS: dict[str, Callable[[str], pl.Expr]] = {
    "first": lambda c: pl.col(c).first(),
    "max": lambda c: pl.col(c).max(),
    "min": lambda c: pl.col(c).min(),
    "last": lambda c: pl.col(c).drop_nulls().last(),
    # 来源没有这列（Hyperliquid 补位时段的主动买入量、xyz 的成交笔数）时仍为空，不是 0
    "sum": lambda c: pl.when(pl.col(c).is_not_null().any()).then(pl.col(c).sum()),
    "mean": lambda c: pl.col(c).mean(),
    # 按成交量加权；两个均值取自同一批非空行，来源没有这列时仍为空而不是 0
    "volume_weighted": lambda c: (
        (pl.col(c) * pl.col("volume")).mean()
        / pl.col("volume").filter(pl.col(c).is_not_null()).mean()
    ),
}


@dataclass(frozen=True)
class Column:
    """一个可进 bar 的列。

    Attributes:
        series: 来自 index 里哪类 series（``Series.name``）。
        agg: 合成到更粗粒度的方式，``_AGGREGATIONS`` 的键。
        description: 给模型看的一句说明。
    """

    series: str
    agg: str
    description: str


COLUMNS: dict[str, Column] = {
    "open": Column(
        "kline", "first", "Open price; orders fill at the open of the next bar."
    ),
    "high": Column("kline", "max", "Highest price."),
    "low": Column("kline", "min", "Lowest price."),
    "close": Column("kline", "last", "Close price."),
    "volume": Column(
        "kline",
        "sum",
        "Traded volume in base units. A US stock daily bar has everything traded "
        "from the previous close to this close, pre-market, after-hours and "
        "overnight included.",
    ),
    "cash_dividend": Column(
        "kline",
        "sum",
        "Cash distribution per share going ex on this bar, including US fund "
        "capital gains, on the same split-adjusted basis as close. Zero on "
        "other stock bars and null for perps and spot.",
    ),
    "trade_count": Column(
        "kline", "sum", "Number of trades, over the same span as volume."
    ),
    "vwap": Column(
        "kline",
        "volume_weighted",
        "Volume-weighted average price. A US stock daily bar: regular session only.",
    ),
    "taker_buy_volume": Column(
        "kline", "sum", "Volume bought by takers (market buy orders) in base units."
    ),
    "funding_rate": Column(
        "funding",
        "mean",
        "Hyperliquid hourly rate, mean within the bar. Longs pay if positive.",
    ),
    "premium": Column(
        "funding",
        "mean",
        "Hourly premium of the perp over the oracle price that funding is "
        "computed from; aggregated like funding_rate.",
    ),
    # Binance 几小时结算一次：按 bar 求和才不受 bar 里有几行影响，结算的那一根才有值
    "binance_funding_rate": Column(
        "funding",
        "sum",
        "Binance funding, sum within the bar. Longs pay if positive.",
    ),
    "open_interest": Column(
        "oi",
        "last",
        "Open interest on Binance at bar close in base units; NaN where the "
        "hourly snapshot is missing.",
    ),
    "top_account_ratio": Column(
        "oi",
        "last",
        "Long/short ratio by account count among the top 20% of Binance traders "
        "by margin balance, at bar close.",
    ),
    "top_position_ratio": Column(
        "oi",
        "last",
        "Long/short ratio by position size among the top 20% of Binance traders "
        "by margin balance, at bar close.",
    ),
    "account_ratio": Column(
        "oi",
        "last",
        "Long/short ratio by account count among all Binance traders, at bar close.",
    ),
    # 现货不当标的，只给同一个币的永续作参照
    "spot_close": Column(
        "spot",
        "last",
        "Close price on Binance spot, USDT pair.",
    ),
    "spot_volume": Column(
        "spot",
        "sum",
        "Volume traded on Binance spot in base units, summed over the USD "
        "stablecoin pairs (USDT, USDC, FDUSD, BUSD, TUSD, USD1).",
    ),
    "spot_taker_buy_volume": Column(
        "spot",
        "sum",
        "Binance spot volume bought by takers (market buy orders) in base units, "
        "summed over the same pairs as spot_volume.",
    ),
}
#: 行情类 series（``Series.name``）；index 里其余的是扩展因子表
MARKET_SERIES = frozenset(c.series for c in COLUMNS.values())
#: 每根 bar 都带的列；其余登记列按需加载
BASE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
#: 按求和聚合的列：没有新 bar 的槽位这些列为 0，其余列沿用上一根
FLOW_COLUMNS = frozenset(c for c, col in COLUMNS.items() if col.agg == "sum")


class DataNotReadyError(Exception):
    """实盘：采集器还没把决策 bar 要用的数据写进 OD。每个周期刚过的头几分钟都会遇到，
    下一轮轮询重试。"""


@dataclass(frozen=True)
class Bars:
    """一次加载的结果。

    Attributes:
        frame: bars（naive UTC ``datetime`` + ``instrument_id`` + 各列，Float64）。动态池
            含当过成分的标的在整个窗口里的行，进池前的给时序算子预热、出池后的给持仓估值。
        delisted_at: 来源标记已退市、且窗口里有 bar 的标的 → 它在来源里最后一根 bar
            的时间（naive UTC）。只有被标记的才算退市：冷门币没成交导致的停更、加载
            窗口尾部缺 bar 都不是。
        universe: 动态池的每日成分；固定列表为 None。
        leverage: 标的 → 开仓用的杠杆（``Market.leverage``）。
    """

    frame: pl.DataFrame
    delisted_at: dict[str, datetime]
    universe: Universe | None = None
    leverage: dict[str, int] = field(default_factory=dict)

    @property
    def df(self) -> pl.DataFrame:
        """固定列表的 bars。动态池不给：忘了去掉池外的行、或先去掉再算涨跌幅，结果都错而且
        不报错。

        Raises:
            TypeError: 动态池。
        """
        if self.universe:
            raise TypeError(
                "a universe has no df: its rows include days when an instrument was "
                'not a member; use members({"ret": "close / delay(close, 1) - 1"})'
            )
        return self.frame

    def members(self, factors: Mapping[str, str]) -> pl.DataFrame:
        """因子在完整历史上算完，只留当天在池里的行；固定列表全留。

        Args:
            factors: 因子名到 DSL 表达式的映射。
        """
        if not self.universe:
            return calculate_expressions(self.frame, factors)
        member = self.universe.mask(self.frame)
        return calculate_expressions(self.frame, factors, membership=member).filter(
            member
        )


@dataclass(frozen=True)
class Panel:
    """bar 长表在 [时间槽, 标的] 上的坐标：只记行号，值留在长表里。

    时间槽是至少一个标的有 bar 的时刻。同一张索引两种读法：缺 bar 沿用上一根
    （``carried``），持有几槽的收益（``forward_return``）。
    例如 BTC 在 01:00 缺 bar::

        行 0  00:00  BTC          row    BTC  ETH
        行 1  00:00  ETH          槽 0     0    1
        行 2  01:00  ETH          槽 1     0    2    ← 行 0 在槽 0：BTC 这格是沿用的
        行 3  02:00  BTC          槽 2     3    4
        行 4  02:00  ETH

    Attributes:
        dts: 时间轴，升序。
        instrument_ids: 列。
        slot: 每行所在的时间槽。
        col: 每行所在的列。
        row: [时间槽, 标的] → 到这一槽为止这个标的最后一根 bar 的行号；上市前为 -1。
        stale: [时间槽, 标的]：已经上市、这一槽却没有 bar，值是沿用的。
    """

    dts: pl.Series
    instrument_ids: list[str]
    slot: np.ndarray
    col: np.ndarray
    row: np.ndarray
    stale: np.ndarray

    @classmethod
    def of(cls, frame: pl.DataFrame, instrument_ids: list[str]) -> Panel:
        """给 bar 长表建索引。

        Args:
            frame: bar 长表，行序不限。
            instrument_ids: 列的顺序，含 ``frame`` 里的全部标的。

        Raises:
            ValueError: 同一标的同一时刻不止一行。
        """
        dts = frame["datetime"].unique().sort()
        slot = (frame["datetime"].rank("dense") - 1).cast(pl.Int32).to_numpy()
        col = (
            frame["instrument_id"]
            .replace_strict(
                {iid: j for j, iid in enumerate(instrument_ids)}, return_dtype=pl.Int32
            )
            .to_numpy()
        )
        own = np.full((len(dts), len(instrument_ids)), -1, dtype=np.int32)
        own[slot, col] = np.arange(len(frame), dtype=np.int32)
        if np.count_nonzero(own >= 0) < len(frame):
            raise ValueError("bars need one row per (datetime, instrument_id)")
        # 每格沿用的 bar 所在的槽：到这一槽为止这个标的最后一个有行的槽
        source = np.where(own >= 0, np.arange(len(dts), dtype=np.int32)[:, None], -1)
        np.maximum.accumulate(source, axis=0, out=source)
        row = own[source, np.arange(len(instrument_ids))]
        row[source < 0] = -1
        return cls(dts, instrument_ids, slot, col, row, (own < 0) & (source >= 0))

    def carried(
        self,
        values: np.ndarray,
        slots: int | slice = slice(None),
        cols: int | slice = slice(None),
        *,
        flow: bool = False,
    ) -> np.ndarray:
        """[slots, cols]：沿用到这一槽为止最后一根 bar 的值，上市前为 NaN。

        Args:
            values: 长表的一列，与行同序。
            slots: 时间槽，一个或一段。
            cols: 标的列，一个或一段。
            flow: 按求和聚合的列：沿用的格子没有这一份流量，记 0；来源本来就没有这列的
                （xyz 的成交笔数、没上 Binance 的币的 Binance 资金费）仍为 NaN。
        """
        row = self.row[slots, cols]
        carried = values[row]
        carried[row < 0] = np.nan
        if flow:
            carried[self.stale[slots, cols] & ~np.isnan(carried)] = 0.0
        return carried

    def opens(
        self, opens: np.ndarray, closes: np.ndarray, slots: int | slice = slice(None)
    ) -> np.ndarray:
        """[slots, 标的]：开盘时的成交价；这一槽没有 bar 的沿用上一根的收盘价，上市前为 NaN。

        Args:
            opens: 长表的 ``open`` 列。
            closes: 长表的 ``close`` 列。
            slots: 时间槽，一个或一段。
        """
        prices = self.carried(opens, slots)
        np.copyto(prices, self.carried(closes, slots), where=self.stale[slots])
        return prices

    def forward_return(self, frame: pl.DataFrame, bars: int) -> np.ndarray:
        """每行的信号在下一槽开盘买入、持有 ``bars`` 个时间槽后开盘卖出的收益，含期间的
        分红、不含资金费；买卖任一槽这个标的没有 bar 或超出时间轴为 NaN。

        Args:
            frame: 建索引的那张长表，要有 ``open`` 与 ``cash_dividend``。
            bars: 按全池时间轴数的槽数，单个标的缺的 bar 也算。

        Returns:
            与行同序。
        """
        price = frame["open"].to_numpy()
        # 到这根 bar 为止每股累计分到的现金：两端之差不含买入当根除息的那笔
        paid = frame.select(
            pl.col("cash_dividend")
            .fill_null(0.0)
            .cum_sum()
            .over("instrument_id", order_by="datetime")
        )["cash_dividend"].to_numpy()
        entry = self.slot + 1
        leave = entry + bars
        inside = leave < len(self.dts)
        bought, sold = (
            self.row[np.where(inside, slot, 0), self.col] for slot in (entry, leave)
        )
        returns = price[sold]
        returns += paid[sold] - paid[bought]
        returns /= price[bought]
        returns -= 1
        returns[~inside | (self.slot[bought] != entry) | (self.slot[sold] != leave)] = (
            np.nan
        )
        return returns


def dividend_flows(
    panel: Panel, frame: pl.DataFrame, slots: int | slice = slice(None)
) -> np.ndarray:
    """[slots, 标的] 开盘前就持有一股，这一槽除息分到的现金；没有的为 0。"""
    flows = panel.carried(frame["cash_dividend"].to_numpy(), slots, flow=True)
    return np.nan_to_num(flows, copy=False)


def funding_flows(
    panel: Panel, frame: pl.DataFrame, price: np.ndarray, step: timedelta
) -> np.ndarray:
    """[时间槽, 标的] 这一槽持有一单位永续收到的资金费：费率为正时多头付、为负，空头收同样
    的数；没有的为 0。

    每个永续按 ``FUNDING_COLUMNS`` 的顺序取第一个有值的费率列，Binance 永续和综合标的
    反过来。小时费率（bar 内均值）乘到下一槽开盘的实际时长，仓位只在开盘换：所有标的都没有
    bar 的时刻不在时间轴上，那几个小时并进上一槽，归一直拿着的仓位。这个标的缺 bar、别的标的
    有 bar 的槽位，小时费率沿用上一根、结算合计记 0；真实 bar 上缺费率不结算，现货没有费率。

    Args:
        panel: ``frame`` 的坐标。
        frame: 含 ``FUNDING_COLUMNS`` 的 bar 长表。
        price: [时间槽, 标的] 的估值价，资金费按它算名义额。
        step: 一根 bar 的时长，最后一槽只算这么久。
    """
    held = panel.dts.shift(-1).fill_null(panel.dts[-1] + step) - panel.dts
    hours = held.dt.total_seconds().to_numpy()[:, None] / 3600

    def settled(column: str) -> np.ndarray:
        flow = column in FLOW_COLUMNS
        values = panel.carried(frame[column].to_numpy(), flow=flow)
        if not flow:
            values *= hours
        return values

    # 一张矩阵几百 MB：都合进第一张，别的用完就放。Binance 永续和综合标的第二列有值就
    # 用它，其余标的第一列缺值才用
    flows, other = map(settled, FUNDING_COLUMNS)
    binance = np.array(
        [iid.endswith(_BINANCE_FUNDING_FIRST) for iid in panel.instrument_ids]
    )
    np.copyto(flows, other, where=np.where(binance, ~np.isnan(other), np.isnan(flows)))
    del other
    flows *= price
    return np.nan_to_num(np.negative(flows, out=flows), copy=False)


#: Binance 合约代码里表示「多少枚」的前缀，长的在前
_BINANCE_PREFIXES = (("1000000", 1_000_000), ("1000", 1000), ("1M", 1_000_000))
#: 去掉前缀后和 Binance 另一个合约同名、其实是另一个币的：保留原名，不换算。
#: 1000000BOB（2025-06 上市）与 BOB（2025-11 上市）按 1 枚折算价格差 50 万倍
_BINANCE_AS_IS = frozenset({"1000000BOB"})


def binance_coin(name: str) -> tuple[str, int]:
    """Binance 的 coin → (真实币名, 一个合约单位是多少枚)。"""
    if name in _BINANCE_AS_IS:
        return name, 1
    for prefix, multiplier in _BINANCE_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix) :], multiplier
    return name, 1


def hyperliquid_coin(name: str) -> tuple[str, int]:
    """Hyperliquid 的 coin → (真实币名, 一个合约单位是多少枚)：小写 k 开头是 1000 枚。"""
    return (name[1:], 1000) if name.startswith("k") else (name, 1)


#: 交易所（series 的 venue）→ 它的 coin 怎么换成 (真实币名, 一个合约单位是多少枚)
_REAL_COIN = {"hyperliquid": hyperliquid_coin, "binance": binance_coin}


def composite_id(perps: store.Series, coin: str) -> str:
    """交易所永续的 coin → 它读的综合标的：Hyperliquid 的 ``kPEPE``、Binance 的
    ``1000PEPE`` → ``PEPE-USD-PERP``，``xyz:SP500`` → ``SPY-USD-STOCK``。

    Args:
        perps: 这个 coin 所在的 K 线 series。
        coin: 它里面的 coin。
    """
    if perps.path in XYZ_ROWS:
        return US_STOCK_MARKET.instrument(xyz_stock(coin)[0]).id
    return RESEARCH_MARKET.instrument(_REAL_COIN[perps.venue](coin)[0]).id


def composite_ids(venue: str, index: Mapping[str, store.Series]) -> dict[str, str]:
    """``venue`` 这家交易所挂牌表里的每个永续（已下架的也在）→ 它读的综合标的。"""
    return {
        iid: composite_id(perps, coin)
        for perps in index.values()
        if perps.path in LISTINGS[venue]
        for iid, coin in perps.instrument_ids.items()
    }


def to_exchange(
    instruments: list[str],
    venue: str,
    index: Mapping[str, store.Series] | None = None,
) -> list[str]:
    """实盘在 ``venue`` 这家交易所交易的标的。

    池：成分本来就在这家交易的原样，别的换成 ``Pool.live`` 给这家定的（``all_top80pct``
    在 Hyperliquid 是 ``top80pct``、在 Binance 是 ``binance_top80pct``，``us_top1000``
    在 Hyperliquid 是 ``xyz``）；几个池换成同一个的只留一个（``sp500``、``us_top1000`` →
    ``xyz``）。标的：综合标的、美股和别家交易所的永续，换成这家同一个币的永续
    （``composite_id``），这家自己的原样，一一对应。

    换的前后读的是同一份行情，只差合约单位；池的成分按各自的成交额排名，不一样。

    Args:
        instruments: 同 ``load_bars``。
        venue: 交易所，``LISTINGS`` 的键。
        index: ``load_index`` 的结果；不给时写的是标的才去读。

    Raises:
        LookupError: 这家没有在交易的对应永续（别家的现货在这家也没有对应的），或池在
            这家不能实盘（A 股的池哪家都不能，一家交易所的池不能在另一家），或池已经删掉；
            参数是它的 id 或池名。
        ValueError: 同 ``pools_of``；或有标的换成了同一个永续：一个合约只有一个净仓，
            分不出两条腿。
    """
    if pools := pools_of(instruments):
        traded = [
            name if pool.series in LISTINGS[venue] else pool.live.get(venue)
            for pool, name in zip(pools, instruments, strict=True)
        ]
        if None in traded:
            raise LookupError(instruments[traded.index(None)])
        return list(dict.fromkeys(traded))
    index = index or load_index()
    listed = {
        composite_id(perps, coin): iid
        for perps in index.values()
        if perps.path in LISTINGS[venue]
        for iid, coin in perps.instrument_ids.items()
        if coin not in perps.delisted
    }
    # 别家交易所的永续按它读的综合标的找这家的
    composite = {
        iid: name
        for other in LISTINGS
        if other != venue
        for iid, name in composite_ids(other, index).items()
    }
    suffixes = (RESEARCH_SUFFIX, f"-{InstrumentKind.STOCK}")
    # 一家交易所自己的标的都用它的结算币报价
    own = tuple(
        store.MarketSpec(kind, perps.market.quote).instrument("").id
        for perps in index.values()
        if perps.path in LISTINGS[venue]
        for kind in InstrumentKind
    )
    traded = []
    for i in instruments:
        name = composite.get(i, i)
        # 标的 id 都带 -，不带的是已经删掉的池
        if "-" not in i or (
            name not in listed if name.endswith(suffixes) else not i.endswith(own)
        ):
            raise LookupError(i)
        traded.append(listed.get(name, i))
    if same := [
        i for i, t in zip(instruments, traded, strict=True) if traded.count(t) > 1
    ]:
        raise ValueError(
            f"{', '.join(same)} trade the same {venue.capitalize()} contract"
        )
    return traded


def load_index(full: dict[str, store.Series] | None = None) -> dict[str, store.Series]:
    """回测与实盘读的 index。xyz 永续没有自己的行，美股的日线、小时线各给它一条
    （``XYZ_ROWS``）：``coins`` 按它的挂牌表补上，起止是那条里同名代码的，那条里没有的
    代码不给。

    美股是综合数据，不受交易所约束，杠杆给平台上限。桶里留着 1：0.6.0 也读它，又不许做空股票。

    Args:
        full: 已读取的 index；省略时从桶里读。
    """
    if full is None:
        full = store.load_index(store.PublicStore())
    index = dict(full)
    for path, source in XYZ_ROWS.items():
        if stocks := index.get(source):
            leverage = dict.fromkeys(stocks.coins, MAX_LEVERAGE)
            index[source] = replace(stocks, leverage=leverage)
            if xyz := full.get(XYZ_PERPS):
                index[path] = replace(
                    xyz,
                    path=path,
                    interval=stocks.interval,
                    coins={
                        coin: stocks.coins[stock]
                        for coin in xyz.leverage
                        if (stock := xyz_stock(coin)[0]) in stocks.coins
                    },
                )
    return index


def _klines(index: Mapping[str, store.Series]) -> list[store.Series]:
    return [s for s in index.values() if s.name == "kline"]


def rows_of(
    series: store.Series, coin: str, index: Mapping[str, store.Series]
) -> tuple[store.Series, str, int]:
    """一条 K 线 series 里一个 coin 的行实际从哪条 series 的哪个 coin 读，一个合约单位
    是那边的几份：交易所的永续是统一行情（Hyperliquid 的 ``kPEPE``、Binance 的
    ``1000PEPE`` 都是 1000 枚 PEPE），xyz 永续是同粒度的美股行情（``xyz:SP500`` 是 10 份
    SPY）。其余各类行情读这条 series 所在市场的（``companion``），币名也是这里给的。"""
    if series.path in UNIFIED:
        return index[UNIFIED[series.path]], *_REAL_COIN[series.venue](coin)
    if series.path in XYZ_ROWS:
        return index[XYZ_ROWS[series.path]], *xyz_stock(coin)
    return series, coin, 1


def _pick_source(
    instrument: str,
    sources: list[store.Series],
    interval: Interval,
) -> tuple[store.Series, str]:
    """一个标的选 K 线来源 → ``(series, coin)``。

    Raises:
        ValueError: 没有任何来源，或来源都给不了该粒度。
    """
    covering = [s for s in sources if instrument in s.instrument_ids]
    if not covering:
        raise ValueError(
            f"no series covers instrument {instrument!r}; "
            "ids look like NVDA-USD-STOCK, 600519.SH-CNY-STOCK, BTC-USD-PERP"
        )
    step = interval.step
    usable = [s for s in covering if not step % s.interval.step]
    if not usable:
        available = ", ".join(sorted(s.interval.value for s in covering))
        raise ValueError(
            f"no series provides interval {interval.value} for {instrument!r}; "
            f"available intervals: {available}"
        )
    source = max(usable, key=lambda s: s.interval.step)
    return source, source.instrument_ids[instrument]


def companion(
    rows: store.Series, name: str, index: Mapping[str, store.Series]
) -> store.Series | None:
    """与 K 线行所在的 series（``rows_of``）同市场的 ``name`` 类 series；市场里没有这类
    数据时为 None。"""
    return next(
        (s for s in index.values() if s.name == name and s.venue == rows.venue),
        None,
    )


def floor_time(ts: datetime, interval: Interval) -> datetime:
    """``ts`` 所在那根 bar 的开盘时间（UTC 自然边界）。"""
    return _EPOCH + (ts - _EPOCH) // interval.step * interval.step


def resample(
    df: pl.DataFrame, source: Interval, target: Interval, *, point: bool = False
) -> pl.DataFrame:
    """原始行按可用时刻合成到目标粒度（UTC 自然边界），按登记方式聚合。

    ``point`` 表示时间戳就是可用时刻（资金费率），否则时间戳是区间开盘。桶内有行
    就聚合，不要求根数齐全：源数据的洞只让对应的桶变成近似值，不会让它消失。收没
    收盘是时间属性不是数据属性，由加载窗口保证。
    """
    if source is target and not point:
        return df
    columns = [c for c in df.columns if c in COLUMNS]
    # 可用时刻落在 (t, t+粒度] 的行归 t
    shift = -_TICK if point else source.step - _TICK
    return (
        df.sort("instrument_id", "datetime")
        .group_by(
            "instrument_id",
            (pl.col("datetime") + shift).dt.truncate(target.value).alias("datetime"),
            maintain_order=True,
        )
        .agg(_AGGREGATIONS[COLUMNS[c].agg](c) for c in columns)
        .select("datetime", "instrument_id", *columns)
    )


def _served(klines: list[store.Series], interval: Interval) -> set[str]:
    """有来源能给出 ``interval`` 粒度 K 线的标的。"""
    return set().union(
        *(s.instrument_ids for s in klines if not interval.step % s.interval.step)
    )


def klines_synced(
    index: Mapping[str, store.Series],
    instruments: list[str],
    interval: Interval,
    until: datetime,
) -> bool:
    """采集器是否已把这些标的的 K 线采到 ``until``（决策 bar 的收盘）。

    轮询端开沙箱前用它判断：只看 K 线来源，策略另外用到的列在加载时再查。

    Args:
        index: ``load_index`` 的结果。
        instruments: 同 ``load_bars``。
        interval: 目标粒度。
        until: 决策 bar 的收盘（naive UTC）。

    Raises:
        ValueError: 同 ``_pick_source``。
    """
    klines = _klines(index)
    if pools := pools_of(instruments):
        # 成分都出自池子排名用的那条日线；不用解析当日成分，来源是同一批
        pool = index[pools[0].series]
        klines = [s for s in klines if s.market == pool.market]
        served = _served(klines, interval)
        instruments = [iid for iid in pool.instrument_ids if iid in served]
    return all(
        rows_of(*_pick_source(iid, klines, interval), index)[0].synced(until)
        for iid in instruments
    )


def _read(
    series: store.Series,
    coins: Mapping[str, str],
    columns: list[str],
    *,
    start: datetime,
    end_exclusive: datetime,
) -> pl.DataFrame:
    """一条 series 在 ``[start, end_exclusive)`` 内的原始行，coin 换成标的 id。

    series 没有的列为空（xyz 没有成交笔数）。
    """
    present = [c for c in columns if c in series.columns]
    rows = store.read_series(
        series,
        coins=coins.values(),
        start=start,
        end_exclusive=end_exclusive,
        reader=store.PublicStore(),
        columns=present,
        # 只对日线：小时线的清晨盘前、夜盘本来就只有少数代码成交
        clean=trading_days
        if series.market.kind is InstrumentKind.STOCK
        and series.interval is Interval.DAILY
        else None,
    )
    return rows.with_columns(
        pl.col("coin").replace_strict({c: iid for iid, c in coins.items()}),
        *(pl.lit(None, pl.Float64).alias(c) for c in columns if c not in present),
    ).rename({"coin": "instrument_id"})


def _actions(name: str, venue: str, coins: Mapping[str, str]) -> pl.DataFrame:
    """拆股表或分红表里这些股票的行，按除权日（``_day``）升序。"""
    raw = store.PublicStore().get_bytes(f"{name}/{venue}.parquet")
    ids = {coin: iid for iid, coin in coins.items()}
    return (
        pl.read_parquet(io.BytesIO(raw))
        .filter(pl.col("symbol").is_in(list(ids)))
        .with_columns(
            pl.col("symbol").replace_strict(ids).alias("instrument_id"),
            pl.col("date").cast(pl.Datetime("us")).alias("_day"),
        )
        .sort("_day")
    )


def _splits(venue: str, coins: Mapping[str, str]) -> pl.DataFrame:
    """这些股票的每次拆股：``ratio`` 是从这次起各次合计，1 股变成多少股。"""
    return _actions("splits", venue, coins).select(
        "instrument_id",
        "_day",
        (pl.col("numerator") / pl.col("denominator"))
        .cum_prod(reverse=True)
        .over("instrument_id")
        .alias("ratio"),
    )


def _with_ratio(
    rows: pl.DataFrame, splits: pl.DataFrame, *, same_day: bool
) -> pl.DataFrame:
    """接上 ``ratio``：``_day`` 之后（``same_day`` 时含当天）各次拆股合计，1 股变成多少股。"""
    return rows.join_asof(
        splits,
        on="_day",
        by="instrument_id",
        strategy="forward",
        allow_exact_matches=same_day,
        check_sortedness=False,
    ).with_columns(pl.col("ratio").fill_null(1.0))


def _trading_day(ts: pl.Expr, series: store.Series) -> pl.Expr:
    """股票 bar 的时刻 → 它所属的交易日。日线标在交易日零点；小时线标的是 UTC 时刻，按
    ``session_day`` 换：冬令时前一天美东 19 点那根标在第二天的 UTC 零点。"""
    day = ts if series.interval is Interval.DAILY else session_day(ts)
    return day.cast(pl.Datetime("us"))


def _split_adjusted(
    rows: pl.DataFrame, series: store.Series, splits: pl.DataFrame
) -> pl.DataFrame:
    """未复权的股票行情 → 今天的股数口径：一根 bar 所属的交易日之后每拆一次股，价格除以、
    成交量乘以那次的比例。除权日当天的 bar 已经是拆股后的价，不动。"""
    ratio = pl.col("ratio")
    days = rows.sort("datetime").with_columns(
        _trading_day(pl.col("datetime"), series).alias("_day")
    )
    return (
        _with_ratio(days, splits, same_day=False)
        .with_columns(
            *(pl.col(c) / ratio for c in PRICE_COLUMNS if c in rows.columns),
            *(pl.col(c) * ratio for c in AMOUNT_COLUMNS if c in rows.columns),
        )
        .drop("_day", "ratio")
    )


def _with_dividends(
    rows: pl.DataFrame,
    series: store.Series,
    coins: Mapping[str, str],
    splits: pl.DataFrame,
    start: datetime,
) -> pl.DataFrame:
    """填上 ``cash_dividend``。每笔按今天的股数口径：分红按除息前的股数派，同一天又拆股的也要
    除以那次的比例。除息日停牌的记在复牌那根上，日内的记在除息日第一根上。

    ``start`` 是 ``rows`` 的窗口起点，那一刻之前已经开始的交易日除息的不算：第一根在窗口
    之前。分段加载拼起来，每笔只有一次。
    """
    dividends = _actions("dividends", series.venue, coins).filter(
        pl.col("_day") > _trading_day(pl.lit(start - _TICK), series)
    )
    paid = _with_ratio(dividends, splits, same_day=True).select(
        "instrument_id",
        "_day",
        (pl.col("dividend") / pl.col("ratio"))
        .cum_sum()
        .over("instrument_id")
        .alias("_paid"),
    )
    total = pl.col("_paid").fill_null(0.0)
    return (
        rows.sort("datetime")
        .with_columns(_trading_day(pl.col("datetime"), series).alias("_day"))
        .join_asof(
            paid,
            on="_day",
            by="instrument_id",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            # 比上一根多出来的累计分红，首根是窗口开始以来的
            total.diff()
            .over("instrument_id", order_by="datetime")
            .fill_null(total)
            .alias("cash_dividend")
        )
        .drop("_day", "_paid")
    )


def session_day(ts: pl.Expr) -> pl.Expr:
    """美股日内 bar 的时刻（naive UTC）→ 它所属的交易日（naive 零点）：前一天美东 20 点
    起的夜盘算这一天。"""
    local = ts.dt.replace_time_zone("UTC").dt.convert_time_zone(US_EASTERN)
    return (local + US_OVERNIGHT).dt.date().cast(pl.Datetime("us"))


def _read_rows(
    series: store.Series,
    coins: Mapping[str, str],
    columns: list[str],
    index: Mapping[str, store.Series],
    kline: store.Series,
    *,
    start: datetime,
    end_exclusive: datetime,
) -> pl.DataFrame:
    """``kline`` 上的标的在 ``series`` 里 ``[start, end_exclusive)`` 内的行。

    ``series`` 是 K 线行所在的那条（``rows_of``）或与它同市场的另一类（``companion``），
    ``coins`` 是标的 id → 它在 ``kline`` 里的 coin。股票按拆股换算、填上分红。K 线行在别处的
    （Hyperliquid 永续读统一行情，xyz 永续读同粒度的美股行情）：换算回 Hyperliquid 的合约单位
    （``kPEPE`` 是 1000 枚 PEPE，``xyz:SP500`` 是 10 份 SPY），Hyperliquid 下架之后的
    行不要——区间型到末根开盘为止，资金费到末根收盘那次结算为止。
    """
    sources = {iid: rows_of(kline, coin, index) for iid, coin in coins.items()}
    names = {iid: name for iid, (_, name, _) in sources.items()}
    rows = _read(series, names, columns, start=start, end_exclusive=end_exclusive)
    stock = series.market.kind is InstrumentKind.STOCK
    if stock:
        splits = _splits(series.venue, names)
        rows = _split_adjusted(rows, series, splits)
    if next(iter(sources.values()))[0] is kline:
        # 只给股票自己：xyz 永续读的也是美股行情，但持有它分不到红
        if stock and "cash_dividend" in columns:
            rows = _with_dividends(rows, series, names, splits, start)
        return rows
    multiplier = pl.col("instrument_id").replace_strict(
        {iid: float(units) for iid, (_, _, units) in sources.items()}
    )
    settles = kline.interval.step if series.name in _POINT_SERIES else timedelta(0)
    delisted = {
        iid: kline.coins[coin][1] + settles
        for iid, coin in coins.items()
        if coin in kline.delisted
    }
    return rows.with_columns(
        *(pl.col(c) * multiplier for c in PRICE_COLUMNS if c in columns),
        *(pl.col(c) / multiplier for c in AMOUNT_COLUMNS if c in columns),
    ).filter(
        pl.col("datetime")
        <= pl.col("instrument_id").replace_strict(
            delisted, default=datetime.max, return_dtype=pl.Datetime("us")
        )
    )


def table_name(series: store.Series) -> str:
    """扩展因子表在因子表达式里的名字：按标的接的是表名；不属于任何标的、接到所有标的
    上的（宏观）带上国家，各国的同名表才分得开（``us_treasury``）。"""
    return series.name if series.market else f"{series.venue}_{series.name}"


def extra_tables(
    index: Mapping[str, store.Series], venue: str
) -> dict[str, store.Series]:
    """行情在 ``venue`` 的标的能读的扩展因子表：表达式里的名字 → series。

    以标的为主键的表按「市场 + 代码」对上，只给同一市场的标的（代码跨市场会重名：
    ``BTC`` 既是币也是美股 ETF）；不属于任何标的的表接到所有标的上。

    Raises:
        ValueError: 同一个名字对上不止一张表。
    """
    found: dict[str, store.Series] = {}
    for s in index.values():
        if s.name in MARKET_SERIES or (s.market and s.venue != venue):
            continue
        name = table_name(s)
        if name in found:
            raise ValueError(f"table {name!r} has more than one series in {venue}")
        found[name] = s
    return found


def _close(venue: str, interval: Interval) -> pl.Expr:
    """``venue`` 上一根 ``interval`` 的 bar 收盘的时刻（naive UTC）。全天交易的和日内的是开盘
    加一个周期；股票日线标在交易日零点，收盘在当地下午（``_DAILY_CLOSES``）。"""
    opened = pl.col("datetime")
    calendar = _CALENDARS.get(venue)
    if calendar is None or interval is not Interval.DAILY:
        return opened + interval.step
    zone, hour = _DAILY_CLOSES[calendar]
    return (
        (opened + timedelta(hours=hour))
        .dt.replace_time_zone(zone)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )


def _join_tables(
    bars: pl.DataFrame,
    tables: Mapping[str, list[str]],
    rows: store.Series,
    coins: Mapping[str, str],
    index: Mapping[str, store.Series],
    interval: Interval,
    end_exclusive: datetime,
) -> pl.DataFrame:
    """给 ``bars`` 接上扩展因子表的列 ``表名.列名``：每根 bar 取不晚于它收盘那一刻的最后一行，
    窗口在 bar 收盘前结束的（末根没收完的桶）取不晚于窗口结束的。

    Args:
        bars: 已合成到目标粒度的一组标的。
        tables: 表名 → 要的列。
        rows: 这组标的的行情实际所在的 series（``rows_of``）：读它能读的表
            （``extra_tables``）。
        coins: 标的 id → 它在 ``rows`` 里的 coin。
        index: ``load_index`` 的结果。
        interval: ``bars`` 的粒度。
        end_exclusive: 加载窗口的结束。

    Raises:
        ValueError: 同名的表不止一张，或表里没有要的列。
    """
    if not tables:
        return bars
    available = extra_tables(index, rows.venue)
    bars = bars.with_columns(
        pl.min_horizontal(_close(rows.venue, interval), pl.lit(end_exclusive)).alias(
            "_close"
        )
    ).sort("_close")
    # 正好在末根收盘那一刻可用的行也要
    until = bars["_close"].max() + _TICK
    for table, cols in tables.items():
        series = available.get(table)
        if series is None:
            bars = bars.with_columns(
                pl.lit(None, pl.Float64).alias(f"{table}.{c}") for c in cols
            )
            continue
        missing = [c for c in cols if c not in series.columns]
        if missing:
            raise ValueError(
                f"table {table!r} has no columns {missing}; "
                f"it has {list(series.columns)}"
            )
        # 不属于任何标的的表（宏观）每个时刻一行，接到每个标的上；其余按标的接
        shared = series.market is None
        # 状态只存变化：从头读，窗口前最后一次变化才接得上
        values = store.read_series(
            series,
            coins=[store.GLOBAL] if shared else coins.values(),
            start=_EPOCH,
            end_exclusive=until,
            reader=store.PublicStore(),
            columns=cols,
        ).rename({"datetime": "_close"} | {c: f"{table}.{c}" for c in cols})
        if shared:
            values = values.drop("coin")
        else:
            values = values.with_columns(
                pl.col("coin").replace_strict({c: iid for iid, c in coins.items()})
            ).rename({"coin": "instrument_id"})
        bars = bars.join_asof(
            values.sort("_close"),
            on="_close",
            by=None if shared else "instrument_id",
            strategy="backward",
            check_sortedness=False,
        )
    return bars.drop("_close")


#: 分块合成的块长（月），块越短合成时的内存越省
_CHUNK_MONTHS = 6


def _chunks(
    start: datetime, end_exclusive: datetime
) -> Iterator[tuple[datetime, datetime]]:
    """把 ``[start, end_exclusive)`` 在月初切成每 ``_CHUNK_MONTHS`` 个月一块。"""
    while start < end_exclusive:
        month = start.year * 12 + start.month - 1 + _CHUNK_MONTHS
        cut = min(datetime(month // 12, month % 12 + 1, 1), end_exclusive)
        yield start, cut
        start = cut


def _within(start: datetime, end_exclusive: datetime) -> pl.Expr:
    return pl.col("datetime").is_between(start, end_exclusive, closed="left")


def load_bars(
    instruments: str | list[str],
    interval: Interval | str,
    *,
    start: datetime | str,
    end_exclusive: datetime | str | None = None,
    columns: Iterable[str] = (),
    live: bool = False,
    held_instruments: Iterable[str] = (),
) -> Bars:
    """按标的与粒度选来源，加载 ``[start, end_exclusive)`` 并对齐到 ``interval``。

    Args:
        instruments: 标的 id，或同一个市场的几个池名，成分每天取并集；列表或逗号分隔。
        interval: 目标粒度，或它的值（``"1d"``）。
        start: 含起始（naive UTC，或 ISO 格式的字符串）。
        end_exclusive: 不含结束（同 ``start``）；实盘是决策 bar 的收盘。默认是现在这根 bar
            的开盘：更粗的粒度由细粒度合成，不取整的话最后一根是半根。
        columns: ``BASE_COLUMNS`` 之外还要的登记列，或扩展因子表的 ``表名.列名``。
        live: 实盘传入：要读的每条行情 series，采集器都得已经采到 ``end_exclusive``。
        held_instruments: 动态池仍需估值和平仓的持仓标的。

    Returns:
        目标粒度的 bars 与已退市标的的末根时间。

    Raises:
        ValueError: 同 ``pools_of``；粒度或日期写错；有标的没有来源、来源无法提供该粒度、交易日历不同的市场混用、
            某个来源在窗口内没有任何 bar；动态池的日线还没写到末根 bar 所在日；
            ``表名.列名`` 的表是行情 series、哪个市场都没有，或表里没有这一列。
        DataNotReadyError: 实盘时有 series 还没采到决策 bar。
    """
    if isinstance(instruments, str):
        instruments = [i.strip() for i in instruments.split(",")]
    interval = Interval(interval)
    if isinstance(start, str):
        start = datetime.fromisoformat(start)
    if end_exclusive is None:
        end_exclusive = floor_time(datetime.now(UTC).replace(tzinfo=None), interval)
    elif isinstance(end_exclusive, str):
        end_exclusive = datetime.fromisoformat(end_exclusive)
    index = load_index()
    klines = _klines(index)
    universe = None
    held = set(held_instruments)
    if pools_of(instruments):
        # 成分区间含末日，行情不含 end_exclusive：不能把那天才进池的也载进来
        last_day = end_exclusive - timedelta(microseconds=1)
        universe = reduce(
            or_, (resolve_universe(i, start, last_day, index) for i in instruments)
        )
        # 成分是点时的：本粒度数据起点前就退市的成员没有来源，同其他标的起点前一样没有 bar
        served = _served(klines, interval)
        instruments = sorted(
            held.union(*(m & served for m in universe.members.values()))
        )
        if not instruments:
            raise ValueError("universe has no eligible instruments in this window")
    wanted = list(dict.fromkeys([*BASE_COLUMNS, *columns]))
    by_name: dict[str, list[str]] = {}
    tables: dict[str, list[str]] = {}
    for c in wanted:
        if "." not in c:
            by_name.setdefault(COLUMNS[c].series, []).append(c)
            continue
        table, _, col = c.partition(".")
        # 行情 series 按区间开盘标时间，按状态接会读到还没收盘的 bar
        if table in MARKET_SERIES:
            raise ValueError(f"{c!r} is not a table column; use {col!r}")
        if not any(table_name(s) == table for s in index.values()):
            raise ValueError(
                f"no table {table!r}; use the tables resolve_instruments lists"
            )
        tables.setdefault(table, []).append(col)

    chosen = {iid: _pick_source(iid, klines, interval) for iid in instruments}

    calendars = {_CALENDARS.get(s.venue, "24/7") for s, _ in chosen.values()}
    if len(calendars) > 1:
        raise ValueError(
            f"instruments trade on different calendars ({', '.join(sorted(calendars))}) "
            "and cannot be mixed in one backtest"
        )

    by_series: dict[str, list[str]] = {}
    for iid, (s, _) in chosen.items():
        by_series.setdefault(s.path, []).append(iid)
    if live:
        # 先看 index 再读文件：没采到时不白下载
        for ids in by_series.values():
            source = rows_of(*chosen[ids[0]], index)[0]
            for name in by_name:
                series = source if name == "kline" else companion(source, name, index)
                if series is None or series.synced(end_exclusive):
                    continue
                raise DataNotReadyError(
                    f"{series.path} has not reached {end_exclusive} yet"
                )
    frames: list[pl.DataFrame] = []
    delisted_at: dict[str, datetime] = {}
    for ids in by_series.values():
        kline = chosen[ids[0]][0]
        coins = {iid: chosen[iid][1] for iid in ids}
        source = rows_of(*chosen[ids[0]], index)[0]
        # 每条 series 整段只读一次，文件各下载一次、一起下载；再按块合成：整段一起合成时，
        # 资金费的合成与连接要占数据本身好几倍的内存。块的边界在 UTC 零点，各粒度的 bar
        # 都不跨块；时点型多读的一根落在块外，左连接时丢掉
        chunks = list(_chunks(start, end_exclusive))
        rows = _read_rows(
            source,
            coins,
            by_name["kline"],
            index,
            kline,
            start=start,
            end_exclusive=end_exclusive,
        )
        if rows.is_empty():
            raise ValueError(f"no bars for {ids} in [{start}, {end_exclusive})")
        parts = [
            resample(rows.filter(_within(lo, hi)), kline.interval, interval)
            for lo, hi in chunks
        ]
        for name, cols in by_name.items():
            if name == "kline":
                continue
            series = companion(source, name, index)
            # 按 K 线行所在市场的币名看：HL 永续的 kPEPE 在统一行情里是 PEPE
            covered = {
                iid: c
                for iid, c in coins.items()
                if series is not None and rows_of(kline, c, index)[1] in series.coins
            }
            if not covered:
                parts = [
                    bars.with_columns(pl.lit(None, pl.Float64).alias(c) for c in cols)
                    for bars in parts
                ]
                continue
            step = series.interval.step
            # 时点型在决策 bar 收盘那一刻的那一行（结算）属于决策 bar
            after = step if name in _POINT_SERIES else timedelta(0)
            rows = _read_rows(
                series,
                covered,
                cols,
                index,
                kline,
                start=start - step,
                end_exclusive=end_exclusive + after,
            )
            # 逐块替换，同一时刻只多出一块的拷贝
            for i, (lo, hi) in enumerate(chunks):
                aligned = resample(
                    rows.filter(_within(lo - step, hi + after)),
                    series.interval,
                    interval,
                    point=name in _POINT_SERIES,
                )
                parts[i] = parts[i].join(
                    aligned, on=["datetime", "instrument_id"], how="left"
                )
        bars = _join_tables(
            # 旧分区缺的列整块补成 Float64，与别块的 Int64 拼接时要放宽
            pl.concat(parts, how="vertical_relaxed"),
            tables,
            source,
            {iid: rows_of(kline, c, index)[1] for iid, c in coins.items()},
            index,
            interval,
            end_exclusive,
        )
        frames.append(
            bars.select("datetime", "instrument_id", *wanted).with_columns(
                pl.col(wanted).cast(pl.Float64)
            )
        )
        # 池子按 D−2 数据算成分，下架后还挂一两天：窗口从下架之后开始时它没有 bar，
        # 不算本次加载的退市标的，否则引擎会去找一个不存在的标的
        loaded = set(bars["instrument_id"])
        delisted_at.update(
            {
                iid: kline.coins[c][1]
                for iid, c in coins.items()
                if c in kline.delisted and iid in loaded
            }
        )
    frame = pl.concat(frames).sort(["datetime", "instrument_id"])
    last = frame["datetime"].max().date()
    if universe is not None and last not in universe.members:
        raise ValueError(f"universe daily bars have not reached {last}; retry later")
    leverage = {iid: source.leverage[coin] for iid, (source, coin) in chosen.items()}
    return Bars(frame, delisted_at, universe, leverage)


#: 一根 bar 平均占几个日历周期，按 bar 最稀的市场取，留些余量：日线是 A 股，一年约
#: 242 个交易日（365 / 242 ≈ 1.51）；日内是美股小时线，一个交易日最多 16 根（美东 4 点
#: 到 20 点）、一年约 252 个交易日（24 × 365 / (16 × 252) ≈ 2.17）。加密每个周期都有
#: bar，按它会多载。
_DAILY_PERIODS_PER_BAR = 1.6
_INTRADAY_PERIODS_PER_BAR = 2.3
#: 再多取这么久，盖住最长的连续休市：根数少时只按比例不够。日线是 A 股春节（约 11 天），
#: 日内是美股的长周末（周四晚到周一凌晨，约 80 小时）
_DAILY_CLOSURE = timedelta(days=14)
_INTRADAY_CLOSURE = timedelta(days=4)


def bars_span(interval: Interval, count: int) -> timedelta:
    """至少装得下 ``count`` 根 bar 的日历时长：股票的周末、节假日、夜里没有 bar。"""
    if not count:
        return timedelta(0)
    if interval is Interval.DAILY:
        return interval.step * ceil(count * _DAILY_PERIODS_PER_BAR) + _DAILY_CLOSURE
    return interval.step * ceil(count * _INTRADAY_PERIODS_PER_BAR) + _INTRADAY_CLOSURE


def load_bars_window(
    instruments: list[str],
    interval: Interval,
    *,
    start: datetime,
    end: datetime,
    warmup_bars: int,
    forward_bars: int = 0,
    columns: Iterable[str] = (),
) -> Bars:
    """按目标粒度在 ``[start, end]`` 前后扩窗加载。

    前面至少多 ``warmup_bars`` 根给策略历史 / 因子表达式当窗口，后面至少多
    ``forward_bars`` 根给前向收益（``bars_span``）；含 ``end`` 的那个目标桶整桶载入，
    末桶才是完整的一根。请求起点必须落在数据里，不静默缩窗。

    Args:
        instruments: 同 ``load_bars``。
        interval: 目标粒度。
        start: 正式区间起点（含，naive UTC）。
        end: 正式区间终点（含，naive UTC）。
        warmup_bars: ``start`` 之前至少多载的根数。
        forward_bars: ``end`` 之后至少多载的根数。
        columns: ``BASE_COLUMNS`` 之外还要的登记列。

    Returns:
        同 ``load_bars``。

    Raises:
        ValueError: 同 ``load_bars``；或 ``start`` 不在数据区间内。
    """
    bars = load_bars(
        instruments,
        interval,
        start=start - bars_span(interval, warmup_bars),
        end_exclusive=floor_time(end, interval)
        + interval.step
        + bars_span(interval, forward_bars),
        columns=columns,
    )
    first, last = bars.frame["datetime"].min(), bars.frame["datetime"].max()
    if not first <= start <= last:
        raise ValueError(
            f"data for {instruments} covers [{first}, {last}] but start is {start}; "
            "move start into that range"
        )
    return bars
