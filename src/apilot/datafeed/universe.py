"""预定义池：成分按历史日线计算，或取指数当时的成分，不保存另一份派生数据。

``top*pct`` 按 Hyperliquid 永续排名，``binance_top*pct`` 按 Binance USDT 永续排名；
``all_top*pct`` 按综合行情（统一行情，``{币}-USD-PERP``）排名，历史更长，实盘时换成所在
交易所同一档的池；``xyz`` 是 xyz 上标的为美股的永续，不排名；``us_top1000`` 是按成交额排名的
前 1000 只美股（不含 ETF），``sp500``、``nasdaq100`` 是标普 500、纳斯达克 100 当时的成分，
实盘时都换成 ``xyz``。

``csi300``、``csi500``、``csi1000`` 是沪深 300、中证 500、中证 1000 当时的成分，不能实盘。A 股
不按成交额排名：2016-03 至 2026-12 成交额前 300 每年换掉一半、每月等权亏 63%，同期沪深 300
成分股赚 19%，排在前面的多是当时被炒的股票。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import polars as pl

from apilot.constant import InstrumentKind
from apilot.datafeed import store

_DAY = timedelta(days=1)
#: D 日的成分只用截至 D−2 的数据
_LAG = 2 * _DAY
BUFFER = 2
#: 按只数分档的缓冲：取前 N 只的池，新进要排进前 0.9N，已在池里的排到 1.1N 以内都留着
_COUNT_BUFFER = 10
#: 综合行情的市场：标的 id 是 ``{币}-USD-PERP``，不在任何交易所挂牌，实盘时换成交易所的
RESEARCH_MARKET = store.MarketSpec(InstrumentKind.PERP, "USD")
#: 综合标的 id 的结尾
RESEARCH_SUFFIX = RESEARCH_MARKET.instrument("").id
#: Binance USDT 永续的市场：标的 id 是 ``{合约代码去掉 USDT}-USDT-PERP``
BINANCE_MARKET = store.MarketSpec(InstrumentKind.PERP, "USDT")


@dataclass(frozen=True)
class Pool:
    """一个预定义池。

    Attributes:
        top: 按 30 根日线的日均成交额从高到低取前百分之几（``by_count`` 时是前几只）；
            百分比的 100 是全部，不排名。
        series: 排名用的日线，成分都是它里面的 coin。
        live: 交易所（``LISTINGS`` 的键）→ 在那家实盘时换成的池。成分本身就在那家交易的
            不用写；哪家都没有的（A 股）不能实盘。
        by_count: ``top`` 是只数：股票能取到日线的家数随年份变化很大（非 ETF 2016 年约
            4,550 只、2022 年约 8,480 只、现在约 6,920 只，数据源早年缺后来退市的公司），
            按百分比取的话池子大小跟着数据覆盖变。
        index_name: 成分取指数成分表（``index_members``）里的这个指数，不排名。
    """

    top: int
    series: str
    live: Mapping[str, str] = field(default_factory=dict)
    by_count: bool = False
    index_name: str | None = None

    @property
    def dex(self) -> str:
        """成分在 Hyperliquid 的哪个永续 dex 交易：主站是空串。"""
        return "xyz" if self.series == XYZ_PERPS else ""


#: Hyperliquid 永续的日线：它的池按它排名，综合标的按它找同一个币的永续
HYPERLIQUID_PERPS = "kline/1d/hyperliquid"
#: Binance USDT 永续的日线，用法同上
BINANCE_PERPS = "kline/1d/binance"
_RESEARCH = "kline/1d/crypto"
#: xyz 上标的是美股的永续：没有自己的行，index 里只记哪些在挂、各自的杠杆
XYZ_PERPS = "kline/1d/xyz"
#: 美股日线：xyz 永续的行读它里面的（``xyz_stock``）
US_STOCKS = "kline/1d/us"
CN_STOCKS = "kline/1d/cn"
#: xyz 上的美股指数永续 → (读的 ETF, 一个合约单位是几份)：标价约是 ETF 的这么多倍，
#: 2025-10 至 2026-12 收盘比的中位数 SP500 / SPY 10.03、XYZ100 / QQQ 41.09
XYZ_INDEXES = {"xyz:SP500": ("SPY", 10), "xyz:XYZ100": ("QQQ", 41)}
US_STOCK_MARKET = store.MarketSpec(InstrumentKind.STOCK, "USD")
#: 交易所（gateway 的 ``venue``）→ 记着它挂牌表的日线：在挂哪些永续、何时下架、各自的杠杆
LISTINGS = {
    "hyperliquid": (HYPERLIQUID_PERPS, XYZ_PERPS),
    "binance": (BINANCE_PERPS,),
}
#: 池名 → 定义；按成交额排名的每套三档嵌套
UNIVERSES: dict[str, Pool] = {
    **{f"top{top}pct": Pool(top, HYPERLIQUID_PERPS) for top in (80, 50, 20)},
    **{f"binance_top{top}pct": Pool(top, BINANCE_PERPS) for top in (80, 50, 20)},
    **{
        f"all_top{top}pct": Pool(
            top,
            _RESEARCH,
            live={"hyperliquid": f"top{top}pct", "binance": f"binance_top{top}pct"},
        )
        for top in (80, 50, 20)
    },
    "xyz": Pool(100, XYZ_PERPS),
    "us_top1000": Pool(1000, US_STOCKS, live={"hyperliquid": "xyz"}, by_count=True),
    **{
        name: Pool(100, US_STOCKS, live={"hyperliquid": "xyz"}, index_name=name)
        for name in ("sp500", "nasdaq100")
    },
    **{
        name: Pool(100, CN_STOCKS, index_name=name)
        for name in ("csi300", "csi500", "csi1000")
    },
}


def pools_of(instruments: list[str]) -> list[Pool]:
    """``instruments`` 写的是池名时给出这些池，是标的 id 时为空。

    几个池合在一起用（成分取并集）得是同一条日线的：别的市场交易日、计价和实盘去处都不同。

    Raises:
        ValueError: 池名和标的 id 混写，或几个池不是同一个市场的。
    """
    pools = [UNIVERSES[i] for i in instruments if i in UNIVERSES]
    if pools and len(pools) < len(instruments):
        raise ValueError("use universe names or instruments, not a mixture")
    if len({pool.series for pool in pools}) > 1:
        raise ValueError(
            f"universes {', '.join(instruments)} are not of the same market and "
            "cannot be combined"
        )
    return pools


def xyz_stock(coin: str) -> tuple[str, int]:
    """xyz 永续的 coin → (它读的美股代码, 一个合约单位是几股)：``xyz:AAPL`` →
    ``("AAPL", 1)``；指数永续读跟踪那个指数的 ETF，``xyz:SP500`` → ``("SPY", 10)``。"""
    return XYZ_INDEXES.get(coin) or (coin.removeprefix("xyz:"), 1)


@dataclass(frozen=True)
class Universe:
    """日期 → 当日成分。"""

    members: dict[date, frozenset[str]]

    def __or__(self, other: Universe) -> Universe:
        """每天的成分取并集。"""
        none = frozenset[str]()
        return Universe(
            {
                day: self.members.get(day, none) | other.members.get(day, none)
                for day in self.members.keys() | other.members.keys()
            }
        )

    def at(self, dt: datetime) -> frozenset[str]:
        """``dt`` 所在生效日的成分。"""
        return self.members.get(dt.date(), frozenset())

    def mask(self, frame: pl.DataFrame) -> pl.Series:
        """按输入行序返回成分掩码，不移除标的的时序预热。"""
        members = pl.DataFrame(
            [(day, iid) for day, ids in self.members.items() for iid in ids],
            schema={"date": pl.Date, "instrument_id": pl.String},
            orient="row",
        ).with_columns(pl.lit(True).alias("member"))
        return (
            frame.select(pl.col("datetime").dt.date().alias("date"), "instrument_id")
            .join(
                members, on=["date", "instrument_id"], how="left", maintain_order="left"
            )["member"]
            .fill_null(False)
        )


def resolve_universe(
    name: str,
    start: datetime,
    end: datetime,
    index: dict[str, store.Series] | None = None,
) -> Universe:
    """从日线起点重放缓冲规则，再截取 [start, end]；D 日只用截至 D−2 数据。

    永续的池里，只能逐仓的币（杠杆 1）照常参与排名、但不进成分：池里的币都能加杠杆，
    其他币的成分不受影响。股票的池不收 ETF，按交易日排名；周末和休市日沿用最近一个
    交易日算出的成分。指数的池直接取那天的成分，不排名。

    Args:
        name: UNIVERSES 中的精确名称。
        start: 需要的第一天，包含因子预热。
        end: 需要的最后一天。永续的池日线还没写到的日期没有成分；股票的池（含 xyz、
            指数）沿用最近的成分。
        index: 和行情加载共用的挂牌表与采集进度。

    Returns:
        每日成分，包含历史上后来退市的标的。

    Raises:
        ValueError: 池名不存在。
    """
    if name not in UNIVERSES:
        raise ValueError(
            f"unknown universe {name!r}; available: {', '.join(UNIVERSES)}"
        )
    pool = UNIVERSES[name]
    reader = store.PublicStore()
    if index is None:
        index = store.load_index(reader)
    series = index[pool.series]
    if pool.series == XYZ_PERPS:
        return _xyz_stocks(series, index[US_STOCKS], start, end)
    if pool.index_name:
        return _index_members(pool.index_name, series, reader, start, end)
    stocks = series.market.kind is InstrumentKind.STOCK
    coins = list(series.coins)
    if stocks:
        # 截面因子比的是公司：ETF 不和个股一起排
        profile = store.read_parquet(
            reader, f"profile/{series.venue}.parquet", columns=["symbol", "isEtf"]
        )
        etfs = set(profile.filter("isEtf")["symbol"])
        coins = [c for c in coins if c not in etfs]
    first = min(lo for lo, _ in series.coins.values())
    until = datetime.combine(end.date(), datetime.min.time()) - _DAY
    daily = store.read_series(
        series,
        coins=coins,
        start=first,
        end_exclusive=until,
        reader=reader,
        columns=["close", "volume"],
        clean=trading_days if stocks else None,
    )
    members = calculate_members(daily, name)
    if not stocks:
        members = members.filter(
            pl.col("coin").is_in([c for c, lev in series.leverage.items() if lev > 1])
        )
    by_day = {
        day: frozenset(series.market.instrument(coin).id for coin in held)
        for day, held in members.group_by("date").agg("coin").iter_rows()
    }
    if stocks and by_day:
        by_day = _every_day(by_day, end.date())
    return Universe(
        {day: ids for day, ids in by_day.items() if start.date() <= day <= end.date()}
    )


def _every_day(
    members: dict[date, frozenset[str]], last: date
) -> dict[date, frozenset[str]]:
    """只有交易日算出的成分 → 首个生效日到 ``last`` 的每一天，没算的日子沿用前一天。"""
    day, current, filled = min(members), frozenset[str](), {}
    while day <= last:
        current = members.get(day, current)
        filled[day] = current
        day += _DAY
    return filled


def _days(start: datetime, end: datetime) -> list[date]:
    """``start`` 到 ``end`` 的每一天，含两头。"""
    return [
        start.date() + i * _DAY for i in range((end.date() - start.date()).days + 1)
    ]


def trading_days(file: pl.DataFrame) -> pl.DataFrame:
    """一个股票年份文件去掉非交易日的行。

    数据源会在休市日给少数代码返回行：留着的话那几天的截面只有零星几只。
    一天里有行情的代码数不到这一年常态的一半，就不是交易日。
    """
    listed = pl.len().over("datetime")
    return file.filter(listed * 2 >= listed.median())


def _xyz_stocks(
    series: store.Series, stocks: store.Series, start: datetime, end: datetime
) -> Universe:
    """xyz 上标的是美股的永续，每天的成分：那只股票有日线两天之后算起，不排名。

    只看 index 里 xyz 的挂牌表和各只股票日线的起止，不读文件。成分是今天 xyz 的名单：
    xyz 上线之前的日期也按它算，所以长历史回测用的是事后挑出来的股票。只能逐仓的（杠杆
    1）也在内：xyz 上的股票大多如此，照别的池那样去掉就只剩十来只。
    """
    spans = {
        series.market.instrument(coin).id: stocks.coins[xyz_stock(coin)[0]]
        for coin in series.leverage
    }
    # 日线采到哪天：还在交易的股票末根都是它，沿用到 ``end``（同股票池的周末、休市日；周一的
    # 小时线比周一的日线早到一天）；末根更早的是停牌或退市，过两天出池
    latest = max(hi for _, hi in spans.values())
    return Universe(
        {
            day: frozenset(
                iid
                for iid, (lo, hi) in spans.items()
                if (lo + _LAG).date() <= day
                and (hi == latest or day <= (hi + _LAG).date())
            )
            for day in _days(start, end)
        }
    )


def _index_members(
    name: str,
    series: store.Series,
    reader: store.ByteSource,
    start: datetime,
    end: datetime,
) -> Universe:
    """指数 ``name`` 每天的成分。调样提前公布，生效那天起就按新名单；没有日线的成分不要。"""
    spans = store.read_parquet(reader, f"index_members/{series.venue}.parquet").filter(
        pl.col("index") == name, pl.col("symbol").is_in(list(series.coins))
    )
    members = [
        (series.market.instrument(symbol).id, first, after or date.max)
        for symbol, first, after in spans.select("symbol", "start", "end").iter_rows()
    ]
    return Universe(
        {
            day: frozenset(iid for iid, first, after in members if first <= day < after)
            for day in _days(start, end)
        }
    )


def calculate_members(daily: pl.DataFrame, name: str) -> pl.DataFrame:
    """完整历史日线 → 每日成分；首次按原边界，此后进入收紧、退出放宽。

    成交额需要 30 根日线（股票是 30 个交易日）。同分按 coin 排序。
    成分有状态，输入必须从历史起点开始，不可按调用方窗口重新初始化。
    """
    frame = (
        daily.sort("coin", "datetime")
        .with_columns(
            (pl.col("close") * pl.col("volume"))
            .rolling_mean(30)
            .over("coin")
            .alias("adv")
        )
        .sort("datetime", "coin")
    )
    pool = UNIVERSES[name]
    buffer = _COUNT_BUFFER if pool.by_count else BUFFER
    previous: set[str] | None = None
    rows = []
    for day in frame.partition_by("datetime", maintain_order=True):
        effective = (day["datetime"][0] + _LAG).date()
        sample = day.filter(pl.col("adv").is_finite())
        if sample.is_empty() and previous is None:
            continue  # 尚无合格候选，不能提前消耗首次建池。
        margin = (
            0
            if previous is None
            else pl.when(pl.col("coin").is_in(previous)).then(buffer).otherwise(-buffer)
        )
        # 用整数比较，避免浮点分位在边界上误剔除。
        rank = pl.col("adv").rank("ordinal", descending=True)
        bound = (
            pool.top * (100 + margin)
            if pool.by_count
            else (pool.top + margin) * pl.len()
        )
        sample = sample.filter(rank * 100 <= bound)
        previous = set(sample["coin"])
        rows.extend((effective, coin) for coin in sample["coin"])
    return pl.DataFrame(rows, schema={"date": pl.Date, "coin": pl.String}, orient="row")
