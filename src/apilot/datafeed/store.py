"""R2 上的行情与参考数据存储。

桶是公开的：谁都不用凭据，从 ``PUBLIC_URL`` 读（``PublicStore``），平台的回测、实盘也这样
读。只有平台的采集器写。对象::

    index.json
    {name}/{interval}/{venue}/{period}.parquet    series
    {name}/{venue}.parquet                        参考表
    {name}/{venue}/{year}.parquet                 按年分文件的参考表

bucket 里只有这一份 ``index.json``，每个数据文件都登记在里面。路径第一段是数据是什么
（``kline``、``funding``、``fundamentals``、``profile``），``venue`` 是它属于哪个市场或
来源：``us``、``cn``、``crypto``（综合永续）、``binance``、``hyperliquid``、
``hyperliquid-spot``、``xyz``。

series 的 ``period`` 按 partition 取 ``YYYY-MM``（month）或 ``YYYY``（year）。每个
parquet 是该 series 该 period 内全部 coin 的行：``datetime``（naive UTC）、``coin``、
值列；按 (coin, datetime) 排序。读端整份下载再过滤。写端每次写完按写入内容折叠更新
index：写入只会扩大 coin 区间，改挂缩小或去掉原 coin 的区间::

    {"series": {"kline/1h/hyperliquid": {
        "market": {"kind": "PERP", "quote": "USDC"},
        "interval": "1h", "partition": "month", "columns": ["open", ...],
        "periods": ["2023-10", ...],
        "coins": {"BTC": ["2023-11-04T06:00:00", "2026-09-07T23:00:00"], ...},
        "delisted": ["FTM", ...], "leverage": {"BTC": 20, ...},
        "synced_until": "2026-09-08T00:00:00"}},
     "tables": {"insider/us": {
        "columns": ["cik", ...], "periods": ["2015", ...],
        "updated": "2026-11-30T02:01:34"}}}

``delisted`` 与 ``leverage`` 是交易所的挂牌状态，不随行情折叠：写端每轮整份覆盖。
``synced_until`` 是写端最近一轮采全的时刻：此前该有的行都已在文件里，读端据此区分
「这一格没有行」和「还没写到」。

扩展因子表（K 线、资金费、未平仓量之外的表，如财报指标）也是 series，约定三条：不记
``coins``（几千只股票的区间会把 index 撑大）；``datetime`` 是这一状态可以看到的时刻，
每行是该 coin 此刻的完整数值状态，只存有变化的行；由原始事实算出来的表每天整份重算，
``synced_until`` 记重算那天的零点，直接存观测值的表采到新值就追加一行，记在写完之后的下一个
整点。一行就是一次观测的表另有一个日期列，记这个值说的是哪一天（指数、国债、融资融券的
``trade_date``，手续费的 ``end_date``）：日期列是说明，不是因子，不登记进 index 的
``columns``。没有 ``market`` 的
（宏观数据）不属于任何标的：coin 是 ``global``，每个时刻一行，接到所有标的上；venue 照样
是它所属的国家（``treasury/1d/us``）。

参考表（``tables``）不按 (时间, coin) 排，回测不读、给研究用（读法见
``apilot.datafeed.tables``）。
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Protocol

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from apilot.constant import InstrumentKind, Interval
from apilot.models import Instrument

#: 桶的公开地址：不列目录，文件清单在 ``index.json``。实盘也从这里读，所以这个域名上不能开
#: 边缘缓存（会读到旧的 K 线），限速、拦机器人的规则不能拦到我们的服务器和沙箱。
PUBLIC_URL = "https://data.alphapilot.tech"
INDEX_KEY = "index.json"
#: 不属于任何标的的扩展因子表（宏观）每行的 coin
GLOBAL = "global"

Partition = Literal["month", "year"]
KEY_COLUMNS = ("datetime", "coin")
#: ``datetime`` 列的类型，存的是 naive UTC
DATETIME = pl.Datetime("us")
#: ``read_series`` 同时下载几个文件
_DOWNLOADS = 4
#: 建连、两次收到数据之间最多等几秒
_HTTP_TIMEOUT = (10, 60)


@dataclass(frozen=True)
class MarketSpec:
    """series 里 coin 所属的市场：把 coin 拼成 canonical 标的 id 需要的全部信息。"""

    kind: InstrumentKind
    quote: str

    def instrument(self, coin: str) -> Instrument:
        return Instrument(coin, self.quote, self.kind)


@dataclass(frozen=True)
class Series:
    """index 里一条 series 的完整描述；只给前四项是还没写过数据的空 series。

    Attributes:
        path: ``{name}/{interval}/{venue}``。
        market: coin → 标的 id 的合同；``global`` 的表没有。
        interval: 原生粒度。
        partition: 文件按月还是按年切。
        columns: 值列（不含 datetime/coin）。
        periods: 已存在的文件标签，升序。
        coins: coin → (首根, 末根)，naive UTC。
        delisted: 交易所标记已退市的 coin。冷门币长时间没成交也会停更，末根时间
            不能当退市；HL 现货交易对没有退市，恒为空。
        leverage: coin → 开仓用的杠杆（``Market.leverage``），含已退市的 coin。
        synced_until: 写端最近一轮采全的时刻（naive UTC）：在此刻或之前收盘的 bar、
            发生的结算、可以看到的扩展因子表状态都已写入。还没有采全过一轮时为 None。
    """

    path: str
    market: MarketSpec | None
    interval: Interval
    partition: Partition
    columns: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    coins: dict[str, tuple[datetime, datetime]] = field(default_factory=dict)
    delisted: frozenset[str] = frozenset()
    leverage: dict[str, int] = field(default_factory=dict)
    synced_until: datetime | None = None

    @property
    def name(self) -> str:
        """series 类型：kline / funding / ..."""
        return self.path.split("/")[0]

    @property
    def venue(self) -> str:
        """属于哪个市场或来源：us / crypto / hyperliquid / ..."""
        return self.path.split("/")[2]

    def synced(self, until: datetime) -> bool:
        """写端是否已经采到 ``until``（naive UTC）。"""
        return self.synced_until is not None and self.synced_until >= until

    @cached_property
    def instrument_ids(self) -> Mapping[str, str]:
        """标的 id → coin。同一轮轮询共享，重新读 index 时随 series 一起换。"""
        return {self.market.instrument(coin).id: coin for coin in self.coins}


def object_key(path: str, period: str) -> str:
    return f"{path}/{period}.parquet"


@dataclass(frozen=True)
class Table:
    """index 里一张参考表。

    Attributes:
        path: ``{name}/{venue}``。整张一个文件的在 ``{path}.parquet``，按年分的在
            ``{path}/{year}.parquet``。
        columns: 列名。
        periods: 按年分文件的表已有的年份，升序；整张一个文件的为空。
        updated: 写端最近一次写完它的时刻（naive UTC）。
    """

    path: str
    columns: tuple[str, ...]
    periods: tuple[str, ...]
    updated: datetime


def period_labels(
    partition: Partition, start: datetime, end_exclusive: datetime
) -> list[str]:
    """``[start, end_exclusive)`` 触及的 period 标签，升序。"""
    if end_exclusive <= start:
        return []
    last = end_exclusive - timedelta(microseconds=1)
    if partition == "year":
        return [f"{y:04d}" for y in range(start.year, last.year + 1)]
    labels = []
    y, m = start.year, start.month
    while (y, m) <= (last.year, last.month):
        labels.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return labels


# --- 读 ---


class ByteSource(Protocol):
    def get_bytes(self, key: str) -> bytes: ...


class PublicStore:
    """从 ``PUBLIC_URL`` 读桶里的对象，不要凭据。

    读过的对象存在 ``~/.cache/apilot``，再读时带着 ETag 问一遍，没变就用存着的，变了重下：
    读到的总是最新的。环境变量 ``APILOT_CACHE_DIR`` 换位置，设成空串就不存；平台的 api 和
    沙箱都不存（沙箱用完即弃，整段美股小时线就有几个 GB）。
    """

    def __init__(self) -> None:
        cache = os.environ.get("APILOT_CACHE_DIR", str(Path.home() / ".cache/apilot"))
        self._cache = Path(cache) if cache else None
        self._session = requests.Session()
        # 建连失败和 5xx 由连接池重试；``read_series`` 几个线程同时下载，池子要够大
        retry = Retry(
            total=4,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            raise_on_status=False,
        )
        self._session.mount(
            "https://", HTTPAdapter(pool_maxsize=_DOWNLOADS, max_retries=retry)
        )

    def get_bytes(self, key: str) -> bytes:
        """下载一个对象；读到一半连接断开时从断开处接着下，连着 3 次一个字节都没下到才放弃。

        Raises:
            FileNotFoundError: 对象不存在。
            requests.RequestException: 连着 3 次没有进展，或其他 HTTP 错误。
        """
        path = self._cache / key if self._cache else None
        # 存的是「ETag 一行 + 内容」，整份替换：ETag 和内容不会对不上
        cached_etag, cached = (
            path.read_bytes().split(b"\n", 1) if path and path.exists() else (b"", b"")
        )
        # 正在下的这份的 ETag，只用来续传：还没下完的不能拿去问「变了没」
        body, etag, stalls = bytearray(), b"", 0
        while True:
            if body:
                headers = {"Range": f"bytes={len(body)}-", "If-Range": etag.decode()}
            else:
                headers = {"If-None-Match": cached_etag.decode()} if cached_etag else {}
            received = 0
            try:
                with self._session.get(
                    f"{PUBLIC_URL}/{key}",
                    headers=headers,
                    stream=True,
                    timeout=_HTTP_TIMEOUT,
                ) as response:
                    if response.status_code == 304:
                        return cached
                    if response.status_code == 404:
                        raise FileNotFoundError(f"not found: {key}")
                    response.raise_for_status()
                    # 续传时对象已经换了，服务器整份重发
                    if response.status_code == 200:
                        body.clear()
                        etag = response.headers["ETag"].encode()
                    for chunk in response.iter_content(1 << 20):
                        body += chunk
                        received += len(chunk)
                break
            # 连接池只重试到收到响应头，读响应体时断开它不管；走公开地址时 60 天断过 19 次，
            # 本机走代理时下几百 KB 就断
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ):
                stalls = 0 if received else stalls + 1
                if stalls == 3:
                    raise
                time.sleep(stalls)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(
                f"{path.name}.{os.getpid()}.{threading.get_ident()}"
            )
            partial.write_bytes(etag + b"\n" + body)
            partial.replace(path)
        return bytes(body)


def read_parquet(
    source: ByteSource, key: str, *, columns: list[str] | None = None
) -> pl.DataFrame:
    """从对象存储读一份 Parquet，可只解析需要的列。"""
    return pl.read_parquet(io.BytesIO(source.get_bytes(key)), columns=columns)


def _parse_series(path: str, raw: dict[str, Any]) -> Series:
    market = raw["market"]
    synced = raw.get("synced_until")
    return Series(
        path=path,
        market=market
        and MarketSpec(InstrumentKind(market["kind"]), str(market["quote"])),
        interval=Interval(str(raw["interval"])),
        partition=raw["partition"],
        columns=tuple(raw["columns"]),
        periods=tuple(raw["periods"]),
        coins={
            str(coin): (datetime.fromisoformat(lo), datetime.fromisoformat(hi))
            for coin, (lo, hi) in raw["coins"].items()
        },
        delisted=frozenset(raw["delisted"]),
        leverage=raw["leverage"],
        synced_until=synced and datetime.fromisoformat(synced),
    )


def load_series_and_tables(
    source: ByteSource,
) -> tuple[dict[str, Series], dict[str, Table]]:
    """从同一份 ``index.json`` 读行情和参考表。还没写过数据的桶没有 index，当作空的。"""
    try:
        return parse_index(source.get_bytes(INDEX_KEY))
    except FileNotFoundError:
        return {}, {}


def parse_index(data: bytes) -> tuple[dict[str, Series], dict[str, Table]]:
    """``index.json`` 的内容 → (series, 参考表)，键都是 path。"""
    raw = json.loads(data)
    return (
        {path: _parse_series(path, item) for path, item in raw["series"].items()},
        {
            path: Table(
                path,
                tuple(item["columns"]),
                tuple(item["periods"]),
                datetime.fromisoformat(item["updated"]),
            )
            for path, item in raw["tables"].items()
        },
    )


def load_index(source: ByteSource) -> dict[str, Series]:
    """读 ``index.json`` 里的 series：path → Series。"""
    return load_series_and_tables(source)[0]


def load_tables(source: ByteSource) -> dict[str, Table]:
    """读 ``index.json`` 里的参考表：path → Table。"""
    return load_series_and_tables(source)[1]


def read_series(
    series: Series,
    *,
    coins: Iterable[str],
    start: datetime,
    end_exclusive: datetime,
    reader: ByteSource,
    columns: Iterable[str] | None = None,
    clean: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """读 series 在 ``[start, end_exclusive)`` 内指定 coin 的行。

    只请求 index 里存在的 period 文件，每个整份下载一次：按谓词走 HTTP scan 要发很多
    Range 请求，实测慢 7–9 倍，且前后请求之间文件可能被采集器整份替换而读出坏文件。
    耗时几乎全在下载，几个文件一起下：E2B 沙箱里读美股 12 个年份文件（448 MB），逐个
    31–45 秒，4 路 6–15 秒。
    文件里没有的 coin 自然不返回行；``columns`` 给出时只解析这些值列，旧分区尚未包含的新增
    列补为空，默认全部。
    ``clean`` 给出时，每个文件先整份过它一遍再按 coin 取：要看全市场才能判断的行由它去掉。
    """
    keys = [
        object_key(series.path, p)
        for p in period_labels(series.partition, start, end_exclusive)
        if p in series.periods
    ]
    if not keys:
        return pl.DataFrame(
            schema={
                "datetime": DATETIME,
                "coin": pl.String,
                **dict.fromkeys(columns or (), pl.Float64),
            }
        )
    read = None if columns is None else [*KEY_COLUMNS, *columns]
    wanted = (
        pl.col("coin").is_in(list(coins))
        & (pl.col("datetime") >= start)
        & (pl.col("datetime") < end_exclusive)
    )

    def _rows(key: str) -> pl.DataFrame:
        buf = io.BytesIO(reader.get_bytes(key))
        if read is None:
            file = pl.read_parquet(buf)
        else:
            present = [c for c in read if c in pl.read_parquet_schema(buf)]
            buf.seek(0)
            file = pl.read_parquet(buf, columns=present)
        return (clean(file) if clean else file).filter(wanted)

    # 逐个文件过滤再拼：一个文件是全部 coin，长窗口先拼再滤要把几十个整份同时留在内存里
    with ThreadPoolExecutor(_DOWNLOADS) as pool:
        frame = pl.concat(pool.map(_rows, keys), how="diagonal_relaxed")
    if read is None:
        return frame
    return frame.with_columns(
        *(pl.lit(None, pl.Float64).alias(c) for c in read if c not in frame.columns)
    ).select(read)
