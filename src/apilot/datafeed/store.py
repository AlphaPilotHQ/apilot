"""R2 上的行情与参考数据存储。

桶是公开的：谁都不用凭据，从 ``PUBLIC_URL`` 读（``PublicStore``），平台的回测、实盘也这样
读。只有采集器写，走 R2 的 S3 API（``R2Store``）。对象::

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
index：写入只会扩大 coin 区间，改挂（``SeriesWriter.move``）缩小或去掉原 coin 的区间::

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
每行是该 coin 此刻的完整数值状态，只存有变化的行；由原始事实算出来的表每天整份重算
（``write_factor_table``），``synced_until`` 记重算那天的零点，直接存观测值的表采到新值就
追加一行，记在写完之后的下一个整点（``available_from``）。一行就是一次观测的表另有一个
日期列，记这个值说的是哪一天（指数、国债、融资融券的 ``trade_date``，手续费的
``end_date``）：日期列是说明，不是因子，不登记进 index 的 ``columns``。没有 ``market`` 的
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
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Protocol

import boto3
import polars as pl
import requests
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
)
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
_DATETIME = pl.Datetime("us")
#: ``read_series`` 同时下载几个文件
_DOWNLOADS = 4
#: 建连、两次收到数据之间最多等几秒
_HTTP_TIMEOUT = (10, 60)
#: 追加一批扩展因子表的行要留的时间（``available_from``）：取数在这之前，这里只算写文件和 index
_WRITE_MARGIN = timedelta(minutes=5)
_INDEX_LOCK = threading.Lock()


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


def period_expr(partition: Partition) -> pl.Expr:
    """把 ``datetime`` 列映射到 period 标签的表达式。"""
    fmt = "%Y-%m" if partition == "month" else "%Y"
    return pl.col("datetime").dt.strftime(fmt)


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


def _dump_series(series: Series) -> dict[str, Any]:
    """``_parse_series`` 的反向：index 里存的形状。"""
    return {
        "market": series.market and asdict(series.market),
        "interval": series.interval.value,
        "partition": series.partition,
        "columns": list(series.columns),
        "periods": list(series.periods),
        "coins": {
            coin: [lo.isoformat(), hi.isoformat()]
            for coin, (lo, hi) in series.coins.items()
        },
        "delisted": sorted(series.delisted),
        "leverage": series.leverage,
        "synced_until": series.synced_until and series.synced_until.isoformat(),
    }


def load_series_and_tables(
    source: ByteSource,
) -> tuple[dict[str, Series], dict[str, Table]]:
    """从同一份 ``index.json`` 读行情和参考表。还没写过数据的桶没有 index，当作空的。"""
    try:
        return _parse_index(source.get_bytes(INDEX_KEY))
    except FileNotFoundError:
        return {}, {}


def _parse_index(data: bytes) -> tuple[dict[str, Series], dict[str, Table]]:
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
                "datetime": _DATETIME,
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


# --- 写 ---


class Store(Protocol):
    def get_bytes(self, key: str) -> bytes: ...

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> None: ...

    def update_bytes(
        self,
        key: str,
        change: Callable[[bytes | None], bytes | None],
        *,
        content_type: str,
    ) -> None:
        """读出对象、写回 ``change`` 的结果，读写之间别的进程写过就从新的内容重来，不盖掉它。

        Args:
            key: 对象。
            change: 现有内容（对象不存在时为 None）→ 新内容，为 None 时不写。会跑不止一次。
            content_type: 写回时的类型。
        """
        ...


class MemoryStore:
    """进程内 dict，测试用。"""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def get_bytes(self, key: str) -> bytes:
        try:
            return self.objects[key]
        except KeyError:
            raise FileNotFoundError(f"not found: {key}") from None

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> None:
        self.objects[key] = data

    def update_bytes(
        self,
        key: str,
        change: Callable[[bytes | None], bytes | None],
        *,
        content_type: str,
    ) -> None:
        data = change(self.get_bytes(key) if key in self.objects else None)
        if data is not None:
            self.put_bytes(key, data, content_type=content_type)


class R2Store:
    """采集器的写端：Cloudflare R2 的 S3 API，凭据来自 ``R2_*`` / ``OPENDATA_R2_BUCKET``
    环境变量。写之前要读的也从这里读：``update_bytes`` 要对象的 ETag。"""

    def __init__(self) -> None:
        """读环境变量建 S3 客户端，不发请求。

        Raises:
            RuntimeError: 有环境变量没配或是空的。部署把没配的 secret 传成空串，读成空的不拦，
                发出的请求要到用的时候才被 R2 拒掉。
        """
        env = {
            name: os.environ.get(name, "").strip()
            for name in (
                "OPENDATA_R2_BUCKET",
                "R2_ENDPOINT_URL",
                "R2_ACCESS_KEY_ID",
                "R2_SECRET_ACCESS_KEY",
            )
        }
        if missing := [name for name, value in env.items() if not value]:
            raise RuntimeError(f"missing env: {', '.join(missing)}")
        self._bucket = env["OPENDATA_R2_BUCKET"]
        # 默认 session 不能在几个线程里同时建 client，采集器的几个任务在不同线程里同时跑
        self._client = boto3.session.Session().client(
            "s3",
            endpoint_url=env["R2_ENDPOINT_URL"],
            aws_access_key_id=env["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"mode": "standard", "max_attempts": 5},
            ),
        )

    def get_bytes(self, key: str) -> bytes:
        """下载一个对象；读到一半连接断开时重新下载，最多 3 次。

        Raises:
            FileNotFoundError: 对象不存在。
            botocore.exceptions.BotoCoreError: 3 次都断开。
            botocore.exceptions.ClientError: 其他 S3 错误。
        """
        return self._read(key)[0]

    def _read(self, key: str) -> tuple[bytes, str]:
        """对象的内容和它的 ETag；会抛的错同 ``get_bytes``。"""
        for delay in (1, 2, None):
            try:
                response = self._client.get_object(Bucket=self._bucket, Key=key)
                return response["Body"].read(), response["ETag"]
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                    raise FileNotFoundError(f"not found: {key}") from e
                raise
            # 发请求时断连 boto3 自己重试，读响应体时断开它不管
            except (IncompleteReadError, ReadTimeoutError, ResponseStreamingError):
                if delay is None:
                    raise
                time.sleep(delay)

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> None:
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

    def update_bytes(
        self,
        key: str,
        change: Callable[[bytes | None], bytes | None],
        *,
        content_type: str,
    ) -> None:
        while True:
            try:
                old, etag = self._read(key)
                unchanged = {"IfMatch": etag}
            except FileNotFoundError:
                old, unchanged = None, {"IfNoneMatch": "*"}
            data = change(old)
            if data is None:
                return
            try:
                self._client.put_object(
                    Bucket=self._bucket,
                    Key=key,
                    Body=data,
                    ContentType=content_type,
                    **unchanged,
                )
                return
            except ClientError as e:
                if e.response["Error"]["Code"] != "PreconditionFailed":
                    raise


def normalize_rows(df: pl.DataFrame) -> pl.DataFrame:
    """写入前的合同检查：``datetime`` 归一到 naive UTC 微秒、``coin`` 字符串、其余的列是数值
    （值列）或日期（说明列），按 (coin, datetime) 排序。

    Raises:
        ValueError: 缺列，或有既不是数值也不是日期的列。
    """
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    dt = df.schema["datetime"]
    if not isinstance(dt, pl.Datetime):
        raise ValueError(f"datetime must be a Datetime column, got {dt}")
    ts = pl.col("datetime")
    if dt.time_zone is not None:
        ts = ts.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    df = df.with_columns(ts.cast(_DATETIME), pl.col("coin").cast(pl.String))
    bad = [
        c
        for c, dtype in df.schema.items()
        if c not in KEY_COLUMNS and not dtype.is_numeric() and dtype != pl.Date
    ]
    if bad:
        raise ValueError(f"columns must be numeric or dates: {bad}")
    return df.sort(list(KEY_COLUMNS))


def _read_existing(store: Store, key: str) -> bytes | None:
    try:
        return store.get_bytes(key)
    except FileNotFoundError:
        return None


def _merge_period(raw: bytes | None, part: pl.DataFrame) -> bytes:
    """现有 period 文件（可能没有）合并新行：同 (coin, datetime) 以新行为准。"""
    merged = part
    if raw is not None:
        merged = pl.concat(
            [pl.read_parquet(io.BytesIO(raw)), part], how="diagonal_relaxed"
        )
    merged = merged.unique(subset=list(KEY_COLUMNS), keep="last").sort(
        list(KEY_COLUMNS)
    )
    buffer = io.BytesIO()
    merged.write_parquet(buffer)
    return buffer.getvalue()


class SeriesWriter:
    """一个 series 的写端：按 period 合并写文件，再折叠更新 index。

    只有采集器在写：同一 series 的任务不重叠，period 文件没有竞争；各 series 共用一个
    index，任务会重叠，也不都在一个进程里，互不覆盖靠 ``_edit_index``。
    ``track_coins`` 为 False 时 index 不记 coin 区间（扩展因子表）。
    """

    def __init__(
        self,
        store: Store,
        path: str,
        *,
        market: MarketSpec | None,
        interval: Interval,
        partition: Partition,
        track_coins: bool = True,
    ) -> None:
        self.store = store
        self.path = path
        self.market = market
        self.interval = interval
        self.partition = partition
        self.track_coins = track_coins

    def current(self, index: Mapping[str, Series]) -> Series:
        """本 series 在 ``index`` 里的记录；还没写过时是只有前四项的空记录。"""
        return index.get(self.path) or Series(
            self.path, self.market, self.interval, self.partition
        )

    def last_row(self) -> dict[str, Any] | None:
        """最后一个 period 文件的最后一行：只有一个 coin 的表（``global``）现在的状态。还没写过
        时为 None。"""
        periods = self.current(load_index(self.store)).periods
        if not periods:
            return None
        key = object_key(self.path, periods[-1])
        return read_parquet(self.store, key).row(-1, named=True)

    def upsert(self, df: pl.DataFrame, *, overwrite: bool = False) -> None:
        """把行合并进对应 period 文件（同 (coin, datetime) 以新行为准），更新 index。

        Args:
            df: ``datetime`` + ``coin`` + 值列，可以带日期列；可跨多个 period。
            overwrite: 每次整份重算的表：period 文件只留 ``df`` 的行，index 的 period
                与列也换成 ``df`` 的，重算后不再有的旧行、旧分区、删掉的列都不再读到。
                ``df`` 为空时不写，保留上一次的结果。

        Raises:
            ValueError: 行不符合合同。
        """
        df = normalize_rows(df)
        if df.is_empty():
            return
        parts = df.with_columns(period_expr(self.partition).alias("__period"))
        for (period,), part in parts.partition_by("__period", as_dict=True).items():
            key = object_key(self.path, period)
            existing = None if overwrite else _read_existing(self.store, key)
            self.store.put_bytes(
                key,
                _merge_period(existing, part.drop("__period")),
                content_type="application/vnd.apache.parquet",
            )
        periods = parts["__period"].unique()
        columns = [
            c for c in df.columns if c not in KEY_COLUMNS and df.schema[c].is_numeric()
        ]
        spans = df.group_by("coin").agg(
            pl.col("datetime").min().alias("lo"), pl.col("datetime").max().alias("hi")
        )

        def _fold(series: Series) -> Series:
            return replace(
                series,
                columns=tuple(
                    columns if overwrite else dict.fromkeys([*series.columns, *columns])
                ),
                periods=tuple(
                    sorted({*periods} if overwrite else {*series.periods, *periods})
                ),
                coins=_widen(series.coins, spans) if self.track_coins else series.coins,
            )

        self._update_index(_fold)

    def move(self, rows: pl.DataFrame) -> None:
        """把已存的行改挂到别的 coin：同一家公司换了代码、代码被别家复用时用。

        先把改挂到的 coin 的区间并进 index，再读原 coin 区间里的每个 period 文件、有改挂的整份
        重写，最后按剩下的行重算原 coin 的区间，没有行了就去掉。文件要重写好几份，中途断了，
        已改挂的行照样读得到，没改的还在原 coin 下（12-11 美股日线改挂 9 个年文件时容器被重启，
        index 没写，ACOR-202404 等三段退市公司的行在文件里却没人读得到）。

        Args:
            rows: ``coin``、``datetime``：要改挂的行；``to``：改挂到哪个 coin，那天还没有行。
        """
        if rows.is_empty():
            return
        rows = rows.with_columns(pl.col("datetime").cast(_DATETIME))

        def relabel(file: pl.DataFrame) -> pl.DataFrame | None:
            if file.join(rows, on=list(KEY_COLUMNS), how="semi").is_empty():
                return None
            return (
                file.join(rows, on=list(KEY_COLUMNS), how="left")
                .with_columns(pl.coalesce("to", "coin").alias("coin"))
                .drop("to")
            )

        targets = rows.group_by(pl.col("to").alias("coin")).agg(
            lo=pl.col("datetime").min(), hi=pl.col("datetime").max()
        )
        self._update_index(
            lambda series: replace(series, coins=_widen(series.coins, targets))
        )
        self._rewrite(set(rows["coin"]), relabel)

    def retain(self, spans: Mapping[str, tuple[datetime, datetime]]) -> None:
        """这些 coin 只留 ``[start, end)`` 里的行，其余删掉：同一家公司的行归了别的 coin 时用。

        读这些 coin 区间里的每个 period 文件，有删的整份重写；index 里它们的区间按剩下的行
        重算，没有行了就去掉。

        Args:
            spans: coin → ``(start, end)``（naive UTC）。
        """
        if not spans:
            return
        bounds = pl.DataFrame(
            [(coin, start, end) for coin, (start, end) in spans.items()],
            schema={"coin": pl.String, "start": _DATETIME, "end": _DATETIME},
            orient="row",
        )

        def trim(file: pl.DataFrame) -> pl.DataFrame | None:
            kept = (
                file.join(bounds, on="coin", how="left")
                .filter(
                    pl.col("start").is_null()
                    | pl.col("datetime").is_between("start", "end", closed="left")
                )
                .drop("start", "end")
            )
            return None if kept.height == file.height else kept

        self._rewrite(set(spans), trim)

    def _rewrite(
        self,
        sources: set[str],
        edit: Callable[[pl.DataFrame], pl.DataFrame | None],
    ) -> None:
        """``sources`` 区间里的每个 period 文件过一遍 ``edit``，改了的整份重写。写完文件，
        index 里 ``sources`` 的区间再按改后的行重算，没有行了就去掉。

        Args:
            edit: period 文件 → 改后的文件；没有要改的给 None。
        """
        series = self.current(load_index(self.store))
        start = min(series.coins[c][0] for c in sources)
        end = max(series.coins[c][1] for c in sources) + timedelta(microseconds=1)
        spans = []
        for period in period_labels(self.partition, start, end):
            if period not in series.periods:
                continue
            key = object_key(self.path, period)
            file = read_parquet(self.store, key)
            if (edited := edit(file)) is not None:
                file = edited
                self.store.put_bytes(
                    key,
                    _merge_period(None, file),
                    content_type="application/vnd.apache.parquet",
                )
            spans.append(
                file.filter(pl.col("coin").is_in(sources))
                .group_by("coin")
                .agg(lo=pl.col("datetime").min(), hi=pl.col("datetime").max())
            )
        found = (
            pl.concat(spans)
            .group_by("coin")
            .agg(pl.col("lo").min(), pl.col("hi").max())
        )

        def _fold(series: Series) -> Series:
            kept = {c: span for c, span in series.coins.items() if c not in sources}
            return replace(series, coins=_widen(kept, found))

        self._update_index(_fold)

    def set_listing(self, leverage: Mapping[str, int], delisted: Iterable[str]) -> None:
        """用交易所当前的挂牌状态覆盖 index 里的 ``leverage`` 与 ``delisted``；没变就不写。

        Args:
            leverage: coin → 开仓用的杠杆。
            delisted: 交易所标记已退市的 coin。
        """
        listing = {"leverage": dict(leverage), "delisted": frozenset(delisted)}
        self._update_index(lambda series: replace(series, **listing))

    def mark_synced(self, until: datetime) -> None:
        """记下这一轮采全了：``until``（naive UTC）及之前该有的行都已写入。"""
        self._update_index(lambda series: replace(series, synced_until=until))

    def _update_index(self, change: Callable[[Series], Series]) -> None:
        """本 series 在 index 里的记录（没有就从空记录起）换成 ``change`` 的结果。"""

        def edit(series: dict[str, Series], tables: dict[str, Table]) -> None:
            series[self.path] = change(self.current(series))

        _edit_index(self.store, edit)


def _widen(
    coins: Mapping[str, tuple[datetime, datetime]], spans: pl.DataFrame
) -> dict[str, tuple[datetime, datetime]]:
    """``coins`` 的区间并上 ``spans``（``coin``、``lo``、``hi``）的：index 里的区间只扩大。"""
    coins = dict(coins)
    for coin, lo, hi in spans.iter_rows():
        old_lo, old_hi = coins.get(coin, (lo, hi))
        coins[coin] = (min(old_lo, lo), max(old_hi, hi))
    return coins


def available_from(now: datetime) -> datetime:
    """``now``（naive UTC）开始写的扩展因子表行从什么时候起可用：留出写入的时间之后的下一个
    整点。决策都在 UTC 整点（最细的 bar 是 1 小时，各市场的日线也在整点收盘），整点之间的时刻
    没有区别；到点还没写完的话，回测在那个整点读得到、实盘读不到。"""
    ready = now + _WRITE_MARGIN
    return ready + (datetime.min - ready) % timedelta(hours=1)


def write_factor_table(
    store: Store, path: str, market: MarketSpec | None, rows: pl.DataFrame
) -> None:
    """整份覆盖写入一张扩展因子表，记下采到今天零点。

    Args:
        store: 写端存储。
        path: ``{name}/1d/{venue}``。
        market: coin → 标的 id 的合同；``global`` 的表没有。
        rows: 重算出的全部行：``datetime`` + ``coin`` + 值列。

    Raises:
        ValueError: ``rows`` 为空。全部历史不会是空的，只可能是数据源坏了：不写、
            不记采到哪，断更探活才报得出来。
    """
    if rows.is_empty():
        raise ValueError(f"{path} 重算结果为空")
    writer = SeriesWriter(
        store,
        path,
        market=market,
        interval=Interval.DAILY,
        partition="year",
        track_coins=False,
    )
    writer.upsert(rows, overwrite=True)
    writer.mark_synced(
        datetime.now(UTC).replace(
            tzinfo=None, hour=0, minute=0, second=0, microsecond=0
        )
    )


def register_table(
    store: Store, path: str, columns: Iterable[str], periods: Iterable[str] = ()
) -> None:
    """写完一张参考表后登记进 index：列换成这次写的，年份并进已有的，更新时刻记为现在。

    Args:
        store: 写端存储。
        path: ``{name}/{venue}``。
        columns: 这次写的列。
        periods: 按年分文件的表这次写了哪些年份。
    """
    # 传进来的可能是只能读一遍的迭代器，``edit`` 会重跑
    columns, periods = tuple(columns), set(periods)

    def edit(series: dict[str, Series], tables: dict[str, Table]) -> None:
        old = tables.get(path)
        tables[path] = Table(
            path,
            columns,
            tuple(sorted(periods.union(old.periods if old else ()))),
            datetime.now(UTC).replace(tzinfo=None, microsecond=0),
        )

    _edit_index(store, edit)


def _edit_index(
    store: Store, edit: Callable[[dict[str, Series], dict[str, Table]], None]
) -> None:
    """读 index，``edit`` 就地改，变了才写回。本进程的线程靠锁排队，别的进程同时在改时 ``edit``
    会在新的 index 上重跑。"""

    def change(data: bytes | None) -> bytes | None:
        series, tables = _parse_index(data) if data else ({}, {})
        before = (dict(series), dict(tables))
        edit(series, tables)
        if (series, tables) == before:
            return None
        index = {
            "series": {path: _dump_series(s) for path, s in series.items()},
            "tables": {
                path: {
                    "columns": list(t.columns),
                    "periods": list(t.periods),
                    "updated": t.updated.isoformat(),
                }
                for path, t in tables.items()
            },
        }
        return json.dumps(index, sort_keys=True, separators=(",", ":")).encode()

    with _INDEX_LOCK:
        store.update_bytes(INDEX_KEY, change, content_type="application/json")
