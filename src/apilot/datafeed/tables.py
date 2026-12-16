"""股票的整表数据：标的资料、报表、指标、预期、财报与分红事件等。

参考表（``store.Table``，登记在 index 的 ``tables`` 里）：采集器写到 ``{表}/{市场}.parquet``，
三张财报按财年、内部人交易按披露年份、报表底层表按受理（A 股：公告）年份分文件
（``{表}/{市场}/{年}.parquet``）。列名照数据源 FMP 的原样；美股的分红表来自 Alpaca，报表底层表
（``financials``）、内部人交易（``insider``）来自 SEC，A 股的报表底层表来自巨潮的定期报告原文，
列是采集器定的（``collector.stock``）。

美股的报表底层表、内部人交易按公司编号（``cik``）存，代码会改名、会给别家，读的时候按代码
对应表（``ciks``）换成代码；内部人交易表里自带的 ``symbol`` 是申报里写的，读出来换成对应表的。
A 股的报表底层表按代码存。
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import polars as pl

from apilot.datafeed import store

#: 按年分文件的参考表
YEARLY = ("income", "balance", "cashflow", "insider", "financials")
#: 按公司编号存的表：(市场, 表)
BY_CIK = (("us", "financials"), ("us", "insider"))
#: 年度文件从这一年起：SEC 的 XBRL 财务数据从 2009 年起
FIRST_YEAR = 2009


def load_table(
    market: str,
    table: str,
    *,
    symbols: Iterable[str] | None = None,
    years: Iterable[int] | None = None,
) -> pl.DataFrame:
    """读一个市场的一张表。

    Args:
        market: ``us``、``hk`` 或 ``cn``。
        table: 表名，如 ``profile``、``income``、``metrics_ttm``。
        symbols: 只要这些代码的行；默认全部。按公司编号存的表（``BY_CIK``）给了代码时，
            结果的 ``symbol`` 是给的代码（同一家公司的几个代码各一份）；没给时是这家公司最近
            一段用的代码。
        years: 财报按财年、内部人交易按披露年份、报表底层表按受理（A 股：公告）年份筛选。默认从
            ``FIRST_YEAR`` 到明年，跳过还没有文件的年份。

    Raises:
        FileNotFoundError: 这个市场没有这张表，或要的年份都没有文件。
        ValueError: 给不按年分的表传了 ``years``。
    """
    reader = store.R2Store()
    keep = pl.lit(True) if symbols is None else pl.col("symbol").is_in(list(symbols))
    names = None
    if (market, table) in BY_CIK:
        names = store.read_parquet(reader, f"ciks/{market}.parquet").filter(keep)
        if symbols is None:
            names = names.sort("to").unique("cik", keep="last")
        keep = pl.col("cik").is_in(names["cik"].implode())

    def read(key: str) -> pl.DataFrame:
        return store.read_parquet(reader, key).filter(keep)

    if table not in YEARLY:
        if years is not None:
            raise ValueError(f"{table} is not split by year; drop years")
        return read(f"{table}/{market}.parquet")

    def read_year(year: int) -> pl.DataFrame | None:
        try:
            return read(f"{table}/{market}/{year}.parquet")
        except FileNotFoundError:
            return None

    wanted = list(years or range(FIRST_YEAR, datetime.now(UTC).year + 2))
    with ThreadPoolExecutor(4) as pool:
        frames = [frame for frame in pool.map(read_year, wanted) if frame is not None]
    if not frames:
        raise FileNotFoundError(f"no {table} files for {market} in {wanted}")
    rows = pl.concat(frames, how="diagonal_relaxed")
    if names is None:
        return rows
    labels = names.select("symbol", "cik").unique()
    return labels.join(rows.drop("symbol", strict=False), on="cik")
