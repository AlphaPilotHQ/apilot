"""业绩统计：回测、因子检验与实盘按同一份口径从净值曲线算收益与风险。"""

from datetime import timedelta
from math import sqrt

import numpy as np
import polars as pl

from apilot.models import TradeData

#: 一年的自然日
ANNUAL_DAYS = 365
#: 比率保留到 0.01%：页面最细显示到这一位，再多的位数只会占模型的上下文
_DECIMALS = 4
_SHARPE_DECIMALS = 2


def nav_statistics(times: pl.Series, nav: pl.Series) -> dict[str, float | None]:
    """净值曲线的收益与风险。

    起点净值为 1、时点是 ``times`` 的首个：它是回撤的第一个高点，也是首日收益的基准。
    回撤看每个点；夏普用每个自然日最后一点的日收益，净值非正之后的日子没有收益率、不计。
    年化收益按首末时点实际经过的时间折年。

    Args:
        times: 按时间升序的非空时点，不带时区的 UTC。
        nav: 各时点的净值，与 ``times`` 等长。

    Returns:
        total_return、annual_return、max_drawdown、sharpe_ratio，比率 4 位小数、夏普
        2 位。算不出的为 None：年化见 :func:`_annual_return`，日收益没有波动（比如
        从未开仓、只有一天）时没有夏普。
    """
    final = float(nav[-1])
    days = (times[-1] - times[0]) / timedelta(days=1)
    equity = np.r_[1.0, nav.to_numpy()]
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    day = times.dt.date()
    closes_at = day.is_last_distinct()
    closes = np.r_[1.0, nav.filter(closes_at).to_numpy()]
    alive = closes[:-1] > 0
    returns = closes[1:][alive] / closes[:-1][alive] - 1
    volatility = returns.std()
    return {
        "total_return": round(final - 1, _DECIMALS),
        "annual_return": _annual_return(final, days),
        "max_drawdown": round(float(drawdown.max()), _DECIMALS),
        "sharpe_ratio": round(
            float(
                returns.mean()
                / volatility
                * sqrt(_annual_periods(day.filter(closes_at)))
            ),
            _SHARPE_DECIMALS,
        )
        if volatility
        else None,
    }


def calculate_statistics(
    df: pl.DataFrame, *, capital: float, trades: list[TradeData]
) -> dict[str, float | int | None]:
    """回测统计：净值曲线的收益与风险（见 :func:`nav_statistics`），加上基准、成本、
    敞口与月度收益，比率一律 4 位小数，0.087 即 8.7%。

    Args:
        df: 按时间升序的非空逐 bar 表，包含 datetime、balance、long 与 short（多头、
            空头敞口，空头为负，权益 ≤ 0 时为空）、fees、funding 与 dividends（手续费、
            资金费与分红对权益的累计贡献，付出为负）、benchmark（等权持有池子的净值，
            起点 1）。
        capital: 正的初始权益。
        trades: 回测成交。

    Returns:
        可直接 JSON 序列化的统计结果。
    """
    stats = {
        "initial_capital": capital,
        **nav_statistics(df["datetime"], df["balance"] / capital),
        "benchmark_return": df["benchmark"][-1] - 1,
        "fee_return": df["fees"][-1] / capital,
        "funding_return": df["funding"][-1] / capital,
        "dividend_return": df["dividends"][-1] / capital,
        "avg_long_exposure": df["long"].mean(),
        "avg_short_exposure": df["short"].mean(),
        "monthly_returns": _monthly_returns(df, capital),
        "trade_count": len(trades),
    }
    return {
        key: round(value, _DECIMALS) if isinstance(value, float) else value
        for key, value in stats.items()
    }


def _annual_return(final: float, days: float) -> float | None:
    """期末净值按经过的天数复利折年。

    Args:
        final: 期末净值，起点为 1。
        days: 经过的天数。

    Returns:
        4 位小数的年化收益。不满一天、期末净值为负（分数次幂是复数）、刚跑几天涨了
        几倍以致折年超出浮点范围时为 None。
    """
    if final < 0 or days < 1:
        return None
    with np.errstate(over="ignore"):
        growth = np.float64(final) ** (ANNUAL_DAYS / days)
    return round(float(growth) - 1, _DECIMALS) if np.isfinite(growth) else None


def _annual_periods(dates: pl.Series) -> float:
    """日表每年的行数：行数按首末日期的自然日跨度折年。

    加密 7×24 每天一行，恰为 365；美股只有交易日有行，约 252。

    Args:
        dates: 按日期升序的非空日期列。

    Returns:
        每年的行数。
    """
    return len(dates) * ANNUAL_DAYS / ((dates[-1] - dates[0]).days + 1)


def _monthly_returns(
    df: pl.DataFrame, capital: float
) -> list[list[int | float | None]]:
    """按月压缩的权益曲线：月末权益对上月末的涨跌，首月对初始权益。

    Args:
        df: 按 datetime 升序的逐 bar 表。
        capital: 初始权益，首月的比较基准。

    Returns:
        ``[[年, 月, 收益率], …]`` 按时间升序；上月末权益非正时该月记 None。
    """
    month_end = (
        df.group_by(
            pl.col("datetime").dt.year().alias("year"),
            pl.col("datetime").dt.month().alias("month"),
        )
        .agg(pl.col("balance").last())
        .sort("year", "month")
    )
    rows: list[list[int | float | None]] = []
    previous = capital
    for year, month, balance in month_end.iter_rows():
        rows.append(
            [
                year,
                month,
                round(balance / previous - 1, _DECIMALS) if previous > 0 else None,
            ]
        )
        previous = balance
    return rows
