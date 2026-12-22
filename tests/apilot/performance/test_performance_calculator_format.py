from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from apilot.performance import calculate_statistics, nav_statistics

HOUR, DAY = timedelta(hours=1), timedelta(days=1)


def _stats(points: list[tuple[timedelta, float]]) -> dict:
    start = datetime(2024, 1, 1)
    return nav_statistics(
        pl.Series([start + offset for offset, _ in points]),
        pl.Series([nav for _, nav in points]),
    )


def _monthly(days: list[datetime], balances: list[float]) -> list:
    df = pl.DataFrame({"datetime": days, "balance": balances}).with_columns(
        long=0.0, short=0.0, fees=0.0, funding=0.0, dividends=0.0, benchmark=1.0
    )
    return calculate_statistics(df, capital=100.0, trades=[])["monthly_returns"]


def test_start_counts_as_a_drawdown_peak() -> None:
    """首日已亏损，之后的局部反弹不能把真实高点从起点改为较低净值。"""
    stats = _stats([(0 * DAY, 0.9), (DAY, 0.95), (2 * DAY, 0.8)])
    assert stats["max_drawdown"] == pytest.approx(0.2)


def test_sharpe_uses_daily_closes_and_drawdown_every_point() -> None:
    """日内从 1.2 跌到 0.9 的回撤要算上；夏普只看每天最后一点，首日对起点 1：
    日收益 +10%、+10%、−10%。"""
    stats = _stats(
        [
            (HOUR, 1.2),
            (2 * HOUR, 0.9),
            (23 * HOUR, 1.1),
            (DAY + HOUR, 1.21),
            (2 * DAY, 1.089),
        ]
    )
    assert stats["max_drawdown"] == pytest.approx(0.25)
    assert stats["sharpe_ratio"] == round((0.1 / 3) / (0.2 / 3 * 2**0.5) * 365**0.5, 2)


def test_a_wiped_out_curve_stops_its_returns_at_zero() -> None:
    """净值归零后还有跨日的点：归零那天是 −100%，之后没有日收益，不能除以 0。"""
    stats = _stats([(HOUR, 1.0), (DAY + HOUR, 0.0), (2 * DAY + HOUR, 0.0)])
    assert stats["max_drawdown"] == 1
    # 日收益只有 0、−100% 两天
    assert stats["sharpe_ratio"] == round(-(365**0.5), 2)
    assert stats["annual_return"] == -1


def test_annual_return_is_none_when_it_cannot_be_computed() -> None:
    """算不出年化的给 None，不能抛错让整个策略列表接口失败：不满一天、负净值的
    分数次幂是复数、跑满一天就涨 7 倍时 7 的 365 次方超出浮点范围。"""
    assert _stats([(0 * DAY, 1.0), (HOUR, 1.5)])["annual_return"] is None
    assert _stats([(0 * DAY, 1.0), (DAY, -0.5)])["annual_return"] is None
    assert _stats([(0 * DAY, 1.0), (DAY, 7.0)])["annual_return"] is None


def test_a_curve_that_never_moves_has_no_sharpe() -> None:
    """从未开仓，日收益全是 0：夏普算不出就是没有，不是 0。"""
    assert _stats([(0 * DAY, 1.0), (DAY, 1.0), (2 * DAY, 1.0)])["sharpe_ratio"] is None


def test_trading_day_table_annualizes_by_calendar_span() -> None:
    """美股只有交易日有行：按行数×365 折年会把 Sharpe 放大。"""
    # 周五、下周一两行，跨 4 个自然日：每年 182.5 行；年化收益按经过的 3 天
    stats = _stats([(4 * DAY, 1.1), (7 * DAY, 1.1)])
    assert stats["annual_return"] == pytest.approx(1.1 ** (365 / 3) - 1, rel=1e-6)
    assert stats["sharpe_ratio"] == pytest.approx(182.5**0.5, abs=5e-3)


def test_monthly_returns_compare_month_end_to_previous_month_end() -> None:
    """月收益是月末对上月末，不是月末对月初：跨月那一夜的涨跌不能丢；首月对初始权益。"""
    monthly = _monthly(
        [
            datetime(2024, 1, 30),
            datetime(2024, 1, 31),
            datetime(2024, 2, 1),
            datetime(2024, 2, 29),
            datetime(2024, 3, 1),
        ],
        [105.0, 110.0, 120.0, 132.0, 99.0],
    )
    assert monthly == [
        [2024, 1, pytest.approx(0.1)],
        [2024, 2, pytest.approx(0.2)],
        [2024, 3, pytest.approx(-0.25)],
    ]


def test_monthly_returns_after_wipeout_are_none_not_inf() -> None:
    """权益归零后再算比率是 inf，json 会写成 Infinity，前端解析直接失败。"""
    monthly = _monthly(
        [datetime(2024, 1, 31), datetime(2024, 2, 29), datetime(2024, 3, 31)],
        [50.0, 0.0, 0.0],
    )
    assert monthly == [
        [2024, 1, pytest.approx(-0.5)],
        [2024, 2, pytest.approx(-1.0)],
        [2024, 3, None],
    ]
