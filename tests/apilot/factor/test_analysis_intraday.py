"""用手算组合收益验证检验入口，覆盖分位折算、Rank IC、bar 位移与多空组合的成本。"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from apilot.constant import FRICTION_RATE, Interval
from apilot.datafeed.bars import FLOW_COLUMNS, Panel, funding_flows
from apilot.datafeed.bars import FUNDING_COLUMNS as FUNDING
from apilot.factor.analysis import (
    QUANTILE_SIGNIFICANT_DIGITS,
    RETURN_DECIMALS,
    FactorTestResult,
    evaluate_factors,
)


def test_equal_weight_returns_keep_their_horizons():
    # 50 个标的分 5 层，每层 10 个
    rates = np.linspace(-0.02, 0.03, 50)
    values = 100 * (1 + rates) ** np.arange(40)[:, None]
    dates = [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(40)]
    bars = pl.DataFrame(
        {
            "datetime": [date for date in dates for _ in rates],
            "instrument_id": [f"A{i:02d}" for i in range(50)] * 40,
            "open": (values / (1 + rates)).reshape(-1),
            "close": values.reshape(-1),
            "volume": np.tile(rates, 40),
            "funding_rate": np.zeros(40 * len(rates)),
            "binance_funding_rate": np.zeros(40 * len(rates)),
            "cash_dividend": np.zeros(40 * len(rates)),
        }
    )
    (result,) = evaluate_factors(
        bars,
        {"rank": "volume"},
        start=dates[0],
        end=dates[-6],
        interval=Interval.HOUR,
        periods=[2, 5],
    )
    assert isinstance(result, FactorTestResult)
    for hold in (2, 5):
        label = f"{hold}h"
        pool = ((1 + rates) ** hold).mean() ** (1 / hold)
        baskets = [
            ((1 + rates[q * 10 : (q + 1) * 10]) ** hold).mean() for q in range(5)
        ]
        # 结果留 QUANTILE_SIGNIFICANT_DIGITS 位有效数字
        assert result.quantile_returns[label] == pytest.approx(
            [basket ** (1 / hold) - pool for basket in baskets],
            rel=0.5 * 10 ** (1 - QUANTILE_SIGNIFICANT_DIGITS),
        )
        # 非线性的未来收益与因子排序完全一致，Pearson 无法给出这里的 1。
        assert result.rank_ic[label]["mean"] == pytest.approx(1)


DAYS = 31
#: 结果留 RETURN_DECIMALS 位小数，手算值在半个末位以内就是同一个数
ROUNDING = 0.5 * 10**-RETURN_DECIMALS


def _daily(
    rank: np.ndarray,
    funding: np.ndarray,
    close: np.ndarray | float = 100.0,
    *,
    column: str = "funding_rate",
    dividend: np.ndarray | float = 0.0,
    overnight: np.ndarray | float = 0.0,
) -> list[FactorTestResult]:
    """日线检验；价格默认不动，多空毛收益为零，净值里只剩手续费与资金费。

    Args:
        rank: 天 × 标的的因子值。
        funding: 每个标的的小时资金费率。
        close: 天 × 标的的收盘价，或所有格子共用的一个价。
        column: 费率放在哪一列，另一列为空。
        dividend: 天 × 标的的每股分红，或所有格子共用的一个数。
        overnight: 天 × 标的，开盘价比上一根收盘价高多少，或所有格子共用的一个数。
    """
    dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(DAYS)]
    n = rank.shape[1]
    close = np.broadcast_to(close, (DAYS, n))
    opens = np.vstack([close[:1], close[:-1]]) + overnight
    bars = pl.DataFrame(
        {
            "datetime": [date for date in dates for _ in range(n)],
            "instrument_id": [f"A{i}" for i in range(n)] * DAYS,
            "open": opens.reshape(-1),
            "close": close.reshape(-1),
            "volume": rank.reshape(-1),
            **{c: pl.Series([None] * (n * DAYS), dtype=pl.Float64) for c in FUNDING},
            column: np.tile(funding, DAYS),
            "cash_dividend": np.broadcast_to(dividend, (DAYS, n)).reshape(-1),
        }
    )
    return evaluate_factors(
        bars,
        {"rank": "volume"},
        start=dates[0],
        end=dates[-2],
        interval=Interval.DAILY,
        periods=[1, 2],
    )


def test_long_short_fees_follow_turnover_between_rebalances():
    """排名每天整体对调：天天调仓时两条腿全换（换手 2），隔天调仓时持仓不变，
    只在两份资金建仓时各换一次。换手按同一份资金自己的上一版算，不是按上一根 bar。"""
    order = np.arange(10.0)
    rank = np.array([order if day % 2 else order[::-1] for day in range(DAYS)])

    (result,) = _daily(rank, np.zeros(10))

    assert isinstance(result, FactorTestResult)
    # 两个周期共用有效样本：最后一个信号次日开盘买、再过 2 天开盘卖
    entries = days = DAYS - 3
    daily = result.long_short["1d"]
    assert daily["fees"] == pytest.approx(
        -(1 + 2 * (entries - 1)) / days * FRICTION_RATE * 365, abs=ROUNDING
    )
    nav = (1 - FRICTION_RATE) * (1 - 2 * FRICTION_RATE) ** (entries - 1)
    assert daily["annual_return"] == pytest.approx(
        nav ** (365 / days) - 1, abs=ROUNDING
    )
    # 隔天调仓的最后一版晚一天平仓，净值多画一天
    assert result.long_short["2d"]["fees"] == pytest.approx(
        -1 / (days + 1) * FRICTION_RATE * 365, abs=ROUNDING
    )


@pytest.mark.parametrize("column", FUNDING)
def test_long_short_long_leg_pays_funding(column):
    """多空同步涨 10%，价差收益为零，资金费按结算时的名义额付。"""
    rate = 1e-4
    funding = np.zeros(10)
    funding[-2:] = rate * 24 if column in FLOW_COLUMNS else rate

    close = 100 * 1.1 ** np.arange(DAYS)[:, None]
    (result,) = _daily(
        np.tile(np.arange(10.0), (DAYS, 1)), funding, close, column=column
    )

    assert isinstance(result, FactorTestResult)
    # 排名 1..10 去均值后 ±0.5..±4.5，绝对值和 25；最高两只权重 (4.5 + 3.5) / 25
    daily = 8 / 25 * rate * 24
    assert result.long_short["1d"]["funding"] == pytest.approx(
        -daily * 1.1 * 365, abs=ROUNDING
    )
    assert result.long_short["2d"]["funding"] == pytest.approx(
        -daily * (1.1 + 1.1**2) * (DAYS - 3) / 2 / (DAYS - 2) * 365, abs=ROUNDING
    )
    assert result.long_short_nav["1d"]["series"]["net"][1] == pytest.approx(
        1 - FRICTION_RATE - daily * 1.1, abs=ROUNDING
    )


def test_long_short_turnover_includes_price_drift_between_rebalances():
    """排名天天不变，但排名最高的标的每天涨 10%：调仓要把漂移后的权重拉回目标，换手不为 0。"""
    close = np.full((DAYS, 10), 100.0)
    close[:, -1] = 100.0 * 1.1 ** np.arange(DAYS)

    (result,) = _daily(np.tile(np.arange(10.0), (DAYS, 1)), np.zeros(10), close)

    assert isinstance(result, FactorTestResult)
    weight = (np.arange(1, 11) - 5.5) / 25
    gain = np.zeros(10)
    gain[-1] = 0.1
    drift = np.abs(weight * (1 + gain) / (1 + weight @ gain) - weight).sum()
    entries = days = DAYS - 3
    assert result.long_short["1d"]["fees"] == pytest.approx(
        -(1 + drift * (entries - 1)) / days * FRICTION_RATE * 365, abs=ROUNDING
    )


def test_long_short_charges_closing_on_a_dropped_cross_section():
    """某天截面整个被清洗掉：上一版在那天平仓、次日重新建仓，两边手续费都要算。"""
    rank = np.tile(np.arange(10.0), (DAYS, 1))
    rank[10] = np.nan

    (result,) = _daily(rank, np.zeros(10))

    assert isinstance(result, FactorTestResult)
    # 建仓、第 10 天平仓、第 11 天重建，各换两条腿（换手 1）
    assert result.long_short["1d"]["fees"] == pytest.approx(
        -3 / (DAYS - 3) * FRICTION_RATE * 365, abs=ROUNDING
    )


def test_long_short_books_moves_on_the_day_they_happen():
    """排名不变，排名最高的标的一天涨 3%、一天跌 2% 交替：隔天调仓的组合每天照样跟着涨跌。

    整笔记在平仓那天的话，两天一版的收益几乎不变，日波动被抹平，夏普虚高。
    """
    close = np.full((DAYS, 10), 100.0)
    close[:, -1] = 100.0 * np.cumprod(np.where(np.arange(DAYS) % 2, 1.03, 0.98))

    (result,) = _daily(np.tile(np.arange(10.0), (DAYS, 1)), np.zeros(10), close)

    assert isinstance(result, FactorTestResult)
    # 第 1 天：第一份持有排名最高的标的 4.5 / 25 = 18%，跟着涨 3%，扣掉建仓的手续费；
    # 第二份刚建仓
    assert result.long_short_nav["2d"]["series"]["net"][1] == pytest.approx(
        1 + (0.18 * 0.03 - FRICTION_RATE) / 2, abs=1e-4
    )
    assert result.long_short["2d"]["sharpe"] == pytest.approx(
        result.long_short["1d"]["sharpe"], rel=0.1
    )


def test_long_short_short_leg_pays_dividends():
    """做空的两只每天除息 1、价格不动：空头要把分红付给出借人，不能白赚除息的跌幅。"""
    dividend = np.zeros((DAYS, 10))
    dividend[:, :2] = 1.0

    (result,) = _daily(
        np.tile(np.arange(10.0), (DAYS, 1)), np.zeros(10), dividend=dividend
    )

    assert isinstance(result, FactorTestResult)
    # 排名最低两只的权重 -(4.5 + 3.5) / 25，价格 100
    daily = 8 / 25 / 100
    assert result.long_short["1d"]["funding"] == pytest.approx(
        -daily * 365, abs=ROUNDING
    )
    assert result.long_short_nav["1d"]["series"]["net"][1] == pytest.approx(
        1 - FRICTION_RATE - daily, abs=ROUNDING
    )


def test_long_short_trades_at_the_open_after_the_signal():
    """信号出来的那晚，做多最多的标的跳空涨 10%、次日开盘又除息：次日开盘才买，两样都没赚到。"""
    close = np.full((DAYS, 10), 100.0)
    close[1:, -1] = 110.0
    overnight, dividend = np.zeros((DAYS, 10)), np.zeros((DAYS, 10))
    overnight[1, -1] = dividend[1, -1] = 10.0

    (result,) = _daily(
        np.tile(np.arange(10.0), (DAYS, 1)),
        np.zeros(10),
        close,
        dividend=dividend,
        overnight=overnight,
    )

    assert isinstance(result, FactorTestResult)
    assert result.long_short["1d"]["funding"] == 0
    assert result.long_short_nav["1d"]["series"]["net"][-1] == pytest.approx(
        1 - FRICTION_RATE, abs=1e-5
    )


def test_funding_settles_every_hour_without_a_bar():
    """缺 bar 的小时：别的标的有 bar 时小时费率沿用上一根（与回测网格一致）；所有标的
    都没有 bar 时并进上一根按实际时长结算。Binance 的结算合计记 0，沿用的话同一笔结算
    会重复扣。真实 bar 缺费率不结算。"""
    hours = [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(7)]
    present = [hours[i] for i in (0, 1, 3, 4, 6)]
    rates = pl.DataFrame(
        {
            # B 撑起 02:00；05:00 谁都没有 bar
            "datetime": present + hours[:5] + present,
            "instrument_id": ["A"] * 5 + ["B"] * 5 + ["C-USD-PERP"] * 5,
            "funding_rate": [1e-4, 2e-4, None, 4e-4, 5e-4] + [0.0] * 5 + [None] * 5,
            "binance_funding_rate": [None] * 10 + [0.0, 8e-4, 0.0, 0.0, 0.0],
            "cash_dividend": pl.Series([None] * 15, dtype=pl.Float64),
        }
    )

    flows = funding_flows(
        Panel.of(rates, ["A", "B", "C-USD-PERP"]),
        rates,
        np.ones((6, 3)),
        Interval.HOUR.step,
    )
    paid = -flows.cumsum(axis=0)

    # 02:00 沿用 01:00 的 2e-4；03:00 的 bar 没有费率，记 0；04:00 连 05:00 结算两小时
    assert paid[:, 0] == pytest.approx([1e-4, 3e-4, 5e-4, 5e-4, 13e-4, 18e-4])
    # 01:00 那笔结算只扣一次
    assert paid[:, 2] == pytest.approx([0, 8e-4, 8e-4, 8e-4, 8e-4, 8e-4])


def test_long_short_inside_one_day_does_not_fail_the_group():
    """小时级检验的起止落在同一自然日：不满一天没有年化收益，不能整组因子失败。"""
    rates = np.linspace(-0.02, 0.03, 12)
    dates = [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(20)]
    bars = pl.DataFrame(
        {
            "datetime": [date for date in dates for _ in rates],
            "instrument_id": [f"A{i}" for i in range(12)] * 20,
            "open": (100 * (1 + rates) ** np.arange(-1, 19)[:, None]).reshape(-1),
            "close": (100 * (1 + rates) ** np.arange(20)[:, None]).reshape(-1),
            "volume": np.tile(rates, 20),
            "funding_rate": np.zeros(240),
            "binance_funding_rate": np.zeros(240),
            "cash_dividend": np.zeros(240),
        }
    )

    (result,) = evaluate_factors(
        bars,
        {"rank": "volume"},
        start=dates[0],
        end=dates[-3],
        interval=Interval.HOUR,
        periods=[1],
    )

    assert isinstance(result, FactorTestResult)
    assert result.long_short["1h"]["annual_return"] is None


def test_wiped_out_long_short_stays_at_zero():
    """做空的标的每天涨到 4 倍，多空一天亏 150%：权益归零后停在 0，再亏 150% 不能把净值乘回正数。"""
    close = np.full((DAYS, 2), 100.0)
    close[:, 0] = 100.0 * 4.0 ** np.arange(DAYS)

    (result,) = _daily(np.tile(np.arange(2.0), (DAYS, 1)), np.zeros(2), close)

    assert isinstance(result, FactorTestResult)
    assert result.long_short_nav["1d"]["series"]["net"][:3] == [1.0, 0.0, 0.0]
    # 隔天调仓：第 1 天第一份还没平仓就亏光，第二份刚建仓；第 2 天两份都归零
    assert result.long_short_nav["2d"]["series"]["net"][:3] == [1.0, 0.5, 0.0]
