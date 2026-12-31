"""内置因子组：跨币可比，且实盘窗口内算出的值与回测一致。"""

from datetime import datetime

import numpy as np
import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import COLUMNS
from apilot.factor.dsl import calculate_expressions, referenced_names
from apilot.factor.groups import GROUPS, LOG_PRICE
from apilot.factor.model import expand_features

START = datetime(2025, 1, 1)
LIVE_ROWS = DEFAULT_WARMUP_BARS + 1  # 决策 bar 与它之前的预热窗口
PRICES = ("open", "high", "low", "close", "vwap")
COIN_AMOUNTS = ("volume", "open_interest")


def _bars(interval: Interval, rows: int = 600) -> pl.DataFrame:
    """每个登记列都是一条随机游走，vwap 也有值，引用它的因子同样受检。

    各标的单价从 1e-6 到 1e6（HL 的永续跨约 8 个数量级），以币计的量反过来；隔几根夹
    一根零成交量、一根一字线（high == low），固定的防零小量、除以零在这里会露馅。
    """
    rng = np.random.default_rng(0)
    frames = []
    for k in range(5):
        unit = 1000.0 ** (k - 2)
        walks = {c: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, rows))) for c in COLUMNS}
        frame = pl.DataFrame(
            {
                "datetime": [START + i * interval.step for i in range(rows)],
                "instrument_id": f"I{k}",
                **walks,
            }
        )
        frames.append(
            frame.with_columns(
                *(pl.col(c) * unit for c in PRICES),
                *(pl.col(c) / unit for c in COIN_AMOUNTS),
            )
        )
    row = pl.int_range(pl.len())
    return pl.concat(frames).with_columns(
        volume=pl.when(row % 37 == 0).then(0.0).otherwise("volume"),
        high=pl.when(row % 41 == 0).then("low").otherwise("high"),
    )


def _last_bar(bars: pl.DataFrame, factors: dict[str, str]) -> pl.DataFrame:
    last = bars["datetime"].max()
    return (
        calculate_expressions(bars, factors)
        .filter(pl.col("datetime") == last)
        .sort("instrument_id")
    )


@pytest.mark.parametrize("group", GROUPS)
def test_group_values_do_not_depend_on_coin_units(group: str) -> None:
    """同一个币换计价单位（HL 的 kPEPE 一份是 1000 枚：价格 ×1000、以币计的量 ÷1000），
    所有标的的因子值都不能变；变了说明跨币比较的其实是单价或发行量。有意带单价的
    ``LOG_PRICE`` 除外。

    倍数取 2 的幂：浮点乘 2 的幂是精确的，换单位前后的中间结果逐位成比例，比较大小、
    并列这类离散运算不会因舍入翻转，查出来的差异只能来自单位。
    """
    factors = GROUPS[group](Interval.DAILY)
    bars = _bars(Interval.DAILY)
    scales = {**dict.fromkeys(PRICES, 1024), **dict.fromkeys(COIN_AMOUNTS, 1 / 1024)}
    rebased = bars.with_columns(
        pl.when(pl.col("instrument_id") == "I0")
        .then(pl.col(c) * scale)
        .otherwise(pl.col(c))
        for c, scale in scales.items()
    )
    expected = calculate_expressions(bars, factors)
    actual = calculate_expressions(rebased, factors)

    for name in factors.keys() - LOG_PRICE.keys():
        np.testing.assert_allclose(
            actual[name],
            expected[name],
            rtol=1e-6,
            atol=1e-8,
            equal_nan=True,
            err_msg=name,
        )


@pytest.mark.parametrize("group", GROUPS)
def test_factors_stay_missing_without_their_data(group: str) -> None:
    """vwap 还没有来源、整列为空：引用它的因子也必须整列为空，不能退化成常数或只剩
    半个公式，否则数据接上后同名因子的含义会突然改变。四种缺失值各放在一个标的上。"""
    factors = {
        name: expression
        for name, expression in GROUPS[group](Interval.DAILY).items()
        if "vwap" in referenced_names(expression)
    }
    missing = {"I0": None, "I1": np.nan, "I2": np.inf, "I3": -np.inf, "I4": None}
    bars = _bars(Interval.DAILY).with_columns(
        vwap=pl.col("instrument_id").replace_strict(missing, return_dtype=pl.Float64)
    )
    values = calculate_expressions(bars, factors)

    assert [name for name in factors if values[name].is_not_null().any()] == []


@pytest.mark.parametrize("group", GROUPS)
def test_group_values_fit_in_the_live_window(group: str) -> None:
    """只测 1h：Bali、Namtso 的公式不随周期变，Nara 在 1h 上窗口最长。"""
    factors = GROUPS[group](Interval.HOUR)
    bars = _bars(Interval.HOUR)
    full = _last_bar(bars, factors)
    live = _last_bar(bars.group_by("instrument_id").tail(LIVE_ROWS), factors)

    for name in factors:
        np.testing.assert_allclose(
            live[name], full[name], rtol=1e-6, equal_nan=True, err_msg=name
        )


@pytest.mark.parametrize("interval", [Interval.HOUR, Interval.DAILY])
def test_all_groups_can_train_one_model(interval: Interval) -> None:
    """几个组的同名特征必须写法一样：Nara 写 ``open / close``、Namtso 写
    ``delay(open, 0) / close`` 时，两组一起选会报 ``conflicting feature``。"""
    features = expand_features(list(GROUPS), {}, interval)

    assert features.keys() == set().union(*(GROUPS[g](interval) for g in GROUPS))
