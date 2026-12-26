"""前向收益、交易日与分层边界：更换数据框架不能改变持有期或样本。"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from apilot.datafeed.bars import Panel
from apilot.factor.preparation import prepare_factor_data, quantize_factor


def _prices(dates, values):
    assets = [chr(65 + i) for i in range(len(values[0]))]
    return pl.DataFrame(
        {
            "datetime": [d for d in dates for _ in assets],
            "instrument_id": assets * len(dates),
            "open": np.asarray(values, dtype=float).reshape(-1),
            "cash_dividend": 0.0,
        }
    )


def _forward(prices: pl.DataFrame, hold: int) -> np.ndarray:
    """每行持有 hold 根的前向收益，与行同序。"""
    panel = Panel.of(prices, prices["instrument_id"].unique().sort().to_list())
    return panel.forward_return(prices, hold)


@pytest.mark.parametrize("leading", [0, 3])
def test_forward_returns_run_from_the_next_open(leading):
    """信号那根自己的开盘价（9）收盘后已经买不到，不进收益。"""
    dates = [
        datetime(2025, 1, 1) + timedelta(days=i - leading) for i in range(leading + 4)
    ]
    prices = _prices(
        dates, [[np.nan, np.nan]] * leading + [[9, 9], [1, 1], [1, 2], [2, 1]]
    )
    np.testing.assert_allclose(
        _forward(prices, 1)[2 * leading :],
        [0, 1, 1, -0.5] + [np.nan] * 4,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        _forward(prices, 2)[2 * leading :],
        [1, 0] + [np.nan] * 6,
        equal_nan=True,
    )


def test_missing_asset_bar_does_not_shift_forward_horizon():
    """B 缺第三根：那一根卖不掉、也买不进，都不算样本；跨过它的持有期不受影响。"""
    dates = [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(4)]
    prices = _prices(dates, [[9, 9], [1, 1], [2, 2], [4, 4]]).filter(
        ~((pl.col("datetime") == dates[2]) & (pl.col("instrument_id") == "B"))
    )
    np.testing.assert_allclose(_forward(prices, 1)[:4], [1.0, np.nan] * 2)
    np.testing.assert_allclose(_forward(prices, 2)[:2], [3.0, 3.0])


def test_forward_return_adds_dividends_that_go_ex_after_entry():
    """除息让价格跌掉分红那么多，持有的人没亏：持有期跨过除息日的收益要加回来，当天才按
    除息后的开盘价买的不加。"""
    dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(5)]
    prices = _prices(dates, [[9], [100], [95], [95], [94]]).with_columns(
        cash_dividend=pl.Series([0.0, 0.0, 5.0, 0.0, 1.0])
    )
    np.testing.assert_allclose(_forward(prices, 1), [0, 0, 0, np.nan, np.nan])
    np.testing.assert_allclose(_forward(prices, 3), [0] + [np.nan] * 4)


def test_panel_rejects_duplicate_bars():
    """同一标的同一时刻两行：索引只能指向其中一行，另一行静默丢掉。"""
    dates = [datetime(2025, 1, 1) + timedelta(hours=i) for i in (0, 1, 1)]
    prices = pl.DataFrame(
        {"datetime": dates, "instrument_id": ["A"] * len(dates), "open": 1.0}
    )
    with pytest.raises(ValueError, match="one row per"):
        Panel.of(prices, ["A"])


@pytest.mark.parametrize(
    ("quantiles", "expected"),
    [
        (4, [1, 2, 3, 4, 4, 3, 2, 1]),
        (2, [1, 1, 2, 2, 2, 2, 1, 1]),
    ],
)
def test_quantile_labels_keep_direction(quantiles, expected):
    data = _prices(
        [datetime(2025, 1, 1), datetime(2025, 1, 2)], [[1, 2, 3, 4], [4, 3, 2, 1]]
    ).rename({"open": "factor"})
    assert quantize_factor(data, quantiles)["factor_quantile"].to_list() == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 1, 2, 3, 4], [1, 1, 1, 2, 2]),
        ([1, 1, 1, 1, 2], [None] * 5),
        ([1, 1, 1, 1, 1], [None] * 5),
    ],
)
def test_quantiles_preserve_ties_and_drop_duplicate_edges(values, expected):
    data = _prices([datetime(2025, 1, 1)], [values]).rename({"open": "factor"})
    assert quantize_factor(data, 2)["factor_quantile"].to_list() == expected


def test_forward_returns_step_across_market_closures():
    """休市不猜成自然日：两根小时 bar 可以跨周末，位移仍按全池共同 bar 轴。"""
    dates = [
        datetime(2025, 1, 3, 18),
        datetime(2025, 1, 3, 19),
        datetime(2025, 1, 3, 20),
        datetime(2025, 1, 6, 14),
        datetime(2025, 1, 6, 15),
    ]
    prices = _prices(dates, [[9, 9], [1, 1], [2, 3], [4, 9], [8, 27]])
    np.testing.assert_allclose(_forward(prices, 1)[:6], [1, 2] * 3)
    np.testing.assert_allclose(_forward(prices, 2)[:4], [3, 8] * 2)


def test_cleaning_drops_cross_sections_with_nothing_to_rank():
    """整个截面一个因子值，排不出名次：这一期不算有效样本；这样的期超过 35% 就报错。"""
    dates = [datetime(2025, 1, day) for day in (1, 2, 3)]
    data = (
        _prices(dates, [[1, 2, 3, 4], [5, 5, 5, 5], [4, 3, 2, 1]])
        .rename({"open": "factor"})
        .with_row_index("row")
    )
    forward = {"1D": np.full(len(data), 0.1)}

    result = prepare_factor_data(data, forward)

    assert result["datetime"].unique().sort().to_list() == [dates[0], dates[2]]
    with pytest.raises(ValueError, match="35%"):
        prepare_factor_data(data.filter(pl.col("datetime") > dates[0]), forward)


def test_cleaning_uses_common_valid_sample_across_horizons():
    data = (
        _prices([datetime(2025, 1, 1)], [[1, 2, 3, 4, 5, 6]])
        .rename({"open": "factor"})
        .with_row_index("row")
    )
    forward = {"1D": np.full(6, 0.1), "2D": np.array([np.nan] + [0.2] * 5)}
    result = prepare_factor_data(data, forward)
    assert result["instrument_id"].to_list() == ["B", "C", "D", "E", "F"]
    with pytest.raises(ValueError, match="35%"):
        prepare_factor_data(data, {"1D": np.array([0.1] * 3 + [np.nan] * 3)})
