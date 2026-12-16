"""策略因子合同：只看行情五列、组内按时间位移、名字不撞列、注入后策略可读。"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.factor.expression import required_columns, validate_factors
from apilot.strategies.engine import MarketGrid

START = datetime(2025, 1, 1)
SYM_A = "AAA-USDC-PERP"
SYM_B = "BBB-USDC-PERP"


def _rows(hours: int = 4) -> list[dict]:
    rows = []
    for i in range(hours):
        for sym, base in ((SYM_A, 100.0), (SYM_B, 10.0)):
            price = base * (1 + 0.01 * i)
            rows.append(
                {
                    "datetime": START + timedelta(hours=i),
                    "instrument_id": sym,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": 1000.0,
                }
            )
    return rows


def _grid(factors: dict[str, str]) -> MarketGrid:
    """_rows 铺成的网格，算好策略声明的 ``factors``。"""
    return MarketGrid(
        Bars(pl.DataFrame(_rows()), {}), [SYM_A, SYM_B], Interval.HOUR, factors
    )


def test_factors_only_see_the_loaded_columns() -> None:
    """没登记的列实盘 bar 里也没有：引用它必须在回测期就报错，而不是实盘才 unknown variable。"""
    with pytest.raises(ValueError, match=r"factor 'x'.*unknown variable"):
        _grid({"x": "amount / close"})


@pytest.mark.parametrize("name", ["close", "is_stale", "1bad"])
def test_factor_name_collision_rejected(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        validate_factors({name: "close"})


def test_factors_are_nan_where_history_is_short() -> None:
    """历史不足处是 NaN 而不是缺键或 None：策略用 ``score == score`` 判 NaN。"""
    grid = _grid({"ret1": "close / delay(close, 1) - 1"})

    for symbol in (SYM_A, SYM_B):
        ret1 = grid.get_values(2, "ret1", 3, symbol)
        assert math.isnan(ret1[0])
        assert ret1[1:] == pytest.approx([0.01, 0.01 / 1.01])


@pytest.mark.parametrize("model", ["m_" + "0" * 24, "m_k3x9m2q7tb"])
def test_table_columns_are_loaded_for_factors_and_models(model: str) -> None:
    """引擎只加载 ``required_columns`` 给的列：漏了 ``表名.列名``（含冻结模型特征里的），
    回测期就是 unknown variable；把表名当成列名去加载则会报没有这一列。

    模型 id 两种都要认：2026-12 之前是 24 位 hex，之后是 10 位短 id。"""
    snapshot = SimpleNamespace(features={"f": "rank_cs(estimates.eps)"})
    factors = {"a": f"close / metrics.pe + predict('{model}')", "b": "metrics.pe"}
    assert required_columns(factors, {model: snapshot}) == [
        "close",
        "estimates.eps",
        "metrics.pe",
    ]
