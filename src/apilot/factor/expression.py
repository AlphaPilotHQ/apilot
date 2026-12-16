"""因子表达式：DSL 命名表达式算成 bar 列，回测、实盘与因子检验走同一条计算路径。

策略在类上声明 ``factors = {名: 表达式}``；引擎在喂策略之前把每个表达式对整段
历史算一遍，拼成 bar 表的列，策略再用 ``bar.get(name)`` /
``get_values(name, n, instrument_id)`` 读。表达式可引用 ``bars.COLUMNS`` 登记的列和
扩展因子表的 ``表名.列名``；
引擎按 ``required_columns`` 只加载表达式用到的列，回测与实盘按同一份声明加载，
两边拿到的列一定一致——没登记的列在回测期就报 unknown variable，登记了但来源没有的列
两边都为空。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from apilot.datafeed.bars import COLUMNS
from apilot.models import BAR_DATA_FIELD_NAMES

from .dsl import referenced_models, referenced_names

if TYPE_CHECKING:
    from .model import ModelSnapshot

_RESERVED_NAMES = BAR_DATA_FIELD_NAMES | frozenset(COLUMNS)


def required_columns(
    factors: Mapping[str, str], models: Mapping[str, ModelSnapshot] | None = None
) -> list[str]:
    """表达式引用到的登记列与 ``表名.列名``，交给加载函数按需读取。

    Args:
        factors: ``{因子名: DSL 表达式}``。
        models: ``predict()`` 引用的冻结模型；它们的特征用到的列也要加载。

    Returns:
        登记列按登记顺序在前，``表名.列名`` 按字母序在后。
    """
    expressions = list(factors.values())
    for model_id in referenced_models(" ".join(expressions)) & (models or {}).keys():
        expressions.extend(models[model_id].features.values())
    names = set().union(*(referenced_names(e) for e in expressions))
    return [c for c in COLUMNS if c in names] + sorted(n for n in names if "." in n)


def validate_factors(factors: dict[str, str]) -> dict[str, str]:
    """校验因子名：是标识符，且不与行情列冲突。

    Args:
        factors: ``{因子名: DSL 表达式}``。

    Returns:
        验证通过的原字典，可直接用作 ``Strategy.factors``。

    Raises:
        ValueError: 名字非法或与行情列冲突。
    """
    for name in factors:
        if not name.isidentifier():
            raise ValueError(f"factor name must be an identifier: {name!r}")
    if conflicts := _RESERVED_NAMES.intersection(factors):
        raise ValueError(
            f"rename these factor keys, which are bar columns: {', '.join(sorted(conflicts))}. "
            "Keep the expressions unchanged."
        )
    return factors
