"""冻结模型的值合同；不在读取快照时重新展开因子组或加载训练依赖。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from apilot.constant import Interval
from apilot.factor.expression import validate_factors
from apilot.factor.groups import GROUPS

Algorithm = Literal["lightgbm", "ridge"]


class ModelSnapshot(BaseModel):
    """一次训练的计算快照；只有创建操作，重新训练生成新 id。

    ``model_text`` 是 LightGBM 模型文本（含参数与特征列序），或 Ridge 的 JSON
    （正则强度、截距和按特征列序的系数），不另存一份。
    """

    model_config = ConfigDict(extra="forbid")

    algorithm: Algorithm
    groups: list[str]
    #: 列序即模型特征顺序
    features: dict[str, str] = Field(min_length=1)
    instruments: list[str] = Field(min_length=1)
    interval: Interval
    start: datetime
    end: datetime
    validation_start: datetime
    #: 包含验证标签的前瞻价格；早停也读了验证集，不能把训练分割点当知识截止。
    usable_after: datetime
    horizon: int
    model_text: str
    importance: dict[str, float]
    #: LightGBM 早停后的树数；Ridge 没有迭代
    iterations: int | None
    train_rows: int
    validation_rows: int


def check_usable(
    models: Mapping[str, ModelSnapshot], interval: Interval, start: datetime
) -> None:
    """模型只能用在它的周期上，且只能评估它没见过的时段。

    Args:
        models: 本次计算引用的冻结模型。
        interval: 回测或检验的周期。
        start: 回测或检验的起点。

    Raises:
        ValueError: 周期不同，或起点早于 ``usable_after``。
    """
    for model_id, model in models.items():
        if model.interval != interval:
            raise ValueError(
                f"{model_id} was trained on {model.interval.value} bars; "
                f"use interval {model.interval.value}"
            )
        if start < model.usable_after:
            raise ValueError(
                f"{model_id} has seen data up to {model.usable_after.isoformat()}; "
                "start at or after it, or the result looks into the future"
            )


def expand_features(
    groups: list[str], factors: dict[str, str], interval: Interval
) -> dict[str, str]:
    """展开显式选择的组和自定义表达式；同名异义报错，不覆盖或删减特征。

    Args:
        groups: 已登记的组名，不设默认组。
        factors: 自定义表达式。
        interval: 训练周期。

    Returns:
        保留声明顺序、可直接冻结保存的特征映射。

    Raises:
        ValueError: 组不存在、特征冲突或没有选择任何特征。
    """
    unknown = set(groups) - GROUPS.keys()
    if unknown:
        raise ValueError(
            f"unknown groups {sorted(unknown)!r}; choose from {list(GROUPS)}"
        )
    features: dict[str, str] = {}
    for source in [*(GROUPS[group](interval) for group in groups), factors]:
        for name, expression in source.items():
            if name in features and features[name] != expression:
                raise ValueError(f"conflicting feature {name!r}")
            features[name] = expression
    if not features:
        raise ValueError("choose at least one group or custom factor")
    return validate_factors(features)
