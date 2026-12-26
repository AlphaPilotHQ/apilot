"""因子检验的数据准备：接上前向收益、清洗样本、给分位收益分层。"""

from collections.abc import Mapping
from itertools import pairwise

import numpy as np
import polars as pl

#: 有效样本、能分层的截面各自至少占这么多，低于它结果不可信
MIN_VALID_SHARE = 0.65


def prepare_factor_data(
    factor: pl.DataFrame, forward_returns: Mapping[str, np.ndarray]
) -> pl.DataFrame:
    """接上前向收益并清洗；所有周期共用有效样本。

    缺因子值或缺任一周期收益的样本不要；整个截面只有一个因子值的 bar 排不出名次，
    也不算有效样本。

    Args:
        factor: 非空的 datetime / instrument_id / row / factor 长表，row 是这一行在行情
            长表里的行号。
        forward_returns: 标签 → 行情长表每一行的前向收益（``Panel.forward_return`` 算出）。

    Returns:
        含因子值和各周期收益的有效样本。

    Raises:
        ValueError: 丢弃超过 35%。
    """
    rows = factor["row"].to_numpy()
    merged = (
        factor.with_columns(
            pl.Series(label, returns[rows])
            for label, returns in forward_returns.items()
        )
        .filter(
            pl.all_horizontal(
                pl.exclude("datetime", "instrument_id", "row").is_finite()
            )
        )
        .filter(pl.col("factor").n_unique().over("datetime") > 1)
        .sort(["datetime", "instrument_id"])
    )
    if len(merged) < len(factor) * MIN_VALID_SHARE:
        raise ValueError(
            "more than 35% of samples dropped: no factor value, no forward return, "
            "or every instrument has the same factor value on the bar"
        )
    return merged


def quantize_factor(data: pl.DataFrame, quantiles: int) -> pl.DataFrame:
    """按横截面的线性分位边界分层；边界重复时整期不可分层，保留空值。"""
    factor = pl.col("factor")
    edges = [
        factor.quantile(i / quantiles, interpolation="linear").over("datetime")
        for i in range(quantiles + 1)
    ]
    # 层号 = 1 + 超过了几条内部边界
    layer = 1 + pl.sum_horizontal(
        (factor > edge).cast(pl.Int32) for edge in edges[1:-1]
    )
    # 分位边界单调不减，各不相同就是严格递增
    distinct = pl.all_horizontal(low < high for low, high in pairwise(edges))
    return data.with_columns(pl.when(distinct).then(layer).alias("factor_quantile"))
