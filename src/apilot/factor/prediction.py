"""冻结模型预测：全历史按列计算，临时列式存储，按行小批读取完整特征。"""

from __future__ import annotations

import gc
import json
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from apilot.factor.dsl import calculate_expressions, referenced_models

if TYPE_CHECKING:
    import pyarrow as pa

    from apilot.factor.model import ModelSnapshot

FEATURE_BATCH_SIZE = 16
ROW_BATCH_SIZE = 8192


def add_predictions(
    bars: pl.DataFrame,
    factors: Mapping[str, str],
    models: Mapping[str, ModelSnapshot],
    membership: pl.Series | None = None,
) -> pl.DataFrame:
    """把因子引用的模型评分拼成以模型 id 命名的列，DSL 的 ``predict()`` 读这一列。

    没加载的模型不拼列，由 DSL 报 ``model ... is not loaded``。

    Args:
        bars: 含模型特征所需行情列的完整长表。
        factors: ``{因子名: DSL 表达式}``。
        models: 已按权限取出的冻结模型，键为模型 id。
        membership: 与 bars 同序的截面成分掩码。

    Returns:
        bars 加上各模型评分列。
    """
    ids = sorted(referenced_models(" ".join(factors.values())) & models.keys())
    return bars.with_columns(
        predict_model(bars, models[model_id], membership=membership).alias(model_id)
        for model_id in ids
    )


def predict_model(
    bars: pl.DataFrame,
    snapshot: ModelSnapshot,
    *,
    membership: pl.Series | None = None,
) -> pl.Series:
    """计算与输入行序一致的模型评分，不同时持有整张宽特征表。

    调用方负责模型权限、周期及正式评估/决策时间校验；输入可以包含更早的预热历史。
    特征计算不按时间或标的截断，保留滚动窗口、截面以及缺数据的原始语义。

    Args:
        bars: 包含模型所需行情列的完整输入长表。
        snapshot: 冻结的特征表达式、列序和模型文本。
        membership: 与 bars 同序的截面成分掩码，不删时序历史。

    Returns:
        与 bars 同序的 Float64 评分列。

    Raises:
        ValueError: 模型文本和冻结列序不一致。
        Exception: 特征计算、磁盘或预测故障原样抛出，退出时清理临时文件。
    """
    names = list(snapshot.features)
    if snapshot.algorithm == "ridge":
        ridge = json.loads(snapshot.model_text)
        trained_names = list(ridge["coef"])
        formulas = ridge_formulas(snapshot.features)
        coef = np.array(list(ridge["coef"].values()))

        def score(values: pa.Table) -> np.ndarray:
            return ridge_scores(ridge_matrix(values), coef, ridge["intercept"])

    else:
        import lightgbm as lgb

        model = lgb.Booster(model_str=snapshot.model_text)
        trained_names = model.feature_name()
        formulas = snapshot.features

        def score(values: pa.Table) -> np.ndarray:
            return model.predict(values, num_threads=pl.thread_pool_size())

    if trained_names != names:
        raise ValueError("model feature names do not match the frozen feature order")
    scores = np.empty(bars.height, dtype=np.float64)
    offset = 0
    for values in feature_rows(bars, formulas, membership):
        end = offset + values.num_rows
        scores[offset:end] = score(values)
        offset = end
    return pl.Series("prediction", scores)


def feature_rows(
    bars: pl.DataFrame, formulas: Mapping[str, str], membership: pl.Series | None
) -> Iterator[pa.Table]:
    """按列分批计算特征并落临时列式文件，再按行小批读出完整宽表。

    Args:
        bars: 含特征所需行情列的完整长表。
        formulas: ``{特征名: DSL 表达式}``，列序即输出列序。
        membership: 与 bars 同序的截面成分掩码。

    Yields:
        与 bars 行序一致、不超过 ``ROW_BATCH_SIZE`` 行的宽表；结束或中断时清理临时文件。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = list(formulas)
    with (
        TemporaryDirectory(prefix="apilot-features-") as directory,
        ExitStack() as stack,
    ):
        paths = []
        for offset in range(0, len(names), FEATURE_BATCH_SIZE):
            columns = names[offset : offset + FEATURE_BATCH_SIZE]
            values = calculate_expressions(
                bars,
                {name: formulas[name] for name in columns},
                membership=membership,
            ).select(columns)
            path = Path(directory) / f"{offset}.parquet"
            values.write_parquet(path, row_group_size=ROW_BATCH_SIZE)
            paths.append(path)
            del values
            gc.collect()
        streams = [
            stack.enter_context(pq.ParquetFile(path)).iter_batches(
                batch_size=ROW_BATCH_SIZE, use_threads=False
            )
            for path in paths
        ]
        for blocks in zip(*streams, strict=True):
            yield pa.Table.from_arrays(
                [column for block in blocks for column in block.columns], names=names
            )


def ridge_formulas(features: Mapping[str, str]) -> dict[str, str]:
    """Ridge 的输入：各特征在截面内按百分位居中到 [-0.5, 0.5]，量纲一致、不受极值影响。"""
    return {name: f"pct_cs({formula}) - 0.5" for name, formula in features.items()}


def ridge_matrix(values: pa.Table) -> np.ndarray:
    """缺失记 0，即截面中位：缺一个特征不让整行失去评分。"""
    return np.nan_to_num(
        np.column_stack([column.to_numpy() for column in values.columns]), nan=0.0
    )


def ridge_scores(matrix: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    """逐行按固定顺序求和，评分与分批方式无关，训练、回测与实盘逐值一致。

    按 ``ROW_BATCH_SIZE`` 分块相乘：训练时传入整段验证矩阵，不再临时复制一份。
    """
    scores = np.empty(len(matrix))
    for start in range(0, len(matrix), ROW_BATCH_SIZE):
        rows = slice(start, start + ROW_BATCH_SIZE)
        scores[rows] = (matrix[rows] * coef).sum(axis=1)
    return scores + intercept
