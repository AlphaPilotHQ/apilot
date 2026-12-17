"""冻结因子训练（LightGBM / Ridge）；按列准备数据，只保留验证段的特征。"""

from __future__ import annotations

import gc
import json
from dataclasses import asdict
from datetime import datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import FUNDING_COLUMNS, Panel, load_bars_window
from apilot.factor.analysis import FactorTestFailure, evaluate_factors
from apilot.factor.dsl import DSLValidationError, calculate_expressions
from apilot.factor.expression import required_columns
from apilot.factor.model import Algorithm, ModelSnapshot, expand_features
from apilot.factor.prediction import (
    FEATURE_BATCH_SIZE,
    feature_rows,
    ridge_formulas,
    ridge_matrix,
    ridge_scores,
)
from apilot.factor.research import ResearchInputError

NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 100
#: Ridge 正则强度网格，乘以中心化 Gram 矩阵的平均特征值，与样本量和特征数无关
RIDGE_ALPHA_GRID = np.logspace(-3, 3, 13)
_KEYS = ["datetime", "instrument_id"]


def training_labels(
    bars: pl.DataFrame, horizon: int, membership: pl.Series | None
) -> pl.DataFrame:
    """按共同 bar 网格算标签及其兑现时间，返回与 bars 同序的窄表。

    Args:
        bars: 未裁掉非成分历史的行情。
        horizon: 前瞻 bar 数。
        membership: 与 bars 同序的当期成分掩码。

    Returns:
        datetime / instrument_id / target / label_end；标签不注入特征输入表。
    """
    panel = Panel.of(bars, bars["instrument_id"].unique().sort().to_list())
    close = bars["close"].to_numpy()
    # 缺未来价的记空：截面排名把 NaN 当最大值排进去，空值才不参与
    forward = pl.Series("forward", panel.forward_return(close, horizon)).fill_nan(None)
    labels = calculate_expressions(
        bars.select(_KEYS).with_columns(forward),
        {"target": "pct_cs(forward)"},
        membership=membership,
    )
    # 按真实 bar 网格 purge，而非减固定小时；全市场缺某根 bar 时也不能穿过验证边界。
    return labels.with_columns(
        panel.dts.shift(-horizon).gather(panel.slot).alias("label_end")
    )


def train_model(
    *,
    algorithm: Algorithm,
    groups: list[str],
    factors: dict[str, str],
    instruments: list[str],
    interval: str,
    start: str,
    end: str,
    horizon: int,
) -> dict:
    """在研究沙箱内训练一个模型，并复用数据生成验证段的普通因子报告。

    Args:
        algorithm: 模型种类，参数用默认值，不对外开放调参。
        groups: 显式选择的内置组。
        factors: 自定义表达式；与组展开后一起冻结。
        instruments: 同 ``load_bars``。
        interval: K 线周期。
        start: 请求区间起点，含，naive UTC。
        end: 请求区间终点，含，naive UTC。
        horizon: 标签与验证报告的前瞻根数。

    Returns:
        model 快照及验证报告；不在沙箱中访问业务 API 或 Mongo。

    Raises:
        ResearchInputError: 参数、特征或有效样本不能完成训练与检验。
        Exception: 数据传输和训练基础设施错误原样抛出。
    """
    bar_interval = Interval(interval)
    begin, finish = datetime.fromisoformat(start), datetime.fromisoformat(end)
    try:
        features = expand_features(groups, factors, bar_interval)
        loaded = load_bars_window(
            instruments,
            bar_interval,
            start=begin,
            end=finish,
            warmup_bars=DEFAULT_WARMUP_BARS,
            forward_bars=horizon,
            # 验证报告的多空组合结算资金费，特征没用到也要加载
            columns=[*required_columns(features), *FUNDING_COLUMNS],
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise ResearchInputError(f"{type(exc).__name__}: {exc}") from exc
    bars = loaded.frame
    membership = loaded.universe.mask(bars) if loaded.universe else None
    del loaded
    if bars["datetime"].max() < finish + horizon * bar_interval.step:
        raise ResearchInputError(
            "data must cover end plus the forward horizon; move end earlier"
        )
    labels = training_labels(bars, horizon, membership)
    in_period = bars["datetime"].is_between(begin, finish)
    labeled = labels["target"].is_finite().fill_null(False)
    eligible = in_period & labeled
    dates = bars["datetime"].filter(eligible).unique().sort()
    if len(dates) < 2:
        raise ResearchInputError(
            "not enough timestamps with finite forward-return labels"
        )
    split = dates[len(dates) * 4 // 5]
    train_mask = eligible & (labels["label_end"] < split)
    valid_mask = in_period & (bars["datetime"] >= split)
    if membership is not None:
        valid_mask &= membership
    # 两块都预测；提前分开保存只为避免之后复制整张宽验证表来过滤训练标签。
    valid_masks = (valid_mask & labeled, valid_mask & ~labeled)
    train_y = labels["target"].filter(train_mask).to_numpy()
    valid_y = labels["target"].filter(valid_masks[0]).to_numpy()
    if not len(train_y) or not len(valid_y):
        raise ResearchInputError(
            "no training/validation rows remain after purging label overlap"
        )
    prices = bars.select(*_KEYS, "close", *FUNDING_COLUMNS)
    validation_keys = [bars.select(_KEYS).filter(mask) for mask in valid_masks]
    # 全池缺 bar 或 end 不对齐时，实际标签兑现点可能晚于 end + horizon。
    usable_after = (
        max(
            finish + horizon * bar_interval.step,
            labels["label_end"].filter(eligible).max(),
        )
        + bar_interval.step
    )
    del labels, dates
    fit = _fit_ridge if algorithm == "ridge" else _fit_lightgbm
    try:
        model_text, importance, iterations, scores = fit(
            bars, features, membership, train_mask, valid_masks, train_y, valid_y
        )
    except DSLValidationError as exc:
        # 特征表达式到沙箱里才编译，写错了是 agent 改参数就能过的输入错误
        raise ResearchInputError(str(exc)) from exc
    del bars, train_mask, valid_mask, valid_masks
    gc.collect()
    predictions = pl.concat(
        keys.with_columns(pl.Series("prediction", values))
        for keys, values in zip(validation_keys, scores, strict=True)
    )
    # 不按未来标签是否可用筛选预测；覆盖损失交给与普通因子完全相同的检验器统计。
    scored = prices.join(
        predictions,
        on=_KEYS,
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    (report,) = evaluate_factors(
        scored,
        {"score": "prediction"},
        start=split,
        end=finish,
        interval=bar_interval,
        periods=[horizon],
        membership=membership,
    )
    if isinstance(report, FactorTestFailure):
        raise ResearchInputError(f"model validation factor test failed: {report.error}")
    snapshot = ModelSnapshot(
        algorithm=algorithm,
        groups=groups,
        features=features,
        instruments=instruments,
        interval=bar_interval,
        start=begin,
        end=finish,
        validation_start=split,
        usable_after=usable_after,
        horizon=horizon,
        model_text=model_text,
        importance=importance,
        iterations=iterations,
        train_rows=len(train_y),
        validation_rows=len(valid_y),
    )
    return {"model": snapshot.model_dump(mode="json"), "result": asdict(report)}


def _fit_lightgbm(
    bars: pl.DataFrame,
    features: dict[str, str],
    membership: pl.Series | None,
    train_mask: pl.Series,
    valid_masks: tuple[pl.Series, pl.Series],
    train_y: np.ndarray,
    valid_y: np.ndarray,
) -> tuple[str, dict[str, float], int | None, tuple[np.ndarray, np.ndarray]]:
    """LightGBM 早停训练；分批构造分箱数据集，不同时持有整张宽训练表。

    Args:
        bars: 未裁掉预热与非成分历史的行情。
        features: 冻结的特征表达式，列序即模型特征顺序。
        membership: 与 bars 同序的当期成分掩码。
        train_mask: 与 bars 同序，已 purge 的训练行。
        valid_masks: 与 bars 同序的验证段有标签行、缺标签行。
        train_y: 训练行的标签。
        valid_y: 验证段有标签行的标签。

    Returns:
        模型文本、特征重要性、迭代数，以及验证段两块各自的评分。
    """
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 10,
        "seed": 42,
        "num_threads": pl.thread_pool_size(),
        "verbosity": -1,
    }
    names = list(features)
    train_set = None
    validation_features = [[], []]
    for offset in range(0, len(names), FEATURE_BATCH_SIZE):
        columns = names[offset : offset + FEATURE_BATCH_SIZE]
        batch = calculate_expressions(
            bars, {name: features[name] for name in columns}, membership=membership
        ).select(columns)
        train = batch.filter(train_mask)
        for blocks, mask in zip(validation_features, valid_masks, strict=True):
            blocks.append(batch.filter(mask))
        del batch
        train_block = lgb.Dataset(
            train.to_arrow(),
            label=train_y,
            feature_name=columns,
            params=params,
        ).construct()
        del train
        if train_set is None:
            train_set = train_block
        else:
            train_set.add_features_from(train_block)
        del train_block
        gc.collect()
    valid, unlabeled = (
        pl.concat(blocks, how="horizontal") for blocks in validation_features
    )
    del validation_features, blocks
    # 只以最终训练集的分箱布局构造验证集；分别追加两者会破坏 bin mapper 对齐。
    valid_set = lgb.Dataset(
        valid.to_arrow(),
        label=valid_y,
        reference=train_set,
        feature_name=names,
        params=params,
    ).construct()
    model = lgb.train(
        params,
        train_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[valid_set],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    model_text = model.model_to_string()
    del train_set, valid_set
    gc.collect()
    importance = dict(
        zip(
            names,
            model.feature_importance(importance_type="gain").tolist(),
            strict=True,
        )
    )
    # 两块都预测；LightGBM 不接受空表，验证段没有缺标签行时直接给空评分。
    scores = tuple(
        model.predict(block.to_arrow()) if block.height else np.empty(0)
        for block in (valid, unlabeled)
    )
    return model_text, importance, model.best_iteration, scores


def _fit_ridge(
    bars: pl.DataFrame,
    features: dict[str, str],
    membership: pl.Series | None,
    train_mask: pl.Series,
    valid_masks: tuple[pl.Series, pl.Series],
    train_y: np.ndarray,
    valid_y: np.ndarray,
) -> tuple[str, dict[str, float], int | None, tuple[np.ndarray, np.ndarray]]:
    """截面百分位特征上的 Ridge；正则强度按验证段 MSE 选，与 LightGBM 早停读同一段。

    训练行只累加 Gram 矩阵，不保留宽训练表。参数与返回值同 ``_fit_lightgbm``，迭代数为 None。
    """
    names = list(features)
    gram = np.zeros((len(names), len(names)))
    cross = np.zeros(len(names))
    total = np.zeros(len(names))
    # 按行数预分配验证段两块，逐批写入：先存分块再拼接会同时持有两份宽表。
    validation = [np.empty((int(mask.sum()), len(names))) for mask in valid_masks]
    filled = [0, 0]
    offset = taken = 0
    for values in feature_rows(bars, ridge_formulas(features), membership):
        end = offset + values.num_rows
        matrix = ridge_matrix(values)
        train = matrix[train_mask[offset:end].to_numpy()]
        gram += train.T @ train
        cross += train.T @ train_y[taken : taken + len(train)]
        total += train.sum(axis=0)
        for i, mask in enumerate(valid_masks):
            chunk = matrix[mask[offset:end].to_numpy()]
            validation[i][filled[i] : filled[i] + len(chunk)] = chunk
            filled[i] += len(chunk)
        offset, taken = end, taken + len(train)
    rows = len(train_y)
    mean_x, mean_y = total / rows, train_y.mean()
    eigenvalues, vectors = np.linalg.eigh(gram - rows * np.outer(mean_x, mean_x))
    alphas = eigenvalues.mean() * RIDGE_ALPHA_GRID
    projected = vectors.T @ (cross - rows * mean_x * mean_y)
    coefs = vectors @ (projected[:, None] / (eigenvalues[:, None] + alphas))
    intercepts = mean_y - mean_x @ coefs
    valid, unlabeled = validation
    errors = ((valid @ coefs + intercepts - valid_y[:, None]) ** 2).mean(axis=0)
    best = int(errors.argmin())
    coef, intercept = coefs[:, best], float(intercepts[best])
    model_text = json.dumps(
        {
            "alpha": float(alphas[best]),
            "intercept": intercept,
            "coef": dict(zip(names, coef.tolist(), strict=True)),
        }
    )
    # 输入同为百分位量纲，系数绝对值可直接比较
    importance = dict(zip(names, np.abs(coef).tolist(), strict=True))
    scores = tuple(ridge_scores(block, coef, intercept) for block in (valid, unlabeled))
    return model_text, importance, None, scores
