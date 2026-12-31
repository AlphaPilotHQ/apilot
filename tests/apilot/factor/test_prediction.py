"""分批预测不改变特征值、列序、行序或缺失值；实盘窗口与整段历史逐值一致。"""

import json
from datetime import datetime
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import Bars
from apilot.factor import prediction
from apilot.factor.dsl import DSLValidationError, calculate_expressions, lookback
from apilot.factor.expression import required_columns
from apilot.factor.model import ModelSnapshot, check_usable, expand_features
from apilot.strategies.engine import MarketGrid

from .test_groups import _bars


@pytest.fixture(scope="module")
def example():
    bars = _bars(Interval.HOUR, rows=800).with_row_index("index")
    bars = (
        bars.filter(~((pl.col("instrument_id") == "I0") & (pl.col("index") % 13 == 0)))
        .with_columns(
            pl.lit(None, pl.Float64).alias("vwap"),
            pl.when(pl.col("index") % 23 == 0)
            .then(float("nan"))
            .otherwise("funding_rate")
            .alias("funding_rate"),
        )
        .sample(fraction=1, shuffle=True, seed=7)
    )
    membership = (bars["instrument_id"] != "I1") | (bars["datetime"].dt.day() % 2 == 0)
    features = {
        "unavailable": "vwap",
        **expand_features(["Nara26.10", "Bali26.10"], {}, Interval.HOUR),
    }
    values = (
        calculate_expressions(bars, features, membership=membership)
        .select(list(features))
        .to_arrow()
    )
    model = lgb.train(
        {
            "objective": "regression",
            "verbosity": -1,
            "num_threads": 2,
            "min_data_in_leaf": 10,
            "seed": 42,
        },
        lgb.Dataset(values, label=np.random.default_rng(0).normal(size=bars.height)),
        num_boost_round=10,
    )
    snapshot = ModelSnapshot(
        algorithm="lightgbm",
        groups=["Nara26.10", "Bali26.10"],
        features=features,
        instruments=[f"I{i}" for i in range(5)],
        interval=Interval.HOUR,
        start=datetime(2024, 1, 1),
        end=datetime(2024, 2, 1),
        validation_start=datetime(2024, 1, 25),
        usable_after=datetime(2024, 2, 2, 1),
        horizon=24,
        model_text=model.model_to_string(),
        importance=dict(
            zip(
                features,
                model.feature_importance(importance_type="gain").tolist(),
                strict=True,
            )
        ),
        iterations=10,
        train_rows=bars.height,
        validation_rows=1,
    )
    return bars, membership, values, model, snapshot


def test_streamed_prediction_matches_full_matrix(example, monkeypatch, tmp_path):
    """特征和行都分多批，末批都不满。"""
    row_batch = 509
    bars, membership, values, model, snapshot = example
    assert len(snapshot.features) % prediction.FEATURE_BATCH_SIZE
    assert bars.height % row_batch
    expected = model.predict(values, num_threads=2)
    original = lgb.Booster.predict
    seen = 0

    def check_batch(self, data, **kwargs):
        nonlocal seen
        assert data.num_rows <= row_batch
        assert data.equals(values.slice(seen, data.num_rows))
        seen += data.num_rows
        return original(self, data, **kwargs)

    monkeypatch.setattr(lgb.Booster, "predict", check_batch)
    monkeypatch.setattr(prediction, "ROW_BATCH_SIZE", row_batch)
    monkeypatch.setattr(
        prediction,
        "TemporaryDirectory",
        lambda **kw: TemporaryDirectory(dir=tmp_path, **kw),
    )
    actual = prediction.predict_model(bars, snapshot, membership=membership)
    np.testing.assert_array_equal(actual.to_numpy(), expected)
    assert seen == bars.height
    assert actual.dtype == pl.Float64
    assert list(tmp_path.iterdir()) == []


def ridge(snapshot: ModelSnapshot) -> ModelSnapshot:
    coef = np.random.default_rng(1).normal(size=len(snapshot.features))
    text = {
        "alpha": 1.0,
        "intercept": 0.5,
        "coef": dict(zip(snapshot.features, coef.tolist(), strict=True)),
    }
    return snapshot.model_copy(
        update={
            "algorithm": "ridge",
            "model_text": json.dumps(text),
            "iterations": None,
        }
    )


@pytest.mark.parametrize("algorithm", ["lightgbm", "ridge"])
def test_live_warmup_matches_full_history_with_gaps_and_membership(example, algorithm):
    bars, membership, values, model, snapshot = example
    if algorithm == "ridge":
        snapshot = ridge(snapshot)
        full = prediction.predict_model(bars, snapshot, membership=membership)
    else:
        full = pl.Series(model.predict(values, num_threads=2))
    dates = bars["datetime"].unique().sort()
    for date in (dates[600], dates[-1]):  # I1 一天在池、一天不在
        window = bars["datetime"].is_between(date - 366 * snapshot.interval.step, date)
        live = bars.filter(window)
        actual = prediction.predict_model(
            live, snapshot, membership=membership.filter(window)
        ).filter(live["datetime"] == date)
        expected = full.filter(bars["datetime"] == date)
        np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("algorithm", ["lightgbm", "ridge"])
def test_rejects_drift_between_snapshot_order_and_model_text(example, algorithm):
    bars, membership, _, _, snapshot = example
    if algorithm == "ridge":
        snapshot = ridge(snapshot)
    names = list(reversed(snapshot.features))
    changed = snapshot.model_copy(
        update={"features": {name: snapshot.features[name] for name in names}}
    )
    with pytest.raises(ValueError, match="frozen feature order"):
        prediction.predict_model(bars, changed, membership=membership)


MODEL_ID = "m_0123456789abcdef01234567"


@pytest.fixture
def small(example) -> ModelSnapshot:
    """两个特征的模型：只测 MarketGrid 的接线，不必每次重算全部特征。"""
    features = {
        "trend": "close / delay(close, 60) - 1",
        "ma": "mean(close, 20) / close",
    }
    return ridge(example[-1].model_copy(update={"features": features}))


def test_strategy_factor_reads_the_same_scores_as_direct_prediction(example, small):
    """回测与实盘都经 MarketGrid 算因子：predict() 必须拿到同一份评分，且能参与运算。"""
    bars = example[0]
    factors = {
        "score": f"predict('{MODEL_ID}')",
        "rank": f"pct_cs(predict('{MODEL_ID}'))",
    }
    grid = MarketGrid(
        Bars(bars.drop("index"), {}),
        sorted(bars["instrument_id"].unique()),
        Interval.HOUR,
        factors,
        {MODEL_ID: small},
    )
    expected = prediction.predict_model(bars.drop("index"), small)
    np.testing.assert_array_equal(grid.frame["score"].to_numpy(), expected.to_numpy())
    assert grid.frame["rank"].drop_nulls().is_between(0, 1).all()


def test_smoothed_score_counts_the_model_features_lookback(example, small):
    """评分本身要特征那么多根历史，再套时序窗口两段相加：装不下实盘窗口要报错，否则
    平滑后的评分在实盘窗口不全，与回测算出不同的数。"""
    bars = example[0]
    features = max(map(lookback, small.features.values()))
    window = DEFAULT_WARMUP_BARS - features + 2  # 合计回看 DEFAULT_WARMUP_BARS + 1
    with pytest.raises(ValueError, match="'smooth' looks back"):
        MarketGrid(
            Bars(bars.drop("index"), {}),
            sorted(bars["instrument_id"].unique()),
            Interval.HOUR,
            {"smooth": f"mean(predict('{MODEL_ID}'), {window})"},
            {MODEL_ID: small},
        )


def test_unloaded_model_is_a_formula_error(example):
    bars, _, _, _, _ = example
    with pytest.raises(DSLValidationError, match="not loaded"):
        calculate_expressions(bars, {"score": f"predict('{MODEL_ID}')"})
    with pytest.raises(DSLValidationError, match="one model id"):
        calculate_expressions(bars, {"score": "predict(close)"})


def test_model_feature_columns_are_loaded(example):
    """实盘按 required_columns 只加载用到的列：漏了模型特征的列，回测能过、实盘才报错。"""
    *_, snapshot = example
    factors = {"score": f"predict('{MODEL_ID}')"}
    assert required_columns(factors) == []
    assert set(required_columns(factors, {MODEL_ID: snapshot})) >= {"close", "vwap"}


@pytest.mark.parametrize(
    ("interval", "start", "message"),
    [
        (Interval.HOUR4, datetime(2024, 3, 1), "trained on 1h"),
        (Interval.HOUR, datetime(2024, 2, 2), "has seen data"),
    ],
)
def test_models_only_score_unseen_bars_on_their_interval(
    example, interval, start, message
):
    *_, snapshot = example
    with pytest.raises(ValueError, match=message):
        check_usable({MODEL_ID: snapshot}, interval, start)
    check_usable({MODEL_ID: snapshot}, Interval.HOUR, snapshot.usable_after)
