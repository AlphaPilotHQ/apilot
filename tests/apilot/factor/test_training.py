"""训练合同：时间泄漏、成分掩码、缺标签预测与分批训练等价性。"""

from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.datafeed.universe import Universe
from apilot.factor import training
from apilot.factor.dsl import calculate_expressions
from apilot.factor.model import ModelSnapshot, expand_features
from apilot.factor.prediction import predict_model
from apilot.factor.research import ResearchInputError
from apilot.factor.training import training_labels
from polars.testing import assert_frame_equal

START = datetime(2025, 1, 1)


def market() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    frames = []
    for coin in range(24):
        returns = np.zeros(720)
        noise = rng.normal(0, 0.01, 720)
        for i in range(1, 720):
            returns[i] = -0.8 * returns[i - 1] + noise[i]
        close = (100 + coin) * np.cumprod(1 + returns)
        frames.append(
            pl.DataFrame(
                {
                    "datetime": [START + timedelta(hours=i) for i in range(720)],
                    "instrument_id": f"I{coin}",
                    "open": np.r_[close[0], close[:-1]],
                    "close": close,
                    "vwap": [None] * 720,
                    "funding_rate": np.zeros(720),
                    "binance_funding_rate": np.zeros(720),
                    "cash_dividend": np.zeros(720),
                }
            ).with_columns(pl.col("vwap").cast(pl.Float64))
        )
    return pl.concat(frames)


@pytest.fixture
def training_request(monkeypatch):
    frame = market()
    monkeypatch.setattr(training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}))
    monkeypatch.setattr(training, "NUM_BOOST_ROUND", 40)
    monkeypatch.setattr(training, "EARLY_STOPPING_ROUNDS", 10)
    return {
        "algorithm": "lightgbm",
        "groups": [],
        "factors": {
            "unavailable": "vwap",
            "rev": "close / delay(close, 1) - 1",
            "level": "log(close)",
        },
        "instruments": [f"I{i}" for i in range(24)],
        "interval": "1h",
        "start": (START + timedelta(hours=200)).isoformat(),
        "end": (START + timedelta(hours=680)).isoformat(),
        "horizon": 1,
    }


def test_labels_align_missing_hours_membership_and_exit_grid():
    bars = pl.DataFrame(
        {
            "datetime": [START + timedelta(hours=i) for i in [0, 1, 3, 4, 5]] * 2,
            "instrument_id": ["A"] * 5 + ["B"] * 5,
            "open": [99.0, 10.0, 20.0, 30.0, 40.0] + [100.0] * 5,
            "cash_dividend": 0.0,
        }
    ).sample(fraction=1, shuffle=True, seed=7)
    membership = ~((bars["instrument_id"] == "A") & (bars["datetime"] == START))
    labels = training_labels(bars, 2, membership)
    assert_frame_equal(
        labels.select("datetime", "instrument_id"),
        bars.select("datetime", "instrument_id"),
    )
    first = labels.filter(pl.col("datetime") == START).sort("instrument_id")
    assert first["target"].to_list() == [None, 1.0]
    # t=1 开盘买、两根后卖，退出点是 t=4，不是墙上时钟 t=3；若验证从 t=4 开始，这些行都应 purge。
    assert first["label_end"].to_list() == [START + timedelta(hours=4)] * 2
    assert labels.filter(pl.col("datetime") == START + timedelta(hours=1)).sort(
        "instrument_id"
    )["target"].to_list() == [1.0, 0.5]


def test_batched_training_matches_full_features_and_round_trip(
    training_request, monkeypatch
):
    monkeypatch.setattr(training, "FEATURE_BATCH_SIZE", 64)
    full = training.train_model(**training_request)
    monkeypatch.setattr(training, "FEATURE_BATCH_SIZE", 1)
    batched = training.train_model(**training_request)
    snapshot = ModelSnapshot.model_validate(batched["model"])
    expected = lgb.Booster(model_str=full["model"]["model_text"])
    restored = lgb.Booster(model_str=snapshot.model_text)
    values = calculate_expressions(market(), snapshot.features).select(
        list(snapshot.features)
    )
    np.testing.assert_array_equal(
        expected.predict(values.to_arrow()), restored.predict(values.to_arrow())
    )
    assert expected.dump_model()["tree_info"] == restored.dump_model()["tree_info"]
    assert restored.feature_name() == ["unavailable", "rev", "level"]
    assert snapshot.importance["unavailable"] == 0
    assert snapshot.usable_after == datetime.fromisoformat(
        training_request["end"]
    ) + timedelta(hours=2)
    assert snapshot.start < snapshot.validation_start < snapshot.end
    assert batched["result"]["rank_ic"]["1h"]["mean"] > 0


@pytest.mark.parametrize("algorithm", ["lightgbm", "ridge"])
def test_validation_scores_match_frozen_model_prediction(
    training_request, monkeypatch, algorithm
):
    """验证报告的评分必须等于回测、实盘用冻结快照算出的评分，否则报告不代表上线的模型。"""
    seen = {}
    evaluate = training.evaluate_factors

    def capture(scored, *args, **kwargs):
        seen["scored"] = scored
        return evaluate(scored, *args, **kwargs)

    monkeypatch.setattr(training, "evaluate_factors", capture)
    training_request["algorithm"] = algorithm
    result = training.train_model(**training_request)
    snapshot = ModelSnapshot.model_validate(result["model"])
    frame = market()
    expected = frame.select("datetime", "instrument_id").with_columns(
        predict_model(frame, snapshot)
    )
    scored = seen["scored"].drop_nulls("prediction")
    assert scored.height == snapshot.validation_rows
    assert_frame_equal(
        scored.select("datetime", "instrument_id", "prediction"),
        expected.join(
            scored.select("datetime", "instrument_id"),
            on=["datetime", "instrument_id"],
            maintain_order="right",
        ),
    )
    assert result["result"]["rank_ic"]["1h"]["mean"] > 0


def test_unlabeled_validation_rows_are_scored_not_hidden(training_request, monkeypatch):
    frame = market().with_columns(
        pl.when(
            (pl.col("instrument_id") == "I0")
            & (pl.col("datetime") == START + timedelta(hours=682))
        )
        .then(None)
        .otherwise("open")
        .alias("open")
    )
    monkeypatch.setattr(training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}))
    result = training.train_model(**training_request)
    # 24 个标的 × 97 个截面里，没有标签的那一行不进检验样本
    assert result["result"]["coverage"]["rows"] == 24 * 97 - 1
    assert result["model"]["validation_rows"] % 24 == 23


@pytest.mark.parametrize("algorithm", ["lightgbm", "ridge"])
def test_labels_cannot_be_referenced_as_features(training_request, algorithm):
    training_request.update(algorithm=algorithm, factors={"leak": "target"})
    with pytest.raises(ResearchInputError, match="unknown variable"):
        training.train_model(**training_request)


@pytest.mark.parametrize(
    ("last", "missing"),
    [
        (681, None),
        # 后面按钟点够两小时，但全池缺了 681 那根：最后一个信号只等得到买入，等不到卖出
        (682, 681),
    ],
)
def test_missing_forward_buffer_is_not_a_silently_shortened_window(
    training_request, monkeypatch, last, missing
):
    hour = (pl.col("datetime") - START).dt.total_hours()
    frame = market().filter(hour <= last, hour.ne_missing(missing))
    monkeypatch.setattr(training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}))
    with pytest.raises(ResearchInputError, match="end plus"):
        training.train_model(**training_request)


def test_training_purges_by_label_exit_not_wall_clock(training_request, monkeypatch):
    frame = market().filter(
        ~pl.col("datetime").is_between(
            START + timedelta(hours=570), START + timedelta(hours=580)
        )
    )
    monkeypatch.setattr(training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}))
    training_request["horizon"] = 24

    class CheckedError(Exception):
        pass

    def check_datasets(_params, train_set, **kwargs):
        # 470 个有效时间点的后 20% 从 t=587 开始；全池缺了 11 根，t=551 的标签
        # 到 t=587 开盘才兑现，已在验证段，不能按 587-25 小时误把它留在训练集。
        assert train_set.num_data() == 351 * 24
        assert kwargs["valid_sets"][0].num_data() == 94 * 24
        raise CheckedError

    monkeypatch.setattr(training.lgb, "train", check_datasets)
    with pytest.raises(CheckedError):
        training.train_model(**training_request)


def test_cutoff_includes_actual_label_close_when_forward_grid_has_a_gap(
    training_request, monkeypatch
):
    finish = START + timedelta(hours=680, minutes=30)
    training_request["end"] = finish.isoformat()
    frame = market().filter(
        (pl.col("datetime") < finish + timedelta(hours=3))
        & (pl.col("datetime") != START + timedelta(hours=681))
    )
    monkeypatch.setattr(training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}))
    result = training.train_model(**training_request)
    # 最后决策在 t=680；下一根实际是 t=682，在那里买入，要等到 t=683 开盘才卖出。
    assert result["model"]["usable_after"] == (START + timedelta(hours=683)).isoformat()


def test_dynamic_pool_masks_labels_features_and_report(training_request, monkeypatch):
    frame = market()
    days = frame["datetime"].dt.date().unique().sort().to_list()
    universe = Universe(
        {
            day: frozenset(f"I{k}" for k in range(12 * (i % 2), 12 * (i % 2 + 1)))
            for i, day in enumerate(days)
        }
    )
    monkeypatch.setattr(
        training, "load_bars_window", lambda *_a, **_k: Bars(frame, {}, universe)
    )
    training_request["instruments"] = ["top20pct"]
    training_request["factors"]["rank_rev"] = "pct_cs(close / delay(close, 1) - 1)"
    expected_membership = universe.mask(frame)
    calculate = training.calculate_expressions

    def check_membership(bars, formulas, *, membership):
        assert membership.equals(expected_membership)
        return calculate(bars, formulas, membership=membership)

    monkeypatch.setattr(training, "calculate_expressions", check_membership)
    result = training.train_model(**training_request)
    assert result["model"]["train_rows"] == 382 * 12
    assert result["model"]["validation_rows"] == 97 * 12
    assert result["result"]["coverage"]["rows"] <= 97 * 12


def test_feature_groups_never_override_custom_features():
    with pytest.raises(ValueError, match="conflicting"):
        expand_features(["Nara26.10"], {"log_price": "close"}, Interval.HOUR)
    with pytest.raises(ValueError, match="at least one"):
        expand_features([], {}, Interval.HOUR)
