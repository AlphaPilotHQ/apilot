"""evaluate_factors 的结果合同：周期标签对齐、方向不算反、可 JSON 序列化、坏因子只坏自己。"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from apilot.constant import Interval
from apilot.factor import analysis
from apilot.factor.analysis import FactorTestFailure, FactorTestResult, evaluate_factors

START = datetime(2025, 1, 1)
BARS = 400
# 分位收益每层至少 10 个标的：50 个正好分 5 层
POOL = 50
REVERSAL = "close / delay(close, 1) - 1"
WINDOW = {
    "start": START + timedelta(hours=100),
    "end": START + timedelta(hours=340),
    "interval": Interval.HOUR,
}


def _reversal_bars(count: int = POOL) -> pl.DataFrame:
    """每个标的收益都是 AR(1) 负系数：这一根涨得多，下一根倾向跌。"""
    rng = np.random.default_rng(7)
    frames = []
    for offset in range(count):
        sym = f"C{offset:03d}-USDC-PERP"
        eps = rng.normal(0, 0.01, BARS)
        returns = np.zeros(BARS)
        for t in range(1, BARS):
            returns[t] = -0.5 * returns[t - 1] + eps[t]
        close = 100.0 * (1 + offset / 10) * np.cumprod(1 + returns)
        frames.append(
            pl.DataFrame(
                {
                    "datetime": [START + timedelta(hours=i) for i in range(BARS)],
                    "instrument_id": [sym] * BARS,
                    "open": np.r_[close[0], close[:-1]],
                    "high": close * 1.001,
                    "low": close * 0.999,
                    "close": close,
                    "volume": np.full(BARS, 1000.0),
                    "funding_rate": np.zeros(BARS),
                    "binance_funding_rate": np.zeros(BARS),
                    "cash_dividend": np.zeros(BARS),
                }
            )
        )
    return pl.concat(frames)


@pytest.fixture(scope="module")
def bars() -> pl.DataFrame:
    return _reversal_bars()


def test_periods_labels_align_with_bars_and_key_every_table(bars) -> None:
    """标签是折算后的持有时长，并为每张表使用同一个键。"""
    # 因子名取 row：检验内部也有一列 row（行号），不能撞名
    (result,) = evaluate_factors(bars, {"row": REVERSAL}, periods=[24, 1], **WINDOW)

    assert isinstance(result, FactorTestResult)
    assert result.periods == [
        {"bars": 1, "label": "1h"},
        {"bars": 24, "label": "24h"},
    ]
    for table in (
        result.rank_ic,
        result.pearson_ic,
        result.quantile_returns,
        result.long_short,
        result.long_short_nav,
    ):
        assert set(table) == {"1h", "24h"}
    assert set(result.ic_cum["series"]) == {"1h", "24h"}
    assert len(result.quantile_returns["1h"]) == 5
    assert result.coverage["instruments"] == POOL
    assert 0 <= result.coverage["dropped_ratio"] < 0.35


def test_constructed_reversal_factor_has_negative_rank_ic(bars) -> None:
    """因子值高（上一根涨得多）的下一根跌：IC 为负、多空亏钱、底分位收益高于顶分位。"""
    (result,) = evaluate_factors(bars, {"rev": REVERSAL}, periods=[1, 24], **WINDOW)

    assert isinstance(result, FactorTestResult)
    assert result.rank_ic["1h"]["mean"] < -0.2
    # 按幅度算的相关同样为负，但不是把 Rank IC 再算一遍
    assert result.pearson_ic["1h"]["mean"] < -0.2
    assert result.pearson_ic["1h"]["mean"] != result.rank_ic["1h"]["mean"]
    assert result.long_short_nav["1h"]["series"]["net"][-1] < 1
    bottom, *_, top = result.quantile_returns["1h"]
    assert bottom > 0 > top
    # 累计 IC 的终点就是全部截面之和：均值 × 截面数（序列只留 5 位有效数字）
    ic_cum = [v for v in result.ic_cum["series"]["1h"] if v is not None]
    assert ic_cum[-1] == pytest.approx(
        result.rank_ic["1h"]["mean"] * result.coverage["dates"], rel=1e-4
    )


def test_bad_expression_fails_only_itself(bars) -> None:
    """vwap 不在可用列里：坏因子记 error，好因子照常出数，顺序不变。"""
    bad, rev = evaluate_factors(
        bars, {"bad": "vwap / close", "rev": REVERSAL}, **WINDOW
    )

    assert isinstance(bad, FactorTestFailure)
    assert bad.name == "bad"
    assert "unknown variable" in bad.error
    assert isinstance(rev, FactorTestResult)


@pytest.mark.parametrize(
    ("count", "quantiles"), [(49, None), (50, 5), (79, 7), (120, 10)]
)
def test_quantile_count_follows_pool_size(count, quantiles) -> None:
    """每层至少 10 个标的、分 5 到 10 层：不到 50 个不出分位收益，100 个以上封顶 10 层。"""
    (result,) = evaluate_factors(
        _reversal_bars(count), {"rev": REVERSAL}, periods=[1], **WINDOW
    )

    assert isinstance(result, FactorTestResult)
    if quantiles is None:
        assert result.quantile_returns is None
    else:
        assert len(result.quantile_returns["1h"]) == quantiles
    # 分不分层不影响 IC
    assert result.rank_ic["1h"]["mean"] < -0.2


def test_empty_quantile_keeps_its_slot(bars) -> None:
    """排名第 10 到 20 的标的并成一个值：五层边界仍各不相同，但第 2 层每根 bar 都没有标的。
    分位数组照样按 Q1..Q5 占位、空层给 None，不能左移成四个数。"""
    rank = "rank_cs(close)"
    tied = f"({rank} <= 9) * {rank} + ({rank} > 9) * ({rank} <= 20) * 9.5 + ({rank} > 20) * {rank}"

    (result,) = evaluate_factors(bars, {"tied": tied}, periods=[1], **WINDOW)

    assert isinstance(result, FactorTestResult)
    table = result.quantile_returns["1h"]
    assert len(table) == 5
    assert table[1] is None
    assert all(value is not None for i, value in enumerate(table) if i != 1)


def test_tied_factor_values_still_rank_and_trade(bars) -> None:
    """0/1 信号分不出五档，IC 与多空照算；整个截面并列的 bar 排不出名次，不算有效样本。"""
    # 第 200 根全体翻倍：这一根所有标的都是 1，下一根都是 0
    spike = START + timedelta(hours=200)
    jumped = bars.with_columns(
        pl.when(pl.col("datetime") == spike)
        .then(pl.col("close") * 2)
        .otherwise(pl.col("close"))
        .alias("close")
    )

    (result,) = evaluate_factors(
        jumped, {"up": "close > delay(close, 1)"}, periods=[1], **WINDOW
    )

    assert isinstance(result, FactorTestResult)
    assert result.rank_ic["1h"]["mean"] < 0
    assert result.long_short["1h"]["fees"] < 0
    assert result.quantile_returns is None
    # 检验区间 241 根，去掉全体并列的两根
    assert result.coverage["dates"] == 239
    json.dumps(asdict(result), allow_nan=False)


def test_quantiles_need_most_bars_to_be_layerable(bars) -> None:
    """12 根里涨了几根只有十来种取值，五层边界在多数 bar 上有重复：能分层的不到两成。
    只拿这两成 bar 算分位收益会把少数几根当成全貌，所以整张表不出；IC 不受影响。"""
    (result,) = evaluate_factors(
        bars, {"ups": "sum(close > delay(close, 1), 12)"}, periods=[1], **WINDOW
    )

    assert isinstance(result, FactorTestResult)
    assert result.quantile_returns is None
    assert result.rank_ic["1h"]["mean"] is not None


def test_results_json_safe_no_nan(bars) -> None:
    """读接口用 JSONResponse(allow_nan=False)，结果里混进 NaN 就是 500。"""
    results = evaluate_factors(bars, {"rev": REVERSAL, "flat": "close * 0"}, **WINDOW)

    json.dumps([asdict(r) for r in results], allow_nan=False)


def _days(t: list[int]) -> list[str]:
    return [datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d") for ms in t]


def test_blocks_have_the_shapes_the_panel_draws(bars) -> None:
    """前端按块画图：日末时序从起点 1 开始且升序，月度落在检验区间内。"""
    (result,) = evaluate_factors(bars, {"rev": REVERSAL}, periods=[1, 24], **WINDOW)

    assert isinstance(result, FactorTestResult)
    nav = result.long_short_nav["1h"]
    assert set(nav["series"]) == {"net"}
    # 检验区间 1 月 5 日 04:00 到 15 日 04:00：起点那根 bar 净值 1，之后 11 个日末点
    assert nav["t"] == sorted(nav["t"])
    assert nav["t"][0] == int(datetime(2025, 1, 5, 4, tzinfo=UTC).timestamp() * 1000)
    assert _days(nav["t"]) == ["2025-01-05"] + [
        f"2025-01-{d:02d}" for d in range(5, 16)
    ]
    assert all(len(values) == 12 for values in nav["series"].values())
    assert all(values[0] == 1.0 for values in nav["series"].values())

    assert _days(result.ic_cum["t"]) == _days(nav["t"])
    # 持有 24 根：区间最后一天建的仓次日才平，净值多画一天
    assert _days(result.long_short_nav["24h"]["t"])[-1] == "2025-01-16"


def test_long_short_does_not_trade_on_missing_future_prices(bars):
    """只删末次信号 24 小时后的一条报价，1 小时持仓不可能受它影响。"""
    gap = (pl.col("instrument_id") == "C049-USDC-PERP") & (
        pl.col("datetime") == WINDOW["end"] + timedelta(hours=24)
    )
    (full,) = evaluate_factors(bars, {"price": "close"}, periods=[1, 24], **WINDOW)
    (missing,) = evaluate_factors(
        bars.filter(~gap), {"price": "close"}, periods=[1, 24], **WINDOW
    )

    assert missing.coverage["rows"] == full.coverage["rows"] - 1
    assert missing.long_short["1h"] == full.long_short["1h"]
    assert missing.long_short_nav["1h"] == full.long_short_nav["1h"]


def test_quantile_returns_are_per_bar_even_without_a_one_bar_period(bars) -> None:
    """折算到单根 bar 的基准是 bar 本身，不是请求里最短的周期：只请求 24 根时数不能变成 24 根口径。"""
    (with_one,) = evaluate_factors(bars, {"rev": REVERSAL}, periods=[1, 24], **WINDOW)
    (alone,) = evaluate_factors(bars, {"rev": REVERSAL}, periods=[24], **WINDOW)

    assert isinstance(with_one, FactorTestResult)
    assert isinstance(alone, FactorTestResult)
    assert alone.quantile_returns["24h"] == pytest.approx(
        with_one.quantile_returns["24h"]
    )
    assert alone.long_short["24h"] == pytest.approx(with_one.long_short["24h"])


def test_daily_frame_caps_points_keeping_both_ends() -> None:
    """多年序列抽稀到上限以内，起点终点不丢、仍升序：整份结果落一个 Mongo 文档，长度得有上界。"""
    index = pl.datetime_range(
        datetime(2020, 1, 1),
        datetime(2020, 1, 1) + timedelta(days=2599),
        interval="1d",
        eager=True,
    )
    frame = pl.DataFrame({"datetime": index, "Q1": np.arange(2600, dtype=float)})

    out = analysis._daily_frame(frame)

    assert (
        analysis.MAX_FRAME_POINTS // 2 < len(out["t"]) <= analysis.MAX_FRAME_POINTS + 1
    )
    assert out["t"] == sorted(out["t"])
    assert out["series"]["Q1"][0] == 0.0
    assert out["series"]["Q1"][-1] == 2599.0


def test_daily_frame_rounds_to_display_precision() -> None:
    """序列值只留 5 位有效数字：全精度落库的四因子检验有 1.3 MB，面板在慢网络上十秒拉不完。"""
    index = pl.datetime_range(
        datetime(2020, 1, 1), datetime(2020, 1, 3), interval="1d", eager=True
    )
    frame = pl.DataFrame(
        {"datetime": index, "Q1": [1.0, 0.9969233613267839, float("nan")]}
    )

    out = analysis._daily_frame(frame)

    assert out["series"]["Q1"] == [1.0, 0.99692, None]


def test_cumulative_ic_holds_through_invalid_cross_sections() -> None:
    """算不出 IC 的截面不打断累计曲线：沿用前值，开头的无效截面从 0 起。"""
    ic = pl.DataFrame(
        {
            "datetime": [START + timedelta(hours=i) for i in range(4)],
            "1h": [None, 0.1, None, 0.2],
        }
    )

    assert analysis._cumulative_ic(ic)["1h"].to_list() == pytest.approx(
        [0.0, 0.1, 0.1, 0.3]
    )
