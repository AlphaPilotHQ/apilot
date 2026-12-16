"""因子 DSL 严格模式：只认白名单函数与简单列名，方法链、幂运算、旧函数名一律拒绝。"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS
from apilot.factor.dsl import (
    DSLValidationError,
    _Compiler,
    calculate_expressions,
    lookback,
)
from apilot.factor.operators import OPERATORS


def calculate_by_expression(df: pl.DataFrame, expression: str) -> pl.DataFrame:
    return calculate_expressions(df, {"data": expression})


def test_membership_masks_cross_sections_but_keeps_time_series_history():
    frame = pl.DataFrame(
        {
            "datetime": [
                datetime(2025, 1, 1),
                datetime(2025, 1, 1),
                datetime(2025, 1, 2),
                datetime(2025, 1, 2),
            ],
            "instrument_id": ["A", "B", "A", "B"],
            "close": [10.0, 100.0, 20.0, 200.0],
        }
    )
    result = calculate_expressions(
        frame,
        {
            "rank": "rank_cs(close)",
            "pct": "pct_cs(close)",
            "mean": "mean_cs(close)",
            "scale": "scale(close)",
            "std": "std_cs(close)",
            "history": "mean(close, 2)",
            "nested": "mean(rank_cs(close), 2)",
        },
        membership=pl.Series([True, False, True, True]),
    )
    assert result["rank"].to_list() == [1.0, None, 1.0, 2.0]
    assert result["pct"].to_list() == [1.0, None, 0.5, 1.0]
    assert result["mean"].to_list() == [10.0, None, 110.0, 110.0]
    assert result["scale"].to_list() == [1.0, None, 20 / 220, 200 / 220]
    assert result["std"].to_list()[:2] == [None, None]
    assert result["history"].to_list() == [10.0, 100.0, 15.0, 150.0]
    assert result["nested"].to_list() == [1.0, None, 1.0, 2.0]


@pytest.fixture
def sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "datetime": [datetime(2024, 1, i + 1) for i in range(30)],
            "instrument_id": ["AAA"] * 30,
            "open": [100.0 + i for i in range(30)],
            "high": [101.0 + i for i in range(30)],
            "low": [99.0 + i for i in range(30)],
            "close": [100.5 + i for i in range(30)],
            "volume": [1000.0] * 30,
            "vwap": [100.2 + i for i in range(30)],
        }
    )


@pytest.mark.parametrize(
    "expression",
    ["ref(close, 1)", '__import__("os")'],
)
def test_reject_unknown_functions(sample_df: pl.DataFrame, expression: str) -> None:
    """报错带上可用函数名：模型猜错名字时靠它一轮改对，而不是再猜一次。"""
    with pytest.raises(DSLValidationError, match=r"unknown function.*available:.*max"):
        calculate_by_expression(sample_df, expression)


@pytest.fixture
def grouped_df() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "datetime": datetime(2024, 1, 1) + timedelta(days=i),
                "instrument_id": symbol,
                "close": (i + 1) * multiplier,
            }
            for i in range(5)
            for symbol, multiplier in [("A", 1), ("B", 10)]
        ]
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("delay(close, 1)", [None, 1, 2, 3, 4]),
        ("delta(close, 1)", [None, 1, 1, 1, 1]),
        ("mean(close, 2)", [1, 1.5, 2.5, 3.5, 4.5]),
        ("std(close, 2)", [0, 0.5, 0.5, 0.5, 0.5]),
        ("min(close, 3)", [1, 1, 1, 2, 3]),
        ("max(close, 3)", [1, 2, 3, 4, 5]),
        ("rank_cs(close)", [1, 1, 1, 1, 1]),
        ("sum(close > 2, 2)", [None, 0, 1, 2, 2]),
        ("where(close > 2, close, -1)", [-1, -1, 3, 4, 5]),
    ],
)
def test_operator_values_and_warmup(
    grouped_df: pl.DataFrame, expression: str, expected: list[float | None]
) -> None:
    """捕获分组串值、窗口预热期、标准差自由度及排名定义变化。"""
    result = calculate_by_expression(grouped_df, expression)
    values = result.filter(pl.col("instrument_id") == "A")["data"].to_list()
    assert values == pytest.approx(expected)
    assert result["data"].dtype == pl.Float64
    if expression == "rank_cs(close)":
        assert (
            result.filter(pl.col("instrument_id") == "B")["data"].to_list() == [2] * 5
        )


def test_window_algorithms_match_per_window_references() -> None:
    """切片矩阵一次算完的窗口算法，在非线性序列上须与逐窗口 NumPy 参考一致。

    线性序列上斜率恒定、R² 恒为 1，抓不住权重方向、去均值和窗口对齐的错误。
    """
    rng = np.random.default_rng(3)
    n = 7
    df = pl.concat(
        pl.DataFrame(
            {
                "datetime": list(range(40)),
                "instrument_id": [symbol] * 40,
                "close": 100 * np.cumprod(1 + rng.normal(0, 0.01, 40)),
            }
        )
        for symbol in ("A", "B")
    )
    t = np.arange(n)
    references = {
        "mean": lambda w: w.mean(),
        "std": lambda w: w.std(ddof=0),
        "sum": lambda w: w.sum(),
        "slope": lambda w: np.polyfit(t, w, 1)[0],
        "rsquare": lambda w: np.corrcoef(t, w)[0, 1] ** 2,
        "resi": lambda w: w[-1] - np.polyval(np.polyfit(t, w, 1), n - 1),
        "decay_linear": lambda w: np.average(w, weights=t + 1),
        "rank_ts": lambda w: (w <= w[-1]).mean(),
        "idxmax": lambda w: w.argmax() + 1,
        "idxmin": lambda w: w.argmin() + 1,
        "product": lambda w: w.prod(),
        "quantile": lambda w: np.quantile(w, 0.3),
    }
    expressions = {
        name: f"{name}(close, {n}, 0.3)"
        if name == "quantile"
        else f"{name}(close, {n})"
        for name in references
    }
    result = calculate_expressions(df, expressions)
    for symbol in ("A", "B"):
        values = df.filter(pl.col("instrument_id") == symbol)["close"].to_numpy()
        got = result.filter(pl.col("instrument_id") == symbol)
        for name, function in references.items():
            if name not in {"mean", "std"}:
                assert got[name].to_list()[: n - 1] == [None] * (n - 1), name
            expected = [
                function(values[end - n : end]) for end in range(n, len(values) + 1)
            ]
            np.testing.assert_allclose(
                got[name].to_numpy()[n - 1 :], expected, rtol=1e-9, err_msg=name
            )


@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf])
def test_undefined_or_missing_inputs_give_missing(missing: float | None) -> None:
    """除以 0、log 非正数无定义；where 的条件、minimum / maximum 的任一边缺失时也不知道
    答案。都记为空，不拿 inf 或另一边顶替。"""
    df = pl.DataFrame(
        {
            "datetime": [0, 0],
            "instrument_id": ["A", "B"],
            "close": [2.0, missing],
            "open": [2.0, 1.0],
        }
    )
    result = calculate_expressions(
        df,
        {
            "div": "open / (close - open)",
            "log": "log(close - open)",
            "where": "where(close > 1, open, 0)",
            "maximum": "maximum(close, open)",
            "minimum": "minimum(close, 3)",
            "rank": "pct_cs(close)",
        },
    )
    assert result.select(pl.exclude("datetime", "instrument_id")).rows() == [
        (None, None, 2.0, 2.0, 2.0, 1.0),
        (None, None, None, None, None, None),
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "close / (close - close)",
        "scale(close - close)",
        "rsi(close, 2)",
        "rsquare(close, 2)",
        "log(close - close)",
        "pow(-close, 0.5)",
        "close * 1e308",
        "1 / (close * 1e308)",
    ],
)
def test_nonfinite_results_cannot_become_signals(expression: str) -> None:
    """无定义的中间值不能被排名、比较、极值或后续算术变回有限信号。"""
    df = pl.DataFrame(
        {
            "datetime": [0, 0, 1, 1, 2, 2],
            "instrument_id": ["A", "B"] * 3,
            "close": [2.0, 3.0] * 3,
        }
    )
    formulas = {
        "raw": expression,
        "rank": f"pct_cs({expression})",
        "where": f"where({expression} > 0, 1, -1)",
        "minimum": f"minimum({expression}, 0)",
        "history": f"rank_ts({expression}, 2)",
    }
    result = calculate_expressions(df, formulas)
    for name in formulas:
        assert result[name].is_null().all(), name


@pytest.mark.parametrize(
    ("operator", "expected"),
    [("+", [202.0, 0.0, None, None]), ("/", [2.0, None, None, None])],
)
def test_long_arithmetic_chains_reference_intermediate_columns(
    operator: str, expected: list[float | None]
) -> None:
    """长加法和嵌套分母只引用中间列，避免有限值检查将子表达式反复展开到 OOM。"""
    df = pl.DataFrame(
        {
            "datetime": [0, 1, 2, 3],
            "instrument_id": "A",
            "close": [2.0, 0.0, np.nan, np.inf],
        }
    )
    compiler = _Compiler(df, membership=None)
    expression = "close"
    for _ in range(100):
        expression = f"close {operator} ({expression})"
        result = compiler.compile(expression)
        # 每层都检查：回归时在短链就失败，不让测试本身因指数展开卡死。
        assert result.meta.is_column()
    stages = len(compiler.stages)
    compiler.compile(expression)
    assert len(compiler.stages) == stages  # 相同子表达式仍跨公式共享
    assert (
        compiler.plan.select(result.alias("value")).collect()["value"].to_list()
        == expected
    )


@pytest.mark.parametrize(
    "expression",
    [
        "mean(funding_rate, 24)",
        "mean(funding_rate, 168)",
        "sum(funding_rate, 24)",
        "std(close, 24)",
        "rsi(close, 24)",
        "atr(high, low, close, 24)",
    ],
)
def test_window_statistics_do_not_carry_roundoff_from_earlier_history(expression):
    """极小的起点误差也会跨过树阈值；必须逐位相同，不能只用 allclose。"""
    rng = np.random.default_rng(0)
    frames = []
    for symbol in ("A", "B"):
        funding = np.r_[rng.normal(0, 1e-4, 233), np.full(367, 1.25e-5)]
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 600)))
        close[:233] *= 1000
        frames.append(
            pl.DataFrame(
                {
                    "datetime": np.arange(600),
                    "instrument_id": symbol,
                    "funding_rate": funding,
                    "close": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                }
            )
        )
    bars = pl.concat(frames).sample(fraction=1, shuffle=True, seed=3)
    full = calculate_by_expression(bars, expression)
    live = calculate_by_expression(bars.filter(pl.col("datetime") >= 233), expression)
    # 不只比最后一行：预热充分后的 200 根，且打乱输入以检查分组与行对齐。
    full = full.filter(pl.col("datetime") >= 400).sort("datetime", "instrument_id")
    live = live.filter(pl.col("datetime") >= 400).sort("datetime", "instrument_id")
    assert full.equals(live)


def test_std_of_constant_window_is_zero_after_price_changes():
    bars = pl.DataFrame(
        {
            "datetime": range(7),
            "instrument_id": "A",
            "close": [1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        }
    )
    assert calculate_by_expression(bars, "std(close, 5)")["data"][-1] == 0


def test_corr_and_cov_depend_only_on_window_values() -> None:
    """相关、协方差每个窗口从头算：与 NumPy 逐窗口参考一致；实盘只拉最近一段时与整段
    历史逐位相同；窗口内某列恒定时相关系数无定义，记为空而不是递推残差算出的噪声。"""
    rng = np.random.default_rng(5)
    n, rows = 4, 30
    x = 100 * np.cumprod(1 + rng.normal(0, 0.01, rows))
    y = np.round(rng.normal(0, 1, rows), 1)
    y[10:16] = 7.0
    df = pl.DataFrame(
        {"datetime": list(range(rows)), "instrument_id": "A", "close": x, "volume": y}
    )
    formulas = {"corr": f"corr(close, volume, {n})", "cov": f"cov(close, volume, {n})"}
    full = calculate_expressions(df, formulas)
    tail = calculate_expressions(df.tail(n + 2), formulas)

    windows = [(x[end - n : end], y[end - n : end]) for end in range(n, rows + 1)]
    np.testing.assert_allclose(
        full["cov"].to_numpy()[n - 1 :], [np.cov(a, b)[0, 1] for a, b in windows]
    )
    corr = full["corr"].to_list()
    assert corr[: n - 1] == [None] * (n - 1)
    assert corr[15] is None  # 窗口 12..15 里 volume 恒为 7
    for end, (a, b) in zip(range(n, rows + 1), windows, strict=True):
        if b.std() > 0:
            assert corr[end - 1] == pytest.approx(np.corrcoef(a, b)[0, 1])
    for name in formulas:
        assert tail[name].to_list()[-3:] == full[name].to_list()[-3:], name


@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf])
def test_window_algorithms_on_degenerate_windows(missing: float | None) -> None:
    """缺数据的完整窗口算子应为空；常量窗口 R² 无定义，但斜率、排名和极值位置仍有值。"""
    df = pl.DataFrame(
        {
            "datetime": list(range(7)),
            "instrument_id": ["A"] * 7,
            "close": [1.0, None, 2.0, 5.0, missing, 5.0, 5.0],
        }
    )
    result = calculate_expressions(
        df,
        {
            "slope": "slope(close, 2)",
            "rsquare": "rsquare(close, 2)",
            "rank_ts": "rank_ts(close, 2)",
            "idxmax": "idxmax(close, 2)",
        },
    )
    expected = {
        "slope": [None, None, None, 3, None, None, 0],
        "rsquare": [None, None, None, 1, None, None, None],
        "rank_ts": [None, None, None, 1, None, None, 1],
        "idxmax": [None, None, None, 2, None, None, 1],
    }
    for name, values in expected.items():
        assert result[name].to_list() == values, name


@pytest.mark.parametrize("q", [90, -1])
def test_quantile_rejects_q_outside_zero_to_one(q: int) -> None:
    """q 越界时 Polars 会 panic（整批因子一起丢）或卡住不返回，要在建表达式时拒绝。"""
    with pytest.raises(ValueError, match="between 0 and 1"):
        OPERATORS["quantile"](pl.col("close"), 2, q)


@pytest.mark.parametrize(
    ("name", "args", "minimum"),
    [("delay", (-1,), 0), ("quantile", (0, 0.5), 1), ("min", (0,), 1)],
)
def test_window_below_minimum_is_rejected(name: str, args: tuple, minimum: int) -> None:
    """负的 delay 会拿到未来的值，0 窗口的 quantile 会让 Polars panic。"""
    with pytest.raises(ValueError, match=f"at least {minimum}"):
        OPERATORS[name](pl.col("close"), *args)


def test_regression_operators_need_two_points(sample_df: pl.DataFrame) -> None:
    with pytest.raises(DSLValidationError, match=r"factor 'bad'.*at least 2"):
        calculate_expressions(
            sample_df, {"good": "slope(close, 2)", "bad": "resi(close, 1)"}
        )


def test_nested_windows_keep_row_alignment_with_missing_bars() -> None:
    """交错的标的与缺 bar 不能让内外层时序/截面窗口串组或错位。"""
    df = pl.DataFrame(
        {
            "datetime": [0, 0, 1, 2, 2, 3, 3],
            "instrument_id": ["A", "B", "A", "A", "B", "A", "B"],
            "close": [1, 30, 40, 20, 10, 100, 20],
        }
    )
    expressions = {
        "ts_of_cs": "mean(rank_cs(close), 2)",
        "cs_of_ts": "rank_cs(mean(close, 2))",
        "nested_ts": "mean(delay(close, 1), 2)",
    }
    result = calculate_expressions(df, expressions)
    assert result.select("datetime", "instrument_id").equals(
        df.select("datetime", "instrument_id")
    )
    assert result["ts_of_cs"].to_list() == [1, 2, 1, 1.5, 1.5, 2, 1]
    assert result["cs_of_ts"].to_list() == [1, 2, 1, 2, 1, 2, 1]
    assert result["nested_ts"].to_list() == [None, None, 1, 20.5, 30, 30, 20]
    for name, expression in expressions.items():
        assert result[name].equals(calculate_by_expression(df, expression)["data"])


def test_input_row_order_does_not_matter() -> None:
    """时序算子自己按时间排：乱序输入算出同样的值，并按输入行序返回。"""
    df = pl.DataFrame(
        {
            "datetime": [0, 0, 1, 2, 2, 3, 3],
            "instrument_id": ["A", "B", "A", "A", "B", "A", "B"],
            "close": [1.0, 30, 40, 20, 10, 100, 20],
        }
    )
    formulas = {
        "prev": "delay(close, 1)",
        "rsi": "rsi(close, 2)",
        "slope": "slope(close, 2)",
        "mixed": "mean(rank_cs(close), 2)",
    }
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=5)
    keys = ["datetime", "instrument_id"]

    result = calculate_expressions(shuffled, formulas)

    assert result.select(keys).equals(shuffled.select(keys))
    assert result.sort(keys).equals(calculate_expressions(df, formulas))


@pytest.mark.parametrize(
    "expression",
    ["delay(close, -1)", "delta(close, 0 - 3)", "mean(delay(close, -1), 2)"],
)
def test_future_bars_are_refused(sample_df: pl.DataFrame, expression: str) -> None:
    """负位移读的是下一根 bar：策略与因子检验一旦放行，回测收益就是偷看来的。"""
    with pytest.raises(DSLValidationError, match="future"):
        calculate_expressions(sample_df, {"leak": expression})


@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_follow_existing_null_window_rules(
    missing: float | None,
) -> None:
    """统一缺失表示，不改变 mean 跳过缺失、sum 要求完整窗口的既有合同。"""
    df = pl.DataFrame(
        {
            "datetime": list(range(7)),
            "instrument_id": "A",
            "close": [None, 1.0, missing, 2.0, None, 3.0, 4.0],
        }
    )
    result = calculate_expressions(
        df, {"mean": "mean(close, 2)", "sum": "sum(close, 2)", "std": "std(close, 2)"}
    )
    assert result["mean"].to_list() == [None, 1, 1, 2, 2, 3, 3.5]
    assert result["sum"].to_list() == [None] * 6 + [7]
    assert result["std"].to_list() == [None, 0, 0, 0, 0, 0, 0.5]


def test_formulas_only_read_input_columns(grouped_df: pl.DataFrame) -> None:
    """输出列与中间列都不回流：后面的公式读到的永远是输入列，哪怕同名。"""
    df = grouped_df.with_columns(pl.lit(7).alias("other"))
    result = calculate_expressions(
        df,
        {
            "close": "delay(close, 1)",
            "other": "mean(close, 2)",
            "raw": "close + other",
        },
    )
    assert result["raw"].to_list() == (df["close"] + 7).to_list()
    assert result["other"].to_list()[:4] == [1, 10, 1.5, 15]
    with pytest.raises(DSLValidationError, match="unknown variable"):
        calculate_expressions(grouped_df, {"x": "mean(close, 2)", "y": "x + 1"})


def test_rsi_and_atr_match_independent_windows():
    """非单调价格检验涨跌两侧、前收对齐和 N 个变化所需的 N+1 根价格。"""
    close = np.array([8.0, 9.0, 7.0, 12.0, 11.0, 11.0, 13.0, 10.0])
    high, low = close + 0.5, close - 0.25
    bars = pl.DataFrame(
        {
            "datetime": range(len(close)),
            "instrument_id": "A",
            "close": close,
            "high": high,
            "low": low,
        }
    )
    result = calculate_expressions(
        bars, {"rsi": "rsi(close, 3)", "atr": "atr(high, low, close, 3)"}
    )
    changes = np.diff(close)
    true_range = np.maximum.reduce(
        [high[1:] - low[1:], abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])]
    )
    expected_rsi, expected_atr = [None] * 3, [None] * 3
    for end in range(3, len(close)):
        window = changes[end - 3 : end]
        gain = window.clip(min=0).mean()
        loss = (-window).clip(min=0).mean()
        expected_rsi.append(100 * gain / (gain + loss))
        expected_atr.append(true_range[end - 3 : end].mean())
    assert result["rsi"].to_list() == pytest.approx(expected_rsi)
    assert result["atr"].to_list() == pytest.approx(expected_atr)


@pytest.mark.parametrize("interleaved", [False, True])
def test_ta_indicators_reset_for_each_instrument(interleaved: bool) -> None:
    """每个标的各自预热，低价标的不能继承前一标的的价格跳变。"""
    df = pl.DataFrame(
        [
            {"datetime": i, "instrument_id": symbol, "close": base + i}
            for i in range(40)
            for symbol, base in [("A", 100.0), ("B", 10.0)]
        ]
    ).with_columns(
        (pl.col("close") + 1).alias("high"), (pl.col("close") - 1).alias("low")
    )
    if not interleaved:
        df = df.sort("instrument_id", "datetime")
    result = calculate_expressions(
        df,
        {
            "rsi": "rsi(close, 14)",
            "atr": "atr(high, low, close, 14)",
            "smoothed_rsi": "mean(rsi(close, 14), 2)",
        },
    )
    for symbol in ["A", "B"]:
        part = result.filter(pl.col("instrument_id") == symbol)
        for name, expected, warmup in [
            ("rsi", 100, 14),
            ("atr", 2, 14),
            ("smoothed_rsi", 100, 14),
        ]:
            assert part[name][:warmup].is_null().all()
            np.testing.assert_allclose(part[name][warmup:].to_numpy(), expected)


@pytest.mark.parametrize(
    "expression",
    [
        "close.pct_change()",
        "delay + close",
        "close ** 2",
        "1 < close < 200",
        "close[0]",
        "close % 2",
        "close != 0",
        "mean(close, window=2)",
        "mean(close)",
        "mean(1, 2)",
        "mean(close, close)",
        "1 + 2",
        "close / (1 / 0)",
        "close + 1e309",
        "close +",
    ],
)
def test_invalid_formula_identifies_factor(
    sample_df: pl.DataFrame, expression: str
) -> None:
    with pytest.raises(DSLValidationError, match="factor 'bad'"):
        calculate_expressions(sample_df, {"good": "close", "bad": expression})


def test_table_columns_compile_as_dotted_column_names(sample_df: pl.DataFrame) -> None:
    """扩展因子表的列在 bar 里是带点的列名 ``表名.列名``；多级属性没有对应的列，
    要报错而不是拼成别的列名。"""
    df = sample_df.with_columns(pl.lit(2.0).alias("metrics.pe"))
    result = calculate_by_expression(df, "close / metrics.pe")
    assert result["data"].to_list() == (df["close"] / 2).to_list()
    with pytest.raises(DSLValidationError, match=r"unknown variable 'metrics\.pb'"):
        calculate_by_expression(df, "metrics.pb")
    with pytest.raises(DSLValidationError, match=r"table\.column"):
        calculate_by_expression(df, "a.metrics.pe")


def _walks(rows: int) -> pl.DataFrame:
    """两个标的的随机游走：每根 bar 的值都不同，少读一根就会算出别的数。"""
    rng = np.random.default_rng(1)
    frames = []
    for instrument in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, rows)))
        frames.append(
            pl.DataFrame(
                {
                    "datetime": [
                        datetime(2024, 1, 1) + timedelta(hours=i) for i in range(rows)
                    ],
                    "instrument_id": instrument,
                    "close": close,
                    "high": close * (1 + rng.uniform(0, 0.01, rows)),
                    "low": close * (1 - rng.uniform(0, 0.01, rows)),
                    "volume": rng.uniform(1, 2, rows),
                }
            )
        )
    return pl.concat(frames)


_CALLS = {
    "quantile": "quantile(close, 5, 0.3)",
    "corr": "corr(close, volume, 5)",
    "cov": "cov(close, volume, 5)",
    "atr": "atr(high, low, close, 5)",
    "where": "where(close > high, close, volume)",
}


@pytest.mark.parametrize(
    "expression",
    [
        # 每个函数都查：时序函数漏登记 LOOKBACK 就记 0，这里只留一根会算出别的数
        *(
            _CALLS.get(
                name,
                f"{name}(close, 5)"
                if len(inspect.signature(function).parameters) == 2
                else f"{name}(close)",
            )
            for name, function in OPERATORS.items()
        ),
        "mean(delay(close, 3), 4) + rsi(close, 6)",
        "corr(delay(close, 2), mean(volume, 3), 4)",
        "std(close / delay(close, 1) - 1, 24 * 7 / 42)",
        "mean(close, (3 > 2) * 5)",
    ],
)
def test_lookback_is_exactly_the_history_a_value_reads(expression: str) -> None:
    """只留当前 bar 和它之前回看那么多根，算出的值与用全部历史算的逐位相同；再少一根
    就不同。回看少算了，实盘窗口装不下的因子不报错，回测与实盘静默算出不同的数；
    多算了，与 guide 写的规则对不上。滚动最值少的那根不是极值时值不变，只查前一半。"""
    bars = _walks(40)

    def last(rows: int) -> pl.DataFrame:
        cut = bars.group_by("instrument_id", maintain_order=True).tail(rows)
        values = calculate_by_expression(cut, expression)
        return values.group_by("instrument_id", maintain_order=True).last()

    full, bars_back = last(40), lookback(expression)
    assert last(bars_back + 1).equals(full)
    if bars_back and not expression.startswith(("min(", "max(")):
        assert not last(bars_back)["data"].equals(full["data"])


def test_lookback_beyond_the_live_window_is_refused() -> None:
    """实盘只加载决策 bar 和它之前 DEFAULT_WARMUP_BARS 根：回看刚好装满能算，多一根就
    报错，因子检验、训练、回测都不能用实盘算不出同一个数的公式。"""
    bars = _walks(3)
    calculate_by_expression(bars, f"mean(close, {DEFAULT_WARMUP_BARS + 1})")
    with pytest.raises(
        DSLValidationError, match=f"looks back {DEFAULT_WARMUP_BARS + 1}"
    ):
        calculate_by_expression(
            bars, f"mean(delay(close, 1), {DEFAULT_WARMUP_BARS + 1})"
        )
