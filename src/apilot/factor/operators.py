"""DSL 算子直接返回 Polars 表达式；时序按标的、截面按时间分组。"""

from collections.abc import Callable

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view


def _window(value: int | float, minimum: int = 1) -> int:
    """将数值窗口转为整数，禁止从行情列中隐式取首值作为窗口。

    Args:
        value: 公式里写的窗口。
        minimum: 最小窗口。delay/delta 取负数会拿到未来的值，0 是当前值；
            Polars 滚动窗口给 0 会 panic，panic 不是 Exception，按因子的错误处理接不住。

    Returns:
        整数窗口。

    Raises:
        ValueError: 不是数值常量，或小于 minimum。
    """
    if not isinstance(value, (int, float)):
        raise ValueError("window must be a numeric constant")
    if value < minimum:
        raise ValueError(f"window must be at least {minimum}")
    return int(value)


def _quantile(x: pl.Expr, window: int | float, q: int | float) -> pl.Expr:
    """滚动分位数；q 越界时 Polars 会 panic 或卡住不返回，只能在这里拦下。"""
    if not isinstance(q, (int, float)) or not 0 <= q <= 1:
        raise ValueError("q must be a number between 0 and 1")
    return _ts(
        x.rolling_quantile(q, interpolation="linear", window_size=_window(window))
    )


def _ts(expr: pl.Expr) -> pl.Expr:
    """时序：每个标的各算各的，组内按时间排，输入行序无关。"""
    return expr.over("instrument_id", order_by="datetime")


def _cs(expr: pl.Expr) -> pl.Expr:
    """截面：同一时刻跨标的算。"""
    return expr.over("datetime")


def _windowed(
    function: Callable[..., np.ndarray],
    window: int | float,
    *columns: pl.Expr,
    minimum: int = 1,
    partial: bool = False,
) -> pl.Expr:
    """按标的把各列切成 (行数, 窗口) 矩阵，每个窗口从头计算，不递推浮点累计值。

    相同窗口不能因历史起点不同而产生末位差异：排名和模型树分裂会放大这种误差。
    默认要求完整且无 null 的窗口；partial 用 NaN 填充不足的历史，由函数跳过缺失值，
    保留 mean/std 的部分窗口合同。计算产生的非有限值仍由 DSL 统一转为 null。
    """
    size = _window(window, minimum)

    def batch(series: list[pl.Series]) -> pl.Series:
        out = np.full(len(series[0]), np.nan)
        if len(out) and (partial or len(out) >= size):
            width = min(size, len(out))
            arrays = (s.to_numpy() for s in series)
            if partial:
                arrays = (
                    np.pad(a, (width - 1, 0), constant_values=np.nan) for a in arrays
                )
            windows = (sliding_window_view(a, width) for a in arrays)
            out[0 if partial else width - 1 :] = function(*windows)
        return pl.Series(out)

    result = pl.map_batches(list(columns), batch, return_dtype=pl.Float64)
    if partial:
        return _ts(result)
    # 只检查缺失标记，不再对行情值做浮点累计来判断窗口是否完整。
    complete = (
        pl.all_horizontal(c.is_not_null() for c in columns)
        .cast(pl.UInt8)
        .rolling_min(size)
        == 1
    )
    return _ts(pl.when(complete).then(result).otherwise(None))


def _mean(windows: np.ndarray) -> np.ndarray:
    """逐窗口均值：跳过缺失值，全空时为 NaN，不把空窗口当成 0。"""
    valid = ~np.isnan(windows)
    counts = valid.sum(axis=1)
    totals = np.sum(windows, axis=1, where=valid)
    return np.divide(
        totals, counts, out=np.full(len(windows), np.nan), where=counts > 0
    )


def _std(windows: np.ndarray) -> np.ndarray:
    """逐窗口总体标准差；先移去窗口内基准，常量窗口严格为 0。"""
    first = (~np.isnan(windows)).argmax(axis=1)
    shifted = windows - windows[np.arange(len(windows)), first, None]
    centered = shifted - _mean(shifted)[:, None]
    return np.sqrt(_mean(centered * centered))


def _linear_fit(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对每个窗口按时间下标做最小二乘，返回斜率、去均值的 y 与去均值的 t。

    逐行乘加而不用 BLAS 点积：相同窗口内容必须得到逐位相同的结果，
    否则离散取值的因子在下游 rank 里会出现假并列或假分裂。
    """
    t = np.arange(windows.shape[1], dtype=float)
    t -= t.mean()
    centered = windows - windows.mean(axis=1, keepdims=True)
    return (centered * t).sum(axis=1) / (t @ t), centered, t


def _slope(windows: np.ndarray) -> np.ndarray:
    return _linear_fit(windows)[0]


def _rsquare(windows: np.ndarray) -> np.ndarray:
    """线性回归 R²；常量窗口无定义，由 DSL 将 NaN 转为 null。"""
    slope, centered, t = _linear_fit(windows)
    with np.errstate(divide="ignore", invalid="ignore"):
        return slope * slope * (t @ t) / (centered * centered).sum(axis=1)


def _residual(windows: np.ndarray) -> np.ndarray:
    """窗口末值相对线性回归预测值的残差。"""
    slope, centered, t = _linear_fit(windows)
    return centered[:, -1] - slope * t[-1]


def _decay_linear(windows: np.ndarray) -> np.ndarray:
    """按从旧到新的 1..N 权重计算均值。"""
    weights = np.arange(1, windows.shape[1] + 1, dtype=float)
    return (windows * weights).sum(axis=1) / weights.sum()


def _rank_ts(windows: np.ndarray) -> np.ndarray:
    """窗口末值的弱百分位排名，重复值全部计入分子。"""
    return (windows <= windows[:, -1:]).sum(axis=1) / windows.shape[1]


def _idxmax(windows: np.ndarray) -> np.ndarray:
    """最大值在窗口内的位置（从 1 起）；缺数据的窗口由 _windowed 屏蔽。"""
    return windows.argmax(axis=1) + 1


def _idxmin(windows: np.ndarray) -> np.ndarray:
    """最小值在窗口内的位置（从 1 起）；缺数据的窗口由 _windowed 屏蔽。"""
    return windows.argmin(axis=1) + 1


def _cov(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """样本协方差（自由度 n - 1）；含 ±inf 的窗口为 NaN。"""
    with np.errstate(invalid="ignore"):
        cx = x - x.mean(axis=1, keepdims=True)
        cy = y - y.mean(axis=1, keepdims=True)
        return (cx * cy).sum(axis=1) / (x.shape[1] - 1)


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson 相关系数；任一列在窗口内恒定时无定义，记 NaN，由调用方转成 null。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = x - x.mean(axis=1, keepdims=True)
        cy = y - y.mean(axis=1, keepdims=True)
        return (cx * cy).sum(axis=1) / np.sqrt(
            (cx * cx).sum(axis=1) * (cy * cy).sum(axis=1)
        )


# RSI / ATR 用最近 n 根的简单均值，不用 Wilder 平滑。两者本质上没有差异：都是对同一条
# 涨跌幅 / 真实波幅序列取平均，只是权重不同。Wilder 是 alpha = 1/n 的指数权重，从序列
# 起点一路递推、记忆无限，值取决于历史从哪根开始，回测对整段算、实盘每轮只拉最近一段，
# 同一根 bar 会算出不同的值；简单均值逐窗口重算，不保留递推舍入状态。


def _rsi(windows: np.ndarray) -> np.ndarray:
    change = np.diff(windows, axis=1)
    gain = change.clip(min=0).mean(axis=1)
    loss = (-change).clip(min=0).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * gain / (gain + loss)


def _atr(high: pl.Expr, low: pl.Expr, close: pl.Expr, window: int | float) -> pl.Expr:
    previous = close.shift(1)
    true_range = pl.max_horizontal(
        high - low, (high - previous).abs(), (low - previous).abs()
    )
    # max_horizontal 跳过 null，首行没有前收也会得到 high - low；
    # 与 RSI 一样从第二行起算
    true_range = pl.when(previous.is_not_null()).then(true_range)
    return _windowed(lambda w: w.mean(axis=1), window, true_range)


# 名字即模型可写的全部函数：增删改名要同步 api 的 strategy_guide.GUIDE 里 Factor expressions 一节。
OPERATORS: dict[str, Callable[..., pl.Expr]] = {
    # 时序：按标的滚动，n 为 bar 数
    "delay": lambda x, n: _ts(x.shift(_window(n, 0))),
    "delta": lambda x, n: x - _ts(x.shift(_window(n, 0))),
    "mean": lambda x, n: _windowed(_mean, n, x, partial=True),
    "std": lambda x, n: _windowed(_std, n, x, partial=True),
    "sum": lambda x, n: _windowed(lambda w: w.sum(axis=1), n, x),
    "min": lambda x, n: _ts(x.rolling_min(_window(n), min_samples=1)),
    "max": lambda x, n: _ts(x.rolling_max(_window(n), min_samples=1)),
    "product": lambda x, n: _windowed(lambda w: w.prod(axis=1), n, x),
    "quantile": _quantile,
    "rank_ts": lambda x, n: _windowed(_rank_ts, n, x),
    "idxmax": lambda x, n: _windowed(_idxmax, n, x),
    "idxmin": lambda x, n: _windowed(_idxmin, n, x),
    "decay_linear": lambda x, n: _windowed(_decay_linear, n, x),
    "slope": lambda x, n: _windowed(_slope, n, x, minimum=2),
    "rsquare": lambda x, n: _windowed(_rsquare, n, x, minimum=2),
    "resi": lambda x, n: _windowed(_residual, n, x, minimum=2),
    "corr": lambda a, b, n: _windowed(_corr, n, a, b, minimum=2),
    "cov": lambda a, b, n: _windowed(_cov, n, a, b, minimum=2),
    "rsi": lambda x, n: _windowed(_rsi, _window(n) + 1, x, minimum=2),
    "atr": _atr,
    # 截面：同一时刻跨标的
    "rank_cs": lambda x: _cs(x.rank()),
    "pct_cs": lambda x: _cs(x.rank() / x.count()),
    "mean_cs": lambda x: _cs(x.mean()),
    "std_cs": lambda x: _cs(x.std()),
    "scale": lambda x: x / _cs(x.abs().sum()),
    # 逐行。缺数据或无定义时结果为空，不拿另一边顶替：否则缺一列的公式会悄悄退化成
    # 常数或半个公式，数据接上后同名因子突然换了含义
    "minimum": lambda x, y: pl.when(x <= y).then(x).when(x > y).then(y),
    "maximum": lambda x, y: pl.when(x >= y).then(x).when(x < y).then(y),
    "pow": lambda x, n: x.pow(n),
    "log": lambda x: x.log(),
    "abs": lambda x: x.abs(),
    "sign": lambda x: x.sign(),
    "where": lambda cond, yes, no: (
        pl.when(cond == 1).then(yes).when(cond.is_not_null()).then(no)
    ),
}

#: 时序函数在当前 bar 之前要读的根数，n 为窗口；嵌套时相加。增删时序函数要同步这里：
#: 漏登记的回看记 0，超出实盘窗口也不报错。
LOOKBACK: dict[str, Callable[[int], int]] = {
    # 位移读 n 根前的值；RSI 的涨跌、ATR 的真实波幅要用窗口前一根
    **dict.fromkeys(("delay", "delta", "rsi", "atr"), lambda n: n),
    # 窗口含当前 bar
    **dict.fromkeys(
        (
            *("mean", "std", "sum", "min", "max", "product", "quantile", "rank_ts"),
            *("idxmax", "idxmin", "decay_linear", "slope", "rsquare", "resi"),
            *("corr", "cov"),
        ),
        lambda n: n - 1,
    ),
}
