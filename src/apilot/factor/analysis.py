"""因子横截面检验：从行情与表达式直接生成可展示、可落库的统计结果。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from apilot.constant import FRICTION_RATE, Interval
from apilot.datafeed.bars import Panel, dividend_flows, funding_flows
from apilot.factor.dsl import calculate_expressions
from apilot.factor.preparation import (
    MIN_VALID_SHARE,
    prepare_factor_data,
    quantize_factor,
)
from apilot.performance import ANNUAL_DAYS, nav_statistics

#: 分位收益每层至少这么多标的，分 MIN_QUANTILES 到 MAX_QUANTILES 层；截面中位数不够分
#: MIN_QUANTILES 层就不出分位收益
MIN_QUANTILE_SIZE = 10
MIN_QUANTILES = 5
MAX_QUANTILES = 10
#: 每条日末序列最多这么多点：图也就这么宽，再多只是撑大落库文档。
MAX_FRAME_POINTS = 1000
#: 日末序列的值只留这么多位有效数字：比图上显示的多一位，整份文档体积减半。
FRAME_SIGNIFICANT_DIGITS = 5
# 汇总值按各自的含义取整：落库、页面和模型读到的是同一个数。
#: IC 均值是相关系数，统计误差（标准差 / √截面数）在千分位上，多留一位。
IC_DECIMALS = 4
#: IR 不年化，bar 越细值越小，显著性看 IR × √截面数：只留 2 位会把 t≈2 的结论翻过去。
IR_DECIMALS = 3
#: 手续费、资金费留到 1bp，与回测统计一致。
RETURN_DECIMALS = 4
#: 分位收益是单根 bar 的超额收益，量级随 bar 周期差几十倍，只能按有效数字留。
QUANTILE_SIGNIFICANT_DIGITS = 3
#: 清洗掉的样本占比。
DROPPED_RATIO_DECIMALS = 3
#: 画图用的时序：详情接口不带、面板按需另取；给模型的由 agent 抽稀。
SERIES_FIELDS = ("ic_cum", "long_short_nav")

#: 日末取值的多列时序：``{"t": [UTC 毫秒], "series": {列: [值]}}``，各列与 t 等长。
type Frame = dict[str, list[int] | dict[str, list[float | None]]]


@dataclass(frozen=True)
class FactorTestResult:
    """一个因子的横截面检验结果；字段名就是落库与前端读到的 JSON 键。"""

    name: str
    expression: str
    #: ``[{"bars": 根数, "label": "24h"}]``，各表的键即这些 label
    periods: list[dict[str, int | str]]
    #: label → ``{mean, ir}``，逐截面 Rank IC 的均值与 IR（均值 ÷ 样本标准差）
    rank_ic: dict[str, dict[str, float | None]]
    #: 同上，逐截面 Pearson IC：按收益幅度算，明显低于 Rank IC 说明排序对在多数小波动上，
    #: 决定收益的大涨大跌没跟上
    pearson_ic: dict[str, dict[str, float | None]]
    #: label → 分位 1..n 的平均收益（层数见 ``_by_quantile``），折算到单根 bar 后减去全池
    #: 等权均值；分不出层的截面不计入，不出分位收益时为 None
    quantile_returns: dict[str, list[float | None]] | None
    #: label → 按截面排名加权的多空组合扣费后表现（见 ``_long_short``）：
    #: ``{annual_return, sharpe, fees, funding}``，funding 是资金费与分红
    long_short: dict[str, dict[str, float | None]]
    #: 累计 Rank IC ``Frame``，列是 label；斜率即均值，走平即失效期
    ic_cum: Frame
    #: label → 多空组合扣费后净值 ``Frame``（列 net，起点 1）；持有 k 根按
    #: k 份错开建仓的资金平均，没平仓的持仓按下一根开盘价计值，末尾比最后一个信号晚 k 根
    long_short_nav: dict[str, Frame]
    #: ``{rows, dates, instruments, dropped_ratio}``，清洗后的样本覆盖
    coverage: dict[str, float | int]


@dataclass(frozen=True)
class FactorTestFailure:
    """一个因子没算出来：表达式是模型写的，错在哪要原样告诉它。"""

    name: str
    expression: str
    error: str


def evaluate_factors(
    bars: pl.DataFrame,
    factors: dict[str, str],
    *,
    start: datetime,
    end: datetime,
    interval: Interval,
    periods: Sequence[int] = (1, 5, 10),
    membership: pl.Series | None = None,
) -> list[FactorTestResult | FactorTestFailure]:
    """对每个因子做横截面检验。

    信号都在下一根开盘成交，收益从那时算起，与回测同口径。

    Args:
        bars: 含预热期和 ``CASH_COLUMNS`` 的行情长表，需在表内走完所有持有期。
        factors: ``{因子名: DSL 表达式}``。
        start: 检验区间起点（含）。
        end: 最晚信号时间（含）。
        interval: K 线周期，把前瞻根数折算成标签、资金费率折算成每根 bar；不推断
            市场交易日历。
        periods: 前瞻期，以全池 bar 数计。

    Returns:
        与 ``factors`` 同序；一个因子失败只影响它自己，记成
        ``FactorTestFailure``。
    """
    if not factors:
        return []
    # 标签是持有时长，单位跟 K 线周期：24 根 1h 是 24h
    count, unit = int(interval.value[:-1]), interval.value[-1]
    holds = {f"{hold * count}{unit}": hold for hold in sorted(periods)}
    panel = Panel.of(bars, bars["instrument_id"].unique().sort().to_list())
    # 所有周期共用一组信号，未到期的尾部不计入清洗损失。
    eligible = panel.slot < len(panel.dts) - max(periods) - 1
    eligible &= bars["datetime"].is_between(start, end).to_numpy()
    if membership is not None:
        eligible &= membership.to_numpy()
    # 在全池共同时间轴上位移；单个标的缺 bar 保留为空，不缩短持有期
    forward_returns = {
        label: panel.forward_return(bars, hold) for label, hold in holds.items()
    }
    # 下面两张表的第 i 行都是第 i 槽的下一根开盘那一刻，也就是第 i 槽的信号成交的时候
    close = bars["close"].to_numpy()
    # 每单位持仓累计收到的现金：第 i 槽的资金费已经结了，下一根的除息在开盘前
    received = funding_flows(panel, bars, panel.carried(close), interval.step)[:-1]
    received += dividend_flows(panel, bars, slice(1, None))
    received.cumsum(axis=0, out=received)
    # 成交和估值都用它；上市前记 0（那时不会有持仓）
    marks = panel.opens(bars["open"].to_numpy(), close, slice(1, None))
    np.nan_to_num(marks, copy=False)
    results: list[FactorTestResult | FactorTestFailure] = []
    for name, expression in factors.items():
        try:
            results.append(
                _test_one(
                    bars,
                    name,
                    expression,
                    panel,
                    forward_returns,
                    marks,
                    received,
                    eligible,
                    holds,
                    membership,
                )
            )
        except Exception as exc:
            # 因子之间互不影响；错误进结果给模型改表达式，不是吞掉
            results.append(
                FactorTestFailure(name, expression, f"{type(exc).__name__}: {exc}")
            )
    return results


def _test_one(
    bars: pl.DataFrame,
    name: str,
    expression: str,
    panel: Panel,
    forward_returns: dict[str, np.ndarray],
    marks: np.ndarray,
    received: np.ndarray,
    eligible: np.ndarray,
    periods: dict[str, int],
    membership: pl.Series | None,
) -> FactorTestResult:
    # 先改名再加行号：因子可以叫 row
    factor = (
        calculate_expressions(bars, {name: expression}, membership=membership)
        .rename({name: "factor"})
        .with_row_index("row")
        .filter(eligible)
    )
    if factor.is_empty():
        raise ValueError(
            f"no eligible signal with {max(periods.values()) + 1} later bars in the window"
        )
    data = prepare_factor_data(factor, forward_returns)
    labels = list(periods)
    ic, pearson = (
        data.group_by("datetime")
        .agg(pl.corr("factor", label, method=method).alias(label) for label in labels)
        .sort("datetime")
        .fill_nan(None)
        for method in ("spearman", "pearson")
    )
    # 分层是这里最占内存的一步，赶在权重矩阵建出来之前算
    quantile_returns = _by_quantile(data, periods)
    # 前向报价只用于统计，建仓只能看到当时的信号。
    finite = factor["factor"].is_finite()
    book = _rank_weights(factor.filter(finite), panel, marks, received)
    long_short = {label: _long_short(*book, hold) for label, hold in periods.items()}

    return FactorTestResult(
        name=name,
        expression=expression,
        periods=[{"bars": hold, "label": label} for label, hold in periods.items()],
        rank_ic=_ic_summary(ic),
        pearson_ic=_ic_summary(pearson),
        quantile_returns=quantile_returns,
        long_short={label: summary for label, (summary, _) in long_short.items()},
        ic_cum=_daily_frame(_cumulative_ic(ic)),
        long_short_nav={
            label: _daily_frame(nav) for label, (_, nav) in long_short.items()
        },
        coverage={
            "rows": len(data),
            "dates": data["datetime"].n_unique(),
            "instruments": data["instrument_id"].n_unique(),
            "dropped_ratio": round(
                1 - len(data) / finite.sum(), DROPPED_RATIO_DECIMALS
            ),
        },
    )


def _by_quantile(
    data: pl.DataFrame, periods: dict[str, int]
) -> dict[str, list[float | None]] | None:
    """各层平均收益；层数由池子大小定，只用能分层的截面。

    层数 = 截面标的数的中位数 // MIN_QUANTILE_SIZE，封顶 MAX_QUANTILES。不够
    MIN_QUANTILES 层，或能分层的截面不到 MIN_VALID_SHARE，就不出分位收益。

    Args:
        data: prepare_factor_data 的有效样本。
        periods: 前瞻期标签 → 持有 bar 数。

    Returns:
        label → 分位 1..层数 的平均收益（折算到单根 bar、减去全池等权均值）；不出
        分位收益时是 None。
    """
    sizes = data.group_by("datetime").len()["len"]
    quantiles = min(int(sizes.median()) // MIN_QUANTILE_SIZE, MAX_QUANTILES)
    if quantiles < MIN_QUANTILES:
        return None
    layered = quantize_factor(data, quantiles).drop_nulls("factor_quantile")
    if layered["datetime"].n_unique() < len(sizes) * MIN_VALID_SHARE:
        return None
    labels = list(periods)
    # 先算等权组合持有期收益，再折算单根 bar；不能对成员收益先开方再平均。
    per_bar = [
        ((1 + pl.col(label).mean()).pow(1 / hold) - 1).alias(label)
        for label, hold in periods.items()
    ]
    means = {
        row["factor_quantile"]: row
        for row in layered.group_by("datetime", "factor_quantile")
        .agg(per_bar)
        .join(layered.group_by("datetime").agg(per_bar), on="datetime", suffix="_pool")
        .group_by("factor_quantile")
        .agg(
            (pl.col(label) - pl.col(f"{label}_pool")).mean().alias(label)
            for label in labels
        )
        .iter_rows(named=True)
    }
    return {
        label: [
            _significant(means.get(q, {}).get(label), QUANTILE_SIGNIFICANT_DIGITS)
            for q in range(1, quantiles + 1)
        ]
        for label in labels
    }


def _rank_weights(
    data: pl.DataFrame, panel: Panel, marks: np.ndarray, received: np.ndarray
) -> tuple[pl.Series, np.ndarray, np.ndarray, np.ndarray]:
    """全部标的按截面排名去均值加权、多空各半仓的目标权重，各持有期共用。

    Args:
        data: 建仓时能观察到的截面。
        panel: 行情长表的坐标。
        marks: [时间槽, 标的] 的估值价。
        received: [时间槽, 标的] 的每单位累计收到的资金费与分红。

    Returns:
        从第一个有效截面起的时间轴，以及三张 bar × 标的矩阵：目标权重（没有有效截面的
        bar 全为 0）、估值价、累计收到的现金。之后逐行取数估值，都按行存。时间记信号那根
        bar 的：它的下一根开盘紧接着它收盘，日收益归到哪天和回测一致。
    """
    rank = pl.col("factor").rank().over("datetime")
    demeaned = rank - rank.mean().over("datetime")
    target = data.select(
        "row", weight=demeaned / demeaned.abs().sum().over("datetime")
    ).filter(pl.col("weight").is_finite())
    rows = target["row"].to_numpy()
    weights = np.zeros_like(marks)
    weights[panel.slot[rows], panel.col[rows]] = target["weight"].to_numpy()
    first = int(np.flatnonzero(weights.any(axis=1))[0])
    return panel.dts[first:], weights[first:], marks[first:], received[first:]


def _long_short(
    times: pl.Series,
    weights: np.ndarray,
    price: np.ndarray,
    received: np.ndarray,
    hold: int,
) -> tuple[dict[str, float | None], pl.DataFrame]:
    """目标权重每 hold 根调仓一次的多空组合，计手续费、资金费与分红。

    资金分成 hold 份错开建仓，各自每 hold 根换一版持仓。手续费按换手乘
    ``FRICTION_RATE``：换手是同一份资金上一版持仓按持有期涨跌漂移后，与这一版目标
    权重之差的和；资金费多付空收，分红多收空付。与回测同口径。

    Args:
        times: _rank_weights 给的时间轴。
        weights: 同上，目标权重。
        price: 同上，估值价。
        received: 同上，每单位累计收到的资金费与分红。
        hold: 持有 bar 数。

    Returns:
        摘要与扣费后净值（datetime / net，起点 1，之后每个自然日末一个点，没平仓的
        持仓按下一根开盘价计值）。摘要里收益年化；fees、funding（资金费与分红）是每年
        对收益的贡献，付出为负。
    """
    # 首末两版之间每根 bar 都调仓：截面被清洗掉的那一根没有新持仓，但上一版照样要
    # 平仓；最后一版之后不再调仓，与回测期末不强平一致。净值画到末版平仓为止
    span = int(np.flatnonzero(weights.any(axis=1))[-1]) + hold + 1
    times, weights, price, received = (
        rows[:span] for rows in (times, weights, price, received)
    )
    # bar × 标的的矩阵一张就几百 MB：同时只留两张，其余原地算
    # 每版持有的数量，占建仓时权益；乘上某根 bar 的价格就是那时的市值
    units = np.divide(weights, price, out=np.zeros_like(weights), where=weights != 0)
    funding = np.einsum("ij,ij->i", units[:-hold], received[hold:] - received[:-hold])
    gross = np.einsum("ij,ij->i", units[:-hold], price[hold:])
    gross -= weights[:-hold].sum(axis=1)
    # 同一份资金的上一版是 hold 根之前那一行：持有期末按各自涨跌漂移、再按组合权益
    # 归一后的权重，这一次调仓从这里换过去
    trade = np.zeros_like(weights[:-hold])
    np.multiply(units[: -2 * hold], price[hold:-hold], out=trade[hold:])
    trade[hold:] /= (1 + gross)[:-hold, None]
    trade -= weights[:-hold]
    fees = -np.abs(trade, out=trade).sum(axis=1) * FRICTION_RATE
    del trade
    # 只出起点和每个自然日末：夏普与图都按日取
    at = np.flatnonzero(_day_ends(times))
    nav = pl.DataFrame(
        {
            "datetime": times.gather(at),
            "net": _staggered_nav(
                units, price + received, np.pad(fees, (0, hold)), hold, at
            ),
        }
    )
    stats = nav_statistics(nav["datetime"], nav["net"])
    # 按实际经过的时间折年：同一自然日内的小时级检验也有天数
    days = (nav["datetime"][-1] - nav["datetime"][0]) / timedelta(days=1)
    summary = {
        "annual_return": stats["annual_return"],
        "sharpe": stats["sharpe_ratio"],
        # 每份只占 1/hold 的资金，成本按各版合计后除以 hold
        "fees": _rounded(
            float(fees.sum()) / hold / days * ANNUAL_DAYS, RETURN_DECIMALS
        ),
        "funding": _rounded(
            float(funding.sum()) / hold / days * ANNUAL_DAYS, RETURN_DECIMALS
        ),
    }
    return summary, nav


def _staggered_nav(
    units: np.ndarray,
    net_price: np.ndarray,
    cost: np.ndarray,
    hold: int,
    at: np.ndarray,
) -> np.ndarray:
    """hold 份错开建仓的资金各自复利后等权平均的净值，没平仓的那版按当根报价计值。

    涨跌记在发生的那根 bar，不等平仓：整笔记在平仓时会把每天的波动抹平，持有期越长
    夏普越虚高。各份自己复利，重叠持有的收益不连乘。

    Args:
        units: bar × 标的，每根 bar 建的那版持有的数量，占建仓时权益；末尾 hold 根
            只平仓不建仓，全为 0。
        net_price: 估值价加上每单位累计收到的资金费与分红，持有期间的差额就是每单位
            净损益。
        cost: 每版调仓的成本，占建仓时权益，从建仓后的下一个点起计入。
        hold: 持有 bar 数。
        at: 要出净值的 bar 位置，升序。

    Returns:
        各位置的净值，起点 1。
    """

    basis = np.einsum("ij,ij->i", units, net_price)

    def value(entry: np.ndarray | slice, when: np.ndarray | slice) -> np.ndarray:
        """entry 建的各版按 when 逐行报价计值的权益，建仓时为 1。"""
        change = np.einsum("ij,ij->i", units[entry], net_price[when]) - basis[entry]
        # 多空一版可以亏超 100%：权益耗尽就停在 0，不让后续收益把负净值乘回正
        return np.maximum(1 + cost[entry] + change, 0.0)

    # 每份资金建某一版时的权益 = 它之前各版平仓时的 value 连乘；同一份的各版相隔 hold 根
    growth = value(slice(0, -hold), slice(hold, None))
    equity = np.ones(len(units))
    for tranche in range(hold):
        equity[tranche + hold :: hold] = np.cumprod(growth[tranche::hold])
    total = equity[at].copy()
    for lag in range(1, hold):
        # 还没建第一版的那份权益是 1
        entry = np.maximum(at - lag, 0)
        total += np.where(at >= lag, equity[entry] * value(entry, at), 1.0)
    return total / hold


def _cumulative_ic(ic: pl.DataFrame) -> pl.DataFrame:
    """逐截面 Rank IC 累加，无效截面沿用前值，起点前为 0。

    Args:
        ic: 按 datetime 升序的 Rank IC，无效值已归一为 null。

    Returns:
        同形状的累计 IC，无空值或 NaN。
    """
    return ic.with_columns(pl.exclude("datetime").fill_null(0.0).cum_sum())


def _daily_frame(frame: pl.DataFrame) -> Frame:
    """保留起点、日末及终点；超出 MAX_FRAME_POINTS 时从终点往回等距抽稀。

    Args:
        frame: 按 datetime 升序的各列时序。

    Returns:
        前端 Frame，各列与 UTC 毫秒时间轴等长，值取 FRAME_SIGNIFICANT_DIGITS 位
        有效数字，非有限值为 None。
    """
    daily = frame.filter(_day_ends(frame["datetime"]))
    if len(daily) > MAX_FRAME_POINTS:
        step = math.ceil(len(daily) / MAX_FRAME_POINTS)
        thin = np.zeros(len(daily), dtype=bool)
        thin[::-step] = True
        thin[0] = True
        daily = daily.filter(thin)
    return {
        "t": daily["datetime"].dt.epoch("ms").to_list(),
        "series": {
            column: [
                _significant(value, FRAME_SIGNIFICANT_DIGITS) for value in daily[column]
            ]
            for column in daily.columns
            if column != "datetime"
        },
    }


def _day_ends(times: pl.Series) -> np.ndarray:
    """起点与每个自然日最后一根 bar 为真的掩码。"""
    keep = times.dt.date().is_last_distinct().to_numpy().copy()
    keep[0] = True
    return keep


def _rounded(value: float | None, decimals: int) -> float | None:
    """有限值留 decimals 位小数，其余 None。"""
    if value is None or not math.isfinite(value):
        return None
    return round(value, decimals)


def _significant(value: float | None, digits: int) -> float | None:
    """有限值取 digits 位有效数字，其余 None。"""
    if value is None or not math.isfinite(value):
        return None
    return float(f"{value:.{digits}g}")


def _ic_summary(ic: pl.DataFrame) -> dict[str, dict[str, float | None]]:
    """每个周期的逐截面 IC 摘要：均值与 IR（均值 ÷ 样本标准差）。"""
    summary = {}
    for col in ic.drop("datetime").columns:
        values = ic[col].drop_nulls()
        mean, std = values.mean(), values.std()
        summary[col] = {
            "mean": _rounded(mean, IC_DECIMALS),
            "ir": _rounded(mean / std, IR_DECIMALS) if std else None,
        }
    return summary
