"""Nara：统计特征组，源自 Qlib Alpha158，加上加密原生因子。

每个因子是一段历史的统计摘要（均值、波动、极值位置、量价相关等），交给模型组合。
Alpha158 的窗口按根数；加密原生因子的窗口按天，随周期换算成根数，1h 上 7 天是
168 根。
"""

from datetime import timedelta

from apilot.constant import Interval

_WINDOWS = (5, 10, 20, 30, 60)

_ROLLING = {
    # 动量：w 根前价格 / 现价、均价 / 现价
    "roc": "delay(close, {w}) / close",
    "ma": "mean(close, {w}) / close",
    # 涨跌根数占比及其差
    "cntp": "mean(close > delay(close, 1), {w})",
    "cntn": "mean(close < delay(close, 1), {w})",
    "cntd": "mean(close > delay(close, 1), {w}) - mean(close < delay(close, 1), {w})",
    # 波动、极值与分位数，均以现价归一
    "std": "std(close, {w}) / close",
    "max": "max(high, {w}) / close",
    "min": "min(low, {w}) / close",
    "qtlu": "quantile(close, {w}, 0.8) / close",
    "qtld": "quantile(close, {w}, 0.2) / close",
    # 最高 / 最低价出现在窗口内的位置
    "imax": "idxmax(high, {w}) / {w}",
    "imin": "idxmin(low, {w}) / {w}",
    "imxd": "(idxmax(high, {w}) - idxmin(low, {w})) / {w}",
    # 现价在窗口内的排名与区间位置（KDJ 的 RSV）
    "rank": "rank_ts(close, {w})",
    "rsv": "(close - min(low, {w})) / (max(high, {w}) - min(low, {w}))",
    # 量价相关。Qlib 原式 log(volume + 1) 的 +1 是给股数防零的；以币计的成交量常远小于 1，
    # +1 会盖过成交量本身，让结果随计价单位变。零成交量的 log 无定义，DSL 记为空
    "corr": "corr(close, log(volume), {w})",
    "cord": "corr(close / delay(close, 1), log(volume / delay(volume, 1) + 1), {w})",
    # 成交量相对现量的均值、波动，以及按涨跌幅加权的成交量波动
    "vma": "mean(volume, {w}) / volume",
    "vstd": "std(volume, {w}) / volume",
    "wvma": "std(abs(close / delay(close, 1) - 1) * volume, {w}) / "
    "mean(abs(close / delay(close, 1) - 1) * volume, {w})",
    # 价格与成交量的涨跌分解：上涨幅度、下跌幅度、净幅度各占总变动的比例
    "sump": "sum(maximum(close - delay(close, 1), 0), {w}) / "
    "sum(abs(close - delay(close, 1)), {w})",
    "sumn": "sum(maximum(delay(close, 1) - close, 0), {w}) / "
    "sum(abs(close - delay(close, 1)), {w})",
    "sumd": "(sum(maximum(close - delay(close, 1), 0), {w}) - "
    "sum(maximum(delay(close, 1) - close, 0), {w})) / "
    "sum(abs(close - delay(close, 1)), {w})",
    "vsump": "sum(maximum(volume - delay(volume, 1), 0), {w}) / "
    "sum(abs(volume - delay(volume, 1)), {w})",
    "vsumn": "sum(maximum(delay(volume, 1) - volume, 0), {w}) / "
    "sum(abs(volume - delay(volume, 1)), {w})",
    "vsumd": "(sum(maximum(volume - delay(volume, 1), 0), {w}) - "
    "sum(maximum(delay(volume, 1) - volume, 0), {w})) / "
    "sum(abs(volume - delay(volume, 1)), {w})",
}

_ALPHA158 = {
    # K 线形态：实体、振幅、上下影线、收盘在区间内的位置
    "kmid": "(close - open) / open",
    "klen": "(high - low) / open",
    "kmid_2": "(close - open) / (high - low)",
    "kup": "(high - maximum(open, close)) / open",
    "kup_2": "(high - maximum(open, close)) / (high - low)",
    "klow": "(minimum(open, close) - low) / open",
    "klow_2": "(minimum(open, close) - low) / (high - low)",
    "ksft": "(close * 2 - high - low) / open",
    "ksft_2": "(close * 2 - high - low) / (high - low)",
    # 当根各价格相对收盘价
    **{f"{field}_0": f"{field} / close" for field in ("open", "high", "low", "vwap")},
    **{
        f"{name}_{w}": template.format(w=w)
        for name, template in _ROLLING.items()
        for w in _WINDOWS
    },
}


def nara(interval: Interval) -> dict[str, str]:
    """按周期给出 Nara 的全部因子。

    Args:
        interval: K 线周期，决定按天定义的窗口换算成多少根。

    Returns:
        ``{因子名: DSL 表达式}``。
    """
    day = timedelta(days=1) // interval.step
    week = 7 * day
    return _ALPHA158 | {
        # 资金费率与溢价的均值：拥挤度
        "fr_1d": f"mean(funding_rate, {day})",
        "fr_7d": f"mean(funding_rate, {week})",
        "prem_1d": f"mean(premium, {day})",
        # 持仓量变化
        "oi_chg_1d": f"open_interest / delay(open_interest, {day}) - 1",
        "oi_chg_7d": f"open_interest / delay(open_interest, {week}) - 1",
        # 成交笔数相对一周均值、一周平均成交额（规模）
        "tc_ratio": f"trade_count / mean(trade_count, {week})",
        "log_dv": f"log(mean(close * volume, {week}))",
    }
