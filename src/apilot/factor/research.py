"""研究沙箱的文件协议：行情和计算留在沙箱，完整结果由编排方取回落库。"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from apilot.constant import Interval
from apilot.datafeed.bars import floor_time
from apilot.factor.analysis import evaluate_factors
from apilot.factor.expression import required_columns
from apilot.factor.model import ModelSnapshot, check_usable
from apilot.factor.prediction import add_predictions
from apilot.strategies.backtest import BacktestEngine, load_backtest_bars
from apilot.strategies.engine import MarketGrid
from apilot.strategies.strategy import StrategySource

#: 策略代码出错时回给模型的 traceback 尾部行数
_ERROR_TAIL_LINES = 80
# 成交明细独立成 backtest_trade 集合后没有文档大小上限，这里只挡住失控的量级：
# 实测 1h × 28 标的两年是 22 万笔。超出只回传前 N 笔，统计仍按全部成交。
_MAX_RETURNED_TRADES = 1_000_000


class ResearchInputError(ValueError):
    """沙箱内可通过修改研究参数纠正的错误；与基础设施故障分开。"""


def factor_test(
    *,
    factors: dict[str, str],
    instruments: list[str],
    interval: str,
    start: str,
    end: str,
    periods: list[int],
    models: dict[str, dict],
) -> list[dict]:
    """加载行情并检验因子；参数边界由 agent 工具校验。

    Args:
        factors: 因子名到 DSL 表达式的映射。
        instruments: 固定标的清单或只含一个动态池名的列表。
        interval: K 线周期。
        start: 检验起点，ISO datetime，包含。
        end: 最后一根可用于结算的 bar 时间，ISO datetime，包含。
        periods: 前瞻根数。
        models: ``predict()`` 引用的冻结模型快照，键为模型 id。

    Returns:
        包含完整图表序列的因子结果；单个表达式失败只影响自身。

    Raises:
        ResearchInputError: 标的、区间或数据集选择错误。
        Exception: 数据传输等基础设施错误原样抛出。
    """
    bar_interval = Interval(interval)
    window = {
        "start": datetime.fromisoformat(start),
        "end": floor_time(datetime.fromisoformat(end), bar_interval),
    }
    snapshots = _snapshots(models)
    try:
        check_usable(snapshots, bar_interval, window["start"])
        bars = load_backtest_bars(
            instruments,
            bar_interval,
            columns=required_columns(factors, snapshots),
            **window,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise ResearchInputError(f"{type(exc).__name__}: {exc}") from exc
    membership = bars.universe.mask(bars.df) if bars.universe else None
    return [
        asdict(result)
        for result in evaluate_factors(
            add_predictions(bars.df, factors, snapshots, membership),
            factors,
            interval=bar_interval,
            periods=periods,
            membership=membership,
            **window,
        )
    ]


def backtest(
    *,
    strategy_code: str,
    instruments: list[str],
    interval: str,
    start: str,
    end: str,
    models: dict[str, dict],
    factor_periods: list[int],
) -> dict:
    """加载行情、执行策略代码并回测；落库由编排方完成。

    Args:
        strategy_code: 模型写的策略源码。
        instruments: 固定标的清单或只含一个动态池名的列表。
        interval: K 线周期。
        start: 回测起点，ISO datetime，包含。
        end: 回测终点，ISO datetime，包含。
        models: ``predict()`` 引用的冻结模型快照，键为模型 id。
        factor_periods: 检验策略因子用的前瞻根数。

    Returns:
        策略因子及其检验结果、统计、按日权益与成交（超出上限只含前若干笔）。回测不加载
        终点之后的行情，最后 ``max(factor_periods)`` 根不进检验样本。

    Raises:
        ResearchInputError: 策略代码、参数或数据集错误，附 traceback 尾部供模型修复。
        Exception: 数据传输等基础设施错误原样抛出。
    """
    bar_interval = Interval(interval)
    begin = datetime.fromisoformat(start)
    snapshots = _snapshots(models)
    try:
        strategy = StrategySource(strategy_code)
    except Exception as exc:
        raise _code_error(exc) from exc
    # 数据加载按存储层的错误契约分流：参数/数据集错误交给模型改，存储故障原样抛
    try:
        check_usable(snapshots, bar_interval, begin)
        bars = load_backtest_bars(
            instruments,
            bar_interval,
            start=begin,
            end=datetime.fromisoformat(end),
            columns=required_columns(strategy.factors, snapshots),
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise _code_error(exc) from exc
    try:
        grid = MarketGrid(bars, instruments, bar_interval, strategy.factors, snapshots)
        engine = BacktestEngine(grid, strategy, start=begin)
        engine.run()
    except Exception as exc:
        # 这一段跑的是模型自己写的策略代码，traceback 就是它要的修复线索
        raise _code_error(exc) from exc
    equity, trades = _result_rows(engine)
    return {
        "factors": strategy.factors,
        # 网格已把因子算成 frame 里的同名列，按列名检验：不重算表达式和模型评分
        "factor_results": [
            {**asdict(result), "expression": strategy.factors[result.name]}
            for result in evaluate_factors(
                grid.frame,
                {name: name for name in strategy.factors},
                start=begin,
                end=datetime.fromisoformat(end),
                interval=bar_interval,
                periods=factor_periods,
                membership=grid.membership,
            )
        ],
        # 摩擦成本是回测条件而非引擎统计：随 stats 落库，回测之间才能对比
        "stats": {**engine.stats, "friction_rate": engine.friction_rate},
        "equity": equity,
        "trades": trades,
    }


def _result_rows(engine: BacktestEngine) -> tuple[list[dict], list[dict]]:
    """把按日权益与成交转成可入库的行；时间戳一律按 UTC 毫秒。"""
    equity = [
        {
            "t": int(
                datetime(
                    row["date"].year, row["date"].month, row["date"].day, tzinfo=UTC
                ).timestamp()
                * 1000
            ),
            "balance": row["balance"],
            "long": row["long"],
            "short": row["short"],
            "fees": row["fees"],
            "funding": row["funding"],
            "benchmark": row["benchmark"],
        }
        for row in engine.daily_df.iter_rows(named=True)
    ]
    # 引擎里是 naive UTC；不附 UTC 直接 timestamp() 会按宿主本地时区解释
    trades = [
        {
            "datetime": int(t.datetime.replace(tzinfo=UTC).timestamp() * 1000),
            "instrumentId": t.instrument_id,
            "side": t.side.value,
            "offset": t.offset.value,
            "price": float(t.price),
            "volume": float(t.quantity),
            # 平仓部分按持仓均价实现的价格盈亏，不含手续费；纯开仓为 0
            "profit": float(t.profit),
        }
        for t in engine.trades[:_MAX_RETURNED_TRADES]
    ]
    return equity, trades


def _snapshots(models: dict[str, dict]) -> dict[str, ModelSnapshot]:
    return {
        model_id: ModelSnapshot.model_validate(snapshot)
        for model_id, snapshot in models.items()
    }


def _code_error(exc: Exception) -> ResearchInputError:
    """只留最后一层异常和策略源码的栈帧：沙箱和引擎的栈帧模型改不了，原因链多是平台
    逐层包装、同一句话的重复。"""
    trace = traceback.TracebackException.from_exception(exc)
    trace.stack[:] = [f for f in trace.stack if f.filename == StrategySource.FILENAME]
    lines = "".join(trace.format(chain=False)).splitlines()
    return ResearchInputError("\n".join(lines[-_ERROR_TAIL_LINES:]))


def run_job(request_path: str, result_path: str) -> None:
    """执行研究请求；失败由 E2B Execution.error 传回，不伪造结果文件。

    Args:
        request_path: 含 task 和 parameters 的 JSON 文件。
        result_path: 完整 JSON 产物路径。
    """
    request = json.loads(Path(request_path).read_text())
    if request["task"] == "train_model":
        from apilot.factor.training import train_model

        result = train_model(**request["parameters"])
    elif request["task"] == "factor_test":
        result = factor_test(**request["parameters"])
    elif request["task"] == "backtest":
        result = backtest(**request["parameters"])
    else:
        raise ValueError(f"unknown research task: {request['task']}")
    Path(result_path).write_text(json.dumps(result, allow_nan=False))
