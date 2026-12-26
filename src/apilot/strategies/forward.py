"""不连交易所的运行：没有真账户，成交和记账由回测引擎从上次停下的地方接着算，成交价、费用、分红、
资金费和强平与回测同一份代码。

每根 bar 收盘后两步：先 ``settle_forward`` 结算，再 ``run_live`` 决策，新的目标权重等下一根开盘
成交。结算不碰策略代码：净值要公开给别人看，和策略代码同一个进程里算的话，它能改账。
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import UTC, datetime

from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import CASH_COLUMNS, bars_span, floor_time, load_bars
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid


def settle_forward(
    *, symbol: str, interval: str, state: dict, now: datetime | None = None
) -> dict:
    """把 ``state`` 结算到最后一根已收盘的 bar：第一根开盘按 ``targets`` 成交，之后拿着不动。

    ``state`` 只存金额和当时的价格，不存数量：股票拆股后历史价格整段折算，数量按上次那根 bar
    现在的收盘价重新换。

    Args:
        symbol: 池名，或逗号分隔的标的 id，同回测。
        interval: K 线周期。
        state: ``{"bar", "cash", "positions", "targets"}``：结算到哪一根（开盘时刻，epoch
            毫秒）、现金、``{标的: {value, price, mark, cost}}``（带正负的名义额、收盘价、上次
            调仓时的价格、开仓均价）、那根收盘时策略定的目标权重（没调仓为 None）。
        now: 当前时刻（naive UTC），默认取系统时钟。

    Returns:
        ``{"state", "points", "fills"}``。``state`` 不带 ``targets``，等策略决策后补上。
        ``points`` 每根 bar 一个 ``{"bar", "equity", "benchmark"}``，``benchmark`` 是等权基准
        这一根的涨幅倍数；没有新 bar 时为空。``fills`` 是这几根里的成交。

    Raises:
        ValueError: 标的或周期不合法。
        DataNotReadyError: 采集器还没采到最后一根已收盘的 bar。
    """
    requested = [s.strip() for s in symbol.split(",") if s.strip()]
    bar_interval = Interval(interval)
    last = datetime.fromtimestamp(state["bar"] / 1000, UTC).replace(tzinfo=None)
    bars = load_bars(
        requested,
        bar_interval,
        # 停牌的要往前找到它最后一根，才有价可沿用
        start=last - bars_span(bar_interval, DEFAULT_WARMUP_BARS),
        end_exclusive=floor_time(
            now or datetime.now(UTC).replace(tzinfo=None), bar_interval
        ),
        columns=CASH_COLUMNS,
        live=True,
        held_instruments=state["positions"],
    )
    grid = MarketGrid(bars, requested, bar_interval, {})
    engine = BacktestEngine(grid, None, start=last, capital=state["cash"])
    base = bisect_right(grid.dts, last) - 1
    engine.resume(base, state["positions"], state["targets"])
    benchmark = grid.benchmark(base)
    points = []
    for slot in range(base + 1, len(grid.dts)):
        engine.settle(slot)
        engine.close_delisted(slot)
        points.append(
            {
                "bar": _ms(grid.dts[slot]),
                "equity": engine.equity(slot),
                "benchmark": float(benchmark[slot] / benchmark[slot - 1]),
            }
        )
    return {
        "state": {"bar": _ms(grid.dts[-1]), **engine.snapshot()},
        "points": points,
        "fills": [
            {
                "bar": _ms(trade.datetime),
                "symbol": trade.instrument_id,
                "side": trade.side.value,
                "offset": trade.offset.value,
                "price": float(trade.price),
                "quantity": float(trade.quantity),
            }
            for trade in engine.trades
        ],
    }


def _ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=UTC).timestamp()) * 1000
