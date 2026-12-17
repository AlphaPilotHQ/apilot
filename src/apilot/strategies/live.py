"""实盘（轮询模式）：读 OD，在最新一根已收盘 bar 上决策一次。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import polars as pl

from apilot.constant import DEFAULT_WARMUP_BARS, MAX_LEVERAGE, Interval, Side
from apilot.datafeed.bars import (
    Bars,
    bars_span,
    floor_time,
    hyperliquid_coin,
    load_bars,
    to_hyperliquid,
)
from apilot.datafeed.universe import (
    RESEARCH_SUFFIX,
    UNIVERSES,
    US_STOCK_MARKET,
    US_STOCKS,
    Universe,
    xyz_stock,
)
from apilot.factor.expression import required_columns
from apilot.gateway.hyperliquid import Hyperliquid
from apilot.models import Market
from apilot.strategies.engine import (
    MarketGrid,
    plan_positions,
    run_bar,
)

if TYPE_CHECKING:
    from apilot.factor.model import ModelSnapshot
    from apilot.strategies.strategy import Strategy, StrategySource


def universe() -> dict[str, Market]:
    """Hyperliquid 挂牌表 ``{instrument id: Market}``，实盘 instruments 必须都在表里。"""
    # 实盘的标的可以是 HIP-3（xyz）；gateway 默认仅主站
    return Hyperliquid(perp_dexs=["", "xyz"]).universe()


def run_live(
    strategy: StrategySource | type[Strategy],
    *,
    symbol: str,
    interval: str,
    equity: float,
    pos_data: Mapping[str, float] | None = None,
    last_bar_dt: int | None = None,
    idle_weights: Mapping[str, float] | None = None,
    models: Mapping[str, ModelSnapshot] | None = None,
    now: datetime | None = None,
) -> dict:
    """加载决策 bar 与它之前至少 ``DEFAULT_WARMUP_BARS`` 根，再决策一次（见 ``decide``）。

    加载的全部是已收盘的 bar，与回测读同一份 OD、走同一段对齐合成
    （``bars.load_bars``）；采集器还没采到决策 bar 时不决策。

    Args:
        strategy: 策略源码或策略类（见 ``run_bar``）；它的因子用到的登记列随行情一起加载。
        symbol: 预定义池名，或逗号分隔的标的 ID（BTC-USDC-PERP,ETH-USDC-PERP）；
            不在 Hyperliquid 挂牌表里的报错。综合行情的池和标的、美股换成 Hyperliquid
            的（``bars.to_hyperliquid``）去读、去交易，策略代码看到的仍是回测里的 id；
            价格是 Hyperliquid 的合约单位（kPEPE 是 1000 枚 PEPE 的价）。
        interval: K 线周期（``Interval`` 的取值，如 1h / 4h / 1d）。
        equity: 账户净值（USDC total + 现货市值）。
        pos_data: 真实持仓；退出成分的持仓标的仍加载行情，才能平仓。
        last_bar_dt: 上次已处理的 bar 开盘时刻（epoch 毫秒）。
        idle_weights: 策略这一根没调仓时改用的目标权重。
        models: 因子里 ``predict()`` 引用的冻结模型。
        now: 当前时刻（naive UTC），默认取系统时钟；决策 bar 是此前最后一根已收盘的。

    Returns:
        同 ``decide``。

    Raises:
        ValueError: 周期不是 ``Interval`` 的取值；标的不在交易所挂牌表里。
        LookupError: 综合标的或股票在 Hyperliquid 上没有在交易的永续。
        DataNotReadyError: 采集器还没采到决策 bar（下一轮轮询重试）。
    """
    requested = [s.strip() for s in symbol.split(",") if s.strip()]
    instruments = to_hyperliquid(requested)
    bar_interval = Interval(interval)
    markets = universe()
    unknown = [s for s in instruments if s not in markets and s not in UNIVERSES]
    if unknown:
        raise ValueError(f"unknown instruments {unknown}")

    end = floor_time(now or datetime.now(UTC).replace(tzinfo=None), bar_interval)
    bars = load_bars(
        instruments,
        bar_interval,
        start=end - bars_span(bar_interval, DEFAULT_WARMUP_BARS + 1),
        end_exclusive=end,
        columns=required_columns(strategy.factors, models),
        live=True,
        held_instruments=list(pos_data or ()),
    )
    # 实盘按交易所此刻的挂牌表算保证金；OD 里的杠杆是采集时记下的，给回测用
    bars = replace(
        bars, leverage={iid: market.leverage for iid, market in markets.items()}
    )
    # 进出策略的 id 都换成回测里的：策略代码会按 id 读 bar、调仓
    names = _strategy_ids(requested, instruments, bars)

    def rename(ids: Mapping[str, float] | None) -> dict[str, float]:
        return {names.get(iid, iid): v for iid, v in (ids or {}).items()}

    result = decide(
        strategy,
        _renamed(bars, names),
        requested,
        bar_interval,
        rename({iid: float(m.quantity_step) for iid, m in markets.items()}),
        equity=equity,
        pos_data=rename(pos_data),
        last_bar_dt=last_bar_dt,
        idle_weights=rename(idle_weights),
        models=models,
    )
    traded = {name: iid for iid, name in names.items()}
    return {
        **result,
        "signals": [
            {**s, "symbol": traded.get(s["symbol"], s["symbol"])}
            for s in result["signals"]
        ],
        "skipped": [
            {**s, "symbol": traded.get(s["symbol"], s["symbol"])}
            for s in result["skipped"]
        ],
        "pos_data": {traded.get(i, i): q for i, q in result["pos_data"].items()},
        "members": [traded.get(i, i) for i in result["members"]],
    }


def _strategy_ids(
    requested: list[str], instruments: list[str], bars: Bars
) -> dict[str, str]:
    """Hyperliquid 的 id → 策略代码里的 id：实盘换了池的每个成分、点名的每个换了的标的。"""
    if requested[0] not in UNIVERSES:
        return {
            hl: name
            for name, hl in zip(requested, instruments, strict=True)
            if name != hl
        }
    pool = UNIVERSES[requested[0]]
    if pool.live is None:
        return {}
    ids = bars.frame["instrument_id"].unique()
    if pool.series == US_STOCKS:
        # xyz:AAPL-USDC-PERP → AAPL-USD-STOCK
        return {
            iid: US_STOCK_MARKET.instrument(xyz_stock(iid.rsplit("-", 2)[0])[0]).id
            for iid in ids
        }
    return {
        iid: hyperliquid_coin(iid.split("-")[0])[0] + RESEARCH_SUFFIX for iid in ids
    }


def _renamed(bars: Bars, names: Mapping[str, str]) -> Bars:
    """把 ``bars`` 里各处的标的 id 按 ``names`` 换掉。"""
    if not names:
        return bars

    def keyed(values: Mapping[str, object]) -> dict:
        return {names.get(iid, iid): v for iid, v in values.items()}

    return Bars(
        bars.frame.with_columns(pl.col("instrument_id").replace(names)),
        keyed(bars.delisted_at),
        bars.universe
        and Universe(
            {
                day: frozenset(names.get(iid, iid) for iid in ids)
                for day, ids in bars.universe.members.items()
            }
        ),
        keyed(bars.leverage),
    )


def decide(
    strategy: StrategySource | type[Strategy],
    bars: Bars,
    instruments: list[str],
    interval: Interval,
    steps: Mapping[str, float],
    *,
    equity: float,
    pos_data: Mapping[str, float] | None = None,
    last_bar_dt: int | None = None,
    idle_weights: Mapping[str, float] | None = None,
    models: Mapping[str, ModelSnapshot] | None = None,
) -> dict:
    """预热历史，仅在最新一根已收盘、未处理过的 bar 上决策一次。

    停机期间错过的 bar 只用于历史与因子预热，不补发过期决策。

    Args:
        strategy: 策略源码或策略类，见 ``run_bar``。
        bars: 已收盘的 bar，最后一根是决策 bar；带各标的的杠杆。
        instruments: 同 ``load_bars``。
        interval: K 线周期。
        steps: 各标的的数量步长。
        equity: 账户净值（USDC total + 现货市值）。
        pos_data: 上次持仓快照，用于恢复仓位避免重复信号。
        last_bar_dt: 上次已处理的 bar 开盘时刻（epoch 毫秒），用于跳过重复决策。
        idle_weights: 策略这一根没调仓时改用的目标权重（名义 / 权益）；已经不在
            截面里的标的不开。
        models: 因子里 ``predict()`` 引用的冻结模型。

    Returns:
        包含 signals / skipped / pos_data / members / last_bar_dt 的结果字典。signals 是
        每条腿的差额，只给运行日志看：真实差额、部分成交与重试由 ExecutionService 按
        ``pos_data`` 重新计算。skipped 是没调到目标的腿还差的量，格式同 signals。members
        是这根 bar 上策略可选的标的，实盘的等权基准按它换仓。

    Raises:
        ValueError: 一根 bar 都没有。
    """
    if bars.frame.is_empty():
        raise ValueError("no closed bars loaded")
    positions = dict(pos_data or {})
    latest = bars.frame["datetime"].dt.epoch("ms").max()
    if last_bar_dt is not None and latest <= last_bar_dt:
        return {
            "signals": [],
            "skipped": [],
            "pos_data": positions,
            "members": [],
            "last_bar_dt": last_bar_dt,
        }

    grid = MarketGrid(bars, instruments, interval, strategy.factors, models)
    slot = len(grid.dts) - 1
    tradable = grid.bars_at(slot)
    weights = run_bar(strategy, grid, slot, tradable, positions)
    if weights is None and idle_weights:
        # 创建者的仓位随盈亏漂移，名义可以超过总仓位上限；跟单者新开的仓缩回上限
        weights = {s: w for s, w in idle_weights.items() if s in tradable}
        gross = sum(map(abs, weights.values()))
        if gross > MAX_LEVERAGE:
            scale = MAX_LEVERAGE / gross
            weights = {s: w * scale for s, w in weights.items()}

    signals: list[dict[str, str | float]] = []
    skipped: list[dict[str, str | float]] = []
    if weights is not None:
        planned, missed = plan_positions(
            weights,
            positions,
            grid.prices(slot),
            equity,
            steps,
            grid.leverage,
            tradable,
        )
        for instrument_id, target in planned.items():
            delta = target - positions.get(instrument_id, 0.0)
            if abs(delta) > 1e-12:
                signals.append(_signal(instrument_id, delta, steps[instrument_id]))
                positions[instrument_id] = target
        skipped = [
            _signal(
                instrument_id,
                target - positions.get(instrument_id, 0.0),
                steps[instrument_id],
            )
            for instrument_id, target in missed.items()
        ]
    return {
        "signals": signals,
        "skipped": skipped,
        "pos_data": positions,
        "members": list(tradable),
        "last_bar_dt": latest,
    }


def _signal(instrument_id: str, delta: float, step: float) -> dict[str, str | float]:
    """一条腿的差额：方向与按十进制四舍五入到 ``step`` 整数倍的数量，抹掉二进制浮点噪声。"""
    volume = round(Decimal(str(abs(delta))) / Decimal(str(step))) * Decimal(str(step))
    return {
        "symbol": instrument_id,
        "side": (Side.BUY if delta > 0 else Side.SELL).value,
        "volume": float(volume),
    }
