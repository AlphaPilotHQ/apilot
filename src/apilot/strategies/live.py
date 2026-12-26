"""实盘（轮询模式）：读 OD，在最新一根已收盘 bar 上决策一次。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import polars as pl

from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import (
    Bars,
    bars_span,
    composite_ids,
    floor_time,
    load_bars,
    load_index,
    to_exchange,
)
from apilot.datafeed.universe import UNIVERSES, Universe
from apilot.factor.expression import required_columns
from apilot.gateway.hyperliquid import Hyperliquid
from apilot.models import Market
from apilot.strategies.engine import MarketGrid, run_bar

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
    venue: str | None = Hyperliquid.venue,
    pos_data: Mapping[str, float] | None = None,
    last_bar_dt: int | None = None,
    models: Mapping[str, ModelSnapshot] | None = None,
    now: datetime | None = None,
) -> dict:
    """加载决策 bar 与它之前至少 ``DEFAULT_WARMUP_BARS`` 根，再决策一次（见 ``decide``）。

    加载的全部是已收盘的 bar，与回测读同一份 OD、走同一段对齐合成
    （``bars.load_bars``）；采集器还没采到决策 bar 时不决策。

    Args:
        strategy: 策略源码或策略类（见 ``run_bar``）；它的因子用到的登记列随行情一起加载。
        symbol: 预定义池名，或逗号分隔的标的 ID（BTC-USDC-PERP,ETH-USDC-PERP）。综合
            行情的池和标的、美股、别家交易所的永续，换成 ``venue`` 这家的
            （``bars.to_exchange``）去读、去交易，策略代码看到的仍是回测里的 id；价格是
            这家的合约单位（Hyperliquid 的 kPEPE 是 1000 枚 PEPE 的价）。
        interval: K 线周期（``Interval`` 的取值，如 1h / 4h / 1d）。
        venue: 在哪家交易所交易，gateway 的 ``venue``；不连交易所的（``forward``）为 None，
            读回测的那些标的。
        pos_data: 真实持仓；退出成分的持仓标的仍加载行情，策略才读得到它。
        last_bar_dt: 上次已处理的 bar 开盘时刻（epoch 毫秒）。
        models: 因子里 ``predict()`` 引用的冻结模型。
        now: 当前时刻（naive UTC），默认取系统时钟；决策 bar 是此前最后一根已收盘的。

    Returns:
        同 ``decide``，标的是 ``venue`` 这家的 id。

    Raises:
        ValueError: 周期不是 ``Interval`` 的取值；标的不在交易所挂牌表里。
        LookupError: 标的在这家没有在交易的永续，或池在这家不能实盘。
        DataNotReadyError: 采集器还没采到决策 bar（下一轮轮询重试）。
    """
    requested = [s.strip() for s in symbol.split(",") if s.strip()]
    instruments = to_exchange(requested, venue) if venue else requested
    bar_interval = Interval(interval)
    # Binance 不问交易所：沙箱在美国，它不服务那里的 IP；没有的标的加载行情时报错
    if venue == Hyperliquid.venue:
        markets = universe()
        if unknown := [
            s for s in instruments if s not in markets and s not in UNIVERSES
        ]:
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
    # 进出策略的 id 都换成回测里的：策略代码会按 id 读 bar、调仓
    if requested[0] not in UNIVERSES:
        names = dict(zip(instruments, requested, strict=True))
    elif instruments != requested:
        composite = composite_ids(venue, load_index())
        names = {iid: composite[iid] for iid in bars.frame["instrument_id"].unique()}
    else:
        names = {}

    result = decide(
        strategy,
        _renamed(bars, names),
        requested,
        bar_interval,
        pos_data={names.get(iid, iid): q for iid, q in (pos_data or {}).items()},
        last_bar_dt=last_bar_dt,
        models=models,
    )
    traded = {name: iid for iid, name in names.items()}
    weights = result["weights"]
    return {
        **result,
        "weights": weights and {traded.get(i, i): w for i, w in weights.items()},
        "members": [traded.get(i, i) for i in result["members"]],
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
    *,
    pos_data: Mapping[str, float] | None = None,
    last_bar_dt: int | None = None,
    models: Mapping[str, ModelSnapshot] | None = None,
) -> dict:
    """预热历史，仅在最新一根已收盘、未处理过的 bar 上回调策略一次。

    停机期间错过的 bar 只用于历史与因子预热，不补发过期决策。权重换成仓位是下单一方的
    事（``execution.orders.plan_targets``）：它按下单那一刻的净值和价格算，这里不碰账户。

    Args:
        strategy: 策略源码或策略类，见 ``run_bar``。
        bars: 已收盘的 bar，最后一根是决策 bar。
        instruments: 同 ``load_bars``。
        interval: K 线周期。
        pos_data: 真实持仓，策略用 ``get_pos`` 读。
        last_bar_dt: 上次已处理的 bar 开盘时刻（epoch 毫秒），用于跳过重复决策。
        models: 因子里 ``predict()`` 引用的冻结模型。

    Returns:
        ``{weights, members, last_bar_dt}``。weights 是策略这一根声明的目标权重（名义 /
        权益），没调仓或没有新 bar 为 None。members 是这根 bar 上策略可选的标的，实盘的
        等权基准按它换仓。last_bar_dt 是决策 bar 的开盘时刻，没有新 bar 时原样返回。

    Raises:
        ValueError: 一根 bar 都没有。
    """
    if bars.frame.is_empty():
        raise ValueError("no closed bars loaded")
    latest = bars.frame["datetime"].dt.epoch("ms").max()
    if last_bar_dt is not None and latest <= last_bar_dt:
        return {"weights": None, "members": [], "last_bar_dt": last_bar_dt}

    grid = MarketGrid(bars, instruments, interval, strategy.factors, models)
    slot = len(grid.dts) - 1
    tradable = grid.bars_at(slot)
    # 回调之前取：策略会改 bars 这个 dict
    members = list(tradable)
    weights = run_bar(strategy, grid, slot, tradable, pos_data or {})
    return {"weights": weights, "members": members, "last_bar_dt": latest}
