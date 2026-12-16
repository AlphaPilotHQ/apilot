"""回测：逐槽回放行情网格，目标组合在信号 bar 的 close 原子成交，自己记账。"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from apilot.constant import DEFAULT_WARMUP_BARS, FRICTION_RATE, Interval, Offset, Side
from apilot.datafeed.bars import (
    FUNDING_COLUMNS,
    Bars,
    funding_shares,
    load_bars_window,
)
from apilot.models import TradeData
from apilot.performance import calculate_statistics
from apilot.strategies.engine import (
    MarketGrid,
    plan_positions,
    run_bar,
)

if TYPE_CHECKING:
    from apilot.strategies.strategy import Strategy, StrategySource


def load_backtest_bars(
    instruments: list[str],
    interval: Interval,
    *,
    start: datetime,
    end: datetime,
    columns: Iterable[str] = (),
) -> Bars:
    """按标的与粒度加载 ``[start, end]`` 的 bar，并在前面多载预热历史。

    ``start`` 之前至少 ``DEFAULT_WARMUP_BARS`` 根只用于预热策略历史
    （``get_values``）与因子，不撮合、不调 ``on_data``、不写入日度结果。

    Args:
        instruments: 标的 id 列表，或只含一个预定义 universe 名称。
        interval: K 线周期（目标回测粒度）。
        start: 正式回测起点（含）。
        end: 正式回测终点（含）。
        columns: OHLCV 之外还要加载的登记列，传策略因子用到的
            （``required_columns``）；资金费率总会加载，用来结算永续持仓。

    Raises:
        ValueError: 没有来源能提供该标的与粒度、数据起点晚于 ``start``、
            close 不是正的有限数。
    """
    bars = load_bars_window(
        instruments,
        interval,
        start=start,
        end=end,
        warmup_bars=DEFAULT_WARMUP_BARS,
        columns=[*columns, *FUNDING_COLUMNS],
    )
    # close 同时用于估值和成交，NaN 会让权益静默变成 NaN
    close = bars.df["close"]
    if close.null_count() or not (close.is_finite() & (close > 0)).all():
        raise ValueError(f"close of {instruments} must be positive and finite")
    return bars


class BacktestEngine:
    """回测引擎：持有模拟账本（现金、持仓、成交），逐槽回放网格并出统计。

    当前 bar 产生信号后，目标组合按该 bar 的 ``close`` 原子成交，估值也用 close。
    退市由来源判定（series 在回放末根之前停更），该标的在最后一根 bar 强平并移出
    截面。仓位的钱不够时按 close 强平，见 ``_liquidate``。

    Attributes:
        positions: 未平仓标的的净持仓，空为负；平掉的标的不留键。
        trades: 全部成交。
        daily_df: ``run`` 之后的按日结果。
        stats: ``run`` 之后的统计。
    """

    def __init__(
        self,
        grid: MarketGrid,
        strategy: StrategySource | type[Strategy],
        *,
        start: datetime,
        capital: float = 10_000.0,
        size: float = 0.00001,
        friction_rate: float = FRICTION_RATE,
    ) -> None:
        """
        Args:
            grid: 行情网格，``start`` 之前的槽位只作预热历史。
            strategy: 策略源码或策略类，见 ``run_bar``。
            start: 正式回测起点（含）。
            capital: 本金。
            size: 数量步长。默认取极小值 ≈「不做手数取整」：未显式配置精度时，
                不应把正常小数手数吞成 0。
            friction_rate: 每笔成交按名义额扣的摩擦成本（手续费与滑点的合计估计，
                单边），一进一出扣两次；回测按 close 零滑点成交。
        """
        self.grid = grid
        self.strategy = strategy
        self.start = start
        self.capital = float(capital)
        self.friction_rate = float(friction_rate)
        self._steps = dict.fromkeys(grid.instrument_ids, float(size))

        self.cash = self.capital
        # 两项成本对权益的累计贡献，付出为负
        self.fee_pnl = 0.0
        self.funding_pnl = 0.0
        self.positions: dict[str, float] = {}
        # 持仓加权开仓均价（用于计算单笔交易 profit）
        self._pos_cost: defaultdict[str, float] = defaultdict(float)
        # 上次调仓时各标的的价格：那一刻杠杆 1 的腿各押满名义，剩下的权益归全仓
        self._marks: dict[str, float] = {}
        self.trades: list[TradeData] = []
        self._liquidations = 0
        self.daily_df: pl.DataFrame | None = None
        self.stats: dict = {}

    def run(self) -> None:
        """回放 ``start`` 起的每个时间槽并算出统计；之前的槽位只作预热历史。"""
        grid = self.grid
        first = bisect_left(grid.dts, self.start)
        benchmark = self._benchmark(first)
        shares = funding_shares(grid.panel, grid.frame)
        # 每根 bar 结算后的（时点, 权益, 多头敞口, 空头敞口, 累计手续费, 累计资金费,
        # 基准净值）
        marks: list[
            tuple[datetime, float, float | None, float | None, float, float, float]
        ] = []
        for slot in range(first, len(grid.dts)):
            now, prices = grid.dts[slot], grid.prices(slot)
            # 槽位内持有的仓位先结资金费、看要不要强平，再回调策略
            self._settle_funding(shares[slot], prices)
            self._liquidate(prices, now)
            bars = grid.bars_at(slot)
            weights = run_bar(self.strategy, grid, slot, bars, self.positions)
            if weights is not None:
                targets, _ = plan_positions(
                    weights,
                    self.positions,
                    prices,
                    self._equity(prices),
                    self._steps,
                    grid.leverage,
                    bars,
                )
                self._require_margin(weights)
                self._fill_targets(targets, prices, now)
                self._marks = prices
            # 退市标的在最后一根 bar 回调之后按它的 close 强平
            for instrument_id in grid.delist_slots.get(slot, ()):
                if pos := self.positions.get(instrument_id):
                    self._record_fill(instrument_id, prices[instrument_id], -pos, now)
            # 敞口 = 多头 / 空头持仓名义占权益之比，空头为负；权益 ≤ 0 时记空
            equity = self._equity(prices)
            notionals = [
                pos * prices[instrument_id]
                for instrument_id, pos in self.positions.items()
            ]
            marks.append(
                (
                    now,
                    equity,
                    sum(n for n in notionals if n > 0) / equity if equity > 0 else None,
                    sum(n for n in notionals if n < 0) / equity if equity > 0 else None,
                    self.fee_pnl,
                    self.funding_pnl,
                    benchmark[slot],
                )
            )
        by_bar = pl.DataFrame(
            marks,
            schema={
                "datetime": pl.Datetime,
                "balance": pl.Float64,
                "long": pl.Float64,
                "short": pl.Float64,
                "fees": pl.Float64,
                "funding": pl.Float64,
                "benchmark": pl.Float64,
            },
            orient="row",
        )
        # 权益与累计成本取当日最后一根 bar 之后的账户状态；敞口取当日各 bar 的平均，
        # 日内开平的仓位才不会被收盘快照漏掉
        self.daily_df = by_bar.group_by(
            pl.col("datetime").dt.date().alias("date"), maintain_order=True
        ).agg(
            pl.col("long", "short").mean(),
            pl.col("balance", "fees", "funding", "benchmark").last(),
        )
        self.stats = calculate_statistics(
            by_bar, capital=self.capital, trades=self.trades
        )
        self.stats["liquidations"] = self._liquidations

    def _benchmark(self, first: int) -> np.ndarray:
        """基准净值：从 ``first`` 槽起等权持有当期的池子成分，逐槽再平衡、不扣成本。

        每段收益是上一槽成分在两槽之间 close 涨跌的均值；退市后没有价格的成分不计，
        一个成分都没有的一段记 0。

        Returns:
            按槽位的净值，``first`` 及之前为 1。
        """
        grid = self.grid
        close = grid.read("close")
        held = grid.present[:-1]
        if grid.universe:
            held = held & np.array(
                [
                    [iid in members for iid in grid.instrument_ids]
                    for members in map(grid.universe.at, grid.dts[:-1])
                ]
            )
        growth = np.where(held, close[1:] / close[:-1], np.nan)
        counted = np.isfinite(growth)
        steps = np.where(
            counted.any(axis=1),
            np.nansum(growth, axis=1) / np.maximum(counted.sum(axis=1), 1),
            1.0,
        )
        return np.r_[np.ones(first + 1), np.cumprod(steps[first:])]

    def _equity(self, prices: dict[str, float]) -> float:
        """权益 = 现金 + 持仓按 ``prices`` 的市值，空头市值为负。"""
        return self.cash + sum(
            pos * prices[instrument_id] for instrument_id, pos in self.positions.items()
        )

    def _settle_funding(self, shares: np.ndarray, prices: dict[str, float]) -> None:
        """结算上一格以来持有的永续仓位：多头付、空头收。

        Args:
            shares: 各标的这一格付的资金费、占名义额（``funding_shares`` 的一行），列与
                ``grid.instrument_ids`` 同序；没有费率的为 NaN。
            prices: 各标的的估值价。
        """
        by_id = dict(zip(self.grid.instrument_ids, shares.tolist(), strict=True))
        for instrument_id, pos in self.positions.items():
            share = by_id[instrument_id]
            if share != share:
                continue
            paid = pos * prices[instrument_id] * share
            self.cash -= paid
            self.funding_pnl -= paid

    def _require_margin(self, weights: dict[str, float]) -> None:
        """回测里保证金不够直接报错，策略作者当场改权重。

        实盘同样的情况由 ``plan_positions`` 把加仓缩小：那多半是交易所改了挂牌，整次不调
        仓比少开几条腿糟。``weights`` 已过 ``plan_positions``，非零的腿都在网格里。

        Raises:
            ValueError: 各腿押的保证金（权益的 ``|weight| / 杠杆``）合计超过权益。
        """
        leverage = {i: self.grid.leverage[i] for i, w in weights.items() if w}
        used = sum(abs(weights[i]) / lev for i, lev in leverage.items())
        if used > 1.0 + 1e-9:
            raise ValueError(
                f"rebalance uses {used:.4f} of equity as margin, more than 1: a "
                "leg uses abs(weight) / leverage of equity, and the lowest leverage "
                f"of these legs is {min(leverage.values())}"
            )

    def _locked(self, instrument_id: str, pos: float, price: float) -> float:
        """锁在一条杠杆 1 的腿（现货、只能逐仓的永续）里的钱。

        每次调仓 ``plan_positions`` 把权益重新分一遍：杠杆 1 的腿各押满当时的名义，剩下的
        归全仓。所以锁住的钱 = 上次调仓时的名义 + 之后的盈亏，多头正好是市值。
        """
        mark = self._marks[instrument_id]
        return abs(pos) * mark + pos * (price - mark)

    def _cross_money(self, prices: dict[str, float]) -> float:
        """全仓仓位能用的钱：权益减去锁在杠杆 1 的腿里的钱。"""
        locked = sum(
            self._locked(instrument_id, pos, prices[instrument_id])
            for instrument_id, pos in self.positions.items()
            if self.grid.leverage[instrument_id] == 1
        )
        return self._equity(prices) - locked

    def _liquidate(self, prices: dict[str, float], now: datetime) -> None:
        """钱不够的仓位按 ``prices`` 强平；各仓的钱各管各的，互不兜底也互不牵连。

        杠杆 1 的腿各是一个小账户：钱亏完（空头涨到上次调仓时的两倍）就平掉，亏损封顶在
        押的钱。全仓仓位是杠杆大于 1 的永续，合用一份钱：不够维持保证金（名义 /
        (2 × 杠杆)）就全部平掉，平完剩下的留在账户里。亏穿的部分由交易所承担。只看
        close：bar 内碰过强平线、收盘又回来的不算。
        """
        leverage = self.grid.leverage
        for instrument_id, pos in list(self.positions.items()):
            if leverage[instrument_id] > 1:
                continue
            money = self._locked(instrument_id, pos, prices[instrument_id])
            if money <= 0:
                self._record_fill(instrument_id, prices[instrument_id], -pos, now)
                self.cash -= money
                self._liquidations += 1
        cross = {
            instrument_id: pos
            for instrument_id, pos in self.positions.items()
            if leverage[instrument_id] > 1
        }
        maintenance = sum(
            abs(pos) * prices[instrument_id] / (2 * leverage[instrument_id])
            for instrument_id, pos in cross.items()
        )
        if not cross or self._cross_money(prices) >= maintenance:
            return
        for instrument_id, pos in cross.items():
            self._record_fill(instrument_id, prices[instrument_id], -pos, now)
        self.cash -= min(self._cross_money(prices), 0.0)
        self._liquidations += 1

    def _fill_targets(
        self, targets: dict[str, float], prices: dict[str, float], now: datetime
    ) -> None:
        """在当前 signal bar 原子切到完整目标仓位。

        ``plan_positions`` 已保证目标含全部持仓、价格有效、不超预算；stale 腿的
        价格是沿价补齐后的 close。反手拆成平旧仓与开新仓两笔，成交记录的开平与
        平仓盈亏才按笔对得上。
        """
        for instrument_id, target in sorted(targets.items()):
            current = self.positions.get(instrument_id, 0.0)
            if abs(target - current) <= 1e-12:
                continue
            price = prices[instrument_id]
            if current and current * target <= 0:
                self._record_fill(instrument_id, price, -current, now)
                current = 0.0
            if target:
                self._record_fill(instrument_id, price, target - current, now)

    def _record_fill(
        self, instrument_id: str, price: float, quantity: float, now: datetime
    ) -> None:
        """按 ``price`` 成交 ``quantity``（买正卖负），现金全额进出并扣摩擦成本。

        调用方已把反手拆成两笔，一笔要么只减仓、要么只开仓或加仓：减仓按持仓均价
        实现盈亏，开仓按成交价更新加权均价。均价与盈亏只用于成交记录。
        """
        pos = self.positions.get(instrument_id, 0.0)
        avg = self._pos_cost[instrument_id]
        offset = Offset.OPEN if pos * quantity >= 0 else Offset.CLOSE
        if offset is Offset.OPEN:
            self._pos_cost[instrument_id] = (pos * avg + quantity * price) / (
                pos + quantity
            )
        pnl = (avg - price) * quantity if offset is Offset.CLOSE else 0.0

        fee = price * abs(quantity) * self.friction_rate
        self.cash -= price * quantity + fee
        self.fee_pnl -= fee
        self.positions[instrument_id] = pos + quantity
        if not self.positions[instrument_id]:
            del self.positions[instrument_id]
        self.trades.append(
            TradeData(
                instrument_id=instrument_id,
                side=Side.BUY if quantity > 0 else Side.SELL,
                price=Decimal(str(price)),
                quantity=Decimal(str(abs(quantity))),
                datetime=now,
                offset=offset,
                profit=Decimal(str(pnl)),
            )
        )
