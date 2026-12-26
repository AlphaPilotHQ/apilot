"""回测：逐槽回放行情网格，目标组合在信号 bar 的下一根开盘原子成交，自己记账。"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from apilot.constant import (
    DEFAULT_WARMUP_BARS,
    FRICTION_RATE,
    MIN_ORDER_NOTIONAL,
    Interval,
    Offset,
    Side,
)
from apilot.datafeed.bars import (
    CASH_COLUMNS,
    Bars,
    dividend_flows,
    funding_flows,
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
        instruments: 同 ``load_bars``。
        interval: K 线周期（目标回测粒度）。
        start: 正式回测起点（含）。
        end: 正式回测终点（含）。
        columns: OHLCV 之外还要加载的登记列，传策略因子用到的
            （``required_columns``）；``CASH_COLUMNS`` 总会加载，用来结算持仓。

    Raises:
        ValueError: 没有来源能提供该标的与粒度、数据起点晚于 ``start``、
            open 或 close 不是正的有限数。
    """
    bars = load_bars_window(
        instruments,
        interval,
        start=start,
        end=end,
        warmup_bars=DEFAULT_WARMUP_BARS,
        columns=[*columns, *CASH_COLUMNS],
    )
    # 成交用 open、估值用 close，NaN 会让权益静默变成 NaN
    for name in ("open", "close"):
        price = bars.frame[name]
        if price.null_count() or not (price.is_finite() & (price > 0)).all():
            raise ValueError(f"{name} of {instruments} must be positive and finite")
    return bars


class BacktestEngine:
    """回测引擎：持有模拟账本（现金、持仓、成交），逐槽回放网格并出统计。

    当前 bar 收盘产生信号，目标组合在下一根 bar 的 ``open`` 原子成交：收盘价算进了信号，
    看到它的时候已经买不到了，股票要等到下个交易日。末根的信号不成交。估值用 close。
    退市由来源判定（series 在回放末根之前停更），该标的在最后一根 bar 强平并移出
    截面。开盘和收盘时仓位的钱不够就强平，见 ``_liquidate``。

    Attributes:
        positions: 未平仓标的的净持仓，空为负；平掉的标的不留键。
        trades: 全部成交。
        daily_df: ``run`` 之后的按日结果。
        stats: ``run`` 之后的统计。
    """

    def __init__(
        self,
        grid: MarketGrid,
        strategy: StrategySource | type[Strategy] | None,
        *,
        start: datetime,
        capital: float = 10_000.0,
        size: float = 0.00001,
        friction_rate: float = FRICTION_RATE,
    ) -> None:
        """
        Args:
            grid: 行情网格，``start`` 之前的槽位只作预热历史。
            strategy: 策略源码或策略类，见 ``run_bar``；只结算、不决策时（``forward``）为 None。
            start: 正式回测起点（含）。
            capital: 本金。
            size: 数量步长。默认取极小值 ≈「不做手数取整」：未显式配置精度时，
                不应把正常小数手数吞成 0。
            friction_rate: 每笔成交按名义额扣的摩擦成本（手续费与滑点的合计估计，
                单边），一进一出扣两次；回测按 open 零滑点成交。

        Raises:
            ValueError: bars 缺开盘价、资金费或分红列，或有标的没给杠杆。平台加载的都齐全，自带数据的
                人漏了，原本要到回放时才报 polars 的缺列和 KeyError。
        """
        needed = ("open", *CASH_COLUMNS)
        if missing := [c for c in needed if c not in grid.frame.columns]:
            raise ValueError(
                f"bars have no {', '.join(missing)}: add the column; funding and "
                "dividends are null where an instrument has none"
            )
        if unlevered := sorted(set(grid.instrument_ids) - grid.leverage.keys()):
            raise ValueError(
                f"no leverage for {', '.join(unlevered)}: give Bars "
                "leverage={instrument_id: ...}, 1 for spot and A-shares"
            )
        self.grid = grid
        self.strategy = strategy
        self.start = start
        self.capital = float(capital)
        self.friction_rate = float(friction_rate)
        self._steps = dict.fromkeys(grid.instrument_ids, float(size))
        self._min_notional = dict.fromkeys(grid.instrument_ids, MIN_ORDER_NOTIONAL)

        self.cash = self.capital
        # 手续费、资金费、分红对权益的累计贡献，付出为负
        self.fee_pnl = 0.0
        self.funding_pnl = 0.0
        self.dividend_pnl = 0.0
        self.positions: dict[str, float] = {}
        # 持仓加权开仓均价（用于计算单笔交易 profit）
        self._pos_cost: defaultdict[str, float] = defaultdict(float)
        # 上次调仓时各标的的价格：那一刻杠杆 1 的腿各押满名义，剩下的权益归全仓
        self._marks: dict[str, float] = {}
        # 上一根收盘时策略声明、等下一根开盘成交的目标权重；没调仓为 None
        self._pending: dict[str, float] | None = None
        self._funding = funding_flows(
            grid.panel, grid.frame, grid.read("close"), grid.interval.step
        )
        self._dividends = dividend_flows(grid.panel, grid.frame)
        self.trades: list[TradeData] = []
        self._liquidations = 0
        self.daily_df: pl.DataFrame | None = None
        self.stats: dict = {}

    def run(self) -> None:
        """回放 ``start`` 起的每个时间槽并算出统计；之前的槽位只作预热历史。"""
        grid = self.grid
        first = bisect_left(grid.dts, self.start)
        benchmark = grid.benchmark(first)
        # 每根 bar 结算后的（时点, 权益, 多头敞口, 空头敞口, 累计手续费, 累计资金费,
        # 累计分红, 基准净值）
        marks: list[
            tuple[
                datetime, float, float | None, float | None, float, float, float, float
            ]
        ] = []
        for slot in range(first, len(grid.dts)):
            now, prices = grid.dts[slot], grid.prices(slot)
            self.settle(slot)
            bars = grid.bars_at(slot)
            self._pending = run_bar(self.strategy, grid, slot, bars, self.positions)
            if self._pending is not None:
                self._require_margin(self._pending)
            self.close_delisted(slot)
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
                    self.dividend_pnl,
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
                "dividends": pl.Float64,
                "benchmark": pl.Float64,
            },
            orient="row",
        )
        # 权益与累计收付取当日最后一根 bar 之后的账户状态；敞口取当日各 bar 的平均，
        # 日内开平的仓位才不会被收盘快照漏掉
        self.daily_df = by_bar.group_by(
            pl.col("datetime").dt.date().alias("date"), maintain_order=True
        ).agg(
            pl.col("long", "short").mean(),
            pl.col("balance", "fees", "funding", "dividends", "benchmark").last(),
        )
        self.stats = calculate_statistics(
            by_bar, capital=self.capital, trades=self.trades
        )
        self.stats["liquidations"] = self._liquidations

    def settle(self, slot: int) -> None:
        """走一根 bar、不回调策略：开盘按上一根收盘时定的目标权重成交，再结资金费，收盘看强平。"""
        grid = self.grid
        now, prices, opens = grid.dts[slot], grid.prices(slot), grid.opens(slot)
        # 除息在开盘前，分红归上一根就持有的仓位；资金费在盘中结，归调仓后的仓位
        self.dividend_pnl += self._collect(self._dividends[slot])
        # 开盘跳空亏穿的仓位先强平，不能让调仓按正常平仓把亏损记到别的钱上
        self._liquidate(opens, now)
        if self._pending is not None:
            targets, _ = plan_positions(
                # 去掉不在截面里的：上一根收盘后退市的，和权重写 0 的无关标的
                {i: w for i, w in self._pending.items() if opens.get(i)},
                self.positions,
                opens,
                self._equity(opens),
                self._steps,
                grid.leverage,
                self._min_notional,
            )
            self._fill_targets(targets, opens, now)
            self._marks = opens
            self._pending = None
        self.funding_pnl += self._collect(self._funding[slot])
        self._liquidate(prices, now)

    def close_delisted(self, slot: int) -> None:
        """在它的最后一根 bar 收盘后，按收盘价平掉退市标的。"""
        now, prices = self.grid.dts[slot], self.grid.prices(slot)
        for instrument_id in self.grid.delist_slots.get(slot, ()):
            if pos := self.positions.get(instrument_id):
                self._record_fill(instrument_id, prices[instrument_id], -pos, now)

    def resume(
        self,
        slot: int,
        positions: dict[str, dict[str, float]],
        targets: dict[str, float] | None,
    ) -> None:
        """接上 ``slot`` 收盘时停下的账本，见 ``snapshot``；现金由 ``capital`` 给。

        拆股后整段历史折算过，数量按那根 bar 现在的收盘价换。停下之后才知道 ``slot`` 是它最后
        一根的（退市），按停下时的价平掉。
        """
        grid = self.grid
        prices = grid.prices(slot)
        alive = grid.present[min(slot + 1, len(grid.dts) - 1)]
        for instrument_id, held in positions.items():
            column = grid.columns.get(instrument_id)
            gone = column is None or not alive[column]
            price = held["price"] if gone else prices[instrument_id]
            pos = held["value"] / price
            self.positions[instrument_id] = pos
            self._pos_cost[instrument_id] = held["cost"] * price / held["price"]
            self._marks[instrument_id] = held["mark"] * price / held["price"]
            if gone:
                self._record_fill(instrument_id, price, -pos, grid.dts[slot])
        self._pending = targets

    def snapshot(self) -> dict:
        """最后一根收盘后的账本，能存成 JSON；仓位按金额和价格记，见 ``resume``。"""
        prices = self.grid.prices(len(self.grid.dts) - 1)
        return {
            "cash": self.cash,
            "positions": {
                instrument_id: {
                    "value": pos * prices[instrument_id],
                    "price": prices[instrument_id],
                    "mark": self._marks[instrument_id],
                    "cost": self._pos_cost[instrument_id],
                }
                for instrument_id, pos in self.positions.items()
            },
        }

    def equity(self, slot: int) -> float:
        """``slot`` 收盘时的权益。"""
        return self._equity(self.grid.prices(slot))

    def _equity(self, prices: dict[str, float]) -> float:
        """权益 = 现金 + 持仓按 ``prices`` 的市值，空头市值为负。"""
        return self.cash + sum(
            pos * prices[instrument_id] for instrument_id, pos in self.positions.items()
        )

    def _collect(self, flows: np.ndarray) -> float:
        """把持仓在这一槽产生的现金收进账本，返回收了多少。

        Args:
            flows: 每单位持仓的现金，按 ``grid.columns`` 取列。
        """
        columns = self.grid.columns
        received = sum(
            pos * float(flows[columns[iid]]) for iid, pos in self.positions.items()
        )
        self.cash += received
        return received

    def _require_margin(self, weights: dict[str, float]) -> None:
        """回测里保证金不够直接报错，策略作者当场改权重。

        实盘同样的情况由 ``plan_positions`` 把加仓缩小：那多半是交易所改了挂牌，整次不调
        仓比少开几条腿糟。``weights`` 已过 ``check_weights``，非零的腿都在网格里。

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
        押的钱。全仓仓位是杠杆大于 1 的腿，合用一份钱：不够维持保证金（名义 /
        (2 × 杠杆)）就全部平掉，平完剩下的留在账户里。亏穿的部分由交易所承担。只看
        open 和 close：bar 内碰过强平线、收盘又回来的不算。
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
        """按 ``prices`` 原子切到完整目标仓位。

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
