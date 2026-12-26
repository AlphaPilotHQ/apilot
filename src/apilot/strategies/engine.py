"""回测与实盘共用的策略内核：行情网格、单根 bar 的策略回调、权重到目标仓位的换算。

回测（``backtest.py``）与实盘（``live.py``）必须让同一份策略代码看到完全相同的世界：
截面里有哪些标的、缺数据时补什么、历史怎么读、权重怎么换成仓位，只允许有一份实现，
都在这里。两边各自只负责数据来源（历史回放 / 交易所拉取）、账户状态（模拟账本 /
交易所真值）与目标出口（回测原子成交 / 实盘把权重交给下单的一方）。

策略源码每根 bar 从头执行一遍（``StrategySource``）：模块、类、实例都是新的，回调
结束即丢弃。所有跨 bar 的状态（行情历史、仓位、预算）都在策略之外，策略通过
get_values / get_pos 读取。实盘每轮轮询本来就是新沙箱、重新执行源码，回测走同一个
入口，有状态的策略在回测里就会暴露，不会等到实盘才静默失效。

行情以列存放：bar 长表的每列一个数组，再用一张 [时间槽, 标的] 的行号索引（``Panel``）
按格取值；只在回调的槽位现建当期截面的 BarData，整段历史不物化成逐 bar 对象。
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from datetime import timedelta
from decimal import Decimal
from math import copysign, floor, isfinite
from typing import TYPE_CHECKING

import numpy as np

from apilot.constant import DEFAULT_WARMUP_BARS, MAX_LEVERAGE, InstrumentKind
from apilot.datafeed.bars import CASH_COLUMNS, FLOW_COLUMNS, Panel
from apilot.factor.dsl import calculate_expressions, lookback
from apilot.factor.expression import required_columns, validate_factors
from apilot.factor.prediction import add_predictions
from apilot.models import BarData

if TYPE_CHECKING:
    from apilot.constant import Interval
    from apilot.datafeed.bars import Bars
    from apilot.factor.model import ModelSnapshot
    from apilot.strategies.strategy import Strategy, StrategySource

logger = logging.getLogger(__name__)

# 净仓浮点比较容差。
_POS_EPS: float = 1e-12

STOCK_SUFFIX = f"-{InstrumentKind.STOCK}"
#: A 股融券受限，是市场本身的规则；美股可以做空，实盘换成 xyz 永续
_LONG_ONLY = (f"-{InstrumentKind.SPOT}", f"-CNY{STOCK_SUFFIX}")


def floor_to(value: float, step: float) -> float:
    """按十进制把 value 向下取整到 step 的整数倍。"""
    return float(floor(Decimal(str(value)) / Decimal(str(step))) * Decimal(str(step)))


class MarketGrid:
    """只读的行情网格：构造时算好策略因子，按 [时间槽, 标的] 读 bar 长表。

    因子按各标的自己的 bar 序列计算：数据洞不占槽位，沿价补齐的槽位沿用上一根的
    因子值。某槽位缺 bar 的标的沿用上一根（成交类列为 0，记 ``is_stale``）；上市前
    与退市后的槽位不进截面。回测与实盘都从这里读，因子与截面口径只有这一份。

    Attributes:
        frame: bar 长表，已拼上因子列。
        instrument_ids: 网格的列，也是截面里标的的顺序：动态池是窗口里出现过的全部
            标的，固定列表按请求的顺序。
        interval: K 线周期。
        universe: 动态池的每日成分；固定列表为 None。
        leverage: 标的 → 开仓用的杠杆：一条腿押的保证金 = 名义 / 杠杆。
        dts: 时间轴：至少一个标的有 bar 的时刻，升序。股票的周末、节假日没有槽位，
            get_values 往回数的是交易时段；单个标的停牌的槽位仍沿用（#3199）。
        delist_slots: 退市标的最后一根 bar 所在的槽位 → 标的。
        panel: ``frame`` 的行号索引，列与 ``instrument_ids`` 同序。
        present: [时间槽, 标的] 是否已上市且未退市。
        membership: 与 ``frame`` 同序的成分掩码，算因子和检验因子用；固定列表或没有
            因子时为 None。
        lookbacks: 因子 → 它在当前 bar 之前要读的根数；行情列不在里面，回看为 0。
    """

    def __init__(
        self,
        bars: Bars,
        instruments: list[str],
        interval: Interval,
        factors: Mapping[str, str],
        models: Mapping[str, ModelSnapshot] | None = None,
    ) -> None:
        """
        Args:
            bars: 已加载的 bar，含预热历史。
            instruments: 同 ``load_bars``。
            interval: K 线周期。
            factors: 策略声明的 ``{因子名: DSL 表达式}``。
            models: 因子里 ``predict()`` 引用的冻结模型，调用方按权限取出。

        Raises:
            ValueError: 因子名非法或与行情列冲突、表达式非法、引用了没加载的列、模型或
                未来的 bar，回看超过 DEFAULT_WARMUP_BARS；bar 时间不在 ``interval``
                网格上。
        """
        self.interval = interval
        self.universe = bars.universe
        self.leverage = bars.leverage
        self.instrument_ids: list[str] = (
            bars.frame["instrument_id"].unique().sort().to_list()
            if self.universe
            else instruments
        )
        frame = bars.frame
        self.membership = None
        self.lookbacks: dict[str, int] = {}
        if factors:
            validate_factors(factors)
            self.membership = self.universe.mask(frame) if self.universe else None
            values = calculate_expressions(
                add_predictions(frame, factors, models or {}, self.membership),
                factors,
                membership=self.membership,
            )
            frame = frame.hstack(values.drop("datetime", "instrument_id"))
            # 表达式自己的回看算的时候已查过；模型评分的回看要加上它特征的回看
            scores = {
                model_id: max(map(lookback, model.features.values()))
                for model_id, model in (models or {}).items()
            }
            self.lookbacks = {name: lookback(f, scores) for name, f in factors.items()}
            for name in factors:
                self._check_history(name, 1)
        self.frame = frame

        first = frame["datetime"].min()
        offsets = (frame["datetime"] - first).dt.total_microseconds()
        step_us = interval.step // timedelta(microseconds=1)
        off_grid = frame.filter(offsets % step_us != 0)
        if not off_grid.is_empty():
            raise ValueError(
                f"bar at {off_grid['datetime'].min()} is not on the "
                f"{interval.value} grid starting {first}"
            )
        self.panel = Panel.of(frame, self.instrument_ids)
        self.dts = self.panel.dts.to_list()
        self._index = {iid: j for j, iid in enumerate(self.instrument_ids)}
        row = self.panel.row
        # 每个标的在截面里的最后一个槽位：只有来源判定退市、且末根在回放末根之前的才算退市
        last = np.full(len(self._index), len(self.dts) - 1)
        self.delist_slots: dict[int, list[str]] = {}
        for iid, ts in bars.delisted_at.items():
            if ts < self.dts[-1]:
                j = self._index[iid]
                last[j] = self.panel.slot[row[-1, j]]
                self.delist_slots.setdefault(int(last[j]), []).append(iid)
        self.present = (row >= 0) & (np.arange(len(self.dts))[:, None] <= last)
        # 策略能读的列与实盘加载的一致：回测为结算总会加载 CASH_COLUMNS，没有
        # 因子用到就不给读
        hidden = {"datetime", "instrument_id", *CASH_COLUMNS}.difference(
            required_columns(factors, models)
        )
        self._values = {
            name: frame[name].to_numpy().astype(float, copy=False)
            for name in frame.columns
            if name not in hidden
        }

    def read(
        self,
        name: str,
        slots: int | slice = slice(None),
        cols: int | slice = slice(None),
    ) -> np.ndarray:
        """``name`` 列在 [slots, cols] 的值：缺 bar 的槽位沿用上一根（成交类列为 0），
        不在截面里的为 NaN。"""
        values = self.panel.carried(
            self._values[name], slots, cols, flow=name in FLOW_COLUMNS
        )
        values[~self.present[slots, cols]] = np.nan
        return values

    def benchmark(self, first: int) -> np.ndarray:
        """等权只做多的基准净值。从 first 的收盘价建仓，每槽再平衡，计分红，不计交易成本
        和资金费。"""
        nav = np.ones(len(self.dts))
        if first >= len(nav) - 1:
            return nav
        close = self.read("close")
        # 每单位的价值：收盘价加上这一槽分到的红
        worth = self.panel.carried(self.frame["cash_dividend"].to_numpy(), flow=True)
        np.nan_to_num(worth, copy=False)
        worth += close
        # 每段按上一槽的成分算：当期涨跌算完才换成分
        held = self.present[first:-1]
        if self.universe:
            members = np.array(
                [
                    [iid in members for iid in self.instrument_ids]
                    for members in map(self.universe.at, self.dts)
                ]
            )
            held = held & members[first:-1]
        growth = np.where(held, worth[first + 1 :] / close[first:-1], np.nan)
        # 退市后无报价的标的不计；没有任何成分的一段收益记 0。
        counted = np.isfinite(growth)
        steps = np.where(
            counted.any(axis=1),
            np.nansum(growth, axis=1) / np.maximum(counted.sum(axis=1), 1),
            1.0,
        )
        nav[first + 1 :] = np.cumprod(steps)
        return nav

    def bars_at(self, slot: int) -> dict[str, BarData]:
        """``slot`` 的截面：只含当期在市、且在池子成分里的标的。

        BarData 每次现建：策略改动它不影响估值与成交。
        """
        members = self.universe.at(self.dts[slot]) if self.universe else None
        # 整行转成 Python 值再按标的取，避免逐格读 numpy 标量
        columns = {name: self.read(name, slot).tolist() for name in self._values}
        present, stale = self.present[slot].tolist(), self.panel.stale[slot].tolist()
        return {
            iid: BarData(
                datetime=self.dts[slot],
                instrument_id=iid,
                is_stale=stale[j],
                fields={name: values[j] for name, values in columns.items()},
            )
            for iid, j in self._index.items()
            if present[j] and (members is None or iid in members)
        }

    def get_values(
        self, slot: int, field_name: str, count: int, instrument_id: str
    ) -> np.ndarray:
        """读取到 ``slot`` 为止最近 count 个时间槽的数值；历史不足的位置为 NaN。

        Raises:
            ValueError: 最老的值连同它的回看超出 DEFAULT_WARMUP_BARS（见 ``_check_history``）。
            KeyError: bar 上没有 ``field_name``：名字写错，或没有因子用到这一列。
        """
        self._check_history(field_name, count)
        result = np.full(count, np.nan)
        j = self._index.get(instrument_id)
        if j is not None:
            window = self.read(field_name, slice(max(slot + 1 - count, 0), slot + 1), j)
            result[count - len(window) :] = window
        return result

    def _check_history(self, name: str, count: int) -> None:
        """读 ``name`` 最近 count 个值要的历史装得进 DEFAULT_WARMUP_BARS 根。

        实盘只加载决策 bar 和它之前这么多根，装不下的值实盘窗口不全、回测是全的，
        同一根 bar 两边会静默算出不同的数。

        Raises:
            ValueError: 装不下。
        """
        own = self.lookbacks.get(name, 0)
        if (bars := count - 1 + own) > DEFAULT_WARMUP_BARS:
            raise ValueError(
                f"{name!r} looks back {own} bars; reading {count} value(s) of it "
                f"reaches {bars} bars before the current one, more than the "
                f"{DEFAULT_WARMUP_BARS} a live run loads"
            )

    def prices(self, slot: int) -> dict[str, float]:
        """各标的在 ``slot`` 的估值价（沿价补齐后的 close）；不在截面里的为 0。"""
        return self._by_id(self.read("close", slot))

    def opens(self, slot: int) -> dict[str, float]:
        """各标的在 ``slot`` 开盘时的成交价：这一槽没有 bar 的沿用上一根的 close；不在截面
        里的为 0。"""
        stale = self.panel.stale[slot]
        return self._by_id(
            np.where(stale, self.read("close", slot), self.read("open", slot))
        )

    def _by_id(self, prices: np.ndarray) -> dict[str, float]:
        return {
            iid: price if price == price else 0.0
            for iid, price in zip(self.instrument_ids, prices.tolist(), strict=True)
        }


class BarContext:
    """策略实例在一根 bar 里的全部依赖：读历史与仓位，收下一次目标权重。

    Attributes:
        weights: 策略在这次 on_data 里声明的完整目标权重；没调仓为 None。
    """

    def __init__(
        self,
        grid: MarketGrid,
        slot: int,
        bars: Collection[str],
        positions: Mapping[str, float],
    ) -> None:
        self._grid = grid
        self._slot = slot
        # 回调之前就定下：策略往 bars 里加标的，不能让它变成可开仓的
        self._tradable = frozenset(bars)
        self._positions = positions
        self.weights: dict[str, float] | None = None

    def rebalance(self, weights: dict[str, float]) -> None:
        """校验并收下完整目标权重，回调结束后由回测或实盘换成仓位。

        Raises:
            ValueError: 同 ``check_weights``；同一次 on_data 内第二次调用。
        """
        targets = check_weights(weights, self._tradable)
        if self.weights is not None:
            raise ValueError(
                "rebalance called twice in one on_data: build the complete "
                "weights dict first and call rebalance once"
            )
        self.weights = targets

    def get_pos(self, instrument_id: str) -> float:
        """当前净持仓，空为负。"""
        return float(self._positions.get(instrument_id, 0.0))

    def get_values(self, field_name: str, count: int, instrument_id: str) -> np.ndarray:
        """读取最近 count 个时间槽的数值，见 ``MarketGrid.get_values``。"""
        return self._grid.get_values(self._slot, field_name, count, instrument_id)


def run_bar(
    strategy: StrategySource | type[Strategy],
    grid: MarketGrid,
    slot: int,
    bars: dict[str, BarData],
    positions: Mapping[str, float],
) -> dict[str, float] | None:
    """在 ``slot`` 回调策略一次；截面为空不回调。

    Args:
        strategy: 策略源码，这一根从头执行一遍。测试可以直接传策略类，类在各根 bar
            之间是同一个。
        grid: 行情网格，策略从中读历史。
        slot: 当前时间槽。
        bars: ``grid.bars_at(slot)``。
        positions: 各标的净持仓，空为负。

    Returns:
        策略声明的目标权重（名义 / 权益）；这一根没调仓为 None。
    """
    if not bars:
        return None
    context = BarContext(grid, slot, bars, positions)
    strategy._invoke(context, bars)
    return context.weights


def check_weights(
    weights: Mapping[str, float], tradable: Collection[str]
) -> dict[str, float]:
    """校验一次调仓的完整目标权重，回测与实盘同一口径。

    策略调 ``rebalance`` 时查一遍；实盘的权重出自沙箱里的策略代码，下单的一方换成仓位前
    再查一遍。

    Args:
        weights: ``{instrument_id: 名义 / 权益}``，负数做空。
        tradable: 当期截面里的标的；非零目标只能落在其中，池外旧仓仍可平掉。

    Raises:
        ValueError: 权重非有限数；做空现货或 A 股；非零目标不在 ``tradable`` 里；总仓位
            超过 ``MAX_LEVERAGE`` 倍权益。
    """
    targets: dict[str, float] = {}
    for instrument_id, w in weights.items():
        instrument_id, w = str(instrument_id), float(w)
        if not isfinite(w):
            raise ValueError(f"rebalance weight must be finite: {instrument_id}={w!r}")
        if w < 0 and instrument_id.endswith(_LONG_ONLY):
            raise ValueError(f"spot and A-shares are long only: {instrument_id}={w!r}")
        if w != 0.0 and instrument_id not in tradable:
            raise ValueError(
                f"rebalance target {instrument_id!r} is not in bars: use the instrument "
                "ids from bars (e.g. BTC-USDC-PERP), not bare coin names; an id "
                "is also absent before listing and once delisted"
            )
        targets[instrument_id] = w
    gross = sum(abs(w) for w in targets.values())
    if gross > MAX_LEVERAGE + 1e-9:
        raise ValueError(
            f"rebalance weights sum to {gross:.4f} of equity, more than "
            f"{MAX_LEVERAGE}: a weight is notional / equity"
        )
    return targets


def plan_positions(
    weights: Mapping[str, float],
    positions: Mapping[str, float],
    prices: Mapping[str, float],
    equity: float,
    steps: Mapping[str, float],
    leverage: Mapping[str, int],
    min_notional: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """把目标权重换成调仓后的仓位，回测与实盘同一口径。

    仓位名义 = 权重 × 权益，现货与永续同一口径。全量语义：持仓中不在 ``weights``
    里的标的目标为 0。与交易所执行同一个顺序，先减后加：每条腿先减到目标（反手与
    目标为 0 是全平），减完剩下的权益再分给要加仓的腿，不够就等比例缩小，加仓因此
    不会让押的保证金（名义 / 杠杆）超过权益。不到最小下单额的减仓与加仓不做，全平不受限。

    Args:
        weights: 过了 ``check_weights`` 的 ``{instrument_id: 名义 / 权益}``，负数做空。
        positions: 各标的当前净持仓，空为负。
        prices: 各标的的成交价。
        equity: 账户权益。
        steps: 各标的的数量步长。
        leverage: 各标的开仓用的杠杆。
        min_notional: 各标的一张调仓单最少的名义额。

    Returns:
        ``(调仓后的仓位, 没调到目标的腿 → 原目标仓位)``。前者含全部持仓与目标涉及的腿，
        没动的腿是现有仓位。

    Raises:
        ValueError: 涉及的腿价格不是正的有限数。
    """
    equity = max(float(equity), 0.0)
    if equity <= 0:
        logger.warning("rebalance 权益为 0，仅处理平仓")

    held = {s for s, p in positions.items() if abs(p) > _POS_EPS}
    targets: dict[str, float] = {}
    planned: dict[str, float] = {}
    # 要加仓的腿 → (价格, 数量步长, 最小下单额)
    adds: dict[str, tuple[float, float, float]] = {}
    # 减完剩下的权益、加仓要用的资金
    free, want = equity, 0.0

    for instrument_id in sorted(set(weights) | held):
        w = weights.get(instrument_id, 0.0)
        pos = float(positions.get(instrument_id, 0.0))
        if w == 0.0 and abs(pos) <= _POS_EPS:
            continue

        price = prices[instrument_id]
        if not isfinite(price) or price <= 0:
            raise ValueError(
                f"rebalance requires a positive finite trade price: "
                f"{instrument_id}={price!r}"
            )

        margin = 1 / leverage[instrument_id]
        size_step = float(steps[instrument_id])
        target = copysign(floor_to(abs(w) * equity / price, size_step), w)
        targets[instrument_id] = target

        # 减：反手与目标为 0 是全平，同向减仓不到最小下单额就不减
        kept = pos if pos * target > 0 else 0.0
        minimum = min_notional[instrument_id]
        if abs(target - kept) * price >= minimum:
            if abs(target) < abs(kept):
                kept = target
            else:
                adds[instrument_id] = (price, size_step, minimum)
                want += abs(target - kept) * price * margin
        planned[instrument_id] = kept
        free -= abs(kept) * price * margin

    # 加：剩下的权益不够分，加仓量等比例缩小，缩到不到最小下单额的不加
    free = max(free, 0.0)
    for instrument_id, (price, size_step, minimum) in adds.items():
        kept, target = planned[instrument_id], targets[instrument_id]
        if want > free * (1 + 1e-9):
            target = copysign(
                floor_to(abs(kept) + abs(target - kept) * free / want, size_step),
                target,
            )
        if abs(target - kept) * price >= minimum:
            planned[instrument_id] = target

    skipped = {
        instrument_id: target
        for instrument_id, target in targets.items()
        if planned[instrument_id] != target
    }
    return planned, skipped
