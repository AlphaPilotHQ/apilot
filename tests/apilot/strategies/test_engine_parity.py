"""回测/实盘一致性合同：同一策略同一数据，截面与 paper 目标逐 bar 相同。

这是共用内核（apilot/strategies/engine.py）的合同测试：回测与实盘只允许在数据
来源和订单出口上不同，策略看到的世界（截面成员、补齐 bar 的时间戳与 is_stale
标记、估值价、声明因子的值）以及据此形成的 paper 持仓必须完全一致。
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.datafeed.universe import Universe
from apilot.models import BarData
from apilot.strategies.live import decide
from apilot.strategies.strategy import Strategy

SYM_A = "AAA-USDC-PERP"
SYM_B = "BBB-USDC-PERP"
START = datetime(2025, 1, 1)
HOURS = 5
# B 在第 3 根（index 2）缺数据：两边都必须以 is_stale bar 补进截面
MISSING = {(SYM_B, 2)}


def _norm(value: object) -> float | None:
    number = float(value)  # type: ignore[arg-type]
    return None if math.isnan(number) else round(number, 10)


class RecordingStrategy(Strategy):
    """记录截面、恢复持仓与下单动作；按行情时间决策。"""

    factors: ClassVar[dict[str, str]] = {"ret1": "close / delay(close, 1) - 1"}
    observed: ClassVar[list[tuple]] = []
    actions: ClassVar[list[tuple]] = []

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.observed.append(
            tuple(
                (
                    s,
                    bars[s].datetime,
                    bars[s].is_stale,
                    round(float(bars[s].close), 10),
                    _norm(bars[s].get("ret1")),
                    _norm(self.get_pos(s)),
                )
                for s in sorted(bars)
            )
        )
        dt = next(iter(bars.values())).datetime
        if dt == START + timedelta(hours=1):
            self.actions.append(("rebalance", ((SYM_A, 0.01),)))
            self.rebalance({SYM_A: 0.01})
        elif dt == START + timedelta(hours=3):
            self.actions.append(("rebalance", ()))
            self.rebalance({})


def _fresh() -> type[RecordingStrategy]:
    return type("Recording", (RecordingStrategy,), {"observed": [], "actions": []})


def _rows() -> list[dict]:
    rows = []
    for i in range(HOURS):
        dt = START + timedelta(hours=i)
        for sym, base in ((SYM_A, 100.0), (SYM_B, 10.0)):
            if (sym, i) in MISSING:
                continue
            price = base + i
            rows.append(
                {
                    "datetime": dt,
                    "instrument_id": sym,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": 1000.0,
                }
            )
    return rows


STEPS = dict.fromkeys((SYM_A, SYM_B), 0.00001)
LEVERAGE = dict.fromkeys((SYM_A, SYM_B), 3)


def _run_backtest(run_backtest) -> tuple[type[RecordingStrategy], dict[str, float]]:
    cls = _fresh()
    engine = run_backtest(pl.DataFrame(_rows()), Interval.HOUR, cls, capital=100_000)
    return cls, engine.positions


def _run_live() -> tuple[type[RecordingStrategy], dict[str, float]]:
    cls = _fresh()
    positions = {}
    cash = 100_000.0
    last_bar_dt = None
    for hour in range(HOURS):
        # 每轮只加载到当前时刻的历史，并注入上轮成交后的账户快照。
        dt = START + timedelta(hours=hour)
        frame = pl.DataFrame(row for row in _rows() if row["datetime"] <= dt)
        closes = {
            r["instrument_id"]: r["close"] for r in _rows() if r["datetime"] == dt
        }

        result = decide(
            cls,
            Bars(frame, {}, leverage=LEVERAGE),
            [SYM_A, SYM_B],
            Interval.HOUR,
            STEPS,
            pos_data=positions,
            last_bar_dt=last_bar_dt,
            equity=cash + sum(q * closes[s] for s, q in positions.items()),
        )
        # 本例只开平多仓，按当期 close 成交后更新现金。
        for signal in result["signals"]:
            sign = 1 if signal["side"] == "buy" else -1
            cash -= sign * signal["volume"] * closes[signal["symbol"]]
        # 交易所报回的持仓不含平掉的标的
        positions = {s: q for s, q in result["pos_data"].items() if q}
        last_bar_dt = result["last_bar_dt"]
    return cls, positions


def test_backtest_and_live_see_identical_slices_and_emit_identical_actions(
    run_backtest,
) -> None:
    bt, bt_positions = _run_backtest(run_backtest)
    live, live_positions = _run_live()

    # 全部完整 bar 都触发回调，条数一致
    assert len(bt.observed) == HOURS
    assert len(live.observed) == HOURS

    # 截面序列逐 bar 完全一致：成员、时间戳、is_stale、估值价
    assert bt.observed == live.observed

    # 缺数据的截面确实以补齐 bar 出现（而非缺席），且打了 is_stale 标记
    slice_with_gap = bt.observed[2]
    by_symbol = {entry[0]: entry for entry in slice_with_gap}
    assert by_symbol[SYM_B][1] == START + timedelta(hours=2)  # 时间戳是当期
    assert by_symbol[SYM_B][2] is True  # is_stale
    assert by_symbol[SYM_A][2] is False

    # 因子按各标的自己的 bar 序列位移：首根 NaN，补齐 bar 沿用上一根的因子值，
    # 数据洞之后的一根按洞前那根算
    first = {entry[0]: entry for entry in bt.observed[0]}
    assert first[SYM_A][4] is None
    assert by_symbol[SYM_A][4] == pytest.approx(1 / 101)
    previous_b = {entry[0]: entry for entry in bt.observed[1]}[SYM_B][4]
    assert by_symbol[SYM_B][4] == previous_b == pytest.approx(0.1)
    after_gap = {entry[0]: entry for entry in bt.observed[3]}[SYM_B][4]
    assert after_gap == pytest.approx(13 / 11 - 1)

    # 下单动作序列一致
    assert bt.actions == live.actions
    assert bt_positions == live_positions


def test_universe_rotation_keeps_positions_until_rebalance_and_preserves_warmup(
    run_backtest,
):
    first = START + timedelta(hours=22)
    dates = [first + timedelta(hours=i) for i in range(4)]
    members = Universe(
        {
            START.date(): frozenset({SYM_A}),
            dates[-1].date(): frozenset({SYM_B}),
        }
    )
    rows = [
        {"datetime": dt, "instrument_id": sym, "close": base + i}
        for i, dt in enumerate(dates)
        for sym, base in [(SYM_A, 100.0), (SYM_B, 1000.0)]
    ]

    class Rotation(Strategy):
        factors: ClassVar[dict[str, str]] = {
            "rank": "rank_cs(close)",
            "average": "mean(close, 2)",
        }
        seen: ClassVar[list] = []

        def on_data(self, bars):
            self.seen.append(
                [(s, b.get("rank"), b.get("average")) for s, b in bars.items()]
            )
            if next(iter(bars.values())).datetime in (dates[0], dates[-1]):
                self.rebalance({s: 0.5 for s in bars})

    bt = run_backtest(
        pl.DataFrame(rows),
        Interval.HOUR,
        Rotation,
        universe=members,
        capital=1000,
        friction_rate=0,
    )
    expected = Rotation.seen.copy()
    assert [entry[0][0] for entry in expected] == [SYM_A, SYM_A, SYM_B, SYM_B]
    assert expected[2][0][1:] == (1.0, 1001.5)
    # 退池前后不调仓就继续持有；下次 rebalance 才平掉未被选中的旧仓。
    assert not any(t.datetime in dates[1:3] for t in bt.trades)
    assert [
        (t.instrument_id, t.offset.value) for t in bt.trades if t.datetime == dates[-1]
    ] == [(SYM_A, "close"), (SYM_B, "open")]

    Rotation.seen = []
    positions, cash = {}, 1000.0
    for i, dt in enumerate(dates):
        frame = pl.DataFrame([row for row in rows if row["datetime"] <= dt])
        prices = {
            row["instrument_id"]: row["close"] for row in rows if row["datetime"] == dt
        }
        equity = cash + sum(q * prices[s] for s, q in positions.items())
        result = decide(
            Rotation,
            Bars(frame, {}, members, LEVERAGE),
            [SYM_A, SYM_B],
            Interval.HOUR,
            STEPS,
            equity=equity,
            pos_data=positions,
        )
        for signal in result["signals"]:
            sign = 1 if signal["side"] == "buy" else -1
            cash -= sign * signal["volume"] * prices[signal["symbol"]]
        # 交易所报回的持仓不含平掉的标的
        positions = {s: q for s, q in result["pos_data"].items() if q}
        if i in (1, 2):
            assert not result["signals"]
            assert positions[SYM_A] > 0
    assert SYM_A not in positions
    assert Rotation.seen == expected
    assert positions == pytest.approx(bt.positions)
