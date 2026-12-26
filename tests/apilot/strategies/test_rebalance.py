"""rebalance 组合级合同：目标权重在下一根开盘原子生效，名义 = 权重 × 权益；每条腿押名义 / 杠杆的保证金。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import ClassVar

import polars as pl
import pytest
from apilot.constant import MIN_ORDER_NOTIONAL, Interval, Offset, Side
from apilot.strategies.engine import plan_positions
from apilot.strategies.strategy import Strategy

SYM_A = "AAA-USDC-PERP"
SYM_B = "BBB-USDC-PERP"
SPOT_A = "AAA-USDC-SPOT"
AAPL, LLY = "xyz:AAPL-USDC-PERP", "xyz:LLY-USDC-PERP"


class _ScriptedStrategy(Strategy):
    """按预设剧本逐 bar 调用 rebalance 的端到端测试策略。"""

    script: ClassVar[dict[int, list[dict[str, float]]]] = {}
    calls: ClassVar[int] = 0

    def on_data(self, bars):
        type(self).calls += 1
        for weights in self.script.get(self.calls, []):
            self.rebalance(weights)


@pytest.fixture
def run_scripted(run_backtest):
    """构造恒价（或按 prices 指定）日线跑完整回测，返回引擎。``opens`` 不给就等于上一根收盘价。

    ``params`` 传给 ``BacktestEngine``；摩擦成本默认 0，其余取引擎默认值。
    """

    def run(
        script,
        symbols=(SYM_A,),
        prices=None,
        opens=None,
        bars=6,
        interval=Interval.DAILY,
        **params,
    ):
        rows = [
            {
                "datetime": datetime(2025, 1, 1) + interval.step * i,
                "instrument_id": sym,
                "close": (prices or {}).get(sym, [100.0] * bars)[i],
                **({"open": opens[sym][i]} if opens else {}),
            }
            for i in range(bars)
            for sym in symbols
        ]
        return run_backtest(
            pl.DataFrame(rows),
            interval,
            type("Scripted", (_ScriptedStrategy,), {"script": script, "calls": 0}),
            **{"friction_rate": 0.0, **params},
        )

    return run


class TestRebalanceEndToEnd:
    """目标组合在下一根开盘原子生效的端到端合同。"""

    SYM = "AAA-USDC-PERP"
    LEVERAGE: ClassVar = {SYM_A: 3, SPOT_A: 1, AAPL: 20, LLY: 1, "AAA-CNY-STOCK": 1}

    @pytest.mark.parametrize(
        ("weights", "match"),
        [
            # 现货 0.8 全额付款，加永续 0.8 押的 1/3，保证金超过权益
            ({SPOT_A: 0.8, SYM_A: -0.8}, "more than 1"),
            # 只能逐仓的永续杠杆是 1、押满名义：回测不能开出实盘开不了的仓
            ({LLY: 1.2}, "more than 1"),
            # 20 倍的标的保证金只押 27.5%，但总仓位过了平台上限
            ({AAPL: 5.5}, "more than 5"),
            # 现货借不到币，实盘做不了空
            ({SPOT_A: -0.5}, "long only"),
            # A 股也没有可借的券
            ({"AAA-CNY-STOCK": -0.5}, "long only"),
            ({SYM_A: float("nan")}, "finite"),
        ],
    )
    def test_invalid_weights_fail_backtest(self, run_scripted, weights, match):
        """开不出来的仓位直接报错。曾被静默缩放，策略作者看不到 warning 会误以为拿到了仓位。"""
        with pytest.raises(ValueError, match=match):
            run_scripted({1: [weights]}, symbols=tuple(weights), leverage=self.LEVERAGE)

    def test_target_outside_the_cross_section_fails(self, run_scripted):
        """权重只能给这根 bar 截面里的标的。写错的 id 不报错的话，策略作者以为拿到了仓位，
        实际这条腿从没开过；池外的币不报错就是按池外的币成交。"""
        with pytest.raises(ValueError, match="not in bars"):
            run_scripted({1: [{SYM_B: 0.5}]})

    def test_zero_weight_outside_the_cross_section_is_ignored(self, run_scripted):
        """固定配置里把没有数据的标的写成 0：没有仓位要平，不能让回测在成交时报错。"""
        engine = run_scripted({1: [{self.SYM: 0.5, SYM_B: 0.0}]})
        assert engine.positions == {self.SYM: 50.0}

    def test_margin_follows_the_leverage_of_each_leg(self, run_scripted):
        """能全仓的美股永续押名义 / 杠杆：曾经凡是 xyz 一律按全额算，开不过 1 倍。"""
        engine = run_scripted(
            {1: [{AAPL: 1.5}]}, symbols=(AAPL,), leverage=self.LEVERAGE
        )
        assert engine.positions == {AAPL: 150.0}

    def test_full_flip_reaches_short_target(self, run_scripted):
        """满仓多翻满仓空：反手要先平多再开空，最终落到空头目标。"""
        engine = run_scripted({1: [{self.SYM: 1.0}], 3: [{self.SYM: -1.0}]})
        assert engine.positions[self.SYM] == pytest.approx(-100.0, rel=1e-3)

    def test_full_book_rotation_reaches_every_leg(self, run_scripted):
        """满仓换腿是一次组合状态切换，成交顺序不影响最终目标。"""
        c, d = "CCC-USDC-PERP", "DDD-USDC-PERP"
        symbols = (SYM_A, SYM_B, c, d)
        engine = run_scripted(
            {
                1: [{SYM_A: 0.5, SYM_B: -0.5}],
                2: [{c: 0.5, d: -0.5}],
            },
            symbols=symbols,
        )

        # 价格恒为 100：两腿名义合计正好是本金
        assert engine.positions == {c: 50.0, d: -50.0}

    def test_mixed_book_rebalance_converges_after_gain(self, run_scripted):
        """多空混合浮盈后调仓：曾因 budget 高估每根 bar 拒单、永久卡死。"""
        a, b = "AAA-USDC-PERP", "BBB-USDC-PERP"
        prices = {a: [100.0, 100.0, 110.0, 110.0, 110.0, 110.0], b: [100.0] * 6}
        engine = run_scripted(
            {1: [{a: 0.5, b: -0.5}], 3: [{a: 0.5, b: -0.5}]},
            symbols=(a, b),
            prices=prices,
        )
        # 浮盈后权益 10500 → 各腿目标名义 5250
        assert engine.positions[a] * 110.0 == pytest.approx(5250.0, rel=1e-3)
        assert engine.positions[b] * 100.0 == pytest.approx(-5250.0, rel=1e-3)

    def test_rebalance_fills_stale_target_at_carried_price(self, run_backtest):
        """成交那根没有 bar 的腿按沿价成交：数据洞不阻断调仓，成交价取上一根 close。"""
        a, b = "AAA-USDC-PERP", "BBB-USDC-PERP"
        days = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(4)]
        # B 在第 2 根缺数据
        rows = [
            {"datetime": dt, "instrument_id": a, "open": 100.0, "close": 100.0}
            for dt in days
        ] + [
            {"datetime": dt, "instrument_id": b, "open": 180.0, "close": 200.0 + i}
            for i, dt in enumerate(days)
            if i != 1
        ]
        strategy_cls = type(
            "BuyStaleCrossSection",
            (_ScriptedStrategy,),
            {"script": {1: [{a: 0.5, b: 0.5}]}, "calls": 0},
        )

        engine = run_backtest(pl.DataFrame(rows), Interval.DAILY, strategy_cls)

        # 第 1 根的信号该在第 2 根开盘成交，B 那根缺数据：按第 1 根沿价 200.0，而非之后的 202
        prices = {t.instrument_id: float(t.price) for t in engine.trades}
        assert prices == {a: 100.0, b: 200.0}
        assert engine.positions == {a: 50.0, b: 25.0}  # 5000 / 100.0、5000 / 200.0


class TestAccounting:
    """现金按成交全额进出：开仓只是现金换市值，平仓实现盈亏，每笔扣摩擦成本。"""

    def test_equal_spot_and_perp_weights_hedge(self, run_scripted):
        """权重是名义：同样 0.75 的现货与永续空单一样大，正好对冲。

        现货付款 7500 加永续保证金 7500 / 3 正好等于权益，是资金费套利能开到的最大仓位。
        """
        engine = run_scripted(
            {1: [{SPOT_A: 0.75, SYM_A: -0.75}]}, symbols=(SPOT_A, SYM_A), bars=2
        )

        assert engine.positions == {SPOT_A: 75.0, SYM_A: -75.0}

    @pytest.mark.parametrize(
        ("prices", "weight", "equity"),
        [
            # 多 100 个 × (110 - 100) = 1000
            ([100.0, 110.0, 110.0], 1.0, 11_000.0),
            # 空 25 个 × (200 - 180) = 500
            ([200.0, 180.0, 180.0], -0.5, 10_500.0),
        ],
    )
    def test_round_trip_realizes_pnl(self, run_scripted, prices, weight, equity):
        engine = run_scripted(
            {1: [{SYM_A: weight}], 2: [{}]}, prices={SYM_A: prices}, bars=3
        )

        assert engine.positions == {}
        assert engine.daily_df["balance"][-1] == equity

    def test_reversal_splits_into_close_and_open(self, run_scripted):
        """反手在同一个开盘价原子完成，成交拆成平旧仓 + 开新仓两笔。"""
        engine = run_scripted(
            {1: [{SYM_A: 1.0}], 2: [{SYM_A: -1.0}]},
            prices={SYM_A: [100.0, 120.0, 120.0]},
            bars=3,
        )

        # 多头 100 个从 100 涨到 120 盈利 2000，反手后权益 12000
        assert engine.positions == {SYM_A: -100.0}
        assert engine.daily_df["balance"][-1] == 12_000.0
        assert [(t.side, t.offset) for t in engine.trades] == [
            (Side.BUY, Offset.OPEN),
            (Side.SELL, Offset.CLOSE),
            (Side.SELL, Offset.OPEN),
        ]

    def test_friction_is_charged_on_every_fill(self, run_scripted):
        engine = run_scripted({1: [{SYM_A: 1.0}], 2: [{}]}, bars=3, friction_rate=0.001)

        # 满仓 10000 名义，一开一平各扣 10
        assert engine.daily_df["balance"][-1] == pytest.approx(9_980.0)

    def test_exposure_averages_every_bar(self, run_scripted):
        """敞口是名义占权益之比、空头为负，日内与全期都按 bar 平均：日内平掉的仓位
        收盘快照看不到，只有一根 bar 的末日也不能和整天等权。"""
        # 首日 6 根 4h bar，前 3 根多 A 空 B 各 1 倍权益、后 3 根空仓；次日只有 00:00 一根，空仓
        engine = run_scripted(
            {1: [{SYM_A: 1.0, SYM_B: -1.0}], 4: [{}]},
            symbols=(SYM_A, SYM_B),
            bars=7,
            interval=Interval.HOUR4,
        )

        assert engine.daily_df["long"].to_list() == pytest.approx([0.5, 0])
        assert engine.daily_df["short"].to_list() == pytest.approx([-0.5, 0])
        assert engine.stats["avg_long_exposure"] == pytest.approx(3 / 7, abs=5e-5)
        assert engine.stats["avg_short_exposure"] == pytest.approx(-3 / 7, abs=5e-5)

    @pytest.mark.parametrize(("capital", "volume"), [(123.4567, 1.234), (0.09, 0.0)])
    def test_target_volume_floors_to_size(self, run_scripted, capital, volume):
        """目标数量向零取整到 size，取整成 0 就不成交，避免产出不可交易数量。"""
        engine = run_scripted({1: [{SYM_A: 1.0}]}, capital=capital, size=0.001)

        assert engine.positions.get(SYM_A, 0.0) == volume
        assert [float(t.quantity) for t in engine.trades] == (
            [volume] if volume else []
        )


class TestLiquidation:
    """全仓仓位（杠杆大于 1 的永续）的钱不够维持保证金时按 close 全平，各仓的钱各管各的。"""

    LEVERAGE: ClassVar = {SYM_A: 5, SYM_B: 5, SPOT_A: 1, LLY: 1}

    def test_cross_legs_close_below_maintenance_margin(self, run_scripted):
        """5 倍满仓亏到权益不够维持保证金（名义的 1/10）才强平，剩下的钱留着，策略接着跑。

        回测曾经不模拟强平：5 倍多头跌 30% 权益成了负数还照样持有。
        """
        engine = run_scripted(
            {1: [{SYM_A: 5.0}], 5: [{SYM_A: 1.0}]},
            prices={SYM_A: [100.0, 90.0, 88.0, 88.0, 88.0, 88.0]},
            leverage=self.LEVERAGE,
        )

        # 500 个：跌到 90 权益 5000 ≥ 维持保证金 4500，不动；跌到 88 权益 4000 < 4400，全平
        assert [
            (t.side, t.offset, float(t.price), float(t.quantity))
            for t in engine.trades[:2]
        ] == [
            (Side.BUY, Offset.OPEN, 100.0, 500.0),
            (Side.SELL, Offset.CLOSE, 88.0, 500.0),
        ]
        assert engine.stats["liquidations"] == 1
        # 剩下的 4000 再开 1 倍
        assert engine.positions[SYM_A] == pytest.approx(4_000 / 88, abs=1e-5)
        assert engine.daily_df["balance"][-1] == pytest.approx(4_000.0)

    @pytest.mark.parametrize(
        ("weights", "prices", "positions", "balance"),
        [
            # 永续 1 倍权益押 2000，跌 12% 剩 800 < 维持保证金 880：总权益还有 8800，
            # 但现货里的钱交易所不拿来抵
            (
                {SPOT_A: 0.8, SYM_B: 1.0},
                {SYM_B: [100.0, 88.0]},
                {SPOT_A: 80.0},
                8_800.0,
            ),
            # 一根跌 30%，亏的 3000 超过全仓的钱 2000：多亏的 1000 不动现货
            (
                {SPOT_A: 0.8, SYM_B: 1.0},
                {SYM_B: [100.0, 70.0]},
                {SPOT_A: 80.0},
                8_000.0,
            ),
            # 逐仓空头赚的 4000 锁在它自己那一仓里，同样不抵全仓的亏损
            (
                {LLY: -0.8, SYM_B: 1.0},
                {LLY: [100.0, 50.0], SYM_B: [100.0, 88.0]},
                {LLY: -80.0},
                12_800.0,
            ),
        ],
    )
    def test_money_in_spot_and_isolated_legs_stays_out(
        self, run_scripted, weights, prices, positions, balance
    ):
        """现货与只能逐仓的永续不给全仓仓位兜底，也不被全仓的亏损牵连。"""
        engine = run_scripted(
            {1: [weights]},
            symbols=tuple(weights),
            prices=prices,
            bars=2,
            leverage=self.LEVERAGE,
        )

        assert engine.positions == positions
        assert engine.daily_df["balance"][-1] == pytest.approx(balance)
        assert engine.stats["liquidations"] == 1

    def test_isolated_short_closes_when_its_margin_is_gone(self, run_scripted):
        """只能逐仓的空头押满名义，涨到两倍押的钱亏完：平掉，亏损封顶在押的钱。

        曾经一直持有：价格涨到 3 倍时权益是负的一倍本金，实盘不可能亏过押金。
        """
        engine = run_scripted(
            {1: [{LLY: -1.0}]},
            symbols=(LLY,),
            prices={LLY: [100.0, 150.0, 250.0, 300.0]},
            bars=4,
            leverage=self.LEVERAGE,
        )

        # 空 100 个：涨到 150 亏 5000 还剩 5000；涨到 250 亏 15000，超过押的 10000
        assert engine.daily_df["balance"].to_list() == [10_000.0, 5_000.0, 0.0, 0.0]
        assert engine.stats["annual_return"] == -1.0
        assert engine.positions == {}
        assert engine.stats["liquidations"] == 1

    @pytest.mark.parametrize("exit_order", [{}, {2: [{}]}])
    def test_gap_through_the_margin_is_liquidated_at_the_open(
        self, run_scripted, exit_order
    ):
        """开盘跳空亏穿就强平，亏损封顶在押的钱，收盘跌回来也救不活。策略那天正好要平仓也一样：
        当成普通平仓的话会多亏一半本金，权益变成负的。"""
        engine = run_scripted(
            {1: [{LLY: -1.0}]} | exit_order,
            symbols=(LLY,),
            prices={LLY: [100.0, 150.0, 150.0]},
            opens={LLY: [100.0, 100.0, 250.0]},
            bars=3,
            leverage=self.LEVERAGE,
        )

        assert engine.daily_df["balance"].to_list() == [10_000.0, 5_000.0, 0.0]
        assert engine.stats["liquidations"] == 1

    def test_rebalance_resplits_equity_between_isolated_and_cross(self, run_scripted):
        """调仓怎么分钱，强平就怎么认钱：逐仓空头赚了之后再调仓，按新的名义重新押满。

        曾按开仓均价算逐仓押金：空头赚钱后加仓，押金加浮盈超过权益，全仓的钱算成负数，
        全仓腿被误强平，负数还被当成交易所承担的欠款加回现金，价格不动权益却一路涨。
        """
        weights = {LLY: -0.8, SYM_B: 1.0}
        engine = run_scripted(
            {call: [weights] for call in range(1, 6)},
            symbols=tuple(weights),
            prices={LLY: [100.0, 50.0, 50.0, 50.0, 50.0]},
            bars=5,
            leverage=self.LEVERAGE,
        )

        # 空头 80 个从 100 跌到 50 赚 4000，之后价格不动
        assert engine.daily_df["balance"].to_list() == pytest.approx(
            [10_000.0, 14_000.0, 14_000.0, 14_000.0, 14_000.0]
        )
        assert engine.stats["liquidations"] == 0


def _plan(
    weights: dict[str, float],
    positions: dict[str, float],
    prices: dict[str, float],
    equity: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """数量步长 1e-5、现货 1 倍永续 3 倍时的调仓结果。"""
    return plan_positions(
        weights,
        positions,
        prices,
        equity,
        dict.fromkeys(prices, 1e-5),
        {i: 1 if i.endswith("-SPOT") else 3 for i in prices},
        dict.fromkeys(prices, MIN_ORDER_NOTIONAL),
    )


def test_legs_below_min_order_notional_hold_and_are_reported_skipped():
    """交易所拒收 $10 以下的单：差额不到 $10 的腿保持现状、只记作没调到，其余照常调。"""
    c, d, e = "CCC-USDC-PERP", "DDD-USDC-PERP", "EEE-USDC-PERP"

    # A 偏 $15 照常调；B 偏 $5 不调；c 目标 0 全平；d 翻仓，新开那一腿只有 $8，只平不开
    planned, skipped = _plan(
        {SYM_A: 0.5, SYM_B: 0.25, d: -0.004, e: 0.246},
        {SYM_A: 10.15, SYM_B: 4.95, c: 0.05, d: 0.06},
        dict.fromkeys((SYM_A, SYM_B, c, d, e), 100.0),
        2_000.0,
    )

    assert planned == pytest.approx({SYM_A: 10.0, SYM_B: 4.95, c: 0.0, d: 0.0, e: 4.92})
    assert skipped == pytest.approx({SYM_B: 5.0, d: -0.08})


def test_adds_shrink_to_equity_left_by_legs_held_above_target():
    """没调的腿占着超出权重的资金，新开的腿只能用剩下的权益，两腿同比例缩小。

    曾按权重开满：计划占用超过权益，实盘最后下的现货单只成交一部分，留下没对冲的空头。
    """
    b_spot = "BBB-USDC-SPOT"

    # A 两腿各比目标 75 多 $9，不到最小下单额、减不掉，占用现货 84 + 永续保证金 28
    planned, skipped = _plan(
        {SYM_A: -0.375, SPOT_A: 0.375, SYM_B: -0.375, b_spot: 0.375},
        {SYM_A: -84.0, SPOT_A: 84.0},
        dict.fromkeys((SYM_A, SPOT_A, SYM_B, b_spot), 1.0),
        200.0,
    )

    # B 两腿共要 75 + 25 = 100，只剩 88
    assert planned == pytest.approx(
        {SYM_A: -84.0, SPOT_A: 84.0, SYM_B: -66.0, b_spot: 66.0}
    )
    assert skipped == pytest.approx(
        {SYM_A: -75.0, SPOT_A: 75.0, SYM_B: -75.0, b_spot: 75.0}
    )
