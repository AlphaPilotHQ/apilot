"""调仓：目标权重 → 目标仓位，目标差额 → 先平后开的 IOC 市价单。"""

from decimal import Decimal

import pytest
from apilot.constant import InstrumentKind, Offset, Side
from apilot.execution.orders import plan_orders, plan_targets
from apilot.models import Instrument, Market, OrderRequest

BTC = "BTC-USDC-PERP"
ETH = "ETH-USDC-PERP"
BTC_SPOT = "BTC-USDC-SPOT"
MARKETS = {
    market.instrument.id: market
    for market in (
        Market(
            Instrument("BTC", "USDC", kind),
            Decimal("0.001"),
            leverage=1,
        )
        for kind in (InstrumentKind.PERP, InstrumentKind.SPOT)
    )
}


def _shape(request: OrderRequest):
    return (request.instrument_id, request.side, request.quantity, request.offset)


def test_flip_splits_into_close_then_open_and_outside_position_is_closed():
    """翻仓先平后开；目标里没有的仓位按目标 0 处理。"""
    closes, opens = plan_orders(
        {BTC: Decimal("1")},
        {BTC: Decimal("-2"), BTC_SPOT: Decimal("3")},
        MARKETS,
    )

    assert [_shape(r) for r in closes] == [
        (BTC, Side.BUY, Decimal("2"), Offset.CLOSE),
        (BTC_SPOT, Side.SELL, Decimal("3"), Offset.CLOSE),
    ]
    assert [_shape(r) for r in opens] == [(BTC, Side.BUY, Decimal("1"), Offset.OPEN)]
    # perp 平仓单带 reduce_only，现货没有这个标志
    assert [r.reduce_only for r in closes] == [True, False]


def test_unchanged_position_places_nothing_and_slippage_is_per_plan():
    closes, opens = plan_orders(
        {BTC: Decimal("1")}, {BTC: Decimal("1")}, MARKETS, slippage=Decimal("0.05")
    )
    assert (closes, opens) == ([], [])

    closes, _ = plan_orders({}, {BTC: Decimal("1")}, MARKETS, slippage=Decimal("0.05"))
    assert [r.slippage for r in closes] == [Decimal("0.05")]


def test_unknown_instrument_is_a_strategy_error():
    with pytest.raises(ValueError, match="unknown instrument: DOGE-USDC-PERP"):
        plan_orders({"DOGE-USDC-PERP": Decimal("1")}, {}, MARKETS)


# ---------------------------------------------------------------- 权重 → 仓位


def _plan(weights, *, held=None, equity="1000", step="0.1", price="100", tradable=None):
    """BTC、ETH 两个 3 倍的永续，中间价都是 ``price``，默认都能开仓。"""
    markets = {
        iid: Market(Instrument(coin, "USDC", InstrumentKind.PERP), Decimal(step), 3)
        for iid, coin in ((BTC, "BTC"), (ETH, "ETH"))
    }
    return plan_targets(
        weights,
        {iid: Decimal(str(q)) for iid, q in (held or {}).items()},
        Decimal(equity),
        dict.fromkeys(markets, Decimal(price)),
        markets,
        markets if tradable is None else tradable,
    )


def test_weights_are_sized_at_the_mid_and_legs_without_a_weight_are_closed():
    """名义 = 权重 × 净值，按中间价和挂牌表的数量步长换成数量；持仓里权重没提到的全平。"""
    plan = _plan({BTC: 0.5}, held={ETH: 2}, step="0.001", price="101")

    # 500 / 101 向下取整到 0.001
    assert plan["targets"] == {BTC: 4.95, ETH: 0.0}
    assert plan["signals"] == [
        {"symbol": BTC, "side": "buy", "volume": 4.95},
        {"symbol": ETH, "side": "sell", "volume": 2.0},
    ]
    assert plan["skipped"] == []


def test_no_weights_keeps_every_position():
    """策略这一根没调仓：仓位原样是目标。当成空权重的话，每根没调仓的 bar 都会全部平仓。"""
    assert _plan(None, held={BTC: 1.5, ETH: -2}) == {
        "signals": [],
        "skipped": [],
        "targets": {BTC: 1.5, ETH: -2.0},
    }


@pytest.mark.parametrize(
    ("weight", "equity", "held", "signal", "target"),
    [
        # 差额不能因二进制浮点被二次取整少一个 lot：1.5 − 1.1
        (1.0, "150", 1.1, ("buy", 0.4), 1.5),
        # 反手记一条总差额，持仓直接落到目标
        (-1.0, "100", 2.0, ("sell", 3.0), -1.0),
    ],
    ids=["decimal lot", "reversal"],
)
def test_signal_is_the_whole_delta_on_the_lot_grid(
    weight, equity, held, signal, target
):
    plan = _plan({BTC: weight}, held={BTC: held}, equity=equity)

    side, volume = signal
    assert plan["signals"] == [{"symbol": BTC, "side": side, "volume": volume}]
    assert plan["targets"] == {BTC: target}


def test_leg_below_min_order_notional_is_reported_as_skipped():
    """$5 的满仓目标不到交易所最小下单额：仓位不动，没调的差额进 skipped 给运行日志看。"""
    plan = _plan({BTC: 1.0}, equity="5", step="0.00001")

    assert plan["targets"] == {BTC: 0.0}
    assert plan["signals"] == []
    assert plan["skipped"] == [{"symbol": BTC, "side": "buy", "volume": 0.05}]


def test_min_order_notional_is_the_markets_own():
    """币安的 BTC 一单至少 50 美元，别的合约 10 美元。都按 10 美元算，BTC 的小调仓每一轮
    都会发出去、被交易所拒掉，运行页上就是每小时一次「执行失败」。"""
    markets = {
        BTC: Market(
            Instrument("BTC", "USDC", InstrumentKind.PERP),
            Decimal("0.1"),
            3,
            Decimal(50),
        ),
        ETH: Market(Instrument("ETH", "USDC", InstrumentKind.PERP), Decimal("0.1"), 3),
    }

    plan = plan_targets(
        {BTC: 0.03, ETH: 0.03},
        {},
        Decimal(1000),
        dict.fromkeys(markets, Decimal(100)),
        markets,
        markets,
    )

    # 两条腿各 30 美元
    assert plan["targets"] == {BTC: 0.0, ETH: 0.3}
    assert plan["skipped"] == [{"symbol": BTC, "side": "buy", "volume": 0.3}]


def test_margin_shortfall_shrinks_the_add_instead_of_failing():
    """实盘保证金不够不报错：交易所降了杠杆，原本开得出的权重也会超。

    曾经整次报错：每轮重试、一张单不下，已有的仓位没人管。少开的腿进 skipped。
    """
    plan = _plan({BTC: 4.0})

    # 价格 100、杠杆 3：目标 40 个要押 1333，净值只够 30 个
    assert plan["targets"] == {BTC: 30.0}
    assert plan["skipped"] == [{"symbol": BTC, "side": "buy", "volume": 10.0}]


def test_zero_equity_only_closes():
    """净值为 0 是合法的账户状态：不开仓，持仓照样能平。"""
    plan = _plan({BTC: 1.0}, held={ETH: 2}, equity="0")

    assert plan["targets"] == {BTC: 0.0, ETH: 0.0}
    assert plan["signals"] == [{"symbol": ETH, "side": "sell", "volume": 2.0}]


@pytest.mark.parametrize(
    ("weights", "tradable", "match"),
    [
        ({BTC: 3.0, ETH: -2.5}, None, "more than 5"),
        ({ETH: 0.5}, [BTC], "not in bars"),
        ({BTC: float("nan")}, None, "finite"),
    ],
    ids=["gross above the cap", "outside the strategy's instruments", "not a number"],
)
def test_weights_from_the_sandbox_are_checked_again(weights, tradable, match):
    """权重是沙箱里的策略代码报回来的，它能绕过沙箱里的校验：不重新查的话，作者可以让跟投
    的账户按几十倍杠杆开仓，或者买策略没声明的标的。"""
    with pytest.raises(ValueError, match=match):
        _plan(weights, tradable=tradable)


def test_leg_without_a_mid_fails_instead_of_sizing_at_zero():
    markets = {
        BTC: Market(Instrument("BTC", "USDC", InstrumentKind.PERP), Decimal(1), 3)
    }
    with pytest.raises(ValueError, match="positive finite trade price"):
        plan_targets({BTC: 1.0}, {}, Decimal("1000"), {}, markets, markets)
