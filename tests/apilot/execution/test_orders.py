"""拆单：目标差额 → 先平后开的 IOC 市价单。"""

from decimal import Decimal

import pytest
from apilot.constant import InstrumentKind, Offset, Side
from apilot.execution.orders import plan_orders
from apilot.models import Instrument, Market, OrderRequest

BTC = "BTC-USDC-PERP"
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
