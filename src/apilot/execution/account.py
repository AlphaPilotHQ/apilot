"""账户视角的执行快照：仓位与净值。

项目只支持 Hyperliquid Unified Account：root 与策略钱包都在划拨前切成 Unified，
spot 与 perp 共享同一份 USDC 余额。
"""

from __future__ import annotations

from decimal import Decimal

from apilot.constant import InstrumentKind
from apilot.models import Market, PositionData

#: 预算按 USDC 计、归集也换回 USDC：现货只在 USDC 报价对上交易。
SETTLEMENT_QUOTE = "USDC"


def equity(
    usdc_total: Decimal,
    holdings: dict[str, PositionData],
    prices: dict[str, Decimal],
    markets: dict[str, Market],
) -> Decimal:
    """Unified 账户净值：USDC total 已含 perp 保证金与未实现盈亏，再加现货市值。

    ``prices`` 至少要有全部现货的价格。
    """
    return usdc_total + sum(
        (
            position.quantity * prices[instrument_id]
            for instrument_id, position in holdings.items()
            if markets[instrument_id].instrument.kind is InstrumentKind.SPOT
        ),
        Decimal(0),
    )


def account_book(
    gateway, user: str, markets: dict[str, Market]
) -> tuple[dict[str, Decimal], Decimal]:
    """主账户 ``user`` 的全部可交易仓位（带符号数量）与净值。

    策略账户与策略一对一，账户里的每个仓位都归本策略管，所以不按策略标的过滤：
    目标里没有的仓位就是下次下单时要平掉的。仓位口径见 ``Hyperliquid.holdings``。

    预算取净值而不是 ``total − hold``：保证金超过 USDC total 时交易所把 hold 截在
    total，可用读成 0，看不出缺口（2026-10-26 实测）。执行层不对净值做任何折算或
    封顶：目标差额直接下单，能不能开由交易所判。
    """
    holdings, usdc = gateway.holdings(user)
    spot = [
        instrument_id
        for instrument_id in holdings
        if markets[instrument_id].instrument.kind is InstrumentKind.SPOT
    ]
    positions = {
        instrument_id: position.quantity for instrument_id, position in holdings.items()
    }
    return positions, equity(usdc.total, holdings, gateway.mids(spot), markets)
