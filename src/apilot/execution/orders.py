"""拆单：目标仓位 − 当前仓位 → 先平后开的 IOC 市价单意图。"""

from __future__ import annotations

from decimal import Decimal

from apilot.constant import InstrumentKind, Offset, Side
from apilot.gateway.hyperliquid import new_client_order_id
from apilot.models import Market, OrderRequest

# 只做 taker：IOC 保护价相对 mid 的偏离。主流币种 1% 足够吃穿盘口，成交价仍是盘口价。
TAKER_SLIPPAGE = Decimal("0.01")


def order_request(
    market: Market, delta: Decimal, offset: Offset, slippage: Decimal
) -> OrderRequest:
    """一张调仓单的下单意图：delta 的符号定方向，offset 定开平。

    平仓单在 perp 上带 reduce_only，交易所保证不会因为仓位已变而反向开仓；现货没有这个标志。
    """
    return OrderRequest(
        instrument_id=market.instrument.id,
        side=Side.BUY if delta > 0 else Side.SELL,
        quantity=abs(delta),
        reduce_only=offset is Offset.CLOSE
        and market.instrument.kind is InstrumentKind.PERP,
        client_order_id=new_client_order_id(),
        slippage=slippage,
        offset=offset,
    )


def plan_orders(
    targets: dict[str, Decimal],
    positions: dict[str, Decimal],
    markets: dict[str, Market],
    *,
    slippage: Decimal = TAKER_SLIPPAGE,
) -> tuple[list[OrderRequest], list[OrderRequest]]:
    """目标 − 当前 → (平仓单, 开仓单)。

    账户里有、目标里没有的仓位按目标 0 处理：策略换了标的，旧仓位在下一次下单时平掉。
    翻仓拆成先平后开两张单；平仓单先执行，释放的保证金才能给开仓单用。

    Raises:
        ValueError: 目标标的不在交易所挂牌表里。
    """
    closes: list[OrderRequest] = []
    opens: list[OrderRequest] = []
    symbols = list(targets) + [symbol for symbol in positions if symbol not in targets]
    for symbol in symbols:
        market = markets.get(symbol)
        if market is None:
            raise ValueError(f"unknown instrument: {symbol}")
        target = targets.get(symbol, Decimal("0"))
        current = positions.get(symbol, Decimal("0"))
        if target == current:
            continue
        if current != 0 and target != 0 and (target > 0) != (current > 0):
            closes.append(order_request(market, -current, Offset.CLOSE, slippage))
            opens.append(order_request(market, target, Offset.OPEN, slippage))
        elif current != 0 and (target == 0 or abs(target) < abs(current)):
            closes.append(
                order_request(market, target - current, Offset.CLOSE, slippage)
            )
        else:
            opens.append(order_request(market, target - current, Offset.OPEN, slippage))
    return closes, opens
