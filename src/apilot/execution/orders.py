"""调仓的三步：目标权重 → 目标仓位（``plan_targets``），目标仓位 − 当前仓位 → 先平后开的
IOC 市价单意图（``plan_orders``），再一批一批发出去（``send_batch``、``send_order``）。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

from apilot.constant import InstrumentKind, Offset, Side
from apilot.gateway.errors import ExchangeError, OrderNotSentError
from apilot.gateway.hyperliquid import new_client_order_id
from apilot.models import Market, OrderData, OrderRequest
from apilot.strategies.engine import check_weights, plan_positions

# 只做 taker：IOC 保护价相对 mid 的偏离。主流币种 1% 足够吃穿盘口，成交价仍是盘口价。
TAKER_SLIPPAGE = Decimal("0.01")
#: 一个账户同时在途的单数：交易所处理一张单约 1 秒，逐张等的话，二十几张单的头尾差半分钟
_PARALLEL_ORDERS = 8


def plan_targets(
    weights: Mapping[str, float] | None,
    positions: Mapping[str, Decimal],
    equity: Decimal,
    mids: Mapping[str, Decimal],
    markets: Mapping[str, Market],
    tradable: Collection[str],
) -> dict:
    """一根 bar 的目标权重 → 调仓后的仓位，按此刻的中间价算：仓位名义 = 权重 × 净值。

    权重出自沙箱里的策略代码，这里再查一遍（``check_weights``）才换成仓位。

    Args:
        weights: 策略这一根声明的 ``{标的: 名义 / 净值}``；没调仓为 None，仓位不动。
        positions: 策略标的的真实仓位，空为负。
        equity: 账户净值。
        mids: 各标的此刻的中间价，交易所没给价的不在里面。
        markets: 交易所挂牌表，``positions`` 和 ``tradable`` 里的标的都在表里。
        tradable: 这根 bar 上策略能开仓的标的。

    Returns:
        ``{signals, skipped, targets}``。targets 是调仓后各标的的仓位，含全部持仓。signals
        是每条腿的差额、skipped 是没调到目标的腿还差的量，只给运行日志看：真实差额、部分
        成交与重试由 ``plan_orders`` 按 targets 和下单时的仓位重新计算。

    Raises:
        ValueError: 同 ``check_weights``；要调的腿没有中间价。
    """
    held = {iid: float(quantity) for iid, quantity in positions.items()}
    if weights is None:
        return {"signals": [], "skipped": [], "targets": held}
    weights = check_weights(weights, tradable)
    planned, missed = plan_positions(
        weights,
        held,
        # 没给价的记 0：要调这条腿时 plan_positions 报价格无效
        {iid: float(mids.get(iid, 0)) for iid in {*weights, *held}},
        float(equity),
        {iid: float(market.quantity_step) for iid, market in markets.items()},
        {iid: market.leverage for iid, market in markets.items()},
        {iid: float(market.min_notional) for iid, market in markets.items()},
    )
    return {
        "signals": [
            _signal(markets[iid], target - held.get(iid, 0.0))
            for iid, target in planned.items()
            if abs(target - held.get(iid, 0.0)) > 1e-12
        ],
        "skipped": [
            _signal(markets[iid], target - planned[iid])
            for iid, target in missed.items()
        ],
        "targets": planned,
    }


def _signal(market: Market, delta: float) -> dict[str, str | float]:
    """一条腿的差额：方向与按十进制四舍五入到数量步长整数倍的数量，抹掉二进制浮点噪声。"""
    step = market.quantity_step
    return {
        "symbol": market.instrument.id,
        "side": (Side.BUY if delta > 0 else Side.SELL).value,
        "volume": float(round(Decimal(str(abs(delta))) / step) * step),
    }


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


def send_batch[T](
    gateway,
    requests: list[OrderRequest],
    send: Callable[[OrderRequest, Decimal | None], T],
) -> list[T]:
    """把一批单并行交给 ``send(request, mid)``，各单互相独立；全部有了结果才返回，或抛出其中
    一张的异常。先平后开要分两批：平仓单都有了回执，释放的保证金才能给开仓单用。"""
    mids = gateway.mids(request.instrument_id for request in requests)
    with ThreadPoolExecutor(_PARALLEL_ORDERS) as pool:
        return list(
            pool.map(send, requests, [mids.get(r.instrument_id) for r in requests])
        )


def send_order(
    gateway, signer, request: OrderRequest, market: Market, mid: Decimal | None
) -> OrderData:
    """发一张单，``signer`` 是 gateway 给订单签名用的凭证。永续开仓前先设好这个标的在交易所的
    杠杆：它是账户的状态，不是订单参数。

    Raises:
        OrderNotSentError: 单没发出去：缺中间价、数量取整为零，或交易所拒绝设杠杆。
        OperationFailedError: 结果不明，可能已经成交。
    """
    if request.offset is Offset.OPEN and market.instrument.kind is InstrumentKind.PERP:
        try:
            gateway.update_leverage(signer, request.instrument_id)
        except ExchangeError as exc:
            raise OrderNotSentError(f"leverage not set: {exc}") from exc
    return gateway.create_order(signer, request, mid)
