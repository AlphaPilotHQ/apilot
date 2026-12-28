"""在自己的机器上实盘：每根 bar 收盘后决策一次，照目标仓位和真实仓位的差额下单。"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from requests import RequestException

from apilot.constant import Interval
from apilot.datafeed.bars import DataNotReadyError, floor_time
from apilot.execution.account import account_book
from apilot.execution.orders import plan_orders, plan_targets, send_batch, send_order
from apilot.gateway.binance import Binance, BinanceKey
from apilot.gateway.errors import OperationFailedError, OrderNotSentError
from apilot.gateway.hyperliquid import BUILDER_FEE, Hyperliquid, HyperliquidKey
from apilot.models import OrderRequest
from apilot.strategies.live import run_live

if TYPE_CHECKING:
    from apilot.factor.model import ModelSnapshot
    from apilot.strategies.strategy import Strategy, StrategySource

logger = logging.getLogger(__name__)

_POLL_S = 60


def trade(
    strategy: StrategySource | type[Strategy],
    symbol: str,
    interval: str,
    key: HyperliquidKey | BinanceKey,
    *,
    models: Mapping[str, ModelSnapshot] | None = None,
    resume: bool = False,
) -> None:
    """用 ``key`` 的账户一直实盘下去，直到进程被停掉；停掉时仓位留着不动。

    账户里只能跑这一个策略：调仓时，目标里没有的仓位都会平掉。启动时马上按最近一根已收盘的
    bar 决策。什么都不存，每次都按交易所的真实仓位算差额；重启会把最近一根 bar 再决策一次。

    断线、限流、行情还没采到时，隔一分钟再来；其他错误直接抛出，进程随之结束。

    Args:
        strategy: 同 ``run_live``。
        symbol: 同 ``run_live``，换成这家交易所对应的永续去交易。
        interval: K 线周期（``Interval`` 的取值，如 1h / 4h / 1d）。
        key: 账户的凭证，交易所由它的类型定。
        models: 因子里 ``predict()`` 引用的冻结模型。
        resume: 账户里已有仓位时也启动，重启后接着跑用。

    Raises:
        ValueError: 账户不是统一账户、key 没有交易权限，或账户里有仓位而没有传 ``resume``。
    """
    gateway, reader, signer = _connect(key)
    held = gateway.positions(reader)
    if held and not resume:
        raise ValueError(
            f"the account already holds {', '.join(held)}, and this strategy would "
            "close whatever it does not target. Close them first, or pass resume=True "
            "if they are this strategy's own positions"
        )
    bar_interval = Interval(interval)
    decided = targets = last_bar_dt = None
    while True:
        close = floor_time(datetime.now(UTC).replace(tzinfo=None), bar_interval)
        try:
            # 先把没下完的下完，再看新的 bar：行情没采到也不耽误它
            if targets is not None:
                _rebalance(gateway, reader, signer, targets)
                targets = None
            if close != decided:
                markets = gateway.universe()
                positions, equity = account_book(gateway, reader, markets)
                result = run_live(
                    strategy,
                    symbol=symbol,
                    interval=interval,
                    venue=gateway.venue,
                    pos_data={iid: float(q) for iid, q in positions.items()},
                    last_bar_dt=last_bar_dt,
                    models=models,
                    now=close,
                )
                logger.info("bar closed at %s, equity %.2f", close, equity)
                if result["weights"] is not None:
                    tradable = [iid for iid in result["members"] if iid in markets]
                    plan = plan_targets(
                        result["weights"],
                        positions,
                        equity,
                        gateway.mids({*positions, *tradable}),
                        markets,
                        tradable,
                    )
                    targets = plan["targets"]
                    for leg in plan["skipped"]:
                        # 保证金不够加满，或差额不到最小下单额
                        logger.info(
                            "%s %s %s short of target",
                            *(leg[k] for k in ("side", "volume", "symbol")),
                        )
                decided, last_bar_dt = close, result["last_bar_dt"]
                continue  # 目标定了，不等下一分钟就下单
        except DataNotReadyError as error:
            logger.debug("%s", error)
        except (OperationFailedError, RequestException) as error:
            logger.warning("retrying in %s s: %s", _POLL_S, error)
        time.sleep(_POLL_S)


def _connect(key: HyperliquidKey | BinanceKey):
    """核一遍 key，给出 gateway、读账户的凭证、给订单签名的凭证。"""
    if isinstance(key, BinanceKey):
        gateway = Binance()
        if not gateway.unified(key):
            raise ValueError(
                "this Binance account is not a Portfolio Margin (unified) account: "
                "switch it on Binance, then create a new API key"
            )
        if not gateway.can_trade(key):
            raise ValueError("this Binance API key has no trading permission")
        gateway.prepare(key)
        return gateway, key, key

    # 签名依赖只有 Hyperliquid 要，在可选依赖 apilot[hyperliquid] 里
    from eth_account import Account
    from hyperliquid.utils.signing import sign_approve_builder_fee

    gateway = Hyperliquid(perp_dexs=["", "xyz"])
    wallet = Account.from_key(key.private_key)
    role = gateway.info({"type": "userRole", "user": wallet.address})
    if role["role"] == "missing":
        raise ValueError(
            f"Hyperliquid does not know {wallet.address}: "
            "an API wallet that has expired, or an account with no deposit yet"
        )
    is_agent = role["role"] == "agent"
    user = role["data"]["user"] if is_agent else wallet.address
    if gateway.fetch_user_abstraction(user) != "unifiedAccount":
        raise ValueError(
            f"Hyperliquid account {user} is not a unified account: "
            "switch it on Hyperliquid first"
        )
    if key.builder_fee:
        builder, fee = BUILDER_FEE["b"], BUILDER_FEE["f"]
        approved = gateway.fetch_max_builder_fee(user, builder) >= fee
        # 只有主钱包能签这个授权；没授权的单带上 builder 会被拒，就不带
        if not approved and not is_agent:
            action = {
                "type": "approveBuilderFee",
                "maxFeeRate": f"{fee / 1000}%",
                "builder": builder,
                "nonce": time.time_ns() // 1_000_000,
            }
            signature = sign_approve_builder_fee(wallet, action, True)
            response = gateway.submit_user_signed_action(action, signature)
            approved = response["status"] == "ok"
        if approved:
            gateway.builder = BUILDER_FEE
    return gateway, user, key.private_key


def _rebalance(gateway, reader, signer, targets: Mapping[str, float]) -> None:
    """照 ``targets`` 和此刻真实仓位的差额下单。没成交的不补，下一根 bar 重新算。

    Raises:
        OperationFailedError: 有单结果不明。隔一分钟再调一次：没到交易所的已经作废，到了的已经
            成交，按真实仓位补上剩下的。
    """
    markets = gateway.universe()

    def send(request: OrderRequest, mid: Decimal | None) -> None:
        name = f"{request.side} {request.quantity} {request.instrument_id}"
        market = markets[request.instrument_id]
        try:
            order = send_order(gateway, signer, request, market, mid)
        except OrderNotSentError:
            logger.exception("%s not sent", name)
            return
        if order.reason:
            logger.error("%s rejected: %s", name, order.reason)
        else:
            logger.info("%s filled %s @ %s", name, order.filled, order.average_price)

    for requests in plan_orders(
        {iid: Decimal(str(quantity)) for iid, quantity in targets.items()},
        {iid: position.quantity for iid, position in gateway.positions(reader).items()},
        markets,
    ):
        if requests:
            send_batch(gateway, requests, send)
