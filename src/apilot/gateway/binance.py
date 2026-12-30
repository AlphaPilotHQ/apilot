"""Binance USDⓈ-M 合约 REST gateway：USDT 本位的加密永续，单向持仓、全仓。

账户的读和写都要 API key 签名：查询、下单、改杠杆传同一个 ``BinanceKey``。支持两种账户，
各走一套账户接口：统一账户（Portfolio Margin，``papi``）和合约带单项目（``fapi``，Binance
用户能跟单）。普通的经典账户不支持。接口与字段照官方文档和官方连接器
（binance/binance-connector-python）。Binance 的 coin 带倍数前缀（``1000PEPE``），和别家
的币怎么对应见 ``bars.binance_coin``，这里照抄挂牌表。
"""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any
from urllib.parse import urlencode

from requests import Session
from requests.exceptions import ChunkedEncodingError, Timeout
from requests.exceptions import ConnectionError as RequestsConnectionError

from apilot import models
from apilot.constant import (
    MAX_LEVERAGE,
    MIN_ORDER_NOTIONAL,
    InstrumentKind,
    Side,
    Status,
)
from apilot.gateway.errors import (
    ExchangeError,
    OperationFailedError,
    OrderNotSentError,
)

#: 行情与挂牌表
_MARKET_URL = "https://fapi.binance.com"
_ACCOUNT_INFO_URL = "https://api.binance.com/sapi/v1/account/info"
_SPOT_ACCOUNT_URL = "https://api.binance.com/api/v3/account"
_RESTRICTIONS_URL = "https://api.binance.com/sapi/v1/account/apiRestrictions"
_LEAD_STATUS_URL = "https://api.binance.com/sapi/v1/copyTrading/futures/userStatus"
_TIMEOUT_S = 10
# 查询遇到瞬态故障原样重发的次数与间隔；下单不重发
_RETRIES = 3
_RETRY_DELAY_S = 2
#: 签名请求晚这么久才到交易所就作废。比请求超时短：等到超时的单要么已经处理、要么已经
#: 作废，按 client id 核实的结论才可靠
_RECV_WINDOW_MS = 5000
#: 带单项目每 10 秒最多收 20 单，超了会被拒：同一把 key 的两张单至少隔这么久，留一点余量
_LEAD_ORDER_GAP_S = 0.55
# 挂牌表进程内共用一份，过期重拉：新上的币最晚这么久之后可交易
_LISTINGS_TTL_S = 3600
USDT = "USDT"
#: 结果不明的错误码（官方 10xx 里的服务端与网络故障）：请求可能已经处理
_UNKNOWN_CODES = frozenset({-1000, -1001, -1006, -1007, -1008, -1016})
_ORDER_NOT_FOUND = -2013
#: IOC 单的终态 → 回执状态；NEW、PARTIALLY_FILLED 还没到终态，不在里面
_STATUS = {
    "FILLED": Status.ALLTRADED,
    "EXPIRED": Status.CANCELLED,
    "EXPIRED_IN_MATCH": Status.CANCELLED,
    "CANCELED": Status.CANCELLED,
    "REJECTED": Status.REJECTED,
}


class BinanceRejectedError(ExchangeError):
    """Binance 用错误码拒绝了请求，请求没有被执行。"""

    def __init__(self, code: int, message: str):
        super().__init__(f"binance {code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class BinanceKey:
    """一个 API key：要开交易权限、绑定调用方的出口 IP，不要提现权限。"""

    api_key: str
    api_secret: str = field(repr=False)
    #: 合约带单项目的 key；不是就按统一账户用
    lead: bool = False


@dataclass(frozen=True, slots=True)
class _Api:
    """一种账户的账户接口。两种账户的参数和应答字段相同，不同的只有这里列的。"""

    #: key 的权限（``apiRestrictions``）里管下单的那一项
    permission: str
    #: 持仓模式、杠杆和订单接口的前缀，后面的路径两种账户相同
    trade: str
    positions: str
    account: str
    #: ``account`` 应答里的净值与可用余额
    equity: str
    available: str


_UNIFIED = _Api(
    permission="enablePortfolioMarginTrading",
    trade="https://papi.binance.com/papi/v1/um",
    positions="https://papi.binance.com/papi/v1/um/positionRisk",
    account="https://papi.binance.com/papi/v1/account",
    # accountEquity 是打过抵押折扣的，净值取没打折的
    equity="actualEquity",
    available="totalAvailableBalance",
)
_LEAD = _Api(
    permission="enableFutures",
    trade="https://fapi.binance.com/fapi/v1",
    positions="https://fapi.binance.com/fapi/v3/positionRisk",
    account="https://fapi.binance.com/fapi/v3/account",
    equity="totalMarginBalance",
    available="availableBalance",
)


def _api(key: BinanceKey) -> _Api:
    return _LEAD if key.lead else _UNIFIED


@dataclass(frozen=True, slots=True)
class _Listing:
    """Binance 对一个标的的挂牌，照抄 exchangeInfo。"""

    instrument: models.Instrument
    #: 接口认的名字，``BTCUSDT``
    symbol: str
    quantity_step: Decimal
    tick_size: Decimal
    #: 一张单最少的名义额：多数合约 5 美元，BTC 50；比平台的下限低的按平台的
    min_notional: Decimal
    #: 限价最多偏离标记价的比例（PERCENT_PRICE 上下两侧里小的那个）
    price_band: Decimal


def _listing(row: dict) -> _Listing:
    filters = {f["filterType"]: f for f in row["filters"]}
    percent = filters["PERCENT_PRICE"]
    return _Listing(
        instrument=models.Instrument(row["baseAsset"], USDT, InstrumentKind.PERP),
        symbol=row["symbol"],
        quantity_step=Decimal(filters["LOT_SIZE"]["stepSize"]),
        tick_size=Decimal(filters["PRICE_FILTER"]["tickSize"]),
        min_notional=max(
            Decimal(MIN_ORDER_NOTIONAL), Decimal(filters["MIN_NOTIONAL"]["notional"])
        ),
        price_band=min(
            Decimal(percent["multiplierUp"]) - 1, 1 - Decimal(percent["multiplierDown"])
        ),
    )


def _strip(d: Decimal) -> str:
    """去尾随零且不输出科学计数。"""
    return format(d.normalize(), "f")


def _client_id(client_order_id: str) -> str:
    """执行层的 client id 是 ``0x`` 加 32 位十六进制；统一账户最长只收 32 个字符，去掉前缀。"""
    return client_order_id.removeprefix("0x")


class Binance:
    """Binance USDⓈ-M 合约 REST gateway，进程内共用一个实例。"""

    venue = "binance"

    def __init__(self) -> None:
        self.session = Session()
        self._listings: dict[str, _Listing] = {}
        self._listings_loaded_at = float("-inf")
        self._listings_lock = threading.Lock()
        #: 带单 key → 下一张单最早能发的时刻
        self._lead_slots: dict[str, float] = {}
        self._lead_slots_lock = threading.Lock()

    # --- HTTP ---

    def _send(self, method: str, url: str, params: dict, key: BinanceKey | None) -> Any:
        """一次 HTTP 往返；带 ``key`` 的请求按 HMAC-SHA256 签名。

        Raises:
            OperationFailedError: 断连、超时、限流、5xx，或交易所说结果不明。
            BinanceRejectedError: 交易所用错误码拒绝，请求没有被执行。
        """
        headers = {}
        if key is not None:
            params = {
                **params,
                "recvWindow": _RECV_WINDOW_MS,
                "timestamp": time.time_ns() // 1_000_000,
            }
            headers["X-MBX-APIKEY"] = key.api_key
        query = urlencode(params)
        if key is not None:
            # 签的是整条查询串，signature 放在最后
            signature = hmac.new(
                key.api_secret.encode(), query.encode(), hashlib.sha256
            ).hexdigest()
            query += f"&signature={signature}"
        try:
            response = self.session.request(
                method, f"{url}?{query}", headers=headers, timeout=_TIMEOUT_S
            )
        except (Timeout, RequestsConnectionError, ChunkedEncodingError) as error:
            raise OperationFailedError(f"{self.venue} {method} {url}") from error
        if response.status_code < 400:
            return response.json()
        failure = f"{self.venue} {method} {url} {response.status_code} {response.text}"
        # 408 是后端超时、418 / 429 是限流、403 没有错误码的是防火墙拦的
        if response.status_code in (408, 418, 429) or response.status_code >= 500:
            raise OperationFailedError(failure)
        try:
            error = response.json()
            code, message = error["code"], error["msg"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OperationFailedError(failure) from exc
        if code in _UNKNOWN_CODES:
            raise OperationFailedError(failure)
        raise BinanceRejectedError(code, message)

    def _get(self, url: str, key: BinanceKey | None = None, **params: Any) -> Any:
        """GET；瞬态故障隔 2 秒原样重发，最多 3 次，带 ``key`` 的每次重新签名。

        Raises:
            OperationFailedError: 重试耗尽。
            BinanceRejectedError: 交易所拒绝。
        """
        for _ in range(_RETRIES):
            try:
                return self._send("GET", url, params, key)
            except OperationFailedError:
                time.sleep(_RETRY_DELAY_S)
        return self._send("GET", url, params, key)

    # --- 挂牌表 ---

    def _load_listings(self) -> dict[str, _Listing]:
        """``{标的 ID: 挂牌}``：在交易的 USDT 本位加密永续；用到时加载，过期重拉。

        还没有现货的币先上的盘前合约（``PREMARKET``）也算，和行情里收的一样。股票、商品类
        合约、USDC 本位、交割合约和已经停止交易等待结算的都不在里面。
        """
        with self._listings_lock:
            if time.monotonic() - self._listings_loaded_at > _LISTINGS_TTL_S:
                rows = self._get(f"{_MARKET_URL}/fapi/v1/exchangeInfo")["symbols"]
                listings = [
                    _listing(row)
                    for row in rows
                    if row["contractType"] == "PERPETUAL"
                    and row["status"] == "TRADING"
                    and row["quoteAsset"] == USDT
                    and row["underlyingType"] in ("COIN", "PREMARKET")
                ]
                self._listings = {
                    listing.instrument.id: listing for listing in listings
                }
                self._listings_loaded_at = time.monotonic()
            return self._listings

    def _listing(self, instrument_id: str) -> _Listing:
        listing = self._load_listings().get(instrument_id)
        if listing is None:
            raise ExchangeError(f"{self.venue} unknown instrument: {instrument_id}")
        return listing

    def universe(self) -> dict[str, models.Market]:
        """``{标的 ID: models.Market}``：全部可交易的永续。

        杠杆统一取平台的总仓位上限，综合行情的回测也按它算保证金。不取各合约的最高杠杆：
        Binance 的杠杆越高，一个合约能开的名义额上限越低。
        """
        return {
            instrument_id: models.Market(
                instrument=listing.instrument,
                quantity_step=listing.quantity_step,
                leverage=MAX_LEVERAGE,
                min_notional=listing.min_notional,
            )
            for instrument_id, listing in self._load_listings().items()
        }

    # --- Gateway 契约：账户事实 ---

    def uid(self, key: BinanceKey) -> str:
        """这把 key 所在账户的编号。一个账户能建多把 key，子账户各有自己的编号：两把 key
        是不是同一个账户看它。"""
        return str(self._get(_SPOT_ACCOUNT_URL, key, omitZeroBalances="true")["uid"])

    def unified(self, key: BinanceKey) -> bool:
        """这把 key 的账户是不是统一账户。"""
        return self._get(_ACCOUNT_INFO_URL, key)["isPortfolioMarginRetailEnabled"]

    def leads(self, key: BinanceKey) -> bool:
        """这把 key 是不是合约带单项目的。带单员自己主账户的 key 答否。"""
        return self._get(_LEAD_STATUS_URL, key)["data"]["isLeadTrader"]

    def can_trade(self, key: BinanceKey) -> bool:
        """这把 key 开没开交易权限。新建的 key 只有读取权限，查询都通，到下单才被拒。"""
        return self._get(_RESTRICTIONS_URL, key)[_api(key).permission]

    def positions(self, key: BinanceKey) -> dict[str, models.PositionData]:
        """全部非零持仓。

        Raises:
            ExchangeError: 账户是双向持仓，或持有挂牌表之外的合约（股票类、USDC 本位）：
                执行层只管单向的加密永续，这样的仓位它平不掉。
        """
        symbols = {
            listing.symbol: instrument_id
            for instrument_id, listing in self._load_listings().items()
        }
        out: dict[str, models.PositionData] = {}
        for row in self._get(_api(key).positions, key):
            quantity = Decimal(row["positionAmt"])
            if quantity == 0:
                continue
            instrument_id = symbols.get(row["symbol"])
            if instrument_id is None or row["positionSide"] != "BOTH":
                raise ExchangeError(
                    f"{self.venue} position {row['symbol']} {row['positionSide']} "
                    "is not a one-way position in a listed USDT perpetual"
                )
            out[instrument_id] = models.PositionData(
                instrument_id=instrument_id,
                quantity=quantity,
                entry_price=Decimal(row["entryPrice"]),
            )
        return out

    def balance(self, key: BinanceKey) -> models.BalanceData:
        """账户净值，已含未实现盈亏：统一账户是里面全部资产（杠杆钱包和合约钱包）折成美元的
        市值，带单项目是项目自己的保证金余额，不含跟单者的钱。"""
        api = _api(key)
        account = self._get(api.account, key)
        total = Decimal(account[api.equity])
        return models.BalanceData(
            token=USDT,
            total=total,
            hold=total - Decimal(account[api.available]),
        )

    def holdings(
        self, key: BinanceKey
    ) -> tuple[dict[str, models.PositionData], models.BalanceData]:
        """全部非零持仓与 USDT 余额，口径见 ``positions`` 与 ``balance``。"""
        return self.positions(key), self.balance(key)

    def mids(self, instrument_ids: Iterable[str]) -> dict[str, Decimal]:
        """标的此刻的中间价（买一卖一的均值）；盘口缺一侧的标的不在结果里。

        Raises:
            ExchangeError: 标的不在挂牌表里。
        """
        listings = [self._listing(instrument_id) for instrument_id in instrument_ids]
        book = {
            row["symbol"]: (Decimal(row["bidPrice"]), Decimal(row["askPrice"]))
            for row in self._get(f"{_MARKET_URL}/fapi/v1/ticker/bookTicker")
        }
        return {
            listing.instrument.id: sum(book[listing.symbol]) / 2
            for listing in listings
            if all(book.get(listing.symbol, (0, 0)))
        }

    # --- Gateway 契约：账户设置 ---

    def prepare(self, key: BinanceKey) -> None:
        """开始交易前把账户调成执行层要的样子：单向持仓，已经是的不动。

        Raises:
            BinanceRejectedError: 账户有挂单或持仓，持仓模式改不了。
        """
        trade = _api(key).trade
        if self._get(f"{trade}/accountConfig", key)["dualSidePosition"]:
            self._send(
                "POST",
                f"{trade}/positionSide/dual",
                {"dualSidePosition": "false"},
                key,
            )

    def update_leverage(self, key: BinanceKey, instrument_id: str) -> None:
        """把一个合约的杠杆设成 ``universe`` 给的（杠杆是账户在这个合约上的状态，不是订单
        参数）。保证金模式不用设：统一账户只有全仓，带单项目默认全仓。

        Raises:
            BinanceRejectedError: 这个合约不许开这么高的杠杆。
        """
        self._send(
            "POST",
            f"{_api(key).trade}/leverage",
            {
                "symbol": self._listing(instrument_id).symbol,
                "leverage": MAX_LEVERAGE,
            },
            key,
        )

    # --- Gateway 契约：订单 ---

    def create_order(
        self, key: BinanceKey, request: models.OrderRequest, mid: Decimal | None
    ) -> models.OrderData:
        """下单，盘口不留挂单：统一账户用带保护价的 IOC 限价单，带单项目用市价单。发出前的
        失败抛 ``OrderNotSentError``（肯定没成交）；交易所拒绝返回 ``REJECTED`` 回执；结果
        不明的原样上抛，是否成交要按 client id 再查。

        带单员的市价单立即触发跟单，限价单要全部成交才触发：部分成交的 IOC 单，跟单者跟不上。

        下单的应答不带成交均价（2026-06 起），回执是下单后再查一次单得到的；这次查单失败
        也算结果不明。

        Args:
            mid: 这个标的刚读到的中间价，保护价按它算；一批单用 :meth:`mids` 读一次。
                交易所没给价时传 None，这张单不发。
        """
        listing = self._listing(request.instrument_id)
        if mid is None:
            raise OrderNotSentError(
                f"{self.venue} no mid price for {request.instrument_id}"
            )
        is_buy = request.side is Side.BUY
        if key.lead:
            kind = {"type": "MARKET"}
        else:
            # 限价偏离标记价超过 PERCENT_PRICE 会被拒（BTC 只许 3%，清仓想放到 5%）；手里是
            # 中间价不是标记价，只用这个范围的一半
            slippage = min(request.slippage, listing.price_band / 2)
            price = mid * (1 + slippage if is_buy else 1 - slippage)
            # 买价向下、卖价向上取到价格步长：取整只收紧保护价，不放宽
            price = (price / listing.tick_size).to_integral_value(
                ROUND_FLOOR if is_buy else ROUND_CEILING
            ) * listing.tick_size
            kind = {"type": "LIMIT", "timeInForce": "IOC", "price": _strip(price)}
        quantity = request.quantity // listing.quantity_step * listing.quantity_step
        if quantity == 0:
            raise OrderNotSentError(
                f"{self.venue} order size rounds to 0 at step {listing.quantity_step}"
            )
        if key.lead:
            self._wait_lead_slot(key)
        try:
            self._send(
                "POST",
                f"{_api(key).trade}/order",
                {
                    "symbol": listing.symbol,
                    "side": "BUY" if is_buy else "SELL",
                    **kind,
                    "quantity": _strip(quantity),
                    "reduceOnly": "true" if request.reduce_only else "false",
                    "newClientOrderId": _client_id(request.client_order_id),
                    # 等撮合出终态再返回，紧接着的查单读到的就是终态
                    "newOrderRespType": "RESULT",
                },
                key,
            )
        except BinanceRejectedError as error:
            return models.OrderData(
                venue_order_id=None,
                quantity=quantity,
                status=Status.REJECTED,
                filled=Decimal(0),
                average_price=None,
                reason=str(error),
            )
        order = self.fetch_order(key, request.instrument_id, request.client_order_id)
        if order is None:
            raise OperationFailedError(
                f"{self.venue} order {request.client_order_id} was accepted "
                "but cannot be queried yet"
            )
        return order

    def _wait_lead_slot(self, key: BinanceKey) -> None:
        """排到这把带单 key 的下一个发单时刻再返回；一批单是并行发的，各等各的。"""
        with self._lead_slots_lock:
            now = time.monotonic()
            slot = max(now, self._lead_slots.get(key.api_key, now))
            self._lead_slots[key.api_key] = slot + _LEAD_ORDER_GAP_S
        time.sleep(slot - now)

    def _order(self, row: dict) -> models.OrderData:
        """查单的应答 → OrderData。

        Raises:
            OperationFailedError: 订单还没到终态，稍后再查。
        """
        status = _STATUS.get(row["status"])
        if status is None:
            raise OperationFailedError(
                f"{self.venue} order {row['clientOrderId']} is still {row['status']}"
            )
        filled = Decimal(row["executedQty"])
        return models.OrderData(
            venue_order_id=str(row["orderId"]),
            quantity=Decimal(row["origQty"]),
            status=status,
            filled=filled,
            average_price=Decimal(row["avgPrice"]) if filled else None,
            reason=row["status"] if status is Status.REJECTED else None,
        )

    def fetch_order(
        self, key: BinanceKey, instrument_id: str, client_order_id: str
    ) -> models.OrderData | None:
        """按 client id 查单；交易所没有这张单 → None。

        Raises:
            OperationFailedError: 订单还没到终态，稍后再查。
        """
        try:
            order = self._get(
                f"{_api(key).trade}/order",
                key,
                symbol=self._listing(instrument_id).symbol,
                origClientOrderId=_client_id(client_order_id),
            )
        except BinanceRejectedError as error:
            if error.code == _ORDER_NOT_FOUND:
                return None
            raise
        return self._order(order)
