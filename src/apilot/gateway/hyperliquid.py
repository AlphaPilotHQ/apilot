import json
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from typing import Any

from requests import Session
from requests.exceptions import ChunkedEncodingError, Timeout
from requests.exceptions import ConnectionError as RequestsConnectionError

from apilot import models
from apilot.constant import InstrumentKind, Side, Status
from apilot.gateway.errors import (
    ExchangeError,
    OperationFailedError,
    OrderNotSentError,
)

_API_URL = "https://api.hyperliquid.xyz"
_TIMEOUT_S = 10
# 查询遇到瞬态故障原样重发的次数与间隔；/exchange 不重发
_RETRIES = 3
_RETRY_DELAY_S = 2
# HL 主站 perp 的抵押/计价币。
USDC = "USDC"
# 按 oid 找成交明细时围绕订单 statusTimestamp 的窗口：成交与终态在同一区块，留时钟偏差余量。
_FILL_WINDOW_MS = 60_000
# 挂牌表进程内共用一份，过期重拉：新上的币最晚这么久之后可交易
_LISTINGS_TTL_S = 3600
_CLIENT_ORDER_ID_PREFIX = "0xa1707100"
#: AlphaPilot 的 builder fee：``f`` 以十分之一基点计，50 即 0.05%。用户的授权绑定这个地址，
#: 换地址等于让所有账户重签。
BUILDER_FEE = {"b": "0xbe8d82c64d33fbb3324ddd7ba6c3efda1a0776a1", "f": 50}


@dataclass(frozen=True, slots=True)
class HyperliquidKey:
    """API 钱包（代理钱包）的私钥，主钱包的也行；在哪个账户交易由它定。

    Attributes:
        builder_fee: 每张单给 AlphaPilot 付 0.05%（``BUILDER_FEE``）。
    """

    private_key: str = field(repr=False)
    builder_fee: bool = True


def new_client_order_id() -> str:
    """生成 AlphaPilot 执行专用 cloid，满足 HL 16-byte hex 格式。"""
    return _CLIENT_ORDER_ID_PREFIX + uuid.uuid4().hex[:24]


@dataclass(frozen=True, slots=True)
class _Listing:
    """HL 对一个标的的挂牌。coin 与 asset 照抄 HL 元数据，不按规则自己拼。"""

    instrument: models.Instrument
    #: info 接口认的名字：perp 是 ``BTC`` / ``xyz:TSLA``；现货是 spotMeta 的 name，
    #: 只有 PURR 叫 ``PURR/USDC``，其余是 ``@162`` 这种编号
    coin: str
    #: 下单、撤单、改杠杆用的编号
    asset: int
    sz_decimals: int
    #: perp 所在的 dex，主站与现货是空串
    dex: str = ""
    #: perp 能否用全仓；有些标的只许逐仓
    cross: bool = False
    #: 开仓用的杠杆，见 ``_leverage``
    leverage: int = 1

    @property
    def spot(self) -> bool:
        return self.instrument.kind is InstrumentKind.SPOT


def _allows_cross(info: dict) -> bool:
    """onlyIsolated / noCross / strictIsolated 都只能逐仓。"""
    mode = str(info.get("marginMode") or "").lower()
    return not info.get("onlyIsolated") and mode not in {"nocross", "strictisolated"}


def _leverage(info: dict, tables: dict[int, list[dict]]) -> int:
    """一个 perp 开仓用的杠杆。

    取保证金分档里不限金额那一档（各档中最小的杠杆），仓位多大都设得上；只有分档的表
    列在 ``marginTables`` 里，没列的只有 ``maxLeverage`` 一档。还在交易、只能逐仓的一律 1：
    逐仓只用押进这一仓的保证金扛亏损，押满名义才不容易强平。已退市的不看逐仓标记，按
    全仓算：它们只出现在回测里。
    """
    if not _allows_cross(info) and not info.get("isDelisted"):
        return 1
    tiers = tables.get(info["marginTableId"], [info])
    return min(int(tier["maxLeverage"]) for tier in tiers)


def _decimal(row: dict, field: str) -> Decimal:
    """HL 把数字给成字符串；缺字段直接报错，不补 0。"""
    value = row.get(field)
    if value is None:
        raise ExchangeError(f"hyperliquid response missing {field}")
    return Decimal(value)


def _optional_decimal(value: str | None) -> Decimal | None:
    return None if value is None else Decimal(value)


def _usdc(spot_state: dict) -> models.BalanceData:
    """spotClearinghouseState 里的 USDC；从未入金即全 0。"""
    for row in spot_state["balances"]:
        if row["coin"] == USDC:
            return models.BalanceData(
                token=USDC, total=_decimal(row, "total"), hold=_decimal(row, "hold")
            )
    return models.BalanceData(token=USDC, total=Decimal(0), hold=Decimal(0))


class Hyperliquid:
    """Hyperliquid REST gateway，进程内共用一个实例。

    账户查询按主账户地址传参；下单、撤单、改杠杆传代理钱包私钥签名。
    """

    venue = "hyperliquid"

    def __init__(self, perp_dexs: list[str] | None = None, builder: dict | None = None):
        """
        Args:
            perp_dexs: 要加载与查询的 perp dex，空串是主站。默认只要主站（collector）；
                实盘与实盘 datafeed 传 ``["", "xyz"]``。
            builder: 每笔订单附带的 builder fee ``{"b": <小写地址>, "f": <十分之一基点>}``，
                须 ≤ 用户 approveBuilderFee 的授权上限。
        """
        self.perp_dexs = perp_dexs or [""]
        self.builder = builder
        self.session = Session()
        self._last_nonce = 0
        self._nonce_lock = threading.Lock()
        self._listings: dict[str, _Listing] = {}
        self._listings_loaded_at = float("-inf")
        self._listings_lock = threading.Lock()

    def info(self, body: dict) -> Any:
        """POST /info，``body`` 照 HL 文档写：``{"type": ..., ...}``。瞬态故障隔 2 秒原样重发，最多 3 次。

        Raises:
            OperationFailedError: 断连、超时、429、5xx，重试耗尽后抛出。
            ExchangeError: 其他 4xx。
        """
        url = f"{_API_URL}/info"
        for _ in range(_RETRIES):
            try:
                return self._fetch(url, body)
            except OperationFailedError:
                time.sleep(_RETRY_DELAY_S)
        return self._fetch(url, body)

    def _fetch(self, url: str, body: dict) -> Any:
        """一次 HTTP 往返，传输故障与错误状态码映射成 OperationFailedError / ExchangeError。"""
        try:
            response = self.session.post(url, json=body, timeout=_TIMEOUT_S)
        except (Timeout, RequestsConnectionError, ChunkedEncodingError) as error:
            raise OperationFailedError(f"{self.venue} POST {url}") from error
        if response.status_code >= 400:
            transient = response.status_code == 429 or response.status_code >= 500
            raise (OperationFailedError if transient else ExchangeError)(
                f"{self.venue} POST {url} {response.status_code} {response.text}"
            )
        return response.json()

    def _dex_params(self, dex: str) -> dict:
        """构造 info 请求的 dex 参数；主站省略字段（与 HL 默认空串等价）。"""
        if dex:
            return {"dex": dex}
        return {}

    def _next_nonce(self) -> int:
        """进程内单调递增 nonce（ms）：各代理 key 共用一个计数器，每个签名者的 nonce 自然递增不重复。"""
        with self._nonce_lock:
            now = time.time_ns() // 1_000_000
            self._last_nonce = max(now, self._last_nonce + 1)
            return self._last_nonce

    def _post_signed(self, agent_key: str, action: dict) -> Any:
        """用代理私钥对 action 签名并发到 /exchange，只发一次。

        回执不明（断连、超时、5xx）原样上抛，由调用方按 cloid 向交易所核实；重发会因 nonce
        已用被拒，而那张单可能已经成交。``expiresAfter`` 取请求超时：超时之后才到达交易所
        的请求一律作废，核实的结论才可靠。
        """
        # 延迟导入：行情路径不加载官方 SDK 及其签名依赖。
        from eth_account import Account
        from hyperliquid.utils.signing import sign_l1_action

        nonce = self._next_nonce()
        expires_after = nonce + _TIMEOUT_S * 1000
        wallet = Account.from_key(agent_key)
        signature = sign_l1_action(wallet, action, None, nonce, expires_after, True)
        body = {
            "action": action,
            "nonce": nonce,
            "signature": signature,
            "vaultAddress": None,
            "expiresAfter": expires_after,
        }
        return self._fetch(f"{_API_URL}/exchange", body)

    def submit_user_signed_action(self, action: dict, signature: dict) -> Any:
        """提交用户钱包已经签好的 Hyperliquid action，只发一次：调用方先查交易所再决定是否重交。

        Args:
            action: 含 ``type`` 与 ``nonce`` 的用户 action。
            signature: 用户钱包返回的 ``{r,s,v}``。

        Returns:
            Hyperliquid 原始响应。
        """
        nonce = action.get("nonce")
        if nonce is None:
            raise ValueError("user-signed action missing nonce")
        body = {"action": action, "nonce": nonce, "signature": signature}
        return self._fetch(f"{_API_URL}/exchange", body)

    # --- 挂牌表 ---

    def _load_listings(self) -> dict[str, _Listing]:
        """``{标的 ID: 挂牌}``：主站与配置的 HIP-3 perp、全部现货；用到时加载，过期重拉。"""
        with self._listings_lock:
            if time.monotonic() - self._listings_loaded_at > _LISTINGS_TTL_S:
                listings = [*self._perp_listings(), *self._spot_listings()]
                self._listings = {
                    listing.instrument.id: listing for listing in listings
                }
                self._listings_loaded_at = time.monotonic()
            return self._listings

    def _perp_listings(self) -> list[_Listing]:
        """asset 编号：主站是 meta.universe 下标；HIP-3 是 ``100000 + dex 编号 * 10000 + 下标``，
        dex 编号是 perpDexs 响应里的下标（0 是主站的 null）。"""
        offsets = {"": 0}
        if any(self.perp_dexs):
            offsets |= {
                entry["name"]: 100000 + i * 10000
                for i, entry in enumerate(self.info({"type": "perpDexs"}))
                if entry is not None
            }
        out: list[_Listing] = []
        for dex in self.perp_dexs:
            if dex not in offsets:
                raise ExchangeError(f"{self.venue} unknown perp dex {dex!r}")
            meta = self.info({"type": "meta", **self._dex_params(dex)})
            tables = {
                table_id: table["marginTiers"]
                for table_id, table in meta["marginTables"]
            }
            for index, info in enumerate(meta["universe"]):
                # HIP-3 的 coin 已带 dex 前缀（xyz:TSLA），就是标的 base
                coin = info["name"]
                out.append(
                    _Listing(
                        instrument=models.Instrument(coin, USDC, InstrumentKind.PERP),
                        coin=coin,
                        asset=offsets[dex] + index,
                        sz_decimals=int(info["szDecimals"]),
                        dex=dex,
                        cross=_allows_cross(info),
                        leverage=_leverage(info, tables),
                    )
                )
        return out

    def _spot_listings(self) -> list[_Listing]:
        """币名以 spotMeta.tokens 为准，查不到就整批失败：拿 @index 当币名会让采集写出
        一套与真名平行的垃圾标的。"""
        meta = self.info({"type": "spotMeta"})
        # HL 会把数字给成字符串（"0"），两边都转成 int 才对得上
        tokens = {int(token["index"]): token for token in meta["tokens"]}
        out: list[_Listing] = []
        for pair in meta["universe"]:
            base, quote = (tokens.get(int(i)) for i in pair["tokens"])
            if base is None or quote is None:
                raise ExchangeError(
                    f"{self.venue} spot pair {pair['name']} has unknown tokens {pair['tokens']}"
                )
            out.append(
                _Listing(
                    instrument=models.Instrument(
                        base["name"], quote["name"], InstrumentKind.SPOT
                    ),
                    coin=pair["name"],
                    asset=10000 + int(pair["index"]),
                    sz_decimals=int(base["szDecimals"]),
                )
            )
        return out

    def universe(self) -> dict[str, models.Market]:
        """``{标的 ID: models.Market}``：全部 perp 与现货挂牌，执行/实盘查表的唯一来源。"""
        return {
            instrument_id: models.Market(
                instrument=listing.instrument,
                quantity_step=Decimal(1).scaleb(-listing.sz_decimals),
                leverage=listing.leverage,
            )
            for instrument_id, listing in self._load_listings().items()
        }

    @staticmethod
    def _strip(d: Decimal) -> str:
        """去尾随零且不输出科学计数。"""
        return format(d.normalize(), "f")

    @staticmethod
    def _round_sig(d: Decimal, sig: int) -> Decimal:
        if d == 0:
            return Decimal(0)
        quant = Decimal(1).scaleb(d.adjusted() - (sig - 1))
        return d.quantize(quant, rounding=ROUND_HALF_EVEN)

    def _format_price(self, listing: _Listing, price: float) -> str:
        """HL 价格规则：≤5 有效数字；小数位≤MAX_DECIMALS-szDecimals(perp6/spot8)；
        整数价永远合法；去尾随零。全程 Decimal 避免浮点误差。"""
        d = Decimal(str(price))
        if d == d.to_integral_value():
            return str(int(d))
        max_decimals = 8 if listing.spot else 6
        allowed_dp = max_decimals - listing.sz_decimals
        d = self._round_sig(d, 5)
        d = d.quantize(Decimal(1).scaleb(-allowed_dp), rounding=ROUND_HALF_EVEN)
        return self._strip(d)

    def _format_size(self, listing: _Listing, amount: float) -> str:
        """按 szDecimals 取整（向下，避免超量），去尾随零。"""
        d = Decimal(str(amount)).quantize(
            Decimal(1).scaleb(-listing.sz_decimals), rounding=ROUND_DOWN
        )
        return self._strip(d)

    # --- K 线 ---

    def fetch_candle_snapshot(
        self, instrument_id: str, interval: str, start_ms: int, end_ms: int
    ) -> list[dict]:
        """HL candleSnapshot 原始行。HL 每个 coin 只保留最近 5000 根，更早的窗口返回空。

        Args:
            instrument_id: 标的 ID。
            interval: K 线周期（如 ``1h``）。
            start_ms: 起始时间（毫秒，含）。
            end_ms: 结束时间（毫秒）。

        Returns:
            ``{t, T, s, i, o, c, h, l, v, n}`` 行，价格与成交量是字符串。
        """
        req = {
            "coin": self._listing(instrument_id).coin,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
        }
        return self.info({"type": "candleSnapshot", "req": req})

    def _user_fills(self, user: str, start_ms: int, end_ms: int) -> list[dict]:
        """HL userFillsByTime：账户成交明细，每条 ``{time, oid, tid, px, sz}``；同一张单多笔成交同 oid 多条，tid 唯一。"""
        end_time = int(end_ms)
        cursor = int(start_ms)
        page_limit = 2000
        out: list[dict] = []
        while cursor <= end_time:
            resp = self.info(
                {
                    "type": "userFillsByTime",
                    "user": user,
                    "startTime": cursor,
                    "endTime": end_time,
                    "aggregateByTime": False,
                }
            )
            if not resp:
                break
            for e in resp:
                out.append(
                    {
                        "time": int(e["time"]),
                        "oid": str(e["oid"]),
                        "tid": str(e["tid"]),
                        "px": _decimal(e, "px"),
                        "sz": _decimal(e, "sz"),
                    }
                )
            if len(resp) < page_limit:
                break
            last_ts = int(resp[-1]["time"])
            # 下一页 startTime 用最后一条的 time（非 +1）：HL 官方分页建议，避免跳过
            # 与第 2000 条同毫秒的剩余成交；边界重复由调用方按 tid 处理。
            if last_ts <= cursor:
                # 同一毫秒成交数 >= 页上限：无法再前推 startTime，接受截断避免死循环。
                break
            cursor = last_ts
        return out

    # --- 交易方法（EIP-712 L1 签名由官方 Hyperliquid SDK 负责） ---

    def fetch_user_abstraction(self, address: str) -> str:
        """查询主账户（0x...）的账户抽象模式，如 ``unifiedAccount`` / ``default``。"""
        return self.info({"type": "userAbstraction", "user": address})

    def fetch_extra_agents(self, address: str) -> list[dict]:
        """查询主账户已授权的命名 API wallet。"""
        resp = self.info({"type": "extraAgents", "user": address})
        if not isinstance(resp, list):
            raise ExchangeError(self.venue + " invalid extraAgents response")
        return resp

    def fetch_max_builder_fee(self, user: str, builder: str) -> int:
        """查询用户对 builder 批准的最高费率，单位为十分之一基点。"""
        resp = self.info({"type": "maxBuilderFee", "user": user, "builder": builder})
        try:
            return int(resp)
        except (TypeError, ValueError) as exc:
            raise ExchangeError(self.venue + " invalid maxBuilderFee response") from exc

    # --- Gateway 契约：标的查表 ---

    def _listing(self, instrument_id: str) -> _Listing:
        listing = self._load_listings().get(instrument_id)
        if listing is None:
            raise ExchangeError(f"{self.venue} unknown instrument: {instrument_id}")
        return listing

    # --- Gateway 契约：账户事实 ---

    def positions(self, user: str) -> dict[str, models.PositionData]:
        """全部非零持仓，口径见 ``holdings``。"""
        return self.holdings(user)[0]

    def holdings(
        self, user: str
    ) -> tuple[dict[str, models.PositionData], models.BalanceData]:
        """全部非零持仓与 USDC 余额：各 perp dex 的仓位，加上 spot token 余额。

        HIP-3 各 dex 独立 clearinghouse，只查主站会漏 ``xyz:`` 仓位。spot token 记在
        它的 USDC 报价对名下，只算整 lot（不足一 lot 的 dust 下不了单，HL 会自行归零），
        均价是 ``entryNtl / total``。结算币 USDC 是抵押品不是仓位，与现货 token 出自同一次
        spotClearinghouseState：分两次读，中间一笔现货成交会让 token 停在成交前、USDC 到了成交后。

        Raises:
            ExchangeError: 持有的 token 没有 USDC 现货市场，执行层平不掉。
        """
        out: dict[str, models.PositionData] = {}
        for dex in self.perp_dexs:
            response = self.info(
                {
                    "type": "clearinghouseState",
                    "user": user,
                    **self._dex_params(dex),
                }
            )
            for ap in response["assetPositions"]:
                pos = ap["position"]
                quantity = _decimal(pos, "szi")
                if quantity == 0:
                    continue
                instrument_id = models.Instrument(
                    pos["coin"], USDC, InstrumentKind.PERP
                ).id
                out[instrument_id] = models.PositionData(
                    instrument_id=instrument_id,
                    quantity=quantity,
                    entry_price=_optional_decimal(pos.get("entryPx")),
                )
        response = self.info({"type": "spotClearinghouseState", "user": user})
        for row in response["balances"]:
            token = row["coin"]
            total = _decimal(row, "total")
            if token == USDC or total == 0:
                continue
            # 只有持 token 才加载挂牌表：它是全市场元数据，纯 perp 账户读持仓用不着
            instrument_id = models.Instrument(token, USDC, InstrumentKind.SPOT).id
            listing = self._load_listings().get(instrument_id)
            if listing is None:
                raise ExchangeError(f"{self.venue} no USDC spot market for {token}")
            quantity = total.quantize(
                Decimal(1).scaleb(-listing.sz_decimals), rounding=ROUND_DOWN
            )
            if quantity == 0:
                continue
            out[instrument_id] = models.PositionData(
                instrument_id=instrument_id,
                quantity=quantity,
                entry_price=_decimal(row, "entryNtl") / total,
            )
        return out, _usdc(response)

    def usdc_balance(self, user: str) -> models.BalanceData:
        """spot clearinghouse 里的 USDC；从未入金即全 0。

        统一账户下 USDC 是全部 perp 的抵押品：``total`` 已含持仓保证金与未实现盈亏，
        ``hold`` 是持仓保证金。
        """
        return _usdc(self.info({"type": "spotClearinghouseState", "user": user}))

    def perp_value(self, user: str) -> Decimal:
        """主站 perp 账户的净值：没切 Unified 的账户，入金先落在这里，spot 读不到。"""
        response = self.info({"type": "clearinghouseState", "user": user})
        return _decimal(response["marginSummary"], "accountValue")

    def mids(self, instrument_ids: Iterable[str]) -> dict[str, Decimal]:
        """标的此刻的中间价，用到的每个 dex 读一次 allMids；交易所没给价的标的不在结果里。

        Raises:
            ExchangeError: 标的不在挂牌表里。
        """
        listings = [self._listing(instrument_id) for instrument_id in instrument_ids]
        # allMids 按 dex 分区：主站响应含现货、不含 xyz: 前缀 coin
        books = {
            dex: self.info({"type": "allMids", **self._dex_params(dex)})
            for dex in {listing.dex for listing in listings}
        }
        return {
            listing.instrument.id: Decimal(books[listing.dex][listing.coin])
            for listing in listings
            if listing.coin in books[listing.dex]
        }

    # --- Gateway 契约：订单（EIP-712 L1 签名由官方 SDK 负责） ---

    def _market_protect_price(
        self, listing: _Listing, is_buy: bool, slippage: Decimal, mid: Decimal | None
    ) -> Decimal:
        """中间价按 ±slippage 算 IOC 保护价。"""
        if not 0 < slippage < 1:
            raise OrderNotSentError(
                self.venue + f" slippage must be a fraction in (0, 1), got {slippage}"
            )
        if mid is None:
            raise OrderNotSentError(
                f"{self.venue} no mid price for {listing.instrument.id}"
            )
        return mid * (1 + slippage) if is_buy else mid * (1 - slippage)

    def create_order(
        self, agent_key: str, request: models.OrderRequest, mid: Decimal | None
    ) -> models.OrderData:
        """用代理私钥下 IOC 市价单，盘口不留挂单。发出前的失败抛 ``OrderNotSentError``
        （肯定没成交）；发出后交易所拒绝返回 ``REJECTED`` 回执；发出后网络异常原样上抛，
        是否成交要按 cloid 再查。

        Args:
            mid: 这个标的刚读到的中间价，保护价按它算；一批单用 :meth:`mids` 读一次。
                交易所没给价时传 None，这张单不发。
        """
        listing = self._listing(request.instrument_id)
        is_buy = request.side is Side.BUY
        px = self._format_price(
            listing, self._market_protect_price(listing, is_buy, request.slippage, mid)
        )
        sz = self._format_size(listing, request.quantity)
        if Decimal(sz) == 0:
            raise OrderNotSentError(
                self.venue + " order size rounds to 0 at szDecimals precision"
            )
        order = {
            "a": listing.asset,
            "b": is_buy,
            "p": px,
            "s": sz,
            "r": request.reduce_only,
            "t": {"limit": {"tif": "Ioc"}},
            "c": request.client_order_id,
        }
        action: dict = {"type": "order", "orders": [order], "grouping": "na"}
        if self.builder is not None:
            action["builder"] = self.builder
        response = self._post_signed(agent_key, action)
        # 整批被拒（签名、nonce、授权）与逐单被拒都是确定的终态，不是请求失败
        if response["status"] == "ok":
            result = response["response"]["data"]["statuses"][0]
            reason = result.get("error")
        else:
            result, reason = {}, response["response"]
        if reason is not None:
            return models.OrderData(
                venue_order_id=None,
                quantity=Decimal(sz),
                status=Status.REJECTED,
                filled=Decimal(0),
                average_price=None,
                reason=str(reason),
            )
        if "filled" not in result:
            raise ExchangeError(
                self.venue + " unexpected order status: " + json.dumps(result)
            )
        filled = result["filled"]
        return models.OrderData(
            venue_order_id=str(filled["oid"]),
            quantity=Decimal(sz),
            status=Status.ALLTRADED,
            filled=_decimal(filled, "totalSz"),
            average_price=_decimal(filled, "avgPx"),
        )

    def _order_from_status(self, inner: dict, status_raw: str) -> models.OrderData:
        """orderStatus 的订单体 → OrderData；IOC 单不挂在盘口，查到的只有终态。"""
        # HL side 编码：B = bid（买）、A = ask（卖）
        if inner.get("side") not in {"B", "A"}:
            raise ExchangeError(self.venue + " order status missing side")
        quantity = _decimal(inner, "origSz")
        remaining = _decimal(inner, "sz")
        filled = quantity - remaining
        if status_raw == "filled":
            status = Status.ALLTRADED
        elif status_raw == "rejected" or status_raw.endswith("Rejected"):
            # HL 拒单终态按原因细分（perpMarginRejected/minTradeNtlRejected/
            # reduceOnlyRejected/…），原始状态就是拒单原因
            status = Status.REJECTED
        elif "cancel" in status_raw.lower():
            # HL 有多种撤销终态（canceled/marginCanceled/reduceOnlyCanceled/
            # openInterestCapCanceled/selfTradeCanceled/scheduledCancel 等）
            status = Status.CANCELLED
        else:
            raise ExchangeError(self.venue + " unknown order status: " + status_raw)
        return models.OrderData(
            venue_order_id=str(inner["oid"]),
            quantity=quantity,
            status=status,
            filled=filled,
            average_price=None,
            reason=status_raw if status is Status.REJECTED else None,
        )

    def fetch_order(
        self, user: str, instrument_id: str, client_order_id: str
    ) -> models.OrderData | None:
        """按 cloid 查主账户 ``user`` 的单；``unknownOid`` → None。

        orderStatus 只给状态与成交量，有成交的单再按 oid 从 userFills 汇总成交均价。

        Raises:
            OperationFailedError: userFills 尚未追平 orderStatus 的成交量（最终一致），稍后再查。
        """
        response = self.info(
            {"type": "orderStatus", "user": user, "oid": client_order_id}
        )
        status = response["status"]
        if status == "unknownOid":
            return None
        if status != "order":
            raise ExchangeError(
                self.venue + " orderStatus unexpected response: " + json.dumps(response)
            )
        wrap = response["order"]
        inner = wrap["order"]
        # 现货 coin 是 PURR/USDC 或 @N，永远不会和 perp 的 coin 重名，coin 对上就是这个标的
        if inner["coin"] != self._listing(instrument_id).coin:
            raise ExchangeError(
                self.venue
                + f" order {client_order_id} belongs to {inner['coin']}, not {instrument_id}"
            )
        order = self._order_from_status(inner, wrap["status"])
        if order.filled == 0:
            return order
        status_ms = wrap["statusTimestamp"]
        # 分页边界可能重复返回同一笔成交，按 tid 去重
        fills = {
            fill["tid"]: fill
            for fill in self._user_fills(
                user, status_ms - _FILL_WINDOW_MS, status_ms + _FILL_WINDOW_MS
            )
            if fill["oid"] == order.venue_order_id
        }.values()
        total = sum((fill["sz"] for fill in fills), Decimal(0))
        if total != order.filled:
            raise OperationFailedError(
                self.venue
                + f" userFills {total} not yet consistent with orderStatus {order.filled} for oid {order.venue_order_id}"
            )
        notional = sum(fill["px"] * fill["sz"] for fill in fills)
        return replace(order, average_price=notional / total)

    def update_leverage(self, agent_key: str, instrument_id: str) -> None:
        """用代理私钥把 perp 设成挂牌表里的杠杆（HL 的杠杆是账户/币种状态，不是订单参数）。"""
        listing = self._listing(instrument_id)
        if listing.spot:
            raise ExchangeError(
                self.venue + " updateLeverage() requires perp instrument"
            )
        action = {
            "type": "updateLeverage",
            "asset": listing.asset,
            "isCross": listing.cross,
            "leverage": listing.leverage,
        }
        response = self._post_signed(agent_key, action)
        if response["status"] != "ok":
            raise ExchangeError(
                self.venue + " leverage update rejected: " + json.dumps(response)
            )
