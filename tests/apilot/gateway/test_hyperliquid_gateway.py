import json
import time
from decimal import Decimal

import pytest
import requests
from apilot.constant import InstrumentKind, Offset, Side, Status
from apilot.gateway.hyperliquid import (
    ExchangeError,
    Hyperliquid,
    OperationFailedError,
    OrderNotSentError,
    _Listing,
)
from apilot.models import BalanceData, Instrument, OrderRequest

# ---------- mock 数据 ----------

PERP_META_RESPONSE = {
    "universe": [
        {
            "name": "ETH",
            "szDecimals": 4,
            "maxLeverage": 25,
            "marginTableId": 25,
            "onlyIsolated": False,
        },
        {
            "name": "BTC",
            "szDecimals": 5,
            "maxLeverage": 40,
            "marginTableId": 56,
            "onlyIsolated": False,
        },
        {
            "name": "RLB",
            "szDecimals": 0,
            "maxLeverage": 3,
            "marginTableId": 3,
            "onlyIsolated": True,
            "marginMode": "strictIsolated",
            "isDelisted": True,
        },
    ],
    # 只有分档的表列出来：BTC 超过 1.5 亿美元降到 20×
    "marginTables": [
        [
            56,
            {
                "description": "",
                "marginTiers": [
                    {"lowerBound": "0.0", "maxLeverage": 40},
                    {"lowerBound": "150000000.0", "maxLeverage": 20},
                ],
            },
        ]
    ],
}

SPOT_META_RESPONSE = {
    "universe": [
        {
            "tokens": [1, 0],
            "name": "ETH/USDC",
            "index": 0,
            "isCanonical": True,
        },
    ],
    "tokens": [
        {
            "name": "USDC",
            "szDecimals": 2,
            "weiDecimals": 6,
            "index": 0,
            "tokenId": "0x1234",
        },
        {
            "name": "ETH",
            "szDecimals": 4,
            "weiDecimals": 18,
            "index": 1,
            "tokenId": "0x5678",
        },
    ],
}

# HIP-3 xyz dex（perp_dex_index=1 → asset id = 100000 + 1*10000 + index）
XYZ_META_RESPONSE = {
    "universe": [
        {
            "name": "xyz:XYZ100",
            "szDecimals": 4,
            "maxLeverage": 30,
            "marginTableId": 30,
        },
        {
            "name": "xyz:TSLA",
            "szDecimals": 3,
            "maxLeverage": 10,
            "marginTableId": 10,
            "onlyIsolated": True,
            "marginMode": "noCross",
        },
    ],
    "marginTables": [],
    "collateralToken": 0,
}

PERP_DEXS_RESPONSE = [
    None,
    {
        "name": "xyz",
        "fullName": "XYZ",
        "deployer": "0x" + "8" * 40,
    },
]

CANDLE_RESPONSE = [
    {
        "t": 1700000000000,
        "T": 1700003600000,
        "s": "ETH",
        "i": "1h",
        "o": "3500.0",
        "c": "3510.0",
        "h": "3520.0",
        "l": "3490.0",
        "v": "1234.5678",
        "n": 100,
    },
    {
        "t": 1700003600000,
        "T": 1700007200000,
        "s": "ETH",
        "i": "1h",
        "o": "3510.0",
        "c": "3505.0",
        "h": "3515.0",
        "l": "3500.0",
        "v": "987.1234",
        "n": 80,
    },
]

# ---------- helpers ----------

ETH_PERP = _Listing(
    Instrument("ETH", "USDC", InstrumentKind.PERP), "ETH", 0, 4, cross=True, leverage=25
)
ETH_SPOT = _Listing(Instrument("ETH", "USDC", InstrumentKind.SPOT), "@1", 10001, 4)
TSLA_XYZ = _Listing(
    Instrument("xyz:TSLA", "USDC", InstrumentKind.PERP),
    "xyz:TSLA",
    110001,
    3,
    dex="xyz",
)


WALLET = "0x" + "2" * 40
AGENT_KEY = "0x" + "1" * 64


def _with_listings(hl: Hyperliquid, *listings: _Listing) -> Hyperliquid:
    """直接装好挂牌表，不走 meta / spotMeta 请求。"""
    hl._listings = {listing.instrument.id: listing for listing in listings}
    hl._listings_loaded_at = time.monotonic()
    return hl


@pytest.fixture
def hl() -> Hyperliquid:
    """未加载市场、未配置密钥的干净 gateway。"""
    return Hyperliquid()


def _perp_exchange(**kwargs) -> Hyperliquid:
    """只挂了 ETH 永续的 gateway。"""
    return _with_listings(Hyperliquid(**kwargs), ETH_PERP)


def _make_exchange_with_fetch(mock_fetch) -> Hyperliquid:
    hl = _perp_exchange()
    hl._fetch = mock_fetch
    return hl


def _spy_fetch(hl: Hyperliquid, *responses) -> list:
    """按序返回 responses（用尽后返回 []），并把每次请求的 body 记进返回的 list。"""
    captured: list = []
    queue = list(responses)

    def mock_fetch(url, body):
        captured.append(body)
        return queue.pop(0) if queue else []

    hl._fetch = mock_fetch
    return captured


# ========== TestNonce ==========


class TestNonce:
    def test_nonce_strictly_increases_on_same_ms(self, hl, monkeypatch):
        """HL 按 nonce 在时间窗去重：同一毫秒内多次下单，nonce 也必须严格递增。"""
        monkeypatch.setattr(time, "time_ns", lambda: 1_700_000_000_000_000_000)
        nonces = [hl._next_nonce() for _ in range(10)]
        assert nonces == sorted(set(nonces))


# ========== 传输层 ==========


def _response(status: int, text: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = text.encode()
    return response


class _Session:
    """按序回放 HTTP 响应或传输异常。"""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.urls: list[str] = []

    def post(self, url, **kwargs):
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestTransport:
    @pytest.fixture(autouse=True)
    def _no_sleep(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)

    @pytest.mark.parametrize(
        "failure",
        [
            requests.Timeout(),
            requests.ConnectionError(),
            _response(429, "rate limited"),
            _response(502, "bad gateway"),
        ],
    )
    def test_transient_failure_is_resent(self, hl, failure):
        hl.session = _Session(failure, _response(200, '{"ok": true}'))
        assert hl.info({"type": "meta"}) == {"ok": True}
        assert hl.session.urls == ["https://api.hyperliquid.xyz/info"] * 2

    def test_gives_up_after_three_resends(self, hl):
        hl.session = _Session(*[requests.Timeout()] * 4)
        with pytest.raises(OperationFailedError):
            hl.info({"type": "meta"})
        assert len(hl.session.urls) == 4

    def test_exchange_request_is_never_resent(self):
        """回执不明时重发会因 nonce 已用被拒，而第一次可能已经成交：只发一次，交给 cloid 核实。"""
        hl = _perp_exchange()
        hl.session = _Session(_response(200, json.dumps(MIDS)), requests.Timeout())
        with pytest.raises(OperationFailedError):
            hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        assert hl.session.urls == [
            "https://api.hyperliquid.xyz/info",
            "https://api.hyperliquid.xyz/exchange",
        ]

    def test_client_error_is_not_resent(self, hl):
        hl.session = _Session(_response(422, "Failed to deserialize the JSON body"))
        with pytest.raises(ExchangeError, match="422 Failed to deserialize"):
            hl.info({"type": "bogus"})
        assert len(hl.session.urls) == 1


class TestUserSignedAction:
    def test_submit_user_signed_action_uses_action_nonce(self, hl):
        captured = []
        hl._fetch = lambda url, body: captured.append((url, body)) or {"status": "ok"}
        action = {
            "type": "sendAsset",
            "nonce": 1700000000000,
            "destination": "0x" + "1" * 40,
        }
        signature = {"r": "0x1", "s": "0x2", "v": 27}

        hl.submit_user_signed_action(action, signature)

        assert captured == [
            (
                "https://api.hyperliquid.xyz/exchange",
                {"action": action, "nonce": 1700000000000, "signature": signature},
            )
        ]


# ========== 挂牌表 ==========


class TestListings:
    """coin 与 asset 照抄 HL 元数据，不按规则自己拼。"""

    def _make(self, *, perp_dexs=None, spot_meta=SPOT_META_RESPONSE) -> Hyperliquid:
        hl = Hyperliquid(perp_dexs=perp_dexs)

        def mock_fetch(url, req):
            if req["type"] == "perpDexs":
                return PERP_DEXS_RESPONSE
            if req["type"] == "meta":
                return (
                    XYZ_META_RESPONSE if req.get("dex") == "xyz" else PERP_META_RESPONSE
                )
            if req["type"] == "spotMeta":
                return spot_meta
            raise AssertionError(req)

        hl._fetch = mock_fetch
        return hl

    def test_shared_listings_reload_after_ttl(self, monkeypatch):
        """进程内只有一份挂牌表：不过期重拉，新上的币到重启前都查不到。"""
        hl = self._make()
        calls = []
        fetch = hl._fetch
        hl._fetch = lambda url, req: calls.append(req["type"]) or fetch(url, req)
        clock = iter([0.0, 0.0, 100.0, 3700.0, 3700.0])
        monkeypatch.setattr(time, "monotonic", lambda: next(clock))

        hl.universe()
        hl.universe()
        assert calls.count("spotMeta") == 1
        hl.universe()
        assert calls.count("spotMeta") == 2

    def test_perp_and_spot_listings_feed_the_universe(self):
        """perp 取保证金分档里不限金额那一档的杠杆；现货全额付款，是 1。

        已退市的只能逐仓币按全仓算：按 1 算的话，回测里选到它的池子策略一加杠杆就整次报错。
        """
        hl = self._make()

        assert hl._listing("BTC-USDC-PERP") == _Listing(
            Instrument("BTC", "USDC", InstrumentKind.PERP),
            "BTC",
            1,
            5,
            cross=True,
            leverage=20,
        )
        assert hl._listing("ETH-USDC-SPOT").coin == "ETH/USDC"
        universe = hl.universe()
        assert universe["BTC-USDC-PERP"].quantity_step == Decimal("0.00001")
        assert [
            universe[i].leverage
            for i in ("ETH-USDC-PERP", "ETH-USDC-SPOT", "RLB-USDC-PERP")
        ] == [25, 1, 3]

    def test_spot_coin_is_the_pair_name_from_spot_meta(self):
        """HL 认的现货 coin 是 spotMeta 的 name：PURR 叫 PURR/USDC，其余是 @index。
        按规则拼成 @0 会取不到价，截成 "PURR" 会拿到永续的 K 线。

        index 与 tokens 写成字符串：HL 实际响应就是这个形态。
        """
        spot_meta = {
            "universe": [
                {"tokens": ["1", "0"], "name": "PURR/USDC", "index": "0"},
                {"tokens": ["197", "0"], "name": "@142", "index": "142"},
            ],
            "tokens": [
                {"name": "USDC", "szDecimals": "2", "index": "0"},
                {"name": "PURR", "szDecimals": "0", "index": "1"},
                {"name": "UBTC", "szDecimals": "5", "index": "197"},
            ],
        }
        hl = self._make(spot_meta=spot_meta)

        purr = hl._listing("PURR-USDC-SPOT")
        ubtc = hl._listing("UBTC-USDC-SPOT")
        assert (purr.coin, purr.asset, purr.sz_decimals) == ("PURR/USDC", 10000, 0)
        assert (ubtc.coin, ubtc.asset, ubtc.sz_decimals) == ("@142", 10142, 5)

    def test_spot_missing_token_names_fails_closed(self):
        """tokens 缺失时不能退回 @index 当币名。

        真实事故：spotMeta.tokens 某轮返回不全，全部现货 base 退化成 "@1"/"@142"，
        collector 按 base 建 series，写出一整套与真名平行的垃圾标的。
        """
        spot_meta = {
            "universe": [{"tokens": [197, 0], "name": "@142", "index": 142}],
            "tokens": [{"name": "USDC", "szDecimals": 2, "index": 0}],
        }
        with pytest.raises(ExchangeError, match="unknown tokens"):
            self._make(spot_meta=spot_meta).universe()

    def test_hip3_asset_encodes_the_dex_index(self):
        hl = self._make(perp_dexs=["", "xyz"])

        assert hl._listing("xyz:TSLA-USDC-PERP") == TSLA_XYZ
        assert hl._listing("xyz:XYZ100-USDC-PERP").asset == 110000


class TestFetchCandleSnapshot:
    def test_asks_by_the_listing_coin(self):
        """PURR 现货要用 PURR/USDC 去问；"PURR" 是永续，拿到的是另一份行情。"""
        purr = _Listing(
            Instrument("PURR", "USDC", InstrumentKind.SPOT), "PURR/USDC", 10000, 0
        )
        hl = _with_listings(Hyperliquid(), purr)
        captured = _spy_fetch(hl, CANDLE_RESPONSE)

        assert hl.fetch_candle_snapshot("PURR-USDC-SPOT", "1h", 1, 2) == CANDLE_RESPONSE
        assert captured == [
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": "PURR/USDC",
                    "interval": "1h",
                    "startTime": 1,
                    "endTime": 2,
                },
            }
        ]


class TestFetchUserFills:
    def _make(self, *responses):
        hl = Hyperliquid()
        return hl, _spy_fetch(hl, *responses)

    def test_parses_entries_and_uses_time_pagination(self):
        first_page = [
            {
                "time": 1700000000000,
                "coin": "BTC",
                "oid": 10,
                "tid": 100,
                "px": "1",
                "sz": "2",
                "side": "B",
                "fee": "0.5",
                "builderFee": "0.1",
                "feeToken": "USDC",
                "closedPnl": "0",
                "dir": "Open Long",
                "hash": "0xabc",
            }
            for _ in range(2000)
        ]
        first_page[-1]["time"] = 1700000000100
        hl, captured = self._make(first_page, [])

        out = hl._user_fills(WALLET, 1700000000000, 1700000009999)

        assert len(out) == 2000
        assert out[0] == {
            "time": 1700000000000,
            "oid": "10",
            "tid": "100",
            "px": Decimal("1"),
            "sz": Decimal("2"),
        }
        assert captured[0]["type"] == "userFillsByTime"
        assert captured[0]["aggregateByTime"] is False
        assert captured[0]["user"] == "0x" + "2" * 40
        # 下一页 startTime 用最后一条的 time（非 +1）：避免跳过同毫秒剩余成交，
        # 下游按 (accountId, tid) 幂等 upsert，边界重复无害。
        assert captured[1]["startTime"] == 1700000000100


# ========== TestFormatting ==========


class TestFormatting:
    @pytest.mark.parametrize(
        ("price", "expected"),
        [(3500.12, "3500.1"), (68000, "68000")],
    )
    def test_format_price_five_sig_figs(self, price, expected, hl):
        # szDecimals=4 → 允许小数位 6-4=2；同时 ≤5 有效数字
        assert hl._format_price(ETH_PERP, price) == expected

    @pytest.mark.parametrize(
        ("size", "expected"),
        [(0.123456, "0.1234"), (0.1000, "0.1")],
    )
    def test_format_size_rounds_to_sz_decimals(self, size, expected, hl):
        # szDecimals=4
        assert hl._format_size(ETH_PERP, size) == expected


# ========== 下单 ==========

PERP_ID = "ETH-USDC-PERP"
SPOT_ID = "ETH-USDC-SPOT"
XYZ_ID = "xyz:TSLA-USDC-PERP"

MIDS = {"ETH": "3500.0"}
ORDER_OK_FILLED = {
    "status": "ok",
    "response": {
        "type": "order",
        "data": {
            "statuses": [{"filled": {"oid": 778, "totalSz": "0.1", "avgPx": "3500.5"}}]
        },
    },
}
ORDER_ERR = {
    "status": "ok",
    "response": {
        "type": "order",
        "data": {"statuses": [{"error": "Order must have minimum value of $10."}]},
    },
}


def _balance(token: str, total: str, hold: str = "0") -> BalanceData:
    return BalanceData(token=token, total=Decimal(total), hold=Decimal(hold))


def _order(
    instrument_id: str, side: Side, quantity: str, slippage: str = "0.01"
) -> OrderRequest:
    return OrderRequest(
        instrument_id=instrument_id,
        side=side,
        quantity=Decimal(quantity),
        reduce_only=False,
        client_order_id="0x" + "c" * 32,
        slippage=Decimal(slippage),
        offset=Offset.OPEN,
    )


def _make_trading_exchange(response=None, *, builder=None, mids=MIDS):
    """返回 (gateway, cap)：allMids 回放 mids；其余请求的 body/url 存进 cap，并回放 response。

    Args:
        response: 交易所回包。不传即声明"本用例应在本地校验阶段被拦下"，
            真发出请求会直接断言失败。
    """
    hl = _perp_exchange(builder=builder)
    cap = {}

    def mock_fetch(url, body):
        if body.get("type") == "allMids":
            return mids
        assert response is not None, f"本地校验应先拦下，不该发出请求：{url}"
        cap["body"] = body
        cap["url"] = url
        return response

    hl._fetch = mock_fetch
    return hl, cap


class TestCreateOrder:
    def test_filled_response_is_traded_receipt(self):
        hl, cap = _make_trading_exchange(ORDER_OK_FILLED)
        order = hl.create_order(AGENT_KEY, _order(PERP_ID, Side.SELL, "0.1"))
        assert order.venue_order_id == "778"
        assert order.status is Status.ALLTRADED
        assert order.filled == Decimal("0.1")
        assert order.average_price == Decimal("3500.5")
        assert cap["url"] == "https://api.hyperliquid.xyz/exchange"
        assert cap["body"]["action"]["orders"][0]["c"] == "0x" + "c" * 32

    def test_ioc_protect_price_from_mid_and_slippage(self):
        hl, cap = _make_trading_exchange(ORDER_OK_FILLED)
        hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        order = cap["body"]["action"]["orders"][0]
        assert order["p"] == "3535"  # 3500 * 1.01
        assert order["t"] == {"limit": {"tif": "Ioc"}}
        hl.create_order(AGENT_KEY, _order(PERP_ID, Side.SELL, "0.1"))
        assert cap["body"]["action"]["orders"][0]["p"] == "3465"

    def test_coin_not_in_all_mids_is_not_sent(self):
        # allMids 响应中缺少该 coin → 取不到 mid 价格 → 应拒绝而非以 None 价下单
        hl, _ = _make_trading_exchange(mids={})
        with pytest.raises(OrderNotSentError, match="no mid price"):
            hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))

    def test_signature_covers_expires_after_of_request_timeout(self):
        """超时之后才到交易所的请求要作废；签名不含 expiresAfter，交易所会认成别的签名者。"""
        from eth_account import Account
        from hyperliquid.utils.signing import recover_agent_or_user_from_l1_action

        hl, cap = _make_trading_exchange(ORDER_OK_FILLED)
        hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        body = cap["body"]
        assert body["expiresAfter"] == body["nonce"] + 10_000
        signer = recover_agent_or_user_from_l1_action(
            body["action"],
            body["signature"],
            None,
            body["nonce"],
            body["expiresAfter"],
            True,
        )
        assert signer == Account.from_key(AGENT_KEY).address

    def test_builder_fee_comes_from_gateway(self):
        builder = {"b": "0x" + "b" * 40, "f": 100}
        hl, cap = _make_trading_exchange(ORDER_OK_FILLED, builder=builder)
        hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        assert cap["body"]["action"]["builder"] == builder

        plain, cap = _make_trading_exchange(ORDER_OK_FILLED)
        plain.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        assert "builder" not in cap["body"]["action"]

    def test_error_status_returns_rejected_order(self):
        # 交易所逐单拒绝是订单的一种终态，不是请求失败：带原因返回，不抛异常
        hl, _ = _make_trading_exchange(ORDER_ERR)
        order = hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        assert order.status is Status.REJECTED
        assert order.venue_order_id is None
        assert order.filled == 0
        assert "minimum value" in order.reason

    def test_request_level_rejection_is_also_a_rejected_receipt(self):
        # 整批被拒（签名、nonce、授权失效）同样肯定没成交：带交易所原文返回，调用方据此判授权
        hl, _ = _make_trading_exchange(
            {"status": "err", "response": "User or API Wallet 0xabc does not exist."}
        )
        order = hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))
        assert order.status is Status.REJECTED
        assert "does not exist" in order.reason

    def test_unexpected_status_raises(self):
        # IOC 单不是 filled 就是 error：不能编一个没有单号的 OrderData 交给下游
        hl, _ = _make_trading_exchange(
            {"status": "ok", "response": {"type": "order", "data": {"statuses": [{}]}}}
        )
        with pytest.raises(ExchangeError, match="unexpected order status"):
            hl.create_order(AGENT_KEY, _order(PERP_ID, Side.BUY, "0.1"))


class TestCreateOrderNotSent:
    """本地拦下的单肯定没成交：执行层按 OrderNotSentError 直接记拒单，不去交易所查。"""

    @pytest.mark.parametrize(
        ("order", "match"),
        [
            # 0.00001 在 szDecimals=4 下向下取整为 0，不发零量单给 HL
            (_order(PERP_ID, Side.BUY, "0.00001"), "size"),
            # 误把 5% 写成 5 会让卖单保护价变负数
            (_order(PERP_ID, Side.BUY, "0.1", slippage="5"), "slippage"),
        ],
    )
    def test_invalid_request(self, order, match):
        hl, _ = _make_trading_exchange()
        with pytest.raises(OrderNotSentError, match=match):
            hl.create_order(AGENT_KEY, order)


class TestUpdateLeverage:
    @pytest.mark.parametrize(
        ("listing", "is_cross", "leverage"),
        # 只许逐仓的标的强制 isolated，否则链上拒单；杠杆照挂牌表设
        [(ETH_PERP, True, 25), (TSLA_XYZ, False, 1)],
    )
    def test_update_leverage_builds_action(self, listing, is_cross, leverage):
        hl, cap = _make_trading_exchange({"status": "ok"})
        _with_listings(hl, listing)
        hl.update_leverage(AGENT_KEY, listing.instrument.id)
        assert cap["body"]["action"] == {
            "type": "updateLeverage",
            "asset": listing.asset,
            "isCross": is_cross,
            "leverage": leverage,
        }


# ========== 持仓 / 查单 ==========

CLEARINGHOUSE_STATE = {
    "assetPositions": [
        {
            "type": "oneWay",
            "position": {
                "coin": "ETH",
                "szi": "-1.5",
                "entryPx": "3500.0",
                "leverage": {"type": "cross", "value": 5},
                "unrealizedPnl": "12.3",
            },
        }
    ],
    "marginSummary": {"accountValue": "10000.0"},
}


USDC_ONLY_SPOT_STATE = {
    "balances": [{"coin": "USDC", "total": "100.0", "hold": "0.0", "entryNtl": "0.0"}]
}


def _make_account_exchange(fetch, *, perp_dexs=None):
    """单测默认只查主站，避免 multi-dex 对同一 mock 响应翻倍。"""
    hl = _with_listings(
        Hyperliquid(perp_dexs=perp_dexs or [""]), ETH_PERP, ETH_SPOT, TSLA_XYZ
    )
    hl._fetch = fetch
    return hl


def _account_fetch(perp=CLEARINGHOUSE_STATE, spot=USDC_ONLY_SPOT_STATE):
    return lambda url, body: spot if body["type"] == "spotClearinghouseState" else perp


class TestPositions:
    def test_parses_signed_quantity(self):
        hl = _make_account_exchange(_account_fetch())
        positions = hl.positions(WALLET)
        assert set(positions) == {PERP_ID}
        pos = positions[PERP_ID]
        assert pos.quantity == Decimal("-1.5")
        assert pos.entry_price == Decimal("3500.0")

    def test_multi_dex_queries_each_clearinghouse(self):
        captured = []

        def mock_fetch(url, req):
            captured.append(req)
            if req["type"] == "spotClearinghouseState":
                return USDC_ONLY_SPOT_STATE
            if req.get("dex") == "xyz":
                return {
                    "assetPositions": [
                        {
                            "type": "oneWay",
                            "position": {
                                "coin": "xyz:TSLA",
                                "szi": "2.0",
                                "entryPx": "400.0",
                                "unrealizedPnl": "1.0",
                            },
                        }
                    ]
                }
            return CLEARINGHOUSE_STATE

        hl = _make_account_exchange(mock_fetch, perp_dexs=["", "xyz"])
        positions = hl.positions(WALLET)
        assert [c.get("dex") for c in captured[:2]] == [None, "xyz"]
        assert set(positions) == {PERP_ID, XYZ_ID}
        assert positions[XYZ_ID].quantity == Decimal("2.0")

    def test_zero_size_position_is_omitted(self):
        """szi == 0 的已平仓位仍出现在清算状态里，不能当成持仓返回。"""
        state = {
            "assetPositions": [
                {
                    "type": "oneWay",
                    "position": {"coin": "ETH", "szi": "0", "entryPx": None},
                }
            ]
        }
        hl = _make_account_exchange(_account_fetch(perp=state))
        assert hl.positions(WALLET) == {}

    def test_spot_tokens_are_whole_lot_positions_beside_perps(self):
        """现货 token 记在 USDC 报价对名下，按整 lot 取整、均价 = entryNtl / total；
        USDC 是抵押品，不足一 lot 的 dust 不算仓位。"""
        spot = {
            "balances": [
                {"coin": "USDC", "total": "20.0", "hold": "10.0", "entryNtl": "0.0"},
                {
                    "coin": "ETH",
                    "total": "2.00057",
                    "hold": "0.0",
                    "entryNtl": "7001.995",
                },
            ]
        }
        hl = _make_account_exchange(_account_fetch(spot=spot))

        positions = hl.positions(WALLET)

        assert set(positions) == {PERP_ID, SPOT_ID}
        assert positions[SPOT_ID].quantity == Decimal("2.0005")
        assert positions[SPOT_ID].entry_price == Decimal("3500")

    def test_holdings_take_tokens_and_usdc_from_one_spot_read(self):
        """分两次读，中间一笔现货成交会让 token 停在成交前、USDC 到了成交后，净值多算或漏算。"""
        spot = {
            "balances": [
                {"coin": "USDC", "total": "20.0", "hold": "10.0", "entryNtl": "0.0"},
                {"coin": "ETH", "total": "2.0", "hold": "0.0", "entryNtl": "7000"},
            ]
        }
        requested = []

        def mock_fetch(url, body):
            requested.append(body["type"])
            return _account_fetch(spot=spot)(url, body)

        hl = _make_account_exchange(mock_fetch)

        positions, usdc = hl.holdings(WALLET)

        assert set(positions) == {PERP_ID, SPOT_ID}
        assert usdc == BalanceData("USDC", Decimal("20.0"), Decimal("10.0"))
        assert requested.count("spotClearinghouseState") == 1

    def test_spot_dust_below_one_lot_is_not_a_position(self):
        spot = {
            "balances": [
                {"coin": "ETH", "total": "0.00009", "hold": "0.0", "entryNtl": "0.3"}
            ]
        }
        hl = _make_account_exchange(_account_fetch(spot=spot))
        assert set(hl.positions(WALLET)) == {PERP_ID}

    def test_token_without_usdc_market_fails(self):
        """平不掉的 token 不能悄悄漏掉：执行层会以为账户已经平干净。"""
        spot = {
            "balances": [{"coin": "HFUN", "total": "5", "hold": "0", "entryNtl": "1"}]
        }
        hl = _make_account_exchange(_account_fetch(spot=spot))
        with pytest.raises(ExchangeError, match="HFUN"):
            hl.positions(WALLET)

    def test_perp_only_account_does_not_load_markets(self):
        """市场表是全市场元数据，只有持 token 时才需要拿它换现货标的。"""
        requested = []

        def mock_fetch(url, body):
            requested.append(body["type"])
            return _account_fetch()(url, body)

        hl = Hyperliquid(perp_dexs=[""])
        hl._fetch = mock_fetch

        assert set(hl.positions(WALLET)) == {PERP_ID}
        assert requested == ["clearinghouseState", "spotClearinghouseState"]


ORDER_ROW = {
    "coin": "ETH",
    "side": "B",
    "limitPx": "3499.0",
    "sz": "0.4",
    "origSz": "1.0",
    "oid": 777,
    "cloid": "0xabc",
}


class TestMids:
    def test_reads_each_dex_once_and_prices_spot_by_its_pair_coin(self):
        """现货在主站 allMids 里按 ``@1`` 这种对名给价，HIP-3 带 dex 另读一次；没给价的不在结果里。"""
        requested = []

        def mock_fetch(url, body):
            requested.append(body.get("dex"))
            if body.get("dex") == "xyz":
                return {"xyz:TSLA": "400.5"}
            return {"@1": "3501.5"}

        hl = _make_account_exchange(mock_fetch, perp_dexs=["", "xyz"])

        assert hl.mids([PERP_ID, SPOT_ID, XYZ_ID]) == {
            SPOT_ID: Decimal("3501.5"),
            XYZ_ID: Decimal("400.5"),
        }
        assert sorted(requested, key=str) == [None, "xyz"]


def _order_status(status: str, **inner) -> dict:
    return {
        "status": "order",
        "order": {
            "order": {**ORDER_ROW, **inner},
            "status": status,
            "statusTimestamp": 1700000000123,
        },
    }


class TestFetchOrder:
    def _make(self, resp):
        """orderStatus 回放 resp；有成交时 userFills 给出与之一致的一笔成交。"""

        def fetch(url, req):
            if req.get("type") != "userFillsByTime":
                return resp
            inner = resp["order"]["order"]
            filled = Decimal(inner["origSz"]) - Decimal(inner["sz"])
            return [
                {
                    "time": 1700000000000,
                    "oid": inner["oid"],
                    "tid": 1,
                    "px": inner["limitPx"],
                    "sz": str(filled),
                }
            ]

        return _make_account_exchange(fetch)

    def test_parses_partially_filled_ioc(self):
        # IOC 没吃满的余量当场撤销：终态 canceled，成交量是 origSz − sz
        order = self._make(_order_status("canceled")).fetch_order(
            WALLET, PERP_ID, "0xabc"
        )
        assert order.venue_order_id == "777"
        assert order.quantity == Decimal("1.0")
        assert order.filled == Decimal("0.6")
        assert order.status is Status.CANCELLED

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("filled", Status.ALLTRADED),
            ("rejected", Status.REJECTED),
            ("perpMarginRejected", Status.REJECTED),
            ("reduceOnlyCanceled", Status.CANCELLED),
            ("scheduledCancel", Status.CANCELLED),
        ],
    )
    def test_maps_terminal_states(self, raw, expected):
        # 拒单的原始状态就是拒单原因
        order = self._make(_order_status(raw, sz="1.0")).fetch_order(
            WALLET, PERP_ID, "0xabc"
        )
        assert order.status is expected
        assert order.reason == (raw if expected is Status.REJECTED else None)

    def test_unknown_status_raises(self):
        with pytest.raises(ExchangeError, match="unknown order status"):
            self._make(_order_status("somethingNew")).fetch_order(
                WALLET, PERP_ID, "0xabc"
            )

    @pytest.mark.parametrize("side", [None, "BUY"])
    def test_invalid_side_raises(self, side):
        with pytest.raises(ExchangeError, match="missing side"):
            self._make(_order_status("filled", side=side)).fetch_order(
                WALLET, PERP_ID, "0xabc"
            )

    def test_instrument_mismatch_raises(self):
        # 用错标的查单会把别的腿的成交量记到这条腿上
        with pytest.raises(ExchangeError, match="belongs to"):
            self._make(_order_status("filled")).fetch_order(WALLET, XYZ_ID, "0xabc")

    def test_unknown_order_returns_none(self):
        # 交易所明确说没有这张单是一个确定答案（单没进交易所），不是查询失败
        hl = self._make({"status": "unknownOid"})
        assert hl.fetch_order(WALLET, PERP_ID, "0xabc") is None

    def test_other_non_order_response_raises(self):
        # 错误对象 / 未知 status 不是"没有这张单"：调用方会把 None 结算成拒单，不能猜
        with pytest.raises(ExchangeError, match="unexpected response"):
            self._make({"status": "err", "response": "rate limited"}).fetch_order(
                WALLET, PERP_ID, "0xabc"
            )

    @staticmethod
    def _filled_with_fills(fills, captured=None):
        """orderStatus 说已成交 1.0；userFills 回放 fills。"""

        def fetch(url, req):
            if captured is not None:
                captured.append(req)
            if req["type"] == "userFillsByTime":
                return fills
            return _order_status("filled", sz="0.0")

        return _make_account_exchange(fetch)

    def test_client_order_id_is_sent_and_average_comes_from_user_fills(self):
        """orderStatus 没有均价：按 oid 从 statusTimestamp 附近的 userFills 汇总，分页边界重复的 tid 只算一次。"""
        captured = []
        fills = [
            {"time": 1700000000000, "oid": 777, "tid": 1, "px": "3500", "sz": "0.4"},
            {"time": 1700000000000, "oid": 777, "tid": 2, "px": "3510", "sz": "0.6"},
            {"time": 1700000000000, "oid": 777, "tid": 2, "px": "3510", "sz": "0.6"},
            {"time": 1700000000000, "oid": 999, "tid": 3, "px": "1", "sz": "5"},
        ]
        order = self._filled_with_fills(fills, captured).fetch_order(
            WALLET, PERP_ID, "0xabc"
        )
        assert captured[0]["oid"] == "0xabc"
        assert (captured[1]["startTime"], captured[1]["endTime"]) == (
            1700000000123 - 60_000,
            1700000000123 + 60_000,
        )
        assert order.filled == Decimal("1.0")
        assert order.average_price == Decimal("3506")

    def test_user_fills_lagging_behind_order_status_is_transient(self):
        # userFills 最终一致，可能晚于 orderStatus；按不全的成交算均价会错，宁可稍后再查
        with pytest.raises(OperationFailedError, match="not yet consistent"):
            self._filled_with_fills(
                [{"time": 1, "oid": 777, "tid": 1, "px": "3500", "sz": "0.4"}]
            ).fetch_order(WALLET, PERP_ID, "0xabc")

    def test_unfilled_order_does_not_read_user_fills(self):
        captured = []
        order = _make_account_exchange(
            lambda *a, **k: (captured.append(1), _order_status("canceled", sz="1.0"))[1]
        ).fetch_order(WALLET, PERP_ID, "0xabc")
        assert order.average_price is None
        assert len(captured) == 1


# ========== 余额 ==========


class TestUsdcBalance:
    def _make(self, resp):
        hl = _make_exchange_with_fetch(lambda *a, _r=resp, **k: _r)
        return hl

    def test_never_funded_account_is_zero(self):
        assert self._make({"balances": []}).usdc_balance(WALLET) == _balance(
            "USDC", "0"
        )
