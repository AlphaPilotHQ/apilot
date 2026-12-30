"""Binance gateway：挂牌筛选、签名、两种账户的账户接口、下单与回执、按 client id 核实、
错误分类。"""

import json
import time
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from apilot.constant import MAX_LEVERAGE, Offset, Side, Status
from apilot.gateway.binance import Binance, BinanceKey, BinanceRejectedError
from apilot.gateway.errors import (
    ExchangeError,
    OperationFailedError,
    OrderNotSentError,
)
from apilot.models import OrderRequest

KEY = BinanceKey("api-key", "api-secret")
LEAD = BinanceKey("lead-key", "lead-secret", lead=True)
BTC = "BTC-USDT-PERP"
PEPE = "1000PEPE-USDT-PERP"
MID = Decimal("49341.35")


def _symbol(symbol, base, *, step, tick, band, notional="5", **overrides) -> dict:
    """exchangeInfo 里的一个合约，默认是在交易的 USDT 本位加密永续。"""
    return {
        "symbol": symbol,
        "baseAsset": base,
        "quoteAsset": "USDT",
        "contractType": "PERPETUAL",
        "status": "TRADING",
        "underlyingType": "COIN",
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": tick},
            {"filterType": "LOT_SIZE", "stepSize": step},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "9"},
            {"filterType": "MIN_NOTIONAL", "notional": notional},
            {
                "filterType": "PERCENT_PRICE",
                "multiplierUp": str(1 + Decimal(band)),
                "multiplierDown": str(1 - Decimal(band)),
            },
        ],
        **overrides,
    }


EXCHANGE_INFO = {
    "symbols": [
        _symbol(
            "BTCUSDT", "BTC", step="0.001", tick="0.10", band="0.03", notional="50"
        ),
        _symbol("1000PEPEUSDT", "1000PEPE", step="1", tick="0.0000001", band="0.15"),
        _symbol("PREDICTUSDT", "PREDICT", step="1", tick="0.0001", band="0.1")
        | {"underlyingType": "PREMARKET"},
        _symbol("AAPLUSDT", "AAPL", step="0.01", tick="0.01", band="0.1")
        | {"contractType": "TRADIFI_PERPETUAL", "underlyingType": "EQUITY"},
        _symbol("ETHUSDC", "ETH", step="0.001", tick="0.01", band="0.1")
        | {"quoteAsset": "USDC"},
        _symbol("FTTUSDT", "FTT", step="0.1", tick="0.001", band="0.1")
        | {"status": "SETTLING"},
        _symbol("BTCUSDT_270326", "BTC", step="0.001", tick="0.1", band="0.1")
        | {"contractType": "CURRENT_QUARTER"},
    ]
}


def _response(status: int, body) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    return response


class _Session:
    """按序回放 HTTP 响应或传输异常，记下每次请求。"""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, str, dict, dict]] = []
        self.urls: list[str] = []

    def request(self, method, url, *, headers, timeout):
        parts = urlsplit(url)
        params = {k: v[0] for k, v in parse_qs(parts.query).items()}
        self.calls.append((method, parts.path, params, headers))
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _gateway(*outcomes) -> Binance:
    """挂牌表已经加载好的 gateway，之后的请求按 ``outcomes`` 回放。"""
    gateway = Binance()
    gateway.session = _Session(_response(200, EXCHANGE_INFO))
    gateway.universe()
    gateway.session = _Session(*outcomes)
    return gateway


def _order(side: Side, quantity: str, *, slippage="0.01", reduce_only=False):
    return OrderRequest(
        instrument_id=BTC,
        side=side,
        quantity=Decimal(quantity),
        reduce_only=reduce_only,
        client_order_id="0xa1707100" + "ab" * 12,
        slippage=Decimal(slippage),
        offset=Offset.CLOSE if reduce_only else Offset.OPEN,
    )


#: 下单的应答：2026-06 起不带 avgPrice 和 cumQuote，成交均价只有查单给
ACCEPTED = {
    "orderId": 8389765,
    "clientOrderId": "a1707100" + "ab" * 12,
    "status": "FILLED",
    "origQty": "0.012",
    "executedQty": "0.012",
    "cumQty": "0.012",
}


def _receipt(status: str, executed: str, avg: str = "0.00") -> dict:
    """查单的应答。"""
    return {
        "orderId": 8389765,
        "clientOrderId": "a1707100" + "ab" * 12,
        "status": status,
        "origQty": "0.012",
        "executedQty": executed,
        "avgPrice": avg,
    }


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _: None)


# ---------------------------------------------------------------- 挂牌与行情


def test_universe_keeps_only_trading_usdt_crypto_perpetuals():
    """股票类合约、USDC 本位、交割合约、停止交易等结算的都不能进来：策略的权重会落到它们
    上，前三种和综合行情不是一个标的，最后一种下不了单。盘前合约（PREDICT）行情里有，要能
    下单。"""
    markets = _gateway().universe()

    assert set(markets) == {BTC, PEPE, "PREDICT-USDT-PERP"}
    # 数量步长取限价单的（LOT_SIZE），不是市价单的；杠杆是平台的总仓位上限
    assert markets[BTC].quantity_step == Decimal("0.001")
    assert markets[PEPE].leverage == MAX_LEVERAGE
    # BTC 一单至少 50 美元，照它算；PEPE 只要 5 美元，仍按平台的 10 美元（和回测一致）
    assert (markets[BTC].min_notional, markets[PEPE].min_notional) == (50, 10)


def test_mid_is_the_average_of_best_bid_and_ask_and_one_sided_books_have_none():
    book = [
        {"symbol": "BTCUSDT", "bidPrice": "49341.30", "askPrice": "49341.40"},
        {"symbol": "1000PEPEUSDT", "bidPrice": "0", "askPrice": "0.0038951"},
    ]
    gateway = _gateway(_response(200, book), _response(200, book))

    assert gateway.mids([BTC, PEPE]) == {BTC: MID}
    with pytest.raises(ExchangeError, match="unknown instrument: AAPL-USDT-PERP"):
        gateway.mids(["AAPL-USDT-PERP"])


# ---------------------------------------------------------------- 签名与传输


def test_signed_request_matches_the_signature_example_in_the_official_docs(
    monkeypatch,
):
    """官方文档的签名样例：同样的 key、参数和时间戳要算出同一个签名。签名错了，所有账户
    接口都是 -1022。secret 只用来算签名，不能出现在请求里。"""
    key = BinanceKey(
        "vmPUZE6mv9SD5VNHk4HlWFsOr6aKE2zvsw0MuIgwCIPy6utIco14y7Ju91duEh8A",
        "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j",
    )
    monkeypatch.setattr(time, "time_ns", lambda: 1499827319559 * 1_000_000)
    gateway = _gateway(_response(200, {}))

    gateway._send(
        "POST",
        "https://api.binance.com/api/v3/order",
        {
            "symbol": "LTCBTC",
            "side": "BUY",
            "type": "LIMIT",
            "timeInForce": "GTC",
            "quantity": 1,
            "price": 0.1,
        },
        key,
    )

    _, _, params, headers = gateway.session.calls[0]
    assert params["signature"] == (
        "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"
    )
    assert headers == {"X-MBX-APIKEY": key.api_key}
    assert key.api_secret not in gateway.session.urls[0]
    assert key.api_secret not in repr(key)


@pytest.mark.parametrize(
    "failure",
    [
        requests.Timeout(),
        _response(429, {"code": -1003, "msg": "Too many requests"}),
        _response(418, {"code": -1003, "msg": "IP banned"}),
        _response(503, "Service Unavailable."),
        _response(408, {"code": -1007, "msg": "Timeout waiting for response"}),
        # 防火墙拦的没有错误码
        _response(403, "<html>forbidden</html>"),
        _response(400, {"code": -1001, "msg": "Internal error"}),
    ],
)
def test_transient_failure_is_resent_on_queries_and_surfaces_as_unknown(failure):
    url = "https://papi.binance.com/papi/v1/account"
    gateway = _gateway(failure, _response(200, {"actualEquity": "1"}))
    assert gateway._get(url, KEY) == {"actualEquity": "1"}
    assert len(gateway.session.calls) == 2

    gateway = _gateway(*[failure] * 4)
    with pytest.raises(OperationFailedError):
        gateway._get(url, KEY)
    assert len(gateway.session.calls) == 4


def test_rejection_with_an_error_code_is_not_resent():
    """-2015 是 key、IP 或权限不对：重发没用，错误码要留给调用方判断是不是授权失效。"""
    gateway = _gateway(
        _response(401, {"code": -2015, "msg": "Invalid API-key, IP, or permissions"})
    )
    with pytest.raises(BinanceRejectedError, match="-2015: Invalid API-key") as caught:
        gateway.balance(KEY)
    assert caught.value.code == -2015
    assert len(gateway.session.calls) == 1


# ---------------------------------------------------------------- 账户


def test_account_kind_and_trade_permission_are_asked_before_trading():
    """经典账户的 key、只有读取权限的 key，签名和现货查询都通，到读持仓或下单才是 -2015：
    开始前要问得出来。勾了「允许合约」不算，统一账户下单认的是另一个勾。"""
    gateway = _gateway(
        _response(200, {"isPortfolioMarginRetailEnabled": False}),
        _response(200, {"enableFutures": True, "enablePortfolioMarginTrading": False}),
    )

    assert not gateway.unified(KEY)
    assert not gateway.can_trade(KEY)
    assert [path for _, path, _, _ in gateway.session.calls] == [
        "/sapi/v1/account/info",
        "/sapi/v1/account/apiRestrictions",
    ]


def test_leverage_and_orders_go_through_the_unified_account_api():
    """统一账户只有全仓，没有改保证金模式的接口，杠杆设成平台的；client id 最长 32 个字符，
    执行层的 34 个字符原样发会被拒。"""
    gateway = _gateway(
        _response(200, {"leverage": 5}),
        _response(200, ACCEPTED),
        _response(200, _receipt("FILLED", "0.012", "49341.40")),
    )

    gateway.update_leverage(KEY, BTC)
    order = gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)
    assert order.average_price == Decimal("49341.40")

    sent = [
        (
            method,
            path,
            params.get("newClientOrderId") or params.get("origClientOrderId"),
        )
        for method, path, params, _ in gateway.session.calls
    ]
    assert gateway.session.calls[0][2]["leverage"] == str(MAX_LEVERAGE)
    assert sent == [
        ("POST", "/papi/v1/um/leverage", None),
        ("POST", "/papi/v1/um/order", "a1707100" + "ab" * 12),
        ("GET", "/papi/v1/um/order", "a1707100" + "ab" * 12),
    ]


def test_positions_are_signed_and_balance_total_is_the_account_equity():
    gateway = _gateway(
        _response(
            200,
            [
                {
                    "symbol": "BTCUSDT",
                    "positionSide": "BOTH",
                    "positionAmt": "-0.012",
                    "entryPrice": "49000.5",
                },
                {
                    "symbol": "1000PEPEUSDT",
                    "positionSide": "BOTH",
                    "positionAmt": "0",
                    "entryPrice": "0.0",
                },
            ],
        ),
        # accountEquity 是打过抵押折扣的，净值取没打折的 actualEquity
        _response(
            200,
            {
                "accountEquity": "95.4",
                "actualEquity": "95.5",
                "totalAvailableBalance": "60.25",
            },
        ),
    )

    positions, balance = gateway.holdings(KEY)

    assert {i: (p.quantity, p.entry_price) for i, p in positions.items()} == {
        BTC: (Decimal("-0.012"), Decimal("49000.5"))
    }
    assert (balance.token, balance.total, balance.available) == (
        "USDT",
        Decimal("95.5"),
        Decimal("60.25"),
    )
    assert [path for _, path, _, _ in gateway.session.calls] == [
        "/papi/v1/um/positionRisk",
        "/papi/v1/account",
    ]


def test_lead_project_goes_through_its_own_api_and_trades_at_market():
    """带单 key 调统一账户的接口是 -2015，两套不能串；权限认的也是另一个勾。单要是市价单：
    限价单没有全部成交，跟单者就不跟。"""
    position = {
        "symbol": "BTCUSDT",
        "positionSide": "BOTH",
        "positionAmt": "0.012",
        "entryPrice": "49341.4",
    }
    gateway = _gateway(
        _response(200, {"data": {"isLeadTrader": True}}),
        _response(200, {"enableFutures": True, "enablePortfolioMarginTrading": False}),
        _response(200, {"dualSidePosition": True}),
        _response(200, {"code": 200, "msg": "success"}),
        _response(200, {"leverage": 5}),
        _response(200, ACCEPTED),
        _response(200, _receipt("FILLED", "0.012", "49341.40")),
        _response(200, [position]),
        _response(200, {"totalMarginBalance": "500.5", "availableBalance": "380.25"}),
    )

    assert gateway.leads(LEAD)
    assert gateway.can_trade(LEAD)
    gateway.prepare(LEAD)
    gateway.update_leverage(LEAD, BTC)
    order = gateway.create_order(LEAD, _order(Side.BUY, "0.0127"), MID)
    positions, balance = gateway.holdings(LEAD)

    assert (order.status, order.filled) == (Status.ALLTRADED, Decimal("0.012"))
    assert positions[BTC].quantity == Decimal("0.012")
    assert (balance.total, balance.available) == (Decimal("500.5"), Decimal("380.25"))
    calls = gateway.session.calls
    assert [(method, path) for method, path, _, _ in calls] == [
        ("GET", "/sapi/v1/copyTrading/futures/userStatus"),
        ("GET", "/sapi/v1/account/apiRestrictions"),
        ("GET", "/fapi/v1/accountConfig"),
        ("POST", "/fapi/v1/positionSide/dual"),
        ("POST", "/fapi/v1/leverage"),
        ("POST", "/fapi/v1/order"),
        ("GET", "/fapi/v1/order"),
        ("GET", "/fapi/v3/positionRisk"),
        ("GET", "/fapi/v3/account"),
    ]
    sent = calls[5][2]
    assert (sent["type"], sent["quantity"]) == ("MARKET", "0.012")
    # 市价单带这两个参数会被拒（-1106）
    assert not {"price", "timeInForce"} & set(sent)


@pytest.mark.parametrize(
    "row",
    [
        {"symbol": "BTCUSDT", "positionSide": "LONG", "positionAmt": "0.01"},
        {"symbol": "AAPLUSDT", "positionSide": "BOTH", "positionAmt": "1"},
    ],
    ids=["hedge mode", "contract outside the listing"],
)
def test_position_the_execution_layer_cannot_manage_fails_loudly(row):
    """双向持仓和股票类合约的仓位执行层平不掉：读成空仓的话，账户里一直留着没人管的仓位。"""
    gateway = _gateway(_response(200, [{**row, "entryPrice": "1"}]))
    with pytest.raises(ExchangeError, match="not a one-way position"):
        gateway.positions(KEY)


@pytest.mark.parametrize(
    ("config", "posts"),
    [
        ({"dualSidePosition": True, "multiAssetsMargin": False}, 1),
        ({"dualSidePosition": False, "multiAssetsMargin": False}, 0),
    ],
    ids=["hedge mode", "already one-way"],
)
def test_prepare_switches_a_hedge_mode_account_to_one_way(config, posts):
    """双向持仓的账户发不了带 reduceOnly 的单，每张平仓单都会被拒。"""
    gateway = _gateway(_response(200, config), _response(200, {"code": 200}))

    gateway.prepare(KEY)

    sent = [
        (m, path, p.get("dualSidePosition")) for m, path, p, _ in gateway.session.calls
    ]
    assert sent[1:] == [("POST", "/papi/v1/um/positionSide/dual", "false")] * posts


# ---------------------------------------------------------------- 订单


def test_buy_is_an_ioc_limit_at_the_protect_price_on_the_tick_and_lot_grid():
    """成交均价不在下单的应答里：直接从应答取，成交了的单反而拿不到回执。"""
    gateway = _gateway(
        _response(200, ACCEPTED),
        _response(200, _receipt("FILLED", "0.012", "49341.40")),
    )

    order = gateway.create_order(KEY, _order(Side.BUY, "0.0127"), MID)

    method, path, params, _ = gateway.session.calls[0]
    assert (method, path) == ("POST", "/papi/v1/um/order")
    assert {k: params[k] for k in params if k not in ("timestamp", "signature")} == {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "type": "LIMIT",
        "timeInForce": "IOC",
        # 0.0127 向下取到 0.001；49341.35 × 1.01 = 49834.7635 向下取到 0.1
        "quantity": "0.012",
        "price": "49834.7",
        "reduceOnly": "false",
        # 去掉 0x：统一账户最长只收 32 个字符，两种账户发同一个
        "newClientOrderId": "a1707100" + "ab" * 12,
        "newOrderRespType": "RESULT",
        "recvWindow": "5000",
    }
    assert (order.status, order.filled, order.average_price, order.venue_order_id) == (
        Status.ALLTRADED,
        Decimal("0.012"),
        Decimal("49341.40"),
        "8389765",
    )


def test_a_large_lead_rebalance_stays_under_twenty_orders_per_ten_seconds(monkeypatch):
    """三十几个币的策略一次并行发出去，第 21 张起会被拒，仓位就偏离目标。统一账户没有这个
    限制，不能跟着变慢；另一个带单项目的单也不占这边的名额。"""
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    monkeypatch.setattr(time, "monotonic", lambda: 1000.0)
    filled = [
        _response(200, ACCEPTED),
        _response(200, _receipt("FILLED", "0.012", "49341.40")),
    ]
    gateway = _gateway(*filled * 38)

    for _ in range(36):
        gateway.create_order(LEAD, _order(Side.BUY, "0.012"), MID)
    other = BinanceKey("other-lead", "lead-secret", lead=True)
    gateway.create_order(other, _order(Side.BUY, "0.012"), MID)
    gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)

    *lead, other_wait = waits
    assert len(lead) == 36
    assert all(lead[i + 20] - lead[i] >= 10 for i in range(16))
    assert other_wait == 0


def test_exit_slippage_wider_than_the_price_band_is_narrowed():
    """清仓的保护价放到 5%，BTC 的限价最多偏离标记价 3%：照 5% 发会被整单拒掉，仓位平不了。"""
    gateway = _gateway(
        _response(200, ACCEPTED), _response(200, _receipt("FILLED", "0.012", "49300"))
    )

    gateway.create_order(
        KEY, _order(Side.SELL, "0.012", slippage="0.05", reduce_only=True), MID
    )

    params = gateway.session.calls[0][2]
    # 只用限价范围的一半：49341.35 × (1 − 0.015) = 48601.22975；卖价向上取到 0.1，
    # 向下取就比设定的滑点多让了一个价格步长（步长粗的币上是 20bp）
    assert (params["price"], params["reduceOnly"]) == ("48601.3", "true")


def test_partial_fill_is_a_cancelled_receipt_with_the_filled_quantity():
    gateway = _gateway(
        _response(200, ACCEPTED | {"status": "EXPIRED", "executedQty": "0.005"}),
        _response(200, _receipt("EXPIRED", "0.005", "49350.1")),
    )

    order = gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)

    assert (order.status, order.quantity, order.filled, order.average_price) == (
        Status.CANCELLED,
        Decimal("0.012"),
        Decimal("0.005"),
        Decimal("49350.1"),
    )


def test_exchange_rejection_is_a_receipt_and_unknown_outcome_is_raised_once():
    """保证金不够是确定没成交，落成拒绝回执；超时不知道成没成交，原样抛出、不重发，
    由调用方按 client id 核实：重发可能下出两张单。"""
    gateway = _gateway(
        _response(400, {"code": -2019, "msg": "Margin is insufficient."})
    )
    order = gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)
    assert (order.status, order.filled, order.reason) == (
        Status.REJECTED,
        Decimal(0),
        "binance -2019: Margin is insufficient.",
    )

    gateway = _gateway(requests.Timeout())
    with pytest.raises(OperationFailedError):
        gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)
    assert len(gateway.session.calls) == 1


def test_accepted_order_that_cannot_be_queried_yet_is_an_unknown_outcome():
    """交易所收下了单、查单却说没有：这张单可能已经成交，不能当成没发出去或被拒。"""
    gateway = _gateway(
        _response(200, ACCEPTED),
        _response(400, {"code": -2013, "msg": "Order does not exist."}),
    )
    with pytest.raises(OperationFailedError, match="cannot be queried yet"):
        gateway.create_order(KEY, _order(Side.BUY, "0.012"), MID)


@pytest.mark.parametrize(
    ("quantity", "mid", "match"),
    [("0.012", None, "no mid price"), ("0.0009", MID, "rounds to 0")],
)
def test_order_that_cannot_be_sent_never_reaches_the_exchange(quantity, mid, match):
    gateway = _gateway()
    with pytest.raises(OrderNotSentError, match=match):
        gateway.create_order(KEY, _order(Side.BUY, quantity), mid)
    assert gateway.session.calls == []


def test_fetch_order_tells_unknown_from_unfinished():
    """回执丢了以后按 client id 核实：交易所没有这张单是没发出去（None）；还没到终态的
    不能当成没成交，稍后再查。"""
    cloid = "0xa1707100" + "ab" * 12
    gateway = _gateway(
        _response(400, {"code": -2013, "msg": "Order does not exist."}),
        _response(200, _receipt("NEW", "0")),
        _response(200, _receipt("FILLED", "0.012", "49341.40")),
    )

    assert gateway.fetch_order(KEY, BTC, cloid) is None
    with pytest.raises(OperationFailedError, match="still NEW"):
        gateway.fetch_order(KEY, BTC, cloid)
    assert gateway.fetch_order(KEY, BTC, cloid).status is Status.ALLTRADED
    _, path, params, _ = gateway.session.calls[0]
    assert (path, params["symbol"], params["origClientOrderId"]) == (
        "/papi/v1/um/order",
        "BTCUSDT",
        cloid.removeprefix("0x"),
    )
