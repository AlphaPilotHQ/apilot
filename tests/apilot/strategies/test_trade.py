"""本地实盘：一根 bar 只决策一次、下单按真实仓位算差额，key 对应到哪个账户、收不收 builder fee。"""

import dataclasses
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from apilot.constant import InstrumentKind, Side, Status
from apilot.datafeed.bars import DataNotReadyError
from apilot.gateway.errors import OperationFailedError
from apilot.gateway.hyperliquid import BUILDER_FEE, HyperliquidKey
from apilot.models import BalanceData, Instrument, Market, OrderData, PositionData
from apilot.strategies import trade as module
from apilot.strategies.trade import _connect, trade
from eth_account import Account

BTC, ETH = "BTC-USDC-PERP", "ETH-USDC-PERP"
MARKETS = {
    f"{base}-USDC-PERP": Market(
        Instrument(base, "USDC", InstrumentKind.PERP), Decimal("0.001"), leverage=5
    )
    for base in ("BTC", "ETH")
}


class FakeGateway:
    """净值 1000 美元、每个币 100 美元；``lost`` 里的标的，第一张单成交了但回执丢了。"""

    venue = "hyperliquid"

    def __init__(self, positions=None, lost=()):
        self.held = {s: Decimal(q) for s, q in (positions or {}).items()}
        self.lost = set(lost)
        self.orders = []

    def universe(self):
        return MARKETS

    def positions(self, reader):
        return {s: PositionData(s, q, None) for s, q in self.held.items() if q}

    def holdings(self, reader):
        return self.positions(reader), BalanceData("USDC", Decimal(1000), Decimal(0))

    def mids(self, instrument_ids):
        return dict.fromkeys(instrument_ids, Decimal(100))

    def update_leverage(self, signer, instrument_id):
        pass

    def create_order(self, signer, request, mid):
        symbol, buy = request.instrument_id, request.side is Side.BUY
        delta = request.quantity if buy else -request.quantity
        self.held[symbol] = self.held.get(symbol, Decimal(0)) + delta
        self.orders.append((symbol, delta))
        if symbol in self.lost:
            self.lost.remove(symbol)
            raise OperationFailedError("no response")
        return OrderData("1", request.quantity, Status.ALLTRADED, delta, mid)


class StoppedError(Exception):
    """测试跑够了。"""


@pytest.fixture
def run(monkeypatch):
    """从 2026-01-01 23 点 ``start`` 分起用 1d 跑 ``minutes`` 分钟；``decisions`` 依次是每次决策的
    权重或异常，返回每次决策时 ``(要决策的 bar 收盘, 上次决策的 bar, 策略看到的仓位)``。"""

    def run(gateway, decisions, minutes, start=58, **kwargs):
        clock = [datetime(2026, 1, 1, 23, start, tzinfo=UTC)]
        end = clock[0] + timedelta(minutes=minutes)
        calls, script = [], iter(decisions)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock[0]

        def sleep(seconds):
            clock[0] += timedelta(seconds=seconds)
            if clock[0] >= end:
                raise StoppedError

        def run_live(strategy, *, now, last_bar_dt, pos_data, **_):
            calls.append((now.day, last_bar_dt, pos_data))
            weights = next(script)
            if isinstance(weights, Exception):
                raise weights
            return {"weights": weights, "members": [BTC, ETH], "last_bar_dt": now.day}

        monkeypatch.setattr(module, "_connect", lambda key: (gateway, "r", "s"))
        monkeypatch.setattr(module, "datetime", Clock)
        monkeypatch.setattr(module.time, "sleep", sleep)
        monkeypatch.setattr(module, "run_live", run_live)
        with pytest.raises(StoppedError):
            trade(None, "BTC,ETH", "1d", None, **kwargs)
        return calls

    return run


def test_decides_once_per_bar_and_waits_for_data(run):
    """启动时马上决策一次；新的一天行情没采到就等，采到了只决策一次。"""
    gateway = FakeGateway()
    late = DataNotReadyError("not yet")
    calls = run(gateway, [{BTC: 0.5}, late, late, {ETH: 0.5}], minutes=10)

    assert calls == [
        (1, None, {}),
        *[(2, 1, {BTC: 5.0})] * 3,
    ]
    assert gateway.orders == [(BTC, 5), (BTC, -5), (ETH, 5)]


@pytest.mark.parametrize(
    ("start", "decisions"),
    [(58, [{ETH: 0.5}]), (59, [{ETH: 0.5}, DataNotReadyError("not yet"), None])],
    ids=["same-bar", "next-bar"],
)
def test_lost_receipt_sends_only_what_is_missing(run, start, decisions):
    """平仓单的回执丢了：一根 bar 不重复决策，下一分钟按真实仓位只补还没开的那条腿；
    这时跨进新的 bar，行情还没采到、策略也不调仓，照样补上。"""
    gateway = FakeGateway({BTC: 5}, lost=[BTC])
    calls = run(gateway, decisions, len(decisions) + 1, start=start, resume=True)

    assert len(calls) == len(decisions)
    assert gateway.orders == [(BTC, -5), (ETH, 5)]
    # 新 bar 决策时仓位已经是补完的
    assert calls[-1][2] == ({BTC: 5.0} if len(calls) == 1 else {ETH: 5.0})


@pytest.mark.parametrize(("weights", "orders"), [(None, []), ({}, [(BTC, -5)])])
def test_no_rebalance_keeps_positions_and_empty_weights_close_them(
    run, weights, orders
):
    gateway = FakeGateway({BTC: 5})
    run(gateway, [weights], minutes=2, resume=True)
    assert gateway.orders == orders


def test_refuses_an_account_that_already_holds_positions(monkeypatch):
    """用户自己的仓位会被调仓平掉：不说明是接着跑就不启动。"""
    gateway = FakeGateway({BTC: 5})
    monkeypatch.setattr(module, "_connect", lambda key: (gateway, "r", "s"))
    with pytest.raises(ValueError, match=f"already holds {BTC}"):
        trade(None, "BTC", "1d", None)


KEY = HyperliquidKey("0x" + "11" * 32)
WALLET = Account.from_key(KEY.private_key).address
MASTER = "0x" + "22" * 20


@pytest.mark.parametrize(
    ("role", "key", "approved", "user", "builder", "signed"),
    [
        ("agent", KEY, 50, MASTER, BUILDER_FEE, False),
        ("agent", KEY, 0, MASTER, None, False),
        ("user", KEY, 0, WALLET, BUILDER_FEE, True),
        ("user", dataclasses.replace(KEY, builder_fee=False), 0, WALLET, None, False),
    ],
    ids=["api-wallet-approved", "api-wallet-not-approved", "main-wallet", "turned-off"],
)
def test_hyperliquid_key_finds_its_account_and_builder_approval(
    monkeypatch, role, key, approved, user, builder, signed
):
    """读的账户就是这把 key 下单的账户；没有授权的单不能带 builder，交易所会拒。"""
    posted = []

    def fetch(self, url, body):
        if url.endswith("/exchange"):
            posted.append(body["action"])
            return {"status": "ok"}
        return {
            "userRole": {"role": role, "data": {"user": MASTER}},
            "userAbstraction": "unifiedAccount",
            "maxBuilderFee": approved,
        }[body["type"]]

    monkeypatch.setattr(module.Hyperliquid, "_fetch", fetch)
    gateway, reader, signer = _connect(key)

    assert (reader, signer) == (user, key.private_key)
    assert gateway.builder == builder
    assert [(a["builder"], a["maxFeeRate"]) for a in posted] == (
        [(BUILDER_FEE["b"], "0.05%")] if signed else []
    )
