"""实盘测试：加载窗口、预热、信号、持仓更新、参数校验"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import ClassVar
from unittest.mock import patch

import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, InstrumentKind, Interval
from apilot.datafeed.bars import Bars, bars_span
from apilot.datafeed.universe import UNIVERSES, Universe
from apilot.models import BarData, Instrument, Market
from apilot.strategies.live import decide, run_live, universe
from apilot.strategies.strategy import Strategy

SYM = "BTC-USDT-PERP"


class ExitOnceStrategy(Strategy):
    """有仓则全部平掉（多仓 sell、空仓 buy）"""

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.rebalance({})


class IdleStrategy(Strategy):
    """这一根不调仓"""

    def on_data(self, bars: dict[str, BarData]) -> None:
        pass


class BuyIfEmptyStrategy(Strategy):
    """无持仓时满仓买入的测试策略（通过 get_pos 判断是否已有仓位）"""

    def on_data(self, bars: dict[str, BarData]) -> None:
        bar = next(iter(bars.values()))
        if self.get_pos(bar.instrument_id) == 0:
            self.rebalance({bar.instrument_id: 1.0})


class AllInStrategy(Strategy):
    """每根 bar 都按 ``weight`` 声明满仓，用于验证权益注入与信号。"""

    weight: ClassVar[float] = 1.0

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.rebalance({next(iter(bars)): self.weight})


class ShortAllStrategy(AllInStrategy):
    weight = -1.0


def _make_bars_df(symbol: str = SYM, n: int = 5, start_day: int = 1) -> pl.DataFrame:
    """生成测试用 K 线 DataFrame"""
    base = datetime(2025, 1, start_day)
    rows = []
    for i in range(n):
        dt = base + timedelta(days=i)
        price = 100.0 + i
        rows.append(
            {
                "datetime": dt,
                "instrument_id": symbol,
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price,
                "volume": 1000.0,
            }
        )
    return pl.DataFrame(rows)


def _market(base: str, kind: InstrumentKind) -> Market:
    return Market(
        instrument=Instrument(base, "USDC", kind),
        quantity_step=Decimal("0.001"),
        leverage=1 if kind is InstrumentKind.SPOT else 3,
    )


_UNIVERSE = {
    "BTC-USDC-PERP": _market("BTC", InstrumentKind.PERP),
    "UBTC-USDC-SPOT": _market("UBTC", InstrumentKind.SPOT),
}


def _ms(iso: str) -> int:
    """UTC 时刻的 epoch 毫秒。"""
    return int(datetime.fromisoformat(iso).replace(tzinfo=UTC).timestamp()) * 1000


def _decide(strategy_class: type[Strategy], n: int, step: float = 0.00001, **account):
    """在 n 根已收盘的日线上决策一次（不经过加载）。"""
    return decide(
        strategy_class,
        Bars(_make_bars_df(n=n), {}, leverage={SYM: 3}),
        [SYM],
        Interval.DAILY,
        {SYM: step},
        **account,
    )


class TestRunLive:
    def test_loads_closed_bars_up_to_the_decision_bar(self):
        """决策 bar 是 now 之前最后一根已收盘的；它前面至少 DEFAULT_WARMUP_BARS 根，
        与回测首根同口径。形成中的 bar 不进窗口，否则会拿半根 bar 下单。

        因子用到的列与持仓标的必须传给加载：漏传列时回测能过、实盘才报 unknown
        variable；漏传持仓时退出成分的仓位没有行情、平不掉。
        """

        class OpenInterestStrategy(AllInStrategy):
            factors: ClassVar[dict[str, str]] = {"oi": "open_interest"}

        now = datetime(2025, 1, 5, 10, 17)
        frame = _make_bars_df("BTC-USDC-PERP", n=2).with_columns(
            pl.lit(1.0).alias("open_interest")
        )
        with (
            patch("apilot.strategies.live.universe", return_value=_UNIVERSE),
            patch("apilot.strategies.live.load_bars") as mock_load,
        ):
            mock_load.return_value = Bars(frame, {})
            result = run_live(
                OpenInterestStrategy,
                symbol="BTC-USDC-PERP",
                interval="1h",
                equity=1_000.0,
                pos_data={"UBTC-USDC-SPOT": 0.0},
                now=now,
            )

        decision_close = datetime(2025, 1, 5, 10)
        kwargs = mock_load.call_args.kwargs
        assert mock_load.call_args.args == (["BTC-USDC-PERP"], Interval.HOUR)
        assert kwargs["end_exclusive"] == decision_close
        assert kwargs["start"] == decision_close - bars_span(
            Interval.HOUR, DEFAULT_WARMUP_BARS + 1
        )
        assert kwargs["columns"] == ["open_interest"]
        assert kwargs["live"] is True
        assert kwargs["held_instruments"] == ["UBTC-USDC-SPOT"]
        assert result["last_bar_dt"] == _ms("2025-01-02T00:00:00")
        # 数量步长取挂牌表的 0.001：1000 / 101 向下取整
        assert result["signals"] == [
            {"symbol": "BTC-USDC-PERP", "side": "buy", "volume": 9.9}
        ]

    @pytest.mark.parametrize("symbol", ["PEPE-USD-PERP", "all_top20pct"])
    def test_composite_strategies_trade_on_hyperliquid_under_their_backtest_ids(
        self, symbol
    ):
        """综合行情的策略实盘时读、交易 HL 的永续，策略代码却是按回测里的 id 写的：
        ``bars["PEPE-USD-PERP"]``、向它调仓。只换加载的标的的话，每一轮都 KeyError
        或调仓被拒；下单和持仓又要回到 HL 的 id，不然执行找不到这个合约。"""

        class PepeStrategy(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if bars["PEPE-USD-PERP"].close > 0:
                    self.rebalance({"PEPE-USD-PERP": 1.0})

        hl = "kPEPE-USDC-PERP"
        frame = _make_bars_df(hl, n=2)
        pool = symbol in UNIVERSES
        loaded = Bars(
            frame,
            {},
            Universe({day.date(): frozenset({hl}) for day in frame["datetime"]})
            if pool
            else None,
        )
        markets = {hl: _market("kPEPE", InstrumentKind.PERP)}
        with (
            patch("apilot.strategies.live.universe", return_value=markets),
            patch("apilot.strategies.live.to_hyperliquid") as mapped,
            patch("apilot.strategies.live.load_bars", return_value=loaded) as load,
        ):
            mapped.return_value = ["top20pct" if pool else hl]
            result = run_live(
                PepeStrategy,
                symbol=symbol,
                interval="1d",
                equity=1_010.0,
                pos_data={hl: 2.0},
                now=datetime(2025, 1, 3),
            )

        assert load.call_args.args[0] == mapped.return_value
        assert load.call_args.kwargs["held_instruments"] == [hl]
        # 已有 2 张，满仓 1010 / 101 = 10 张，再买 8 张
        assert result["signals"] == [{"symbol": hl, "side": "buy", "volume": 8.0}]
        assert result["pos_data"] == {hl: 10.0}
        assert result["members"] == [hl]

    def test_us_stock_pool_trades_xyz_perps_under_stock_ids(self):
        """美股的池实盘时读、交易 xyz 的池，策略代码却按回测里的股票 id 写：
        ``bars["AAPL-USD-STOCK"]``；下单和持仓要回到 xyz 的 id。"""

        class AppleStrategy(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if bars["AAPL-USD-STOCK"].close > 0:
                    self.rebalance({"AAPL-USD-STOCK": 1.0})

        perp = "xyz:AAPL-USDC-PERP"
        frame = _make_bars_df(perp, n=2)
        loaded = Bars(
            frame,
            {},
            Universe({day.date(): frozenset({perp}) for day in frame["datetime"]}),
        )
        markets = {perp: _market("xyz:AAPL", InstrumentKind.PERP)}
        with (
            patch("apilot.strategies.live.universe", return_value=markets),
            patch("apilot.strategies.live.load_bars", return_value=loaded) as load,
        ):
            result = run_live(
                AppleStrategy,
                symbol="us_top500",
                interval="1d",
                equity=1_010.0,
                pos_data={perp: 2.0},
                now=datetime(2025, 1, 3),
            )

        assert load.call_args.args[0] == ["xyz"]
        assert result["signals"] == [{"symbol": perp, "side": "buy", "volume": 8.0}]
        assert result["pos_data"] == {perp: 10.0}
        assert result["members"] == [perp]

    def test_universe_covers_main_and_xyz(self):
        """实盘挂牌表固定主站 + xyz：少了 xyz，xyz 标的会被当成未上市拒掉。"""
        with patch("apilot.strategies.live.Hyperliquid") as client:
            universe()
        assert client.call_args.kwargs == {"perp_dexs": ["", "xyz"]}

    def test_rejects_ids_outside_universe(self):
        """裸 coin / gateway symbol / 未上市 id 一律报错，不做格式转换。"""
        with (
            patch("apilot.strategies.live.universe", return_value=_UNIVERSE),
            pytest.raises(ValueError, match="unknown instruments"),
        ):
            run_live(IdleStrategy, symbol="BTC", interval="1h", equity=0.0)


class TestSignals:
    def test_signal_volume_converges_on_decimal_lot(self):
        """paper target 差额不能因二进制浮点被二次 floor 少一个 lot。"""
        result = _decide(
            AllInStrategy, n=1, step=0.1, equity=150.0, pos_data={SYM: 1.1}
        )

        assert result["signals"] == [{"symbol": SYM, "side": "buy", "volume": 0.4}]
        assert result["pos_data"] == {SYM: 1.5}

    def test_reversal_is_one_signal_for_the_whole_delta(self):
        """信号只给运行日志看：反手记一条总差额，持仓直接落到目标。"""
        result = _decide(
            ShortAllStrategy, n=1, step=0.1, equity=100.0, pos_data={SYM: 2.0}
        )

        assert result["signals"] == [{"symbol": SYM, "side": "sell", "volume": 3.0}]
        assert result["pos_data"] == {SYM: -1.0}

    def test_exit_short_signal_semantics(self):
        """平空：side=buy，持仓归零"""
        result = _decide(ExitOnceStrategy, n=2, pos_data={SYM: -1.0}, equity=10_000.0)

        assert result["signals"] == [{"symbol": SYM, "side": "buy", "volume": 1.0}]
        assert result["pos_data"] == {SYM: 0.0}

    def test_leg_below_min_order_notional_is_reported_as_skipped(self):
        """$5 的满仓目标不到交易所最小下单额：不出信号，没调的差额进 skipped 给运行日志看。"""
        result = _decide(AllInStrategy, n=1, equity=5.0)

        assert result["signals"] == []
        assert result["skipped"] == [{"symbol": SYM, "side": "buy", "volume": 0.05}]


class TestDecide:
    @pytest.mark.parametrize(
        ("strategy_class", "expected"),
        [(IdleStrategy, {SYM: 5.0}), (ExitOnceStrategy, {})],
        ids=["idle", "rebalanced to flat"],
    )
    def test_idle_weights_apply_only_when_strategy_did_not_rebalance(
        self, strategy_class, expected
    ):
        """策略没调仓才照搬权重，不在截面里的标的不开。策略调成空仓时以它为准：那一刻
        被跟的账户也在平仓，照搬会把它刚平掉的仓位开出来。"""
        result = _decide(
            strategy_class,
            n=1,
            equity=1_000.0,
            # 已退池的腿即使让创建者总仓位超过上限，也不占跟单者的额度。
            idle_weights={SYM: 0.5, "GONE-USDT-PERP": 5.75},
        )

        assert result["pos_data"] == expected

    def test_idle_weights_above_the_gross_cap_scale_down(self):
        """创建者 5 倍多头亏了以后名义是净值的 6 倍多；空仓的跟单者照搬时缩回 5 倍。

        这条路不经过 rebalance 的校验：杠杆 20 的币保证金绰绰有余，曾按 6.4 倍开满。
        """
        result = decide(
            IdleStrategy,
            Bars(_make_bars_df(n=1), {}, leverage={SYM: 20}),
            [SYM],
            Interval.DAILY,
            {SYM: 0.1},
            equity=1_000.0,
            idle_weights={SYM: 6.4},
        )

        assert result["pos_data"] == {SYM: 50.0}

    def test_margin_shortfall_shrinks_the_add_instead_of_failing(self):
        """实盘保证金不够不报错：交易所降了杠杆，原本开得出的权重也会超。

        曾经整次报错：每轮重试、一张单不下，已有的仓位没人管。少开的腿进 skipped。
        """

        class Levered(AllInStrategy):
            weight = 4.0

        result = _decide(Levered, n=1, step=0.1, equity=1_000.0)

        # 价格 100、杠杆 3：目标 40 个要押 1333，权益只够 30 个
        assert result["pos_data"] == {SYM: 30.0}
        assert result["skipped"] == [{"symbol": SYM, "side": "buy", "volume": 10.0}]

    def test_same_bar_second_rebalance_fails(self):
        """实盘与回测同口径：同一截面第二次 rebalance 报错，不出任何信号。"""

        class TwiceStrategy(Strategy):
            def on_data(self, bars):
                symbol = next(iter(bars))
                self.rebalance({symbol: 1.0})
                self.rebalance({symbol: 0.4})

        with pytest.raises(ValueError, match="twice"):
            _decide(TwiceStrategy, n=2, equity=10_000.0)

    def test_zero_equity_is_allowed(self):
        """0.0 是合法当前权益，不得 fallback 到默认 10000。"""
        assert _decide(AllInStrategy, n=2, equity=0.0)["signals"] == []

    @pytest.mark.parametrize(
        "last_bar_dt", [None, _ms("2025-01-02T00:00:00")], ids=["first", "resumed"]
    )
    def test_decides_only_on_latest_bar_with_full_history(self, last_bar_dt):
        """首次与停机恢复都只决策一次；漏掉的 bar 留在历史中，不产生过期信号。"""
        observed = []

        class HistoryAwareStrategy(Strategy):
            def on_data(self, bars):
                symbol = next(iter(bars))
                observed.append(self.get_values("close", 4, symbol).tolist())
                self.rebalance({symbol: 1.0})

        result = _decide(
            HistoryAwareStrategy,
            n=4,
            pos_data={SYM: 0.0},
            last_bar_dt=last_bar_dt,
            equity=10_000.0,
        )
        assert observed == [[100.0, 101.0, 102.0, 103.0]]
        assert len(result["signals"]) == 1
        assert result["last_bar_dt"] == _ms("2025-01-04T00:00:00")

    def test_no_new_bars_returns_empty(self):
        """数据未推进时不回调策略，保留真实仓位与游标。"""
        first = _decide(BuyIfEmptyStrategy, n=3, equity=10_000.0)

        result = _decide(
            BuyIfEmptyStrategy,
            n=3,
            pos_data=first["pos_data"],
            last_bar_dt=first["last_bar_dt"],
            equity=10_000.0,
        )
        assert result["signals"] == []
        assert result["last_bar_dt"] == first["last_bar_dt"]
        assert result["pos_data"] == first["pos_data"]

    def test_no_bars_raises(self):
        """一根 bar 都没有时直接报错，不伪装成无交易信号。"""
        with pytest.raises(ValueError, match="no closed bars"):
            decide(
                BuyIfEmptyStrategy,
                Bars(_make_bars_df(n=1).clear(), {}),
                [SYM],
                Interval.DAILY,
                {SYM: 0.00001},
                equity=10_000.0,
            )
