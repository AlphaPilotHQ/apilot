"""实盘测试：加载窗口、预热、策略看到的标的与持仓、报回的目标权重。"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import ClassVar
from unittest.mock import patch

import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, InstrumentKind, Interval
from apilot.datafeed.bars import Bars, bars_span
from apilot.datafeed.store import MarketSpec, Series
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


class AllInStrategy(Strategy):
    """每根 bar 都声明满仓。"""

    def on_data(self, bars: dict[str, BarData]) -> None:
        self.rebalance({next(iter(bars)): 1.0})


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


def _listing(path: str, quote: str, *coins: str) -> Series:
    return Series(
        path,
        MarketSpec(InstrumentKind.PERP, quote),
        Interval.DAILY,
        "year",
        coins=dict.fromkeys(coins, (datetime(2025, 1, 1), datetime(2025, 1, 2))),
    )


#: 各家交易所的挂牌表：run_live 按它把回测的标的换成这家的、再换回来
_INDEX = {
    series.path: series
    for series in (
        _listing("kline/1d/hyperliquid", "USDC", "BTC", "kPEPE"),
        _listing("kline/1d/xyz", "USDC", "xyz:AAPL"),
        _listing("kline/1d/binance", "USDT", "BTC", "1000PEPE"),
    )
}


def _ms(iso: str) -> int:
    """UTC 时刻的 epoch 毫秒。"""
    return int(datetime.fromisoformat(iso).replace(tzinfo=UTC).timestamp()) * 1000


def _decide(strategy_class: type[Strategy], n: int, **account):
    """在 n 根已收盘的日线上决策一次（不经过加载）。"""
    return decide(
        strategy_class, Bars(_make_bars_df(n=n), {}), [SYM], Interval.DAILY, **account
    )


class TestRunLive:
    @pytest.fixture(autouse=True)
    def _index(self):
        with (
            patch("apilot.datafeed.bars.load_index", return_value=_INDEX),
            patch("apilot.strategies.live.load_index", return_value=_INDEX),
        ):
            yield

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
        assert result["weights"] == {"BTC-USDC-PERP": 1.0}

    @pytest.mark.parametrize(
        ("venue", "perp", "pool"),
        [
            ("hyperliquid", "kPEPE-USDC-PERP", "top20pct"),
            ("binance", "1000PEPE-USDT-PERP", "binance_top20pct"),
        ],
    )
    @pytest.mark.parametrize("symbol", ["PEPE-USD-PERP", "all_top20pct"])
    def test_composite_strategies_trade_on_the_exchange_under_their_backtest_ids(
        self, symbol, venue, perp, pool
    ):
        """综合行情的策略实盘时读、交易所在交易所的永续，策略代码却是按回测里的 id 写的：
        ``bars["PEPE-USD-PERP"]``、读它的持仓、向它调仓。只换加载的标的的话，每一轮都
        KeyError、读不到持仓或调仓被拒；报回的权重又要回到这家的 id，不然执行找不到这个
        合约。Binance 的挂牌表不能在沙箱里问：沙箱在美国，它不服务那里的 IP。"""

        class PepeStrategy(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if bars["PEPE-USD-PERP"].close > 0:
                    self.rebalance({"PEPE-USD-PERP": self.get_pos("PEPE-USD-PERP")})

        frame = _make_bars_df(perp, n=2)
        loaded = Bars(
            frame,
            {},
            Universe({day.date(): frozenset({perp}) for day in frame["datetime"]})
            if symbol in UNIVERSES
            else None,
        )
        asked = (
            {"return_value": {perp: _market("kPEPE", InstrumentKind.PERP)}}
            if venue == "hyperliquid"
            else {"side_effect": AssertionError("asked the exchange")}
        )
        with (
            patch("apilot.strategies.live.universe", **asked),
            patch("apilot.strategies.live.load_bars", return_value=loaded) as load,
        ):
            result = run_live(
                PepeStrategy,
                symbol=symbol,
                interval="1d",
                venue=venue,
                pos_data={perp: 2.0},
                now=datetime(2025, 1, 3),
            )

        assert load.call_args.args[0] == [pool if symbol in UNIVERSES else perp]
        assert load.call_args.kwargs["held_instruments"] == [perp]
        assert result["weights"] == {perp: 2.0}
        assert result["members"] == [perp]

    def test_us_stock_pool_trades_xyz_perps_under_stock_ids(self):
        """美股的池实盘时读、交易 xyz 的池，策略代码却按回测里的股票 id 写：
        ``bars["AAPL-USD-STOCK"]``；持仓和报回的权重要回到 xyz 的 id。"""

        class AppleStrategy(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if bars["AAPL-USD-STOCK"].close > 0:
                    self.rebalance({"AAPL-USD-STOCK": self.get_pos("AAPL-USD-STOCK")})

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
                symbol="sp500,us_top1000",
                interval="1d",
                pos_data={perp: 2.0},
                now=datetime(2025, 1, 3),
            )

        assert load.call_args.args[0] == ["xyz"]
        assert result["weights"] == {perp: 2.0}
        assert result["members"] == [perp]

    def test_universe_covers_main_and_xyz(self):
        """实盘挂牌表固定主站 + xyz：少了 xyz，xyz 标的会被当成未上市拒掉。"""
        with patch("apilot.strategies.live.Hyperliquid") as client:
            universe()
        assert client.call_args.kwargs == {"perp_dexs": ["", "xyz"]}

    def test_rejects_ids_outside_universe(self):
        """不在交易所挂牌表里的 id 报错。"""
        with (
            patch("apilot.strategies.live.universe", return_value=_UNIVERSE),
            pytest.raises(ValueError, match="unknown instruments"),
        ):
            run_live(IdleStrategy, symbol="FOO-USDC-PERP", interval="1h")


class TestDecide:
    def test_strategy_that_does_not_rebalance_reports_no_weights(self):
        """没调仓报 None，不是空权重：下单的一方把空权重当成全部平仓。"""
        assert _decide(IdleStrategy, n=1)["weights"] is None
        assert _decide(ExitOnceStrategy, n=1)["weights"] == {}

    def test_same_bar_second_rebalance_fails(self):
        """实盘与回测同口径：同一截面第二次 rebalance 报错，不报回任何权重。"""

        class TwiceStrategy(Strategy):
            def on_data(self, bars):
                symbol = next(iter(bars))
                self.rebalance({symbol: 1.0})
                self.rebalance({symbol: 0.4})

        with pytest.raises(ValueError, match="twice"):
            _decide(TwiceStrategy, n=2)

    @pytest.mark.parametrize(
        "last_bar_dt", [None, _ms("2025-01-02T00:00:00")], ids=["first", "resumed"]
    )
    def test_decides_only_on_latest_bar_with_full_history(self, last_bar_dt):
        """首次与停机恢复都只决策一次；漏掉的 bar 留在历史中，不产生过期决策。"""
        observed = []

        class HistoryAwareStrategy(Strategy):
            def on_data(self, bars):
                symbol = next(iter(bars))
                observed.append(self.get_values("close", 4, symbol).tolist())
                self.rebalance({symbol: 1.0})

        result = _decide(
            HistoryAwareStrategy, n=4, pos_data={SYM: 0.0}, last_bar_dt=last_bar_dt
        )
        assert observed == [[100.0, 101.0, 102.0, 103.0]]
        assert result["weights"] == {SYM: 1.0}
        assert result["last_bar_dt"] == _ms("2025-01-04T00:00:00")

    def test_no_new_bars_does_not_call_the_strategy(self):
        """数据未推进时不回调策略，游标原样返回：再报一次权重就是重复下单。"""
        first = _decide(AllInStrategy, n=3)

        result = _decide(AllInStrategy, n=3, last_bar_dt=first["last_bar_dt"])
        assert result["weights"] is None
        assert result["last_bar_dt"] == first["last_bar_dt"]

    def test_no_bars_raises(self):
        """一根 bar 都没有时直接报错，不伪装成没调仓。"""
        with pytest.raises(ValueError, match="no closed bars"):
            decide(
                AllInStrategy,
                Bars(_make_bars_df(n=1).clear(), {}),
                [SYM],
                Interval.DAILY,
            )
