"""BacktestEngine 的预热窗口与成本记账。"""

from datetime import datetime, timedelta
from typing import ClassVar

import numpy as np
import polars as pl
import pytest
from apilot.constant import DEFAULT_WARMUP_BARS, Interval
from apilot.datafeed.bars import CASH_COLUMNS, Bars
from apilot.datafeed.universe import Universe
from apilot.models import BarData
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid
from apilot.strategies.strategy import Strategy

SYM = "BTC-USDC-PERP"
OTHER = "ETH-USDC-PERP"
DAY0 = datetime(2024, 1, 1)


class WarmupHistoryStrategy(Strategy):
    """凑满 3 根历史才开仓：start 前的预热 bar 让正式首根即可交易。"""

    def on_data(self, bars: dict[str, BarData]) -> None:
        if np.isnan(self.get_values("close", 3, SYM)).any():
            return
        if self.get_pos(SYM) == 0:
            self.rebalance({SYM: 0.5})


def test_warmup_bars_before_start_do_not_enter_daily_results(run_backtest):
    """start 前数据只建历史，资金曲线和统计从用户回测 start 开始。"""
    df = pl.DataFrame(
        {
            "datetime": [DAY0 + timedelta(days=i) for i in range(7)],
            "instrument_id": [SYM] * 7,
            "close": [100.0 + i for i in range(7)],
        }
    )
    start = DAY0 + timedelta(days=2)
    engine = run_backtest(df, Interval.DAILY, WarmupHistoryStrategy, start=start)

    assert engine.daily_df["date"].to_list() == [
        (start + timedelta(days=i)).date() for i in range(5)
    ]
    # 预热期不回调策略：正式首根 bar 才有信号，下一根开盘成交，之后持仓不动
    assert [t.datetime for t in engine.trades] == [start + timedelta(days=1)]


class _Idle(Strategy):
    def on_data(self, bars: dict[str, BarData]) -> None:
        pass


def test_benchmark_holds_previous_members_equal_weight_from_start(run_backtest):
    """基准从 start 起为 1，每段按上一根的池子成分等权：预热期涨幅和刚退池成分的暴跌都不算。"""
    df = pl.DataFrame(
        {
            "datetime": [DAY0 + timedelta(days=i) for i in range(4) for _ in "ab"],
            "instrument_id": [SYM, OTHER] * 4,
            "close": [50.0, 100.0, 100.0, 100.0, 110.0, 100.0, 121.0, 50.0],
        }
    )
    days = [(DAY0 + timedelta(days=i)).date() for i in range(4)]
    engine = run_backtest(
        df,
        Interval.DAILY,
        _Idle,
        start=DAY0 + timedelta(days=1),
        universe=Universe(
            {
                days[1]: frozenset({SYM, OTHER}),
                days[2]: frozenset({SYM}),
                days[3]: frozenset({SYM, OTHER}),
            }
        ),
    )

    assert engine.daily_df["benchmark"].to_list() == pytest.approx([1, 1.05, 1.155])
    assert engine.stats["benchmark_return"] == pytest.approx(0.155)


def test_orders_fill_at_the_open_of_the_next_session(run_backtest):
    """收盘后才有信号，最早下个交易日开盘才买得到：周五的信号隔着周末和周一假期，周二开盘
    成交。按信号那天的收盘价成交，就白拿了隔夜的涨跌；最后一天的信号没有下一个开盘，不成交。"""
    stock = "AAPL-USD-STOCK"
    friday, tuesday, wednesday = (datetime(2024, *d) for d in ((8, 30), (9, 3), (9, 4)))
    df = pl.DataFrame(
        {
            "datetime": [friday, tuesday, wednesday],
            "instrument_id": [stock] * 3,
            "open": [98.0, 80.0, 100.0],
            "close": [99.0, 90.0, 101.0],
        }
    )

    class Alternate(Strategy):
        def on_data(self, bars):
            self.rebalance({} if self.get_pos(stock) else {stock: 1.0})

    engine = run_backtest(df, Interval.DAILY, Alternate, friction_rate=0.0)
    assert [(t.datetime, float(t.price)) for t in engine.trades] == [
        (tuesday, 80.0),
        (wednesday, 100.0),
    ]
    # 周二按收盘价 90 估值；125 股从 80 卖到 100
    assert engine.daily_df["balance"].to_list() == [10_000.0, 11_250.0, 12_500.0]


def test_replay_stops_at_end(run_backtest):
    """``end`` 之后有数据也不回放：扩窗只往前多取预热，后面只多载 ``end`` 那一根。"""
    df = pl.DataFrame(
        {
            "datetime": [DAY0 + timedelta(days=i) for i in range(30)],
            "instrument_id": [SYM] * 30,
            "close": [100.0] * 30,
        }
    )

    class Idle(Strategy):
        def on_data(self, bars):
            pass

    end = DAY0 + timedelta(days=5)
    engine = run_backtest(df, Interval.DAILY, Idle, end=end)
    assert engine.daily_df["date"][-1] == end.date()


def test_stock_history_fills_the_lookback_at_the_first_bar(run_backtest):
    """股票周末没有 bar：预热按 366 个日历日取的话只有约 260 根，回测第一根
    get_values 取满上限前面是 NaN。实盘用同一个换算（``bars_span``）。"""
    stock = "AAPL-USD-STOCK"
    days = [datetime(2022, 1, 3) + timedelta(days=i) for i in range(735)]
    weekdays = [d for d in days if d.weekday() < 5]
    df = pl.DataFrame(
        {
            "datetime": weekdays,
            "instrument_id": [stock] * len(weekdays),
            "close": [100.0] * len(weekdays),
        }
    )

    class Probe(Strategy):
        first: ClassVar[list[np.ndarray]] = []

        def on_data(self, bars):
            if not self.first:
                self.first.append(self.get_values("close", DEFAULT_WARMUP_BARS, stock))

    run_backtest(df, Interval.DAILY, Probe, start=datetime(2024, 1, 2))
    assert not np.isnan(Probe.first[0]).any()


class TestFundingSettlement:
    """永续持仓按小时资金费结算：多头付、空头收，结算次数由 bar 覆盖的整点数决定。"""

    @staticmethod
    def _run(
        run_backtest,
        interval: Interval,
        n_bars: int,
        weight: float,
        rate: float | None,
        missing: tuple[int, ...] = (),
        friction_rate: float = 0.0,
        filled: bool = True,
    ) -> BacktestEngine:
        """价格恒为 100，首根 bar 收盘决定按 weight 建仓、第二根开盘成交后一直持有；``missing`` 的槽位 SYM
        没有 bar，``filled`` 时 OTHER 有、SYM 沿用上一根。"""
        slots = [i for i in range(n_bars) if i not in missing]
        others = list(missing) if filled else []
        rows = len(slots) + len(others)
        df = pl.DataFrame(
            {
                "datetime": [DAY0 + interval.step * i for i in [*slots, *others]],
                "instrument_id": [SYM] * len(slots) + [OTHER] * len(others),
                "close": [100.0] * rows,
                "funding_rate": pl.Series([rate] * rows, dtype=pl.Float64),
            }
        )

        class HoldFromFirstBar(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if self.get_pos(SYM) == 0:
                    self.rebalance({SYM: weight})

        return run_backtest(df, interval, HoldFromFirstBar, friction_rate=friction_rate)

    @pytest.mark.parametrize(
        ("interval", "n_bars", "weight", "hours"),
        [
            # 1h bar 一根结一次
            (Interval.HOUR, 3, 1.0, 2),
            # 4h bar 的费率是 4 次结算的均值，一根结 4 小时
            (Interval.HOUR4, 3, 1.0, 8),
            # 空头收资金费
            (Interval.HOUR, 3, -1.0, 2),
        ],
    )
    def test_perp_position_settles_hourly_funding(
        self, run_backtest, interval: Interval, n_bars: int, weight: float, hours: int
    ) -> None:
        engine = self._run(run_backtest, interval, n_bars, weight, rate=0.0001)

        # 100 个 @100 名义 10000，小时费率 0.0001 → 每小时 1 USD
        expected = -weight * hours
        assert engine.funding_pnl == pytest.approx(expected)
        assert engine.daily_df["balance"][-1] == pytest.approx(10_000.0 + expected)
        assert engine.stats["funding_return"] == pytest.approx(expected / 10_000.0)

    def test_missing_funding_rate_settles_nothing(self, run_backtest) -> None:
        """现货和没有费率数据的 bar 不结算，也不报错。"""
        engine = self._run(run_backtest, Interval.HOUR, 3, 1.0, rate=None)

        assert engine.funding_pnl == 0.0
        assert engine.stats["funding_return"] == 0.0

    def test_binance_rate_settles_where_hyperliquid_has_none(
        self, run_backtest
    ) -> None:
        """Hyperliquid 的资金费 2023-05 才有：之前的年份按 Binance 的结算，不然偏多的
        策略白赚这几年的资金费；两家都有时按 Hyperliquid 的。"""
        df = pl.DataFrame(
            {
                "datetime": [DAY0 + Interval.HOUR.step * i for i in range(4)],
                "instrument_id": [SYM] * 4,
                "close": [100.0] * 4,
                "funding_rate": pl.Series([None, None, 1e-4, 1e-4], dtype=pl.Float64),
                "binance_funding_rate": [3e-4] * 4,
            }
        )

        class Hold(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if self.get_pos(SYM) == 0:
                    self.rebalance({SYM: 1.0})

        engine = run_backtest(df, Interval.HOUR, Hold)

        # 01:00 按 Binance 3 USD，02:00、03:00 按 Hyperliquid 各 1 USD
        assert engine.funding_pnl == pytest.approx(-5.0)

    @pytest.mark.parametrize("composite", ["PEPE-USD-PERP", "1000PEPE-USDT-PERP"])
    def test_composite_and_binance_perps_settle_binance_funding_first(
        self, run_backtest, composite
    ) -> None:
        """综合标的的 K 线 Binance 优先，资金费也是：两家都有时按 Binance 结算，没上
        Binance 的时段才用 Hyperliquid 的。Binance 的永续同样：持有它付的是 Binance
        的资金费。"""
        df = pl.DataFrame(
            {
                "datetime": [DAY0 + Interval.HOUR.step * i for i in range(4)],
                "instrument_id": [composite] * 4,
                "close": [100.0] * 4,
                "funding_rate": [1e-4] * 4,
                "binance_funding_rate": pl.Series(
                    [3e-4, 3e-4, None, None], dtype=pl.Float64
                ),
            }
        )

        class Hold(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if self.get_pos(composite) == 0:
                    self.rebalance({composite: 1.0})

        engine = run_backtest(df, Interval.HOUR, Hold)

        # 01:00 按 Binance 3 USD，02:00、03:00 Binance 没有，按 Hyperliquid 各 1 USD
        assert engine.funding_pnl == pytest.approx(-5.0)

    def test_binance_settlement_is_not_charged_again_on_slots_without_bars(
        self, run_backtest
    ) -> None:
        """Binance 的资金费是那根 bar 的结算合计：之后它缺 bar、别的标的有 bar 的槽位
        沿用它的话，同一笔 8 小时结算会被扣好几次。"""
        composite = "PEPE-USD-PERP"
        df = pl.DataFrame(
            {
                "datetime": [DAY0 + Interval.HOUR.step * i for i in (0, 1, 4, 2, 3)],
                "instrument_id": [composite] * 3 + [OTHER] * 2,
                "close": [100.0] * 5,
                "binance_funding_rate": [0.0, 3e-4, 0.0, 0.0, 0.0],
            }
        )

        class Hold(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                if self.get_pos(composite) == 0:
                    self.rebalance({composite: 1.0})

        engine = run_backtest(df, Interval.HOUR, Hold)

        # 01:00 那笔 3 USD 只扣一次；02:00、03:00 它沿用上一根，不再扣
        assert engine.funding_pnl == pytest.approx(-3.0)

    @pytest.mark.parametrize("filled", [True, False])
    def test_hour_without_bar_still_settles(self, run_backtest, filled: bool) -> None:
        """它没有 bar 的那个小时资金费照样结算，不随同时加载了哪些标的而变：别的标的有
        bar 时那一格费率沿用上一根；都没有 bar 时那个小时不在时间轴上，并进上一格结算。"""
        engine = self._run(
            run_backtest,
            Interval.HOUR,
            4,
            1.0,
            rate=0.0001,
            missing=(2,),
            filled=filled,
        )

        # 01:00、02:00、03:00 三个小时
        assert engine.funding_pnl == pytest.approx(-3.0)

    def test_gap_hours_are_paid_by_whoever_held_through_them(
        self, run_backtest
    ) -> None:
        """只有一个冷门币时常有整段没行情：缺口前买、缺口后第一根开盘就卖的人付全程的资金费。
        算给缺口后的仓位的话，他能少付好几个小时。"""

        class InAndOut(Strategy):
            def on_data(self, bars: dict[str, BarData]) -> None:
                self.rebalance({} if self.get_pos(OTHER) else {OTHER: 1.0})

        df = pl.DataFrame(
            {
                "datetime": [DAY0 + Interval.HOUR.step * i for i in (0, 1, 4)],
                "instrument_id": [OTHER] * 3,
                "close": [100.0] * 3,
                "funding_rate": [1e-4] * 3,
            }
        )

        engine = run_backtest(df, Interval.HOUR, InAndOut)

        # 01:00 开盘买、04:00 开盘卖，三个小时
        assert engine.funding_pnl == pytest.approx(-3.0)

    def test_daily_costs_add_back_to_price_pnl(self, run_backtest) -> None:
        """日表的累计手续费与资金费加回权益，等于不扣成本的价格盈亏：价格不动时回到本金。"""
        engine = self._run(
            run_backtest, Interval.HOUR, 3, 1.0, rate=0.0001, friction_rate=0.0003
        )

        (trade,) = engine.trades
        fee = float(trade.price * trade.quantity) * 0.0003
        last = engine.daily_df.row(-1, named=True)
        assert last["fees"] == pytest.approx(-fee)
        assert last["funding"] == pytest.approx(engine.funding_pnl)
        assert last["balance"] - last["fees"] - last["funding"] == pytest.approx(
            10_000.0
        )
        assert engine.stats["fee_return"] == pytest.approx(-fee / 10_000.0)


@pytest.mark.parametrize("weight", [1.0, -2.0])
def test_dividend_goes_to_whoever_held_before_the_ex_date_open(run_backtest, weight):
    """每天开盘除息 5、价格跌 5：除息日开盘才买的收不到，开盘才卖的收得到，空头照付；权益和基准
    都不因除息变化，也不记成资金费。"""
    stock = "AAA-USD-STOCK"
    prices = [105.0, 100.0, 95.0, 90.0]
    df = pl.DataFrame(
        {
            "datetime": [DAY0 + timedelta(days=i) for i in range(4)],
            "instrument_id": [stock] * 4,
            "open": prices,
            "close": prices,
            "cash_dividend": [5.0] * 4,
        }
    )

    class BuyThenSell(Strategy):
        def on_data(self, bars: dict[str, BarData]) -> None:
            day = (bars[stock].datetime - DAY0).days
            if day in (0, 2):
                self.rebalance({stock: weight} if day == 0 else {})

    engine = run_backtest(
        df, Interval.DAILY, BuyThenSell, leverage={stock: 5}, friction_rate=0.0
    )

    # 第 1 天开盘 100 买入、第 3 天开盘卖出，每 1 倍 100 股：收第 2、3 天的两笔
    assert engine.positions == {}
    assert engine.daily_df["dividends"].to_list() == pytest.approx(
        [0, 0, 500 * weight, 1000 * weight]
    )
    assert engine.daily_df["balance"].to_list() == pytest.approx([10_000.0] * 4)
    assert engine.stats["dividend_return"] == pytest.approx(0.1 * weight)
    assert engine.stats["funding_return"] == 0.0
    # 基准每天再平衡：(100 + 5) / 105，再 (95 + 5) / 100
    assert engine.daily_df["benchmark"].to_list() == pytest.approx([1, 1, 1, 1])


@pytest.mark.parametrize(
    ("columns", "leverage", "error"),
    [
        ((), {SYM: 3}, "no open, funding_rate, binance_funding_rate, cash_dividend"),
        (("open", *CASH_COLUMNS), {}, f"no leverage for {SYM}"),
    ],
)
def test_own_bars_missing_columns_or_leverage_fail_before_the_replay(
    columns, leverage, error
):
    """自带数据漏了开盘价、资金费、分红列或杠杆：建引擎时就说缺什么，不在回放中途报 polars 缺列或 KeyError。"""
    frame = pl.DataFrame(
        {"datetime": [DAY0], "instrument_id": [SYM], "close": [100.0]}
    ).with_columns(pl.lit(None, pl.Float64).alias(c) for c in columns)
    grid = MarketGrid(Bars(frame, {}, leverage=leverage), [SYM], Interval.DAILY, {})

    with pytest.raises(ValueError, match=error):
        BacktestEngine(grid, Strategy, start=DAY0)
