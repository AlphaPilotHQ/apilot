"""不连交易所的运行：每根收盘后结算、决策一次，和一次回测到底是同一本账。"""

import json
from datetime import UTC, datetime, timedelta
from typing import ClassVar

import numpy as np
import polars as pl
import pytest
from apilot.constant import Interval
from apilot.datafeed.bars import CASH_COLUMNS, Bars
from apilot.strategies import forward, live
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid
from apilot.strategies.forward import settle_forward
from apilot.strategies.live import run_live
from apilot.strategies.strategy import Strategy

A, B, C = "AAA-USD-STOCK", "BBB-USD-STOCK", "CCC-USD-STOCK"
SYMBOLS = [A, B, C]
SYMBOL = ",".join(SYMBOLS)
START = datetime(2025, 1, 1)
DAYS = 30
#: 跑起来之前的历史
WARMUP = 5
EVERY_DAY = range(WARMUP, DAYS)
#: 比较时允许的误差：数量按步长 1e-5 取整，换回数量时最后一位会差
CLOSE = {"rel": 1e-6}


class WeeklyTilt(Strategy):
    """每 4 天按动量调一次仓，多空都有；其余的日子不动。"""

    factors: ClassVar[dict[str, str]] = {"ret": "close / delay(close, 2) - 1"}

    def on_data(self, bars):
        day = next(iter(bars.values())).datetime.toordinal()
        if day % 4 and any(self.get_pos(s) for s in bars):
            return
        order = sorted(bars, key=lambda s: bars[s].ret)
        self.rebalance({order[-1]: 0.6, order[0]: -0.4})


def _frame(last_day: dict[str, int] | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for k, symbol in enumerate(SYMBOLS):
        close = 100.0 * (k + 1) * np.cumprod(1 + rng.normal(0, 0.03, DAYS))
        opens = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.01, DAYS))
        for i in range((last_day or {}).get(symbol, DAYS - 1) + 1):
            rows.append(
                {
                    "datetime": START + timedelta(days=i),
                    "instrument_id": symbol,
                    "open": opens[i],
                    "close": close[i],
                    "cash_dividend": 1.5 if i % 7 == 3 else None,
                }
            )
    return pl.DataFrame(rows).with_columns(
        pl.lit(None, pl.Float64).alias(c)
        for c in ("high", "low", "volume", "vwap", *CASH_COLUMNS)
        if c != "cash_dividend"
    )


def _bars(frame: pl.DataFrame, until: datetime) -> Bars:
    """采到 ``until`` 为止的行情；中途不再有 bar 的算退市。"""
    seen = frame.filter(pl.col("datetime") < until)
    last = seen["datetime"].max()
    ends = seen.group_by("instrument_id").agg(pl.col("datetime").max())
    return Bars(
        seen,
        {iid: end for iid, end in ends.iter_rows() if end < last},
        leverage=dict.fromkeys(SYMBOLS, 3),
    )


def _backtest(frame: pl.DataFrame) -> BacktestEngine:
    bars = _bars(frame, START + timedelta(days=DAYS))
    engine = BacktestEngine(
        MarketGrid(bars, SYMBOLS, Interval.DAILY, WeeklyTilt.factors),
        WeeklyTilt,
        start=START + timedelta(days=WARMUP),
    )
    engine.run()
    return engine


def _forward(monkeypatch, frames, days=EVERY_DAY) -> tuple[dict, list, list]:
    """``days`` 里每天收盘后跑一次：先结算、再决策，账本每次都过一遍 JSON。``frames(day)`` 是那天
    读到的行情。"""
    first = START + timedelta(days=days[0])
    state = {"bar": _ms(first), "cash": 10_000.0, "positions": {}, "targets": None}
    points, fills = [], []
    for day in days:
        until = START + timedelta(days=day + 1)
        for module in (forward, live):
            monkeypatch.setattr(
                module,
                "load_bars",
                lambda *_a, _day=day, _until=until, **_k: _bars(frames(_day), _until),
            )
        settled = settle_forward(
            symbol=SYMBOL, interval="1d", state=json.loads(json.dumps(state)), now=until
        )
        state = settled["state"]
        points += settled["points"]
        fills += settled["fills"]
        state["targets"] = run_live(
            WeeklyTilt,
            symbol=SYMBOL,
            interval="1d",
            venue=None,
            pos_data={
                i: p["value"] / p["price"] for i, p in state["positions"].items()
            },
            now=until,
        )["weights"]
    return state, points, fills


def _ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=UTC).timestamp()) * 1000


def test_running_forward_day_by_day_matches_one_backtest(monkeypatch):
    """每天结算、决策一次，和一次回测到底是同一本账：成交价、手续费、分红、没到调仓日不动。"""
    frame = _frame()
    engine = _backtest(frame)

    state, points, fills = _forward(monkeypatch, lambda _day: frame)

    # 第一天收盘才开始，净值从第二天起有
    balances = engine.daily_df["balance"].to_list()[1:]
    assert [p["equity"] for p in points] == pytest.approx(balances, **CLOSE)
    assert len(fills) == len(engine.trades) > 10
    assert [f["price"] for f in fills] == [float(t.price) for t in engine.trades]
    assert np.prod([p["benchmark"] for p in points]) == pytest.approx(
        engine.daily_df["benchmark"][-1]
    )
    assert state["cash"] == pytest.approx(engine.cash, **CLOSE)


def test_split_between_two_days_does_not_move_the_equity(monkeypatch):
    """第 12 天 A 一股拆两股，数据源把它以前的价格全部减半：存着的仓位按数量算会凭空亏一半。"""
    frame = _frame()
    halved = frame.with_columns(
        pl.when(pl.col("instrument_id") == A).then(pl.col(c) / 2).otherwise(c).alias(c)
        for c in ("open", "close", "cash_dividend")
    )

    _, points, _ = _forward(monkeypatch, lambda day: frame if day < 12 else halved)

    balances = _backtest(frame).daily_df["balance"].to_list()[1:]
    assert [p["equity"] for p in points] == pytest.approx(balances, **CLOSE)


@pytest.mark.parametrize("missed", [(), (10, 11)])
def test_delisted_holding_is_closed_at_its_last_price(monkeypatch, missed):
    """B 停在第 11 天，那天还不知道是最后一根，之后再没有行情：按最后的收盘价平掉，不能变成 0。
    停机正好跨过那天也一样。"""
    frame = _frame({B: 11})
    days = [day for day in EVERY_DAY if day not in missed]

    state, points, _ = _forward(monkeypatch, lambda _day: frame, days)

    balances = _backtest(frame).daily_df["balance"].to_list()
    assert points[-1]["equity"] == pytest.approx(balances[-1], **CLOSE)
    assert B not in state["positions"]


def test_missed_days_fill_the_old_target_once_and_then_hold(monkeypatch):
    """停机三天再恢复：停机前定的目标在它的下一根开盘成交，之后拿着，漏掉的几天不补决策。"""
    frame = _frame()

    _, points, fills = _forward(monkeypatch, lambda _day: frame, days=[5, 9])

    assert [p["bar"] for p in points] == [
        _ms(START + timedelta(days=d)) for d in (6, 7, 8, 9)
    ]
    assert {f["bar"] for f in fills} == {_ms(START + timedelta(days=6))}
