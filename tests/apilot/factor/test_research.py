"""研究沙箱的回测产物：入库行的口径。"""

import time
from datetime import UTC, date, datetime
from types import SimpleNamespace

import polars as pl
import pytest
from apilot.constant import Offset, Side
from apilot.factor.research import _result_rows


class _T:
    def __init__(self):
        self.datetime = datetime(2024, 1, 2, 3)  # naive UTC（引擎口径）
        self.instrument_id = "BTC-USDC-PERP"
        self.price = 100.5
        self.quantity = 2.0
        self.side = Side.BUY
        self.offset = Offset.CLOSE
        self.profit = 1.25


@pytest.fixture
def shanghai(monkeypatch):
    """测试进程固定跑在 UTC，按宿主时区解释的错要换个时区才露得出来。"""
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("shanghai")
def test_result_rows_map_equity_and_trades_in_utc():
    daily = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "balance": [1000.0],
            "long": [0.5],
            "short": [-0.25],
            "fees": [-3.0],
            "funding": [1.5],
            "benchmark": [1.02],
        }
    )
    equity, trades = _result_rows(SimpleNamespace(daily_df=daily, trades=[_T()]))
    # 引擎 trade.symbol 已是 canonical（写入闸门保证），落库原样透传
    assert trades == [
        {
            # 交易时间戳必须按 UTC 解释（不依赖宿主时区）
            "datetime": int(datetime(2024, 1, 2, 3, tzinfo=UTC).timestamp() * 1000),
            "instrumentId": "BTC-USDC-PERP",
            # 开平原样透传引擎打的 offset，落库不再派生 direction / action
            "side": "buy",
            "offset": "close",
            "price": 100.5,
            "volume": 2.0,
            # 成交表的 Closed PnL 读它
            "profit": 1.25,
        }
    ]
    # equity t 为 UTC 当日 0 点毫秒
    assert equity == [
        {
            "t": int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000),
            "balance": 1000.0,
            "long": 0.5,
            "short": -0.25,
            "fees": -3.0,
            "funding": 1.5,
            "benchmark": 1.02,
        }
    ]
