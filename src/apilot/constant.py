"""交易领域的枚举：标的类型、订单语义、K 线周期。"""

from datetime import timedelta
from enum import Enum, StrEnum


class InstrumentKind(StrEnum):
    """标的类型：现货、永续合约或股票。"""

    SPOT = "SPOT"
    PERP = "PERP"
    #: 股票与 ETF。单独一类：美股代码和币名有几百个撞名（``BTC`` 是一只 ETF）
    STOCK = "STOCK"


class Status(Enum):
    ALLTRADED = "FULLY_TRADED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class Side(StrEnum):
    """订单/成交方向：买或卖。"""

    BUY = "buy"
    SELL = "sell"


class Offset(StrEnum):
    """开平：策略下单时就决定，随下单请求、成交一路透传。"""

    OPEN = "open"
    CLOSE = "close"


_UNIT_SECONDS = {"h": 3600, "d": 86400}

#: 每笔成交按名义额扣的摩擦成本（手续费与滑点的合计估计，单边）：回测与因子检验的多空组合共用
FRICTION_RATE = 0.0003

#: 总仓位上限：各腿名义之和不超过权益的这么多倍。每条腿押多少保证金看它自己的杠杆
#: （``Market.leverage``）。
MAX_LEVERAGE = 5

#: 一张调仓单最少的名义额（美元），全平不受限。Hyperliquid 全站是这个数，回测也按它；
#: 交易所对某个合约要求更高时以交易所的为准（``Market.min_notional``）。
MIN_ORDER_NOTIONAL = 10.0

#: 回测与实盘统一的策略可用历史深度（根，按网格的时间槽数）。回测在 start 之前、实盘在
#: 决策 bar 之前都至少加载这么多根（``bars.bars_span``）。策略读到的每个值连同它的回看
#: 都要装进这么多根：装不下的值实盘窗口不全、回测是全的，两边会静默算出不同的数，
#: 所以因子表达式与 get_values 超出时直接报错。
DEFAULT_WARMUP_BARS = 366


class Interval(StrEnum):
    """K 线周期，值形如 ``<数量><单位>``。"""

    HOUR = "1h"
    HOUR2 = "2h"
    HOUR4 = "4h"
    HOUR8 = "8h"
    DAILY = "1d"

    @property
    def seconds(self) -> int:
        return int(self[:-1]) * _UNIT_SECONDS[self[-1]]

    @property
    def step(self) -> timedelta:
        return timedelta(seconds=self.seconds)
