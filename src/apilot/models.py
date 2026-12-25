"""交易领域的数据类型：标的、挂牌、账户、订单、K 线、成交。"""

from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from datetime import datetime as dt  # BarData / TradeData 有同名字段 datetime
from decimal import Decimal

from .constant import MIN_ORDER_NOTIONAL, InstrumentKind, Offset, Side, Status


@dataclass(frozen=True, slots=True)
class Instrument:
    """交易的是什么：base/quote 与现货或合约"""

    base: str
    quote: str
    kind: InstrumentKind

    @property
    def id(self) -> str:
        return f"{self.base}-{self.quote}-{self.kind}"


@dataclass(frozen=True, slots=True)
class Market:
    """某交易所对一个 Instrument 的挂牌：下单需要的精度与开仓用的杠杆。只由 gateway 构造。"""

    instrument: Instrument
    quantity_step: Decimal
    #: 开仓押的保证金 = 名义 / leverage；钱全押在这一仓里的现货与只能逐仓的永续是 1
    leverage: int
    #: 一张调仓单最少的名义额，比它小的交易所必拒；全平不受限
    min_notional: Decimal = Decimal(MIN_ORDER_NOTIONAL)


# --- 交易所事实：只由 gateway 构造，execution 只读 ---


@dataclass(frozen=True, slots=True)
class PositionData:
    """交易所对某个标的的持仓：perp 仓位，或 spot token 余额（记在 USDC 报价对名下）。"""

    instrument_id: str
    quantity: Decimal  # 有符号：多为正、空为负
    entry_price: Decimal | None


@dataclass(frozen=True, slots=True)
class BalanceData:
    """账户某个 token 的余额：现货持有量或抵押品。"""

    token: str
    total: Decimal
    hold: Decimal  # 被占用的部分（含持仓保证金），交易所截在 total 以内

    @property
    def available(self) -> Decimal:
        return self.total - self.hold


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """execution 发给 gateway 的 IOC 市价单意图。client_order_id 发单前生成，供幂等与崩溃恢复核实。"""

    instrument_id: str
    side: Side
    quantity: Decimal
    reduce_only: bool
    client_order_id: str
    slippage: Decimal  # IOC 保护价相对 mid 的偏离比例
    offset: Offset  # 开仓还是平仓：决定成交记录的多空/开平语义


@dataclass(frozen=True, slots=True)
class OrderData:
    """订单执行回执（create/fetch 均返回此类型）。

    交易所拒绝时 status=REJECTED、reason 为原始原因；未分配单号时 venue_order_id 为 None。
    """

    venue_order_id: str | None
    quantity: Decimal
    status: Status
    filled: Decimal
    average_price: Decimal | None
    reason: str | None = None


@dataclass
class BarData:
    datetime: dt
    instrument_id: str = ""
    # 缺 bar 补齐标记：该标的当期无新数据，本 bar 由上一根沿价合成（volume=0），
    # 指标、估值与成交都沿用其价格。
    is_stale: bool = False
    # 业务列：OHLCV、因子用到的列与声明的因子，均为数值，缺数据为 NaN
    fields: dict[str, float] = field(default_factory=dict)

    def get(self, field_name: str) -> object:
        """读取业务列（fields）或引擎注入字段。

        Raises:
            KeyError: 两者都不是：名字写错，或没有因子用到这一列。
        """
        if field_name in BAR_DATA_FIELD_NAMES:
            return getattr(self, field_name)
        return self.fields[field_name]

    def __getattr__(self, name: str) -> object:
        """业务列按属性读取：``bar.close`` 等价于 ``bar.fields["close"]``。"""
        fields = self.__dict__.get("fields")
        if fields is not None and name in fields:
            return fields[name]
        raise AttributeError(f"{type(self).__name__} has no field {name!r}")


BAR_DATA_FIELD_NAMES = frozenset(
    f.name for f in dataclass_fields(BarData) if f.name != "fields"
)


@dataclass
class TradeData:
    """回测引擎合成的一笔成交。"""

    instrument_id: str
    side: Side
    price: Decimal
    quantity: Decimal
    datetime: dt
    offset: Offset  # 引擎按成交前净仓判定
    profit: Decimal = Decimal(0)  # 平仓/减仓实现的盈亏，纯开仓为 0
