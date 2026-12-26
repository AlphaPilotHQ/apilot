"""统一策略基类与策略源码：每根 bar 把源码从头执行一遍，回调 on_data，目标权重调仓 rebalance"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

import numpy as np

from apilot.models import BarData

if TYPE_CHECKING:
    from apilot.strategies.engine import BarContext


class Strategy:
    """唯一策略基类：单实例接收全截面数据，实例只活一根 bar。

    择时、截面、配对等结构差异由策略代码自身决定（读哪些标的、怎么下单），
    不再按类型分基类。因子声明在 ``factors``，算成 bar 字段后与行情列同样读取。

    行情历史、仓位、预算都在策略之外：策略用 ``get_values`` / ``get_pos`` 读行情
    与仓位，用 ``rebalance`` 声明占预算的权重，不接触金额。
    写在 ``self``、类属性、模块变量上的值都带不到下一根 bar（见 ``StrategySource``），
    回测与实盘同样如此；``on_data`` 里给 ``self`` 赋值直接报错。

    不继承 ``ABC``：源码每根 bar 重新执行，带辅助类的策略每根都产生新类，ABC 的子类
    判断缓存会随根数平方增长。
    """

    #: ``{因子名: DSL 表达式}``。回调前按表达式算出整段历史写进
    #: ``bar.fields``，策略用 ``bar.get(name)`` / ``get_values(name, n, instrument_id)``
    #: 读；表达式只能引用 open/high/low/close/volume，回测与实盘同一份注入。
    factors: ClassVar[dict[str, str]] = {}

    def __init__(self, context: BarContext) -> None:
        self._context = context

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_in_on_data"):
            raise AttributeError(
                f"on_data must not assign self.{name}: the strategy source runs "
                "from the top on every bar, so a value on self, on the class or in "
                "a module variable does not reach the next bar; derive cross-bar "
                "state from get_values / get_pos"
            )
        object.__setattr__(self, name, value)

    @classmethod
    def _invoke(cls, context: BarContext, bars: dict[str, BarData]) -> None:
        """新建实例回调一次：进入 on_data 后实例只读，回调结束即被丢弃。"""
        strategy = cls(context)
        object.__setattr__(strategy, "_in_on_data", True)
        strategy.on_data(bars)

    # --- 策略回调 ---

    def on_data(self, bars: dict[str, BarData]) -> None:
        """截面数据回调（唯一必须实现）。

        Args:
            bars: 当前时间截面全部标的的 bar，key 为 canonical instrument id。
                缺新数据的标的用上一根沿价补齐并标记 ``bar.is_stale=True``。
        """
        raise NotImplementedError

    # --- 仓位目标接口 ---

    def rebalance(self, weights: dict[str, float]) -> None:
        """按目标权重声明整个组合，按差额调仓。

        Args:
            weights: ``{instrument_id: weight}``，负数做空。weight 是名义占权益的比例：
                名义 = weight × 权益，现货与永续同一口径，等量反向就是对冲。
                **全量语义**：当前持仓中不在 weights（或权重为 0）的标的会被平掉；
                ``rebalance({})`` 等于全部平仓。幂等：按当前持仓差额下单，重复调用
                不产生额外订单。

        Note:
            - 回测在下一根 bar 按 ``open`` 原子切换到整个目标组合，不存在
              逐腿成交顺序或部分拒单。
            - 当期缺新数据（``is_stale``）的腿按上一根沿价成交，数据洞不阻断
              调仓。
            - 差额不到交易所最小下单额（$10）的腿不调，翻仓时新开那一腿同样；
              目标为 0 的腿总是精确全平。
            - 先减仓后加仓：没调的腿占着超出权重的资金时，减完剩下的权益不够
              加满，加仓的腿等比例缩小。

        Raises:
            ValueError: 权重非有限数；现货或 A 股权重为负（只能做多）；权重非零的标的不在
                ``bars`` 里；各腿权重的绝对值之和超过 ``MAX_LEVERAGE``；同一次
                ``on_data`` 内第二次调用（一次回调是一次完整决策，先构造完整 weights
                再调用一次）；回测里押的保证金超过权益
                （一条腿押权益的 ``|weight| / 杠杆``，现货与只能逐仓的永续杠杆是 1）。
                实盘保证金不够不报错，加仓的腿等比例缩小。
        """
        self._context.rebalance(weights)

    # --- 持仓与数据 ---

    def get_pos(self, instrument_id: str) -> float:
        """当前净持仓，空为负。"""
        return self._context.get_pos(instrument_id)

    def get_values(self, field_name: str, count: int, instrument_id: str) -> np.ndarray:
        """读取最近 count 个时间槽的数值；历史不足的位置为 NaN。

        缺新数据的时间槽沿用上一根的值（``volume`` 为 0），与该槽位的估值和成交
        价同源；多个标的的数组按时间槽对齐。

        Raises:
            ValueError: 最老的值连同它的回看超出 DEFAULT_WARMUP_BARS 根历史。
        """
        return self._context.get_values(field_name, count, instrument_id)


class StrategySource:
    """策略源码：每根 bar 在新模块里从头执行一遍，再回调一次 ``on_data``。

    实盘每根 bar 开新沙箱、重新执行源码；回测走同一个入口，源码里任何地方存的值
    在两边都带不到下一根 bar。源码只编译一次。

    Attributes:
        factors: 策略声明的 ``{因子名: DSL 表达式}``，构造时读一次。
    """

    FILENAME = "strategy.py"

    def __init__(self, code: str) -> None:
        """
        Args:
            code: 策略源码。

        Raises:
            SyntaxError: 源码编译不过。
            ValueError: 源码没有或包含多个可运行 Strategy 子类。
            Exception: 源码顶层自己抛的错，原样抛出。
        """
        self._code = compile(code, self.FILENAME, "exec")
        # 模块名、warning 去重表每根 bar 共用：logging 按模块名登记 logger，warning 按模块
        # 去重，跟着每根的新模块换的话，两万根的回测就留下两万个 logger、同一行打两万遍
        self._name = f"_strategy_{uuid4().hex}"
        self._warned: dict = {}
        with self._load() as strategy_class:
            self.factors = dict(strategy_class.factors)

    def _invoke(self, context: BarContext, bars: dict[str, BarData]) -> None:
        """把源码执行一遍并回调一次；``on_data`` 期间模块保持注册。"""
        with self._load() as strategy_class:
            strategy_class._invoke(context, bars)

    @contextmanager
    def _load(self) -> Iterator[type[Strategy]]:
        """在独立模块中执行源码，取出唯一可运行策略；退出后释放模块。

        注册模块以支持 dataclass 的延迟注解；模块名每份源码一个，同进程的几份源码互不覆盖。
        """
        module = ModuleType(self._name)
        module.__warningregistry__ = self._warned
        sys.modules[self._name] = module
        try:
            exec(self._code, module.__dict__)
            classes = {
                cls
                for cls in vars(module).values()
                if isinstance(cls, type)
                and cls.__module__ == self._name
                and issubclass(cls, Strategy)
                and cls.on_data is not Strategy.on_data
            }
            if len(classes) != 1:
                raise ValueError(
                    "define exactly one Strategy subclass with on_data(self, bars). "
                    f"Found {len(classes)} matching classes."
                )
            yield classes.pop()
        finally:
            del sys.modules[self._name]
