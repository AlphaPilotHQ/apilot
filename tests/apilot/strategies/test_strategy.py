"""策略源码：解析注解、隔离模块、拒绝缺失或歧义的策略、逐根执行不累积。"""

import logging
import sys
import tracemalloc
from dataclasses import fields
from typing import ClassVar, get_type_hints

import pytest
from apilot.strategies.strategy import StrategySource

_STRATEGY_CODE = """from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
from apilot import Strategy
@dataclass
class Payload:
    value: float
    kind: ClassVar[str] = 'signal'
class Parent(Strategy):
    pass
class S(Parent):
    def on_data(self, bars):
        pass
Alias = S
"""


def test_source_resolves_dataclass_annotations_and_isolates_modules():
    """ClassVar 不应变成实例字段；同进程的另一份源码不能覆盖这一份的模块。"""
    with StrategySource(_STRATEGY_CODE)._load() as first:
        module = sys.modules[first.__module__]
        assert [field.name for field in fields(module.Payload)] == ["value"]
        assert get_type_hints(module.Payload)["kind"] == ClassVar[str]
        with StrategySource(_STRATEGY_CODE)._load() as second:
            assert first.__module__ != second.__module__
            assert sys.modules[first.__module__] is module
        assert second.__module__ not in sys.modules
    assert first.__module__ not in sys.modules


@pytest.mark.parametrize(
    "code",
    [
        "from apilot import Strategy\nclass S(Strategy): pass",
        _STRATEGY_CODE + "\nclass Another(S): pass",
        "raise ValueError('broken code')",
    ],
)
def test_source_rejects_missing_ambiguous_or_broken_strategy_and_releases_module(code):
    before = {name for name in sys.modules if name.startswith("_strategy_")}
    with pytest.raises(ValueError, match=r"exactly one|broken code"):
        StrategySource(code)
    assert {name for name in sys.modules if name.startswith("_strategy_")} == before


def test_running_source_every_bar_does_not_accumulate():
    """每根 bar 都产生新模块、新类。Strategy 继承 ABC 时，判断辅助类是不是策略要问遍之前
    每一根留下的策略类，500 根就占 20 多 MiB，两万根的回测跑不完；模块名每根都换时，
    ``logging.getLogger(__name__)`` 每根留下一个 logger。"""
    source = StrategySource(
        "import logging\n"
        "from apilot import Strategy\n"
        "logger = logging.getLogger(__name__)\n"
        "class Helper: pass\n"
        "class S(Strategy):\n"
        "    def on_data(self, bars): pass\n"
    )
    loggers = len(logging.root.manager.loggerDict)
    tracemalloc.start()
    try:
        for _ in range(500):
            with source._load():
                pass
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 5 * 2**20
    assert len(logging.root.manager.loggerDict) == loggers
