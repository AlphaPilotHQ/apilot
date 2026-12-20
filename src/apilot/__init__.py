"""APilot 量化交易平台"""

import importlib as _importlib
import logging as _logging

# 库不配置 logging，输出交给应用侧（各 service 的入口里配）。
# 包根挂一个 NullHandler：宿主没配 handler 时（E2B 沙箱、notebook），避免
# logging.lastResort 把 WARNING 直接打到 stderr。
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__ = ["BarData", "Strategy", "load_bars", "load_earnings", "load_table"]

# 策略代码与取数的公开入口。延迟加载：只 import apilot.models 等子模块时不连带加载策略运行时
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "BarData": ("apilot.models", "BarData"),
    "Strategy": ("apilot.strategies.strategy", "Strategy"),
    "load_bars": ("apilot.datafeed.bars", "load_bars"),
    "load_earnings": ("apilot.datafeed.tables", "load_earnings"),
    "load_table": ("apilot.datafeed.tables", "load_table"),
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        val = getattr(_importlib.import_module(module_path), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'apilot' has no attribute {name!r}")
