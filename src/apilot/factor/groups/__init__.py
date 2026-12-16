"""内置因子组：按因子形态分方向，名字带版本。

有好因子就加进对应的组、升版本并替换旧版本：模型记录存的是展开后的表达式，
不依赖组名，旧版本不用留。
"""

from collections.abc import Callable

from apilot.constant import Interval

from .bali import BALI
from .namtso import NAMTSO
from .nara import nara

#: 单价，Nara、Bali 都带。组里只有它不跨币可比，随计价单位变（HL 的 kPEPE 一份是 1000
#: 枚），但实测有效：2023-06 到 2026-08 三段时期单因子 IC 都在 0.06–0.13，强于成交额规模；
#: 可能替代了缺失的市值（单价 ≈ 市值 / 发行量，发行量巨大的币单价极低）。
LOG_PRICE = {"log_price": "log(close)"}

#: 组名 → 按周期给出 ``{因子名: DSL 表达式}``
GROUPS: dict[str, Callable[[Interval], dict[str, str]]] = {
    "Bali26.10": lambda _: BALI | LOG_PRICE,
    "Nara26.10": lambda interval: nara(interval) | LOG_PRICE,
    "Namtso26.10": lambda _: NAMTSO,
}
