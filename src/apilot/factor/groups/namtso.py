"""Namtso：序列特征组，源自 Qlib Alpha360，给序列模型（LSTM、Transformer 等）用。

不做统计，直接展开最近 60 根的开高低收、vwap（除以现价）和成交量（除以现量），
6 列 × 60 根，由模型自己从序列里学。
"""

_LAGS = range(59, -1, -1)


def _lag(field: str, i: int) -> str:
    """第 0 根不写 ``delay``：和 Nara 的 ``open_0`` 等写法一样，两组一起选时同名特征不冲突。"""
    return f"delay({field}, {i})" if i else field


NAMTSO: dict[str, str] = {
    **{
        f"{field}_{i}": f"{_lag(field, i)} / close"
        for field in ("close", "open", "high", "low", "vwap")
        for i in _LAGS
    },
    **{f"volume_{i}": f"{_lag('volume', i)} / volume" for i in _LAGS},
}
