"""Namtso：序列特征组，源自 Qlib Alpha360，给序列模型（LSTM、Transformer 等）用。

不做统计，直接展开最近 60 根的开高低收、vwap（除以现价）和成交量（除以现量），
6 列 × 60 根，由模型自己从序列里学。
"""

_LAGS = range(59, -1, -1)

NAMTSO: dict[str, str] = {
    **{
        f"{field}_{i}": f"delay({field}, {i}) / close"
        for field in ("close", "open", "high", "low", "vwap")
        for i in _LAGS
    },
    **{f"volume_{i}": f"delay(volume, {i}) / volume" for i in _LAGS},
}
