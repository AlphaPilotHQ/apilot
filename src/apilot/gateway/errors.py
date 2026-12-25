"""各交易所 gateway 共用的错误：调用方只按这三类分支，不看是哪家交易所。"""


class ExchangeError(Exception):
    """交易所明确拒绝或返回了错误：请求本身有问题，重试没有意义。"""


class OrderNotSentError(ExchangeError):
    """下单请求在发往交易所之前就被拦下（凭证、参数、精度）：可以肯定没有成交。"""


class OperationFailedError(Exception):
    """瞬态故障（断连、5xx、限流、超时）：查询原样重发可能成功；下单请求的结果未知。"""
