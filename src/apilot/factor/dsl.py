"""将白名单 DSL 编译为共享的 Polars 计算计划。"""

import ast
import math
import operator
import re
from collections.abc import Mapping

import polars as pl

from apilot.constant import DEFAULT_WARMUP_BARS

from .operators import LOOKBACK, OPERATORS

_KEY_COLUMNS = ("datetime", "instrument_id")
# 第二个参数为负就是读未来 bar 的函数
_SHIFTS = frozenset({"delay", "delta"})
# 时序函数里排在窗口参数前面的数据列个数，其余函数是 1 个
_DATA_ARGS = {"corr": 2, "cov": 2, "atr": 3}
# predict('m_<报告 id>')：冻结模型的评分，由调用方按模型 id 预先算成同名列；
# 报告 id 在 2026-12 之前是 24 位 hex，之后是 10 位小写字母与数字
_MODEL_CALL = re.compile(r"predict\(\s*['\"](m_[0-9a-z]+)['\"]\s*\)")

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_COMPARE_OPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
}


class DSLValidationError(ValueError):
    """DSL 表达式校验错误。"""


class _Compiler(ast.NodeVisitor):
    """把一批公式编译进同一份 lazy 计划。

    每个数据表达式先落成中间列、清理该列的非有限值，外层只引用列名：既避免 Polars 的
    over 套 over，也避免有限值检查重复展开嵌套算式。相同子表达式（按 AST 判等）
    只算一次、跨公式共享。此处只构建计划，整批公式在最后一次 collect 中执行。
    """

    def __init__(self, df: pl.DataFrame, membership: pl.Series | None) -> None:
        self.membership = membership
        self.columns = set(df.columns) - set(_KEY_COLUMNS)
        self.plan = df.lazy()
        if membership is not None:
            self.plan = self.plan.with_columns(membership.alias("#member"))
        self.stages: dict[str, pl.Expr] = {}

    def visit(self, node: ast.AST) -> pl.Expr | int | float:
        key = ast.dump(node)
        if key in self.stages:
            return self.stages[key]
        result = super().visit(node)
        if not isinstance(result, pl.Expr):
            if not math.isfinite(result):
                raise DSLValidationError("numeric constants must be finite")
            return result
        # 中间列名不是合法标识符，公式不能引用它；输入列和输出名也不会混淆。
        column = f"#{len(self.stages)}"
        value = pl.col(column)
        # 先算值再检查列，避免 when 的条件和取值各执行一遍窗口函数。
        self.plan = self.plan.with_columns(result.cast(pl.Float64).alias(column))
        self.plan = self.plan.with_columns(
            pl.when(value.is_finite()).then(value).alias(column)
        )
        self.stages[key] = value
        return value

    def compile(self, expression: str) -> pl.Expr:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise DSLValidationError(f"Expression syntax error: {exc}") from exc
        result = self.visit(tree.body)
        if not isinstance(result, pl.Expr):
            raise DSLValidationError("expression must return exactly one data column")
        if (bars := self.lookback(tree.body, {})) > DEFAULT_WARMUP_BARS:
            raise DSLValidationError(
                f"looks back {bars} bars before the current one, more than the "
                f"{DEFAULT_WARMUP_BARS} a live run loads"
            )
        return result

    def lookback(self, node: ast.AST, scores: Mapping[str, int]) -> int:
        """已编译的 ``node`` 在当前 bar 之前要读的根数，见模块级 ``lookback``。"""
        inner = max(
            (self.lookback(c, scores) for c in ast.iter_child_nodes(node)), default=0
        )
        if not isinstance(node, ast.Call):
            return inner
        name = node.func.id
        if name == "predict":
            return scores.get(node.args[0].value, 0)
        if name not in LOOKBACK:
            return inner
        window = self.visit(node.args[_DATA_ARGS.get(name, 1)])
        return inner + LOOKBACK[name](int(window))

    def generic_visit(self, node: ast.AST) -> pl.Expr:
        raise DSLValidationError("unsupported syntax structures")

    def visit_Constant(self, node: ast.Constant) -> int | float:
        if not isinstance(node.value, (int, float)):
            raise DSLValidationError("only numeric constants are supported")
        return node.value

    def visit_Name(self, node: ast.Name) -> pl.Expr:
        return self._column(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> pl.Expr:
        # 扩展因子表的列：``表名.列名`` 是 bar 里一个带点的列名
        if not isinstance(node.value, ast.Name):
            raise DSLValidationError("only table.column attributes are supported")
        return self._column(f"{node.value.id}.{node.attr}")

    def _column(self, name: str) -> pl.Expr:
        if name not in self.columns:
            raise DSLValidationError(f"unknown variable '{name}'")
        return pl.col(name).cast(pl.Float64)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> pl.Expr | int | float:
        if not isinstance(node.op, ast.USub):
            raise DSLValidationError("unsupported unary operator")
        return -self.visit(node.operand)

    def visit_BinOp(self, node: ast.BinOp) -> pl.Expr | int | float:
        if isinstance(node.op, ast.Pow):
            raise DSLValidationError("'**' is not supported. Use pow(x, y).")
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise DSLValidationError("unsupported binary operator")
        return op(self.visit(node.left), self.visit(node.right))

    def visit_Compare(self, node: ast.Compare) -> pl.Expr | bool:
        if len(node.ops) != 1:
            raise DSLValidationError("chained comparisons are not supported")
        op = _COMPARE_OPS.get(type(node.ops[0]))
        if op is None:
            raise DSLValidationError("unsupported comparison operator")
        result = op(self.visit(node.left), self.visit(node.comparators[0]))
        # 比较结果也是数值列，允许 sum(close > open, 5) 等组合。
        return result.cast(pl.Float64) if isinstance(result, pl.Expr) else result

    def visit_Call(self, node: ast.Call) -> pl.Expr:
        if not isinstance(node.func, ast.Name):
            raise DSLValidationError("function calls must use a simple name")
        name = node.func.id
        if name == "predict":
            return self._model_score(node)
        function = OPERATORS.get(name)
        if function is None:
            raise DSLValidationError(
                f"unknown function '{name}'; available: {', '.join(OPERATORS)}"
            )
        if node.keywords:
            raise DSLValidationError("keyword arguments are not supported")
        args = [self.visit(arg) for arg in node.args]
        if not args or not isinstance(args[0], pl.Expr):
            raise DSLValidationError(f"{name}: first argument must be a data column")
        # 负位移读的是下一根 bar：策略与因子检验一旦读到未来，回测就是假的
        if name in _SHIFTS and any(
            isinstance(a, (int, float)) and a < 0 for a in args[1:]
        ):
            raise DSLValidationError(f"{name}: negative n reads future bars")
        cross_section = name in {"rank_cs", "pct_cs", "mean_cs", "std_cs", "scale"}
        if cross_section and self.membership is not None:
            args[0] = pl.when(pl.col("#member")).then(args[0])
        result = function(*args)
        if cross_section and self.membership is not None:
            result = pl.when(pl.col("#member")).then(result)
        return result

    def _model_score(self, node: ast.Call) -> pl.Expr:
        model_id = node.args[0] if len(node.args) == 1 and not node.keywords else None
        if not (isinstance(model_id, ast.Constant) and isinstance(model_id.value, str)):
            raise DSLValidationError(
                "predict takes one model id from train_model, e.g. predict('m_...')"
            )
        if model_id.value not in self.columns:
            # 模型按源码里的字面 id 预先取出，拼出来的 id 取不到
            raise DSLValidationError(
                f"model {model_id.value!r} is not loaded; "
                "write the model id literally in the source, e.g. predict('m_...')"
            )
        return pl.col(model_id.value)


def lookback(formula: str, scores: Mapping[str, int] | None = None) -> int:
    """公式在当前 bar 之前要读的根数：时序窗口沿嵌套相加，并列的取最大。

    例如 ``std(close / delay(close, 1) - 1, 20)`` 是 1 + 19 = 20。

    Args:
        formula: ``calculate_expressions`` 算得出来的公式，窗口参数已确认是常数。
        scores: 模型 id → 模型评分的回看，``predict()`` 读它；没给的模型记 0。

    Returns:
        根数。
    """
    # 窗口只含常数，空表的编译器就能按编译时同一套规则求值
    compiler = _Compiler(pl.DataFrame(), None)
    return compiler.lookback(ast.parse(formula, mode="eval").body, scores or {})


def referenced_models(text: str) -> set[str]:
    """``predict('m_…')`` 引用的模型 id；因子表达式和策略源码都按字面查找。"""
    return set(_MODEL_CALL.findall(text))


def referenced_names(formula: str) -> set[str]:
    """公式引用的变量名与 ``表名.列名``（函数名、表名本身不算）；语法错误和多级属性
    留给 ``calculate_expressions`` 报。"""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError:
        return set()
    nodes = list(ast.walk(tree))
    skipped = {id(n.func) for n in nodes if isinstance(n, ast.Call)} | {
        id(n.value) for n in nodes if isinstance(n, ast.Attribute)
    }
    names = set()
    for n in nodes:
        if id(n) in skipped:
            continue
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            names.add(f"{n.value.id}.{n.attr}")
    return names


def calculate_expressions(
    df: pl.DataFrame,
    formulas: Mapping[str, str],
    *,
    membership: pl.Series | None = None,
) -> pl.DataFrame:
    """批量计算命名公式，共享中间结果；输入行序无关，输出与输入同序。

    Args:
        df: 含 datetime、instrument_id 和数值列的长表。
        formulas: ``{输出列名: DSL 公式}``；公式只可引用原始输入列，窗口为数值常量。
        membership: 与 df 行序对齐的成分掩码；仅限制截面算子，不删时序历史。

    Returns:
        datetime、instrument_id 及按声明顺序排列的 Float64 结果列。

    Raises:
        DSLValidationError: 公式包含非法语法、未知名称或不合法的参数。
    """
    compiler = _Compiler(df, membership)
    columns = []
    for name, formula in formulas.items():
        try:
            columns.append(compiler.compile(formula).cast(pl.Float64).alias(name))
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise DSLValidationError(f"factor {name!r}: {exc}") from exc
    return compiler.plan.select(*_KEY_COLUMNS, *columns).collect()
