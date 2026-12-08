"""Recover display expressions from the symbolic graph without evaluating it."""

import numpy as np
from pytensor.compile.ops import ViewOp
from pytensor.scalar.basic import ScalarConstant
from pytensor.tensor.basic import ScalarFromTensor, TensorFromScalar
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.math import Dot, Sum
from pytensor.tensor.subtensor import (
    AdvancedSubtensor,
    AdvancedSubtensor1,
    Subtensor,
    get_idx_list,
)
from pytensor.tensor.type_other import MakeSlice, NoneTypeT, SliceConstant
from pytensor.tensor.variable import TensorConstant

_INFIX = {
    "add": ("+", 1),
    "sub": ("-", 1),
    "mul": ("*", 2),
    "true_div": ("/", 2),
    "matmul": ("@", 2),
    "pow": ("**", 3),
}
_FUNCTIONS = {"exp", "log", "sqrt", "sin", "cos", "tanh", "neg", "sigmoid"}


def without_padding(var, refs, *, min_ndim=0):
    """Drop leading singleton axes where the surrounding operation broadcasts."""
    while var not in refs and var.owner and isinstance(op := var.owner.op, DimShuffle):
        source = var.owner.inputs[0]
        padding = ("x",) * (var.ndim - source.ndim)
        if source.ndim < min_ndim or tuple(op.new_order) != padding + tuple(range(source.ndim)):
            break
        var = source
    return var


def _literal(text):
    return {"op": "literal", "text": text}


def _is_none(index):
    return index is None or isinstance(getattr(index, "type", None), NoneTypeT)


def _index(index, refs, budget):
    if _is_none(index):
        return _literal("None")
    if isinstance(index, int | np.integer):
        return _literal(str(index))
    if isinstance(index, SliceConstant):
        index = index.data
    elif getattr(index, "owner", None) and isinstance(index.owner.op, MakeSlice):
        index = slice(*index.owner.inputs)
    if isinstance(index, slice):
        return {
            "op": "slice",
            "args": [
                None if _is_none(value) else _index(value, refs, budget)
                for value in (index.start, index.stop, index.step)
            ],
        }
    return _expression(index, refs, budget)


def _is_matmul(op):
    return isinstance(op, Dot) or isinstance(op, Blockwise) and isinstance(op.core_op, Dot)


def _matrix_vector(op, product, refs):
    if tuple(op.new_order) != (0,) or not product.owner or product in refs:
        return None
    if not _is_matmul(product.owner.op):
        return None
    matrix, column = product.owner.inputs
    if (
        matrix.ndim == column.ndim == 2
        and column not in refs
        and column.owner
        and isinstance(column.owner.op, DimShuffle)
        and tuple(column.owner.op.new_order) == (0, "x")
        and column.owner.inputs[0].ndim == 1
    ):
        # Both supported PyTensor versions implement matrix @ vector via
        # promotion to a column matrix and removal of the final unit axis.
        return matrix, column.owner.inputs[0]
    return None


def _expression(var, refs, budget):
    if not budget:
        raise ValueError("Expression is too large")
    budget.pop()
    if var in refs:
        return {"op": "ref", "id": refs[var]}
    if isinstance(var, ScalarConstant):
        return _literal(str(var.data))
    if isinstance(var, TensorConstant):
        if var.data.ndim == 0:
            return _literal(str(var.data.item()))
        if var.data.size <= 8 and all(length <= 8 for length in var.data.shape):
            return _literal(f"array({var.data.tolist()!r})")
        return {"op": "array_shape", "shape": list(var.data.shape)}
    if not var.owner:
        raise ValueError("The expression references an unnamed input.")
    op = var.owner.op
    inputs = var.owner.inputs
    if isinstance(op, ViewOp | ScalarFromTensor | TensorFromScalar):
        return _expression(inputs[0], refs, budget)
    if isinstance(op, Subtensor | AdvancedSubtensor | AdvancedSubtensor1):
        indices = get_idx_list(inputs, getattr(op, "idx_list", None))
        args = [_expression(inputs[0], refs, budget)]
        args.extend(_index(index, refs, budget) for index in indices)
        return {"op": "index", "args": args}
    if isinstance(op, Sum):
        (operand,) = inputs
        options = {}
        if op.axis is not None:
            options["axis"] = tuple(map(int, op.axis))
        # PyTensor resolves the dtype defaults when it creates the Sum node.
        default = Sum().make_node(operand).op
        if op.dtype != default.dtype:
            options["dtype"] = op.dtype
        if op.acc_dtype != default.acc_dtype:
            options["acc_dtype"] = op.acc_dtype
        return {"op": "sum", "args": [_expression(operand, refs, budget)], "options": options}
    if isinstance(op, DimShuffle):
        if pair := _matrix_vector(op, inputs[0], refs):
            return {"op": "matmul", "args": [_expression(arg, refs, budget) for arg in pair]}
        return {
            "op": "dimshuffle",
            "args": [_expression(inputs[0], refs, budget)],
            "options": {"order": tuple("x" if axis == "x" else int(axis) for axis in op.new_order)},
        }
    if _is_matmul(op):
        return {"op": "matmul", "args": [_expression(arg, refs, budget) for arg in inputs]}
    if isinstance(op, Elemwise):
        name = str(op.scalar_op)
        if name == "identity":
            return _expression(inputs[0], refs, budget)
        if name in _INFIX or name in _FUNCTIONS:
            operands = [without_padding(arg, refs) for arg in inputs]
            if max(arg.ndim for arg in operands) < var.ndim:
                # The leading axes are significant unless another operand restores them.
                operands = inputs
            return {"op": name, "args": [_expression(arg, refs, budget) for arg in operands]}
        raise ValueError(f"Unsupported operation: {name}.")
    raise ValueError(f"Unsupported operation: {type(op).__name__}.")


def inspect_expression(var, refs):
    try:
        return _expression(var, refs, [None] * 100), None
    except ValueError as error:
        return None, str(error)


def expression_text(expr, names, min_precedence=0):
    op = expr["op"]
    if op == "ref":
        return names[expr["id"]]
    if op == "literal":
        text = expr["text"]
        return f"({text})" if text.startswith("-") and min_precedence >= 4 else text
    if op == "array_shape":
        dimensions = " × ".join(map(str, expr["shape"]))
        return f"fixed array (shape {dimensions})"
    args = expr["args"]
    if op == "index":
        base, *indices = args
        items = ", ".join(expression_text(index, names) for index in indices) or "()"
        return f"{expression_text(base, names, 4)}[{items}]"
    if op == "slice":
        parts = [expression_text(part, names) if part is not None else "" for part in args]
        return ":".join(parts if parts[-1] else parts[:2])
    if op in _INFIX:
        symbol, precedence = _INFIX[op]
        text = f" {symbol} ".join(expression_text(arg, names, precedence + 1) for arg in args)
        return f"({text})" if precedence < min_precedence else text
    items = [expression_text(arg, names) for arg in args]
    items.extend(f"{label}={value!r}" for label, value in expr.get("options", {}).items())
    return f"{op}({', '.join(items)})"
