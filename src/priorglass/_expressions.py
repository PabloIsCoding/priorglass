"""Recover display expressions from the symbolic graph without evaluating it."""

import numpy as np
from pymc.ode import DifferentialEquation
from pytensor.compile.ops import ViewOp
from pytensor.graph import ancestors
from pytensor.scalar.basic import ScalarConstant
from pytensor.tensor.basic import Alloc, Eye, Join, MakeVector, ScalarFromTensor, TensorFromScalar
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.extra_ops import CumOp
from pytensor.tensor.math import Dot, Sum
from pytensor.tensor.shape import Reshape
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    Subtensor,
    indices_from_subtensor,
)
from pytensor.tensor.type_other import MakeSlice, NoneTypeT, SliceConstant
from pytensor.tensor.variable import TensorConstant

_INFIX = {
    "lt": ("<", 0),
    "le": ("<=", 0),
    "gt": (">", 0),
    "ge": (">=", 0),
    "eq": ("==", 0),
    "neq": ("!=", 0),
    "add": ("+", 1),
    "sub": ("-", 1),
    "mul": ("*", 2),
    "true_div": ("/", 2),
    "matmul": ("@", 2),
    "pow": ("**", 3),
}
_FUNCTIONS = {
    "abs",
    "cos",
    "erfc",
    "erfinv",
    "exp",
    "expm1",
    "floor",
    "log",
    "log1p",
    "neg",
    "sigmoid",
    "sign",
    "sin",
    "sqrt",
    "tanh",
}
_CUMULATIVE = {"add": "cumsum", "mul": "cumprod"}
# Count repeated visits because shared PyTensor terms expand at each use in the equation.
_MAX_EXPRESSION_VISITS = 200


def differential_equation(var):
    """Recognize the solver's state output, including a named view of it."""
    while var.owner and isinstance(var.owner.op, ViewOp):
        var = var.owner.inputs[0]
    if var.owner and isinstance(var.owner.op, DifferentialEquation) and var.index == 0:
        return var.owner.op
    return None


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


def _compact_float(value):
    text = format(value, ".4g")
    if "e" not in text and float(text) == value:
        return str(value)
    return text


def _compact_array(values):
    if isinstance(values, list):
        return "[" + ", ".join(map(_compact_array, values)) + "]"
    return _compact_float(values)


def _number_literal(value):
    tree = _literal(str(value))
    if isinstance(value, float | np.floating) and (text := _compact_float(value)) != tree["text"]:
        tree["compact"] = text
    return tree


def _is_none(index):
    return index is None or isinstance(getattr(index, "type", None), NoneTypeT)


def _index(index, refs, budget, constants):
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
                None if _is_none(value) else _index(value, refs, budget, constants)
                for value in (index.start, index.stop, index.step)
            ],
        }
    return _expression(index, refs, budget, constants)


def _index_operand(array, indices, refs):
    """Display a leading expanded axis followed by a full slice as a new-axis index."""
    if array in refs or not array.owner or not isinstance(array.owner.op, DimShuffle):
        return array, indices
    (source,) = array.owner.inputs
    added = array.ndim - source.ndim
    if (
        added > 0
        and tuple(array.owner.op.new_order) == ("x",) * added + tuple(range(source.ndim))
        and indices[:added] == (slice(None),) * added
    ):
        return source, (None,) * added + indices[added:]
    return array, indices


def _is_matmul(op):
    return isinstance(op, Dot) or isinstance(op, Blockwise) and isinstance(op.core_op, Dot)


def _matmul_operands(var, refs):
    if not var.owner:
        return None
    op = var.owner.op
    if _is_matmul(op):
        return var.owner.inputs
    if not isinstance(op, DimShuffle) or tuple(op.new_order) != (0,):
        return None
    (product,) = var.owner.inputs
    if product in refs or not product.owner or not _is_matmul(product.owner.op):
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
        # A matrix product can promote a vector to a column and remove the final unit axis.
        return matrix, column.owner.inputs[0]
    return None


def _feature_vectors(coefficient, nodes, width):
    """Follow a feature vector through operations that preserve its coordinate order."""
    pending = [coefficient]
    visited = set()
    while pending:
        var = pending.pop()
        if var in visited or var.ndim != 1:
            continue
        visited.add(var)
        node = nodes.get(var)
        if node is not None:
            if node["role"] not in {"Free", "Deterministic"}:
                continue
            if node["shape"][0] not in (None, width):
                continue
            if not node["dims"] or node["dims"][0] is None:
                yield node["id"]
        if var.owner and isinstance(var.owner.op, Elemwise | ViewOp):
            pending.extend(var.owner.inputs)


def coefficient_feature_dims(model, nodes):
    """Find the named design-matrix axes contracted with each coefficient vector."""
    nodes = {model[node["name"]]: node for node in nodes}
    dimensions = {}
    for var in ancestors(nodes):
        operands = _matmul_operands(var, nodes)
        if operands is None:
            continue
        matrix, coefficient = operands
        data = nodes.get(matrix)
        if data is None or data["role"] != "Data" or matrix.ndim != 2 or coefficient.ndim != 1:
            continue
        if len(data["dims"]) == 2 and (feature := data["dims"][1]) is not None:
            for node_id in _feature_vectors(coefficient, nodes, data["shape"][1]):
                dimensions.setdefault(node_id, set()).add(feature)
    return dimensions


def _packed_cholesky(op, inputs):
    if not (
        isinstance(op, AdvancedIncSubtensor) and op.set_instead_of_inc and op.idx_list == (0, 1)
    ):
        return None
    zeros, packed, rows, columns = inputs
    if (
        packed.ndim != 1
        or not zeros.owner
        or not isinstance(zeros.owner.op, Alloc)
        or not all(isinstance(var, TensorConstant) for var in (rows, columns))
        or not all(isinstance(var, TensorConstant) and var.ndim == 0 for var in zeros.owner.inputs)
    ):
        return None
    fill, *shape = [var.data.item() for var in zeros.owner.inputs]
    if len(shape) != 2 or fill != 0 or shape[0] != shape[1]:
        return None
    # Check the indices as well as the zero base: other indexed writes may
    # carry the triangular tag after being passed as a Cholesky parameter.
    n = shape[0]
    if (
        n < 1
        or rows.data.size != n * (n + 1) // 2
        or packed.type.shape[0] not in (None, rows.data.size)
    ):
        return None
    if all(
        np.array_equal(var.data, expected)
        for var, expected in zip((rows, columns), np.tril_indices(n), strict=True)
    ):
        return n, packed
    return None


class ExpressionArrays(dict):
    def __init__(self, visible=True):
        super().__init__()
        self.visible = visible


def _expression(var, refs, budget, constants):
    if not budget:
        raise ValueError("Expression is too large")
    budget.pop()
    if var in refs:
        return {"op": "ref", "id": refs[var]}
    if isinstance(var, ScalarConstant):
        return _number_literal(var.data)
    if isinstance(var, TensorConstant):
        if var.data.ndim == 0:
            return _number_literal(var.data.item())
        tree = {"op": "array_shape", "shape": list(var.data.shape)}
        if (
            (constants is None or constants.visible)
            and var.data.size <= 8
            and all(length <= 8 for length in var.data.shape)
        ):
            values = var.data.tolist()
            tree = _literal(f"array({values!r})")
            if var.data.dtype.kind == "f":
                text = f"array({_compact_array(values)})"
                if text != tree["text"]:
                    tree["compact"] = text
        if constants is not None and constants.visible:
            # Keep the leaf alive for as long as its array can be looked up by identity.
            constants[id(tree)] = (tree, var.data)
        return tree
    if not var.owner:
        raise ValueError("The expression references an unnamed input.")
    op = var.owner.op
    inputs = var.owner.inputs
    if isinstance(op, ViewOp | ScalarFromTensor | TensorFromScalar):
        return _expression(inputs[0], refs, budget, constants)
    if isinstance(op, DifferentialEquation) and var.index == 0:
        return {
            "op": "DifferentialEquation",
            "args": [_expression(arg, refs, budget, constants) for arg in inputs],
        }
    if isinstance(op, MakeVector):
        return {
            "op": "vector",
            "args": [_expression(arg, refs, budget, constants) for arg in inputs],
        }
    if isinstance(op, Join):
        return {
            "op": "concatenate",
            "args": [_expression(arg, refs, budget, constants) for arg in inputs],
            "options": {"axis": op.axis},
        }
    if isinstance(op, Alloc):
        return {
            "op": "alloc",
            "args": [_expression(arg, refs, budget, constants) for arg in inputs],
        }
    if isinstance(op, Eye):
        rows, columns, offset = inputs
        if (
            all(isinstance(var, TensorConstant) for var in inputs)
            and rows.data.item() == columns.data.item()
            and offset.data.item() == 0
        ):
            inputs = [rows]
        return {"op": "eye", "args": [_expression(arg, refs, budget, constants) for arg in inputs]}
    if getattr(var.tag, "lower_triangular", False):
        if expansion := _packed_cholesky(op, inputs):
            size, packed = expansion
            return {
                "op": "expand_packed_triangular",
                "args": [_literal(str(size)), _expression(packed, refs, budget, constants)],
            }
    if isinstance(op, Subtensor | AdvancedSubtensor):
        indices = indices_from_subtensor(inputs[1:], op.idx_list)
        array, indices = _index_operand(inputs[0], indices, refs)
        args = [_expression(array, refs, budget, constants)]
        args.extend(_index(index, refs, budget, constants) for index in indices)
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
        return {
            "op": "sum",
            "args": [_expression(operand, refs, budget, constants)],
            "options": options,
        }
    if isinstance(op, CumOp) and op.mode in _CUMULATIVE:
        (operand,) = inputs
        axis = op.axis
        # PyTensor implements axis=None by raveling the operand and using axis 0.
        if operand not in refs and operand.owner and isinstance(operand.owner.op, Reshape):
            source, shape = operand.owner.inputs
            if axis == 0 and isinstance(shape, TensorConstant) and shape.data.tolist() == [-1]:
                operand, axis = source, None
        return {
            "op": _CUMULATIVE[op.mode],
            "args": [_expression(operand, refs, budget, constants)],
            "options": {"axis": axis},
        }
    if operands := _matmul_operands(var, refs):
        left, right = operands
        args = [_expression(arg, refs, budget, constants) for arg in operands]
        if (
            left.ndim == 2
            and right not in refs
            and right.owner
            and isinstance(transpose := right.owner.op, DimShuffle)
            and tuple(transpose.new_order) == (1, 0)
            and right.owner.inputs[0] is left
        ):
            # Use ordinary matrix notation for covariance products like L @ L.T.
            args[1] = {"op": "transpose", "args": args[1]["args"]}
        return {"op": "matmul", "args": args}
    if isinstance(op, DimShuffle):
        return {
            "op": "dimshuffle",
            "args": [_expression(inputs[0], refs, budget, constants)],
            "options": {"order": tuple("x" if axis == "x" else int(axis) for axis in op.new_order)},
        }
    if isinstance(op, Elemwise):
        raw_name = str(op.scalar_op)
        name = raw_name.lower()
        if name == "identity":
            return _expression(inputs[0], refs, budget, constants)
        if (
            name == "floor"
            and isinstance(arg := inputs[0], TensorConstant)
            and arg not in refs
            and arg.ndim == 0
        ):
            value = np.floor(np.asarray(arg.data, dtype=var.dtype)).item()
            if np.isfinite(value):
                return _literal("-0.0" if value == 0 and np.signbit(value) else str(int(value)))
        if name in _INFIX or name in _FUNCTIONS or name in {"reciprocal", "switch"}:
            operands = [without_padding(arg, refs) for arg in inputs]
            if max(arg.ndim for arg in operands) < var.ndim:
                # The leading axes are significant unless another operand restores them.
                operands = inputs
            args = [_expression(arg, refs, budget, constants) for arg in operands]
            if name == "reciprocal":
                return {"op": "true_div", "args": [_literal("1"), *args]}
            return {"op": name, "args": args}
        raise ValueError(f"Unsupported operation: {raw_name}.")
    raise ValueError(f"Unsupported operation: {type(op).__name__}.")


def inspect_expression(var, refs, constants=None):
    pending = (
        ExpressionArrays(getattr(constants, "visible", True)) if constants is not None else None
    )
    try:
        tree = _expression(var, refs, [None] * _MAX_EXPRESSION_VISITS, pending)
    except ValueError as error:
        return None, str(error)
    if constants is not None:
        constants.update(pending)
    return tree, None


def array_constant(tree, constants):
    entry = constants.get(id(tree))
    if entry is not None and entry[0] is tree:
        return entry[1]
    return None


def expression_text(expr, names, *, compact=False):
    def render(tree, min_precedence=0):
        op = tree["op"]
        if "label" in tree:
            return tree["label"]
        if op == "ref":
            return names[tree["id"]]
        if op == "literal":
            text = tree.get("compact", tree["text"]) if compact else tree["text"]
            return f"({text})" if text.startswith("-") and min_precedence >= 4 else text
        if op == "array_shape":
            dimensions = " × ".join(map(str, tree["shape"]))
            return f"fixed array (shape {dimensions})"
        args = tree["args"]
        if op == "index":
            base, *indices = args
            items = ", ".join(map(render, indices)) or "()"
            return f"{render(base, 4)}[{items}]"
        if op == "slice":
            parts = [render(part) if part is not None else "" for part in args]
            return ":".join(parts if parts[-1] else parts[:2])
        if op == "switch":
            condition, yes, no = map(render, args)
            text = f"{yes} if {condition} else {no}"
            return f"({text})" if min_precedence else text
        if op in _INFIX:
            symbol, precedence = _INFIX[op]
            text = f" {symbol} ".join(render(arg, precedence + 1) for arg in args)
            return f"({text})" if precedence < min_precedence else text
        items = list(map(render, args))
        if op == "vector":
            return f"[{', '.join(items)}]"
        items.extend(f"{label}={value!r}" for label, value in tree.get("options", {}).items())
        return f"{op}({', '.join(items)})"

    return render(expr)
