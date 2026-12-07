"""Extract report data without evaluating random variables."""

import math
import operator
import statistics

import numpy as np
from pytensor.compile.ops import ViewOp
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import ancestors
from pytensor.scalar.basic import Cast, ScalarConstant
from pytensor.tensor.basic import ScalarFromTensor, TensorFromScalar
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.math import Sum
from pytensor.tensor.subtensor import (
    AdvancedSubtensor,
    AdvancedSubtensor1,
    Subtensor,
    get_idx_list,
)
from pytensor.tensor.type_other import MakeSlice, NoneTypeT, SliceConstant
from pytensor.tensor.variable import TensorConstant

from ._prior import model_chart

_PARAMETER_NAMES = {
    "Bernoulli": ("p",),
    "Beta": ("alpha", "beta"),
    "Binomial": ("n", "p"),
    "HalfNormal": ("loc", "sigma"),
    "Normal": ("mu", "sigma"),
    "Poisson": ("mu",),
    "StudentT": ("nu", "mu", "sigma"),
    "Uniform": ("lower", "upper"),
}
_INFIX = {
    "add": ("+", 1),
    "sub": ("-", 1),
    "mul": ("*", 2),
    "true_div": ("/", 2),
    "pow": ("**", 3),
}


def _stored_array(var):
    if isinstance(var, TensorConstant):
        return var.data
    if isinstance(var, SharedVariable):
        value = var.get_value(borrow=True)
        if isinstance(value, np.ndarray):
            return value
    return None


def _without_padding(var):
    """Drop leading singleton axes added for broadcasting."""
    while var.owner and isinstance(op := var.owner.op, DimShuffle):
        source = var.owner.inputs[0]
        if tuple(op.new_order) != ("x",) * (var.ndim - source.ndim) + tuple(range(source.ndim)):
            break
        var = source
    return var


def _index_expression(index, names, budget):
    if index is None or isinstance(getattr(index, "type", None), NoneTypeT):
        return "None"
    if isinstance(index, int | np.integer):
        return str(index)
    if isinstance(index, SliceConstant):
        index = index.data
    elif getattr(index, "owner", None) and isinstance(index.owner.op, MakeSlice):
        index = slice(*index.owner.inputs)
    if isinstance(index, slice):
        parts = [
            ""
            if value is None or isinstance(getattr(value, "type", None), NoneTypeT)
            else _index_expression(value, names, budget)
            for value in (index.start, index.stop, index.step)
        ]
        return ":".join(parts if parts[-1] else parts[:2])
    return _expression(index, names, budget)


def _expression(var, names, budget, min_precedence=0):
    if not budget:
        raise ValueError("Expression is too large")
    budget.pop()
    if var in names:
        return names[var]
    if isinstance(var, ScalarConstant):
        return str(var.data)
    if isinstance(var, TensorConstant):
        if var.data.ndim == 0:
            literal = str(var.data.item())
            if literal.startswith("-") and min_precedence > _INFIX["pow"][1]:
                return f"({literal})"
            return literal
        if var.data.size <= 8:
            return f"array({var.data.tolist()!r})"
        raise ValueError("Array literal exceeds the 8-entry display limit.")
    if not var.owner:
        raise ValueError("The expression references an unnamed input.")
    op = var.owner.op
    inputs = var.owner.inputs
    if isinstance(op, ViewOp | ScalarFromTensor | TensorFromScalar):
        return _expression(inputs[0], names, budget, min_precedence)
    if isinstance(op, Subtensor | AdvancedSubtensor | AdvancedSubtensor1):
        indices = get_idx_list(inputs, getattr(op, "idx_list", None))
        subscripts = ", ".join(_index_expression(index, names, budget) for index in indices) or "()"
        base = _expression(inputs[0], names, budget, min_precedence=4)
        return f"{base}[{subscripts}]"
    if isinstance(op, Sum):
        (operand,) = inputs
        args = [_expression(operand, names, budget)]
        if op.axis is not None:
            args.append(f"axis={op.axis!r}")
        # PyTensor resolves the dtype defaults when it creates the Sum node.
        default = Sum().make_node(operand).op
        if op.dtype != default.dtype:
            args.append(f"dtype={op.dtype!r}")
        if op.acc_dtype != default.acc_dtype:
            args.append(f"acc_dtype={op.acc_dtype!r}")
        return f"sum({', '.join(args)})"
    if isinstance(op, Elemwise):
        op = str(op.scalar_op)
        if op == "identity":
            return _expression(inputs[0], names, budget, min_precedence)
        operands = [arg if arg in names else _without_padding(arg) for arg in inputs]
        if op in _INFIX:
            symbol, precedence = _INFIX[op]
            expression = f" {symbol} ".join(
                _expression(arg, names, budget, precedence + 1) for arg in operands
            )
            return f"({expression})" if precedence < min_precedence else expression
        if op in {"exp", "log", "sqrt", "sin", "cos", "tanh", "neg", "sigmoid"}:
            args = ", ".join(_expression(arg, names, budget) for arg in operands)
            return f"{op}({args})"
    operation = op if isinstance(op, str) else type(op).__name__
    raise ValueError(f"Unsupported operation: {operation}.")


def _formula(var, names):
    try:
        return _expression(var, names, [None] * 100), None
    except ValueError as error:
        return None, str(error)


def _distribution(var, names, root, dims, coords):
    node = var.owner
    if node is None:
        return None, None
    op = node.op
    family = type(op).__name__.removesuffix("RV")
    if not hasattr(op, "dist_params"):
        return {"family": family, "parameters": None}, None
    try:
        raw_params = op.dist_params(node)
    except (NotImplementedError, ValueError):
        return {"family": family, "parameters": None}, None
    params = [arg if arg in names else _without_padding(arg) for arg in raw_params]
    labels = _PARAMETER_NAMES.get(family, ())
    # An unfamiliar operator signature can still expose its inputs positionally.
    if len(labels) != len(params):
        labels = [f"Parameter {index}" for index in range(1, len(params) + 1)]
    chart = model_chart(var, params, dims, coords) if root else None
    parameters = []
    for label, param in zip(labels, params, strict=True):
        expression, note = _formula(param, names)
        parameters.append(
            {"name": label, "expression": expression, **({"note": note} if note else {})}
        )
    return {"family": family, "parameters": parameters}, chart


def _numeric_summary(values):
    if values.dtype.kind not in "biuf":
        return None

    finite = values[np.isfinite(values)].astype(np.float64, copy=False)
    stats = {"count": int(finite.size), "excluded": int(values.size - finite.size)}
    if not finite.size:
        return {"stats": stats, "histogram": None}

    low, high = float(finite.min()), float(finite.max())
    # Center one-sided data before scaling to retain small differences on a large baseline.
    origin = min(max(0.0, low), high)
    span = max(high - origin, origin - low)
    scaled = (finite - origin) / span if span else np.zeros_like(finite)
    with np.errstate(over="ignore"):
        std = float(scaled.std(ddof=1) * span) if finite.size > 1 else None
    # Select the middle entries in their original units. Only their midpoint needs averaging.
    middle = [(finite.size - 1) // 2, finite.size // 2]
    finite.partition(middle)
    stats.update(
        mean=float(origin + scaled.mean() * span),
        median=statistics.mean(map(float, finite[middle])),
        std=std if std is not None and math.isfinite(std) else None,
        min=low,
        max=high,
    )

    if low == high:
        histogram = {"x": [low], "y": [int(finite.size)]}
    else:
        bins = min(40, max(2, math.ceil(math.sqrt(finite.size))))
        if values.dtype.kind in "biu" and high - low < 40 and max(abs(low), abs(high)) < 2**52:
            edges = np.arange(low - 0.5, high + 1.5)
        else:
            fractions = np.linspace(0, 1, bins + 1)
            edges = np.unique((1 - fractions) * low + fractions * high)
        counts, _ = np.histogram(finite, bins=edges)
        centers = edges[:-1] / 2 + edges[1:] / 2
        histogram = {"x": centers.tolist(), "y": counts.tolist(), "width": np.diff(edges).tolist()}
    return {"stats": stats, "histogram": histogram}


def _data_details(var, include_summary):
    op = var.owner.op if var.owner else None
    cast = isinstance(op, Elemwise) and isinstance(op.scalar_op, Cast)
    values = _stored_array(var.owner.inputs[0] if cast else var)
    if values is None:
        return None, None
    if not include_summary:
        return values.shape, None
    numeric = values.astype(var.dtype, copy=False) if cast else values
    return values.shape, _numeric_summary(numeric)


def describe_model(model, max_values):
    max_values = operator.index(max_values)
    if max_values < 0:
        raise ValueError("max_values must be nonnegative")

    variables = model.named_vars
    names = {var: name for name, var in variables.items()}
    named_variables = frozenset(names)
    ids = {name: f"v{index}" for index, name in enumerate(variables)}
    roles = {
        var: role
        for role, variables_in_role in (
            ("Free", model.free_RVs),
            ("Observed", model.observed_RVs),
            ("Deterministic", model.deterministics),
            ("Potential", model.potentials),
        )
        for var in variables_in_role
    }
    nodes = []
    edges = []
    for name, var in variables.items():
        role = roles.get(var, "Data")
        dims = model.named_vars_to_dims.get(name, ())
        data_var = model.rvs_to_values[var] if role == "Observed" else var
        inputs = list(var.owner.inputs) if var.owner else []
        if role == "Observed":
            inputs.append(data_var)
        parents = {
            names[parent]
            for parent in ancestors(inputs, blockers=named_variables)
            if parent in names
        }
        edges.extend({"source": ids[parent], "target": ids[name]} for parent in sorted(parents))
        shape, summary = None, None
        if role in {"Observed", "Data"}:
            shape, summary = _data_details(data_var, include_summary=max_values > 0)
        if shape is None and (static_shape := getattr(var.type, "shape", None)) is not None:
            shape = list(static_shape)
            for index, dim in enumerate(dims[: len(shape)]):
                coords = model.coords.get(dim)
                if shape[index] is None and coords is not None:
                    shape[index] = len(coords)
        formula, formula_note = None, None
        distribution = None
        chart = None
        if role in {"Deterministic", "Potential"}:
            formula, formula_note = _formula(
                var, {key: label for key, label in names.items() if key is not var}
            )
        if role in {"Free", "Observed"}:
            distribution, chart = _distribution(var, names, not parents, dims, model.coords)
        nodes.append(
            {
                "id": ids[name],
                "name": name,
                "role": role,
                "dtype": getattr(var, "dtype", None),
                "dims": list(dims),
                "shape": shape,
                "formula": formula,
                **({"formula_note": formula_note} if formula_note else {}),
                "distribution": distribution,
                "chart": chart,
                "summary": summary,
            }
        )

    return {"title": model.name or "PyMC model", "nodes": nodes, "edges": edges}
