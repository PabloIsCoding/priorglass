"""Extract report data without evaluating random variables."""

import math
import operator
import statistics

import numpy as np
from pytensor.compile.ops import ViewOp
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import ancestors
from pytensor.scalar.basic import Cast
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.variable import TensorConstant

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


def _expression(var, names, budget, min_precedence=0):
    if not budget:
        raise ValueError("Expression is too large")
    budget.pop()
    if var in names:
        return names[var]
    if isinstance(var, TensorConstant):
        if var.data.ndim == 0:
            literal = str(var.data.item())
            if literal.startswith("-") and min_precedence > _INFIX["pow"][1]:
                return f"({literal})"
            return literal
        if var.data.size <= 8:
            return f"array({var.data.tolist()!r})"
    if var.owner and isinstance(var.owner.op, ViewOp):
        return _expression(var.owner.inputs[0], names, budget, min_precedence)
    if var.owner and isinstance(var.owner.op, Elemwise):
        op = str(var.owner.op.scalar_op)
        if op == "identity":
            return _expression(var.owner.inputs[0], names, budget, min_precedence)
        operands = [arg if arg in names else _without_padding(arg) for arg in var.owner.inputs]
        if op in _INFIX:
            symbol, precedence = _INFIX[op]
            expression = f" {symbol} ".join(
                _expression(arg, names, budget, precedence + 1) for arg in operands
            )
            return f"({expression})" if precedence < min_precedence else expression
        if op in {"exp", "log", "sqrt", "sin", "cos", "tanh", "neg", "sigmoid"}:
            args = ", ".join(_expression(arg, names, budget) for arg in operands)
            return f"{op}({args})"
    raise ValueError("Unsupported symbolic operation")


def _formula(var, names):
    try:
        return _expression(var, names, [None] * 100)
    except ValueError:
        return None


def _scalar_constant(var, names):
    if var in names or not isinstance(var, TensorConstant) or var.data.ndim != 0:
        return None
    value = var.data.item()
    if isinstance(value, int | float) and math.isfinite(value):
        return value
    return None


def _prior_chart(family, values):
    if any(value is None for value in values):
        return None
    if family == "Bernoulli" and len(values) == 1 and 0 <= values[0] <= 1:
        return {"kind": "mass", "x": [0, 1], "y": [1 - values[0], values[0]]}
    if family in {"Normal", "HalfNormal"} and len(values) == 2:
        loc, scale = values
        if scale <= 0:
            return None
        half = family == "HalfNormal"
        z = np.linspace(0 if half else -4, 4, 121)
        with np.errstate(over="ignore", invalid="ignore"):
            x = loc + scale * z
            density = np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi) / scale
            if half:
                density *= 2
        if np.all(np.isfinite(x)) and np.all(np.isfinite(density)) and x[0] < x[-1]:
            return {"kind": "density", "x": x.tolist(), "y": density.tolist()}
    return None


def _distribution(var, names, role):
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
    chart = None
    if role == "Free" and var.ndim == 0 and family in {"Normal", "HalfNormal", "Bernoulli"}:
        chart = _prior_chart(family, [_scalar_constant(param, names) for param in params])
    return {
        "family": family,
        "parameters": [
            {"name": label, "expression": _formula(param, names)}
            for label, param in zip(labels, params, strict=True)
        ],
    }, chart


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
        formula = None
        distribution = None
        chart = None
        if role in {"Deterministic", "Potential"}:
            formula = _formula(var, {key: label for key, label in names.items() if key is not var})
        if role in {"Free", "Observed"}:
            distribution, chart = _distribution(var, names, role)
        nodes.append(
            {
                "id": ids[name],
                "name": name,
                "role": role,
                "dtype": getattr(var, "dtype", None),
                "dims": list(dims),
                "shape": shape,
                "formula": formula,
                "distribution": distribution,
                "chart": chart,
                "summary": summary,
            }
        )

    return {"title": model.name or "PyMC model", "nodes": nodes, "edges": edges}
