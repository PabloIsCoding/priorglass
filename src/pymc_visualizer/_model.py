"""Extract report data without evaluating random variables."""

import math
import operator
import statistics

import numpy as np
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import ancestors
from pytensor.scalar.basic import Cast
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.variable import TensorConstant

from ._expressions import expression_text, inspect_expression, without_padding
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


def _stored_array(var):
    if isinstance(var, TensorConstant):
        return var.data
    if isinstance(var, SharedVariable):
        value = var.get_value(borrow=True)
        if isinstance(value, np.ndarray):
            return value
    return None


def _equation_parameters(op, raw_params, refs, shape):
    core_dims = getattr(op, "ndims_params", None)
    if shape is None or not core_dims or len(core_dims) != len(raw_params):
        return raw_params

    params = [
        without_padding(param, refs, min_ndim=ndim)
        for param, ndim in zip(raw_params, core_dims, strict=True)
    ]
    batch_ndims = [param.ndim - ndim for param, ndim in zip(params, core_dims, strict=True)]
    raw_batch_ndims = [param.ndim - ndim for param, ndim in zip(raw_params, core_dims, strict=True)]
    omitted = max(raw_batch_ndims) - max(batch_ndims)
    for axis, length in enumerate(shape[:omitted]):
        if length in (1, None):
            # Keep the parameter with the most batch axes and the least padding.
            # On a tie, show the expanded inputs because the ranks cannot tell
            # us which parameter supplied the singleton axis.
            ranks = list(zip(raw_batch_ndims, batch_ndims, strict=True))
            highest_rank = max(ranks)
            if ranks.count(highest_rank) > 1:
                return raw_params
            index = ranks.index(highest_rank)
            params[index] = without_padding(
                raw_params[index], refs, min_ndim=raw_params[index].ndim - axis
            )
            break
    return params


def _distribution(var, refs, names, root, shape, dims, coords, constants):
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
    params = _equation_parameters(op, raw_params, refs, shape)
    labels = _PARAMETER_NAMES.get(family, ())
    # An unfamiliar operator signature can still expose its inputs positionally.
    if len(labels) != len(params):
        labels = [f"Parameter {index}" for index in range(1, len(params) + 1)]
    chart = (
        model_chart(var, [without_padding(arg, refs) for arg in raw_params], dims, coords)
        if root
        else None
    )
    parameters = []
    for label, param in zip(labels, params, strict=True):
        tree, note = inspect_expression(param, refs, constants)
        parameters.append(
            {
                "name": label,
                "expression": expression_text(tree, names) if tree is not None else None,
                **({"tree": tree} if tree is not None else {"note": note}),
            }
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


def data_array(var):
    op = var.owner.op if var.owner else None
    cast = isinstance(op, Elemwise) and isinstance(op.scalar_op, Cast)
    values = _stored_array(var.owner.inputs[0] if cast else var)
    return values.astype(var.dtype, copy=False) if cast and values is not None else values


def _data_details(var, include_summary):
    if (values := data_array(var)) is None:
        return None, None
    if not include_summary:
        return values.shape, None
    return values.shape, _numeric_summary(values)


def describe_model(model, max_values, constants=None):
    max_values = operator.index(max_values)
    if max_values < 0:
        raise ValueError("max_values must be nonnegative")

    variables = model.named_vars
    names = {var: name for name, var in variables.items()}
    named_variables = frozenset(names)
    ids = {name: f"v{index}" for index, name in enumerate(variables)}
    refs = {var: ids[name] for var, name in names.items()}
    names_by_id = {node_id: name for name, node_id in ids.items()}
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
        tree, formula_note = None, None
        distribution = None
        chart = None
        if role in {"Deterministic", "Potential"}:
            tree, formula_note = inspect_expression(
                var, {key: node_id for key, node_id in refs.items() if key is not var}, constants
            )
        if role in {"Free", "Observed"}:
            distribution, chart = _distribution(
                var, refs, names_by_id, not parents, shape, dims, model.coords, constants
            )
        nodes.append(
            {
                "id": ids[name],
                "name": name,
                "role": role,
                "dtype": getattr(var, "dtype", None),
                "dims": list(dims),
                "shape": shape,
                "formula": expression_text(tree, names_by_id) if tree is not None else None,
                **({"formula_tree": tree} if tree is not None else {}),
                **({"formula_note": formula_note} if formula_note else {}),
                "distribution": distribution,
                "chart": chart,
                "summary": summary,
            }
        )

    return {"title": model.name or "PyMC model", "nodes": nodes, "edges": edges}
