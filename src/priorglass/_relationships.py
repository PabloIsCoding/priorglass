"""Evaluate supported model expressions on small grids using joint draws."""

import ast
import itertools
import json
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import ancestors

from ._categories import category_relationship_notes
from ._coordinates import (
    axis_coordinates,
    coordinate_identity,
    coordinate_positions,
    coordinates_match,
    describe_coordinates,
    model_positions,
)
from ._draws import axis_positions, draw_axis_positions, generated_dim, model_order, select_draws
from ._expressions import array_constant, without_padding
from ._model import data_array


def _sigmoid(value):
    return np.exp(-np.logaddexp(0, -np.asarray(value, dtype=float)))


_POINTWISE = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "true_div": np.true_divide,
    "pow": np.power,
    "neg": np.negative,
    "log": np.log,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "sigmoid": _sigmoid,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
}
_PARAMETERS = {
    "Normal": ("mu",),
    "StudentT": ("mu",),
    "Bernoulli": ("p",),
    "Binomial": ("p",),
    "Poisson": ("mu",),
}


class _Unavailable(ValueError):
    """The expression cannot be evaluated on the proposed grid."""


class _Withheld(_Unavailable):
    pass


class _NonFiniteData(_Unavailable):
    """The model data cannot supply a numeric value for the plot."""


class _GroupOnly(_Unavailable):
    """Only group membership can vary in this calculation."""


def _constant(text):
    if text.startswith("array(") and text.endswith(")"):
        return np.asarray(ast.literal_eval(text[6:-1]))
    if text in {"nan", "inf", "-inf"}:
        return float(text)
    return ast.literal_eval(text)


def _node_ids(tree):
    if tree["op"] == "ref":
        yield tree["id"]
    for arg in tree.get("args", ()):
        if arg is not None:
            yield from _node_ids(arg)


def _group_lookup(tree, graph):
    if tree["op"] != "index" or len(tree["args"]) < 2:
        return None
    base, index, *columns = tree["args"]
    if not columns and base["op"] == "index" and len(base["args"]) == 3:
        # Both coefficients[:, column][group] and coefficients[group, column]
        # keep the group on the first axis and select one coefficient.
        matrix, rows, column = base["args"]
        if rows != {"op": "slice", "args": [None, None, None]}:
            return None
        base, columns = matrix, [column]
    if base["op"] != "ref" or index["op"] != "ref" or graph[index["id"]]["role"] != "Data":
        return None
    coefficient = graph[base["id"]]
    if coefficient["role"] not in {"Free", "Deterministic"}:
        return None
    shape = coefficient["shape"] or []
    if not columns and len(shape) == 1:
        return index["id"], base["id"], None
    if len(columns) != 1 or len(shape) != 2 or shape[1] is None:
        return None
    column = columns[0]
    if column["op"] != "literal" or not re.fullmatch(r"-?\d+", column["text"]):
        return None
    position = int(column["text"])
    if -shape[1] <= position < shape[1]:
        return index["id"], base["id"], position
    return None


def _number(value):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError("fixed inputs and domains must have finite numeric values")
    if array.dtype.kind in "iu" and np.any(np.abs(array.astype(float)) >= 2**53):
        raise ValueError("fixed inputs and domains must use exactly representable integers")
    return array


def _apply(op, args, values):
    operands = [arg(values) for arg in args]
    result = operands[0]
    if len(operands) == 1:
        return op(result)
    for operand in operands[1:]:
        result = op(result, operand)
    return result


@dataclass
class _Axis:
    node_id: str
    column: int | None
    label: str
    values: np.ndarray
    discrete: bool

    def payload(self):
        return {
            "label": self.label,
            "values": self.values.tolist(),
            "discrete": self.discrete,
        }


class _Calculation:
    def __init__(self, tree, graph):
        self.graph = graph
        self.refs = set()
        self.pointwise = set()
        self.matrices = {}
        self.group_indices = {}
        self.remaining = 400
        self.evaluate = self._compile(tree, set())
        if self.pointwise.intersection(self.matrices.keys() | self.group_indices.keys()):
            raise _Unavailable("An input has multiple roles in this calculation.")

    def _ref(self, node_id):
        self.refs.add(node_id)
        return lambda values: values[node_id]

    def _compile(self, tree, active):
        if not self.remaining:
            raise _Unavailable("This calculation is too large to expand for a grid.")
        self.remaining -= 1
        op = tree["op"]
        if op == "ref":
            node_id = tree["id"]
            node = self.graph[node_id]
            if node["role"] == "Deterministic":
                if node_id in active or "formula_tree" not in node:
                    raise _Unavailable(f"Cannot evaluate {node['name']} on a grid.")
                return self._compile(node["formula_tree"], active | {node_id})
            if node["role"] not in {"Free", "Data"}:
                raise _Unavailable(f"Cannot use {node['name']} as a grid input.")
            self.pointwise.add(node_id)
            return self._ref(node_id)
        if op == "literal":
            try:
                value = _constant(tree["text"])
            except (ValueError, SyntaxError) as error:
                raise _Unavailable("A constant is unavailable for evaluation.") from error
            return lambda values: value
        if op == "array_shape":
            raise _Unavailable("This calculation uses a fixed array that cannot vary on a grid.")
        args = tree["args"]
        if op == "matmul":
            left, right = args
            if left["op"] != "ref" or self.graph[left["id"]]["role"] != "Data":
                raise _Unavailable("A matrix product needs a data design matrix as its left input.")
            right_node = self.graph[right["id"]] if right["op"] == "ref" else None
            if right_node is not None and len(right_node["shape"] or []) != 1:
                raise _Unavailable("A matrix product needs one coefficient per feature.")
            self.matrices.setdefault(left["id"], []).append(right_node)
            matrix = self._ref(left["id"])
            coefficients = self._compile(right, active)
            return lambda values: np.matmul(matrix(values), coefficients(values))
        if lookup := _group_lookup(tree, self.graph):
            group_id, coefficient_id, column = lookup
            self.group_indices.setdefault(group_id, set()).add(coefficient_id)
            coefficient = self._compile({"op": "ref", "id": coefficient_id}, active)
            group = self._ref(group_id)
            if column is None:
                return lambda values: coefficient(values)[group(values)]
            return lambda values: coefficient(values)[group(values), column]
        if op == "index" and len(args) == 2:
            base, index = args
            if index["op"] == "literal" and all(
                self.graph[node_id]["role"] == "Free" for node_id in _node_ids(base)
            ):
                try:
                    position = ast.literal_eval(index["text"])
                except (ValueError, SyntaxError):
                    position = None
                if type(position) is int:
                    operand = self._compile(base, active)
                    return lambda values: np.asarray(operand(values))[position]
        if op in _POINTWISE:
            operands = [self._compile(arg, active) for arg in args]
            return lambda values: _apply(_POINTWISE[op], operands, values)
        raise _Unavailable(f"The operation {op} has no grid evaluation.")


def _dimension(node, index):
    return node["dims"][index] if index < len(node["dims"]) else None


def _coordinates(node, index, length, coords):
    labels = coords.get(_dimension(node, index))
    if labels is None:
        return tuple(range(length))
    if len(labels) != length:
        raise _Unavailable(f"Coordinate length does not match {node['name']}.")
    return tuple(labels)


def _group_labels(graph, coefficient_ids, coords):
    label_sets = []
    for node_id in coefficient_ids:
        node = graph[node_id]
        shape = node["shape"]
        if not shape or len(shape) > 2 or shape[0] is None:
            raise _Unavailable("Group coefficients must share a known coordinate axis.")
        label_sets.append((_dimension(node, 0), _coordinates(node, 0, shape[0], coords)))
    dim, labels = label_sets[0]
    if any(
        (other_dim != dim or len(other) != len(labels)) and not coordinates_match(other, labels)
        for other_dim, other in label_sets[1:]
    ):
        raise _Unavailable("Group coefficients must share a known coordinate axis.")
    return labels


def _check_group_indices(indices):
    if indices is None or indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise _Unavailable("Group indices must be one integer per observation.")


def _check_group_bounds(indices, labels):
    if not labels or (indices < 0).any() or (indices >= len(labels)).any():
        raise _Unavailable("Group indices fall outside the coefficient coordinates.")


def _source_samples(dataset, node, alignment, limit, *, match=None):
    if dataset is None or node["name"] not in dataset.data_vars:
        return None
    array = dataset[node["name"]]
    axes = alignment.axes(dataset, node)
    if axes is None or any(
        axis.position is None or axis.model_rows is None for axis in axes.values()
    ):
        return None
    for dim, axis in axes.items():
        if axis.model_rows != list(range(array.sizes[dim])):
            array = array.isel({dim: axis.model_rows})
    if any(not array.get_index(dim).is_unique for dim in ("chain", "draw")):
        return None
    if match is not None:
        # Match predictive draw labels before applying the same thinning to both arrays.
        for dim in ("chain", "draw"):
            labels = axis_coordinates(array, dim, allow_positions=False)
            needed = axis_coordinates(match, dim, allow_positions=False)
            if labels is None or needed is None:
                return None
            positions = coordinate_positions(labels, needed)
            if positions is None:
                return None
            array = array.isel({dim: positions})
    return select_draws(array, axes, limit)


def _axis_values(column, domain, discrete, count, label):
    if domain is None:
        finite = column[np.isfinite(column)] if column is not None else []
        if not len(finite):
            raise _Unavailable(f"Supply a finite range for {label}.")
        low, high = float(np.min(finite)), float(np.max(finite))
    else:
        bounds = _number(domain)
        if bounds.shape != (2,) or bounds[0] > bounds[1]:
            raise ValueError(f"{label} needs an ordered pair of finite range bounds")
        low, high = map(float, bounds)
    if discrete:
        if max(abs(low), abs(high)) >= 2**53:
            raise _Unavailable(f"Integer settings for {label} exceed the exact plotting range.")
        if domain is None:
            positions = np.unique(finite)
        else:
            if not (low.is_integer() and high.is_integer()) or high - low >= count:
                raise ValueError(f"{label} needs a range of at most {count} integer settings")
            positions = np.arange(int(low), int(high) + 1)
        if len(positions) > count:
            raise _Unavailable(f"Supply a smaller range for discrete predictor {label}.")
        return positions
    if low == high:
        return np.array([low])
    fractions = np.linspace(0, 1, count)
    return np.unique((1 - fractions) * low + fractions * high)


class _Grid:
    def __init__(
        self, calculation, model, graph, settings, allow_data, alignment, fixed_arrays, publication
    ):
        self.calculation = calculation
        self.graph = graph
        self.coords = model.coords
        self.alignment = alignment
        self.fixed_arrays = fixed_arrays
        self.publication = publication
        self.data = {}
        self.fixed = {}
        self.fixed_labels = {}
        self.matrix_columns = {}
        self.row_inputs = {}
        self.group_id = None
        self.group_coordinates = ()
        self.group_values = [(None, None)]
        self.coordinate_labels = {}
        self.unresolved = []
        self.axes = []
        if not isinstance(settings, Mapping) or set(settings) - {"axes", "fixed"}:
            raise ValueError("each relationship override accepts axes and fixed")
        self.axis_specs = settings.get("axes")
        if self.axis_specs is not None and not isinstance(self.axis_specs, (tuple, list)):
            raise ValueError("relationship axes must be a sequence")
        fixed = settings.get("fixed", {})
        if not isinstance(fixed, Mapping):
            raise ValueError("relationship fixed inputs must be a mapping")
        self._configure_inputs(model, fixed, allow_data)
        self._configure_axes(fixed, allow_data)
        self._configure_group()
        lengths = {array.shape[0] for array in self.row_inputs.values()}
        dims = {
            _dimension(graph[node_id], 0)
            for node_id in self.row_inputs
            if _dimension(graph[node_id], 0) is not None
        }
        if len(lengths) > 1 or len(dims) > 1:
            raise _Unavailable("Predictors must share an observation axis.")
        self.rows = next(iter(lengths), None)
        self.row_dim = next(iter(dims), None)

    def _configure_inputs(self, model, fixed, allow_data):
        graph = self.graph
        for node_id in sorted(self.calculation.refs):
            node = graph[node_id]
            name = node["name"]
            if node["role"] == "Free":
                if name in fixed:
                    value = _number(fixed[name])
                    shape = node["shape"]
                    if (
                        shape is None
                        or value.ndim != len(shape)
                        or any(
                            size not in (None, actual)
                            for size, actual in zip(shape, value.shape, strict=True)
                        )
                    ):
                        raise ValueError(f"fixed value for {name} has the wrong shape")
                    self.fixed[node_id] = value
                    self.fixed_labels[name] = value.tolist()
                else:
                    self.unresolved.append(node_id)
                continue
            if self.publication.selective and not self.publication.full_rows(node):
                raise _Withheld()
            array = self.fixed_arrays.get(node_id)
            if array is None:
                array = data_array(model.named_vars[name])
            if array is None or array.dtype.kind not in "biuf":
                raise _Unavailable(f"{name} is unavailable as numeric data.")
            self.data[node_id] = array
            if array.ndim:
                self.row_inputs[node_id] = array
            if name in fixed:
                value = _number(fixed[name])
                if node_id in self.calculation.matrices or value.ndim:
                    raise ValueError(f"fix {name} with a scalar value per predictor or feature")
                self.fixed[node_id] = value[()]
                self.fixed_labels[name] = value.item()
            elif array.ndim == 0:
                if not allow_data:
                    raise _Unavailable(f"Supply a fixed value for {name}.")
                if not np.isfinite(array):
                    raise _NonFiniteData(f"{name} needs a finite value to draw this plot.")
                self.fixed[node_id] = array[()]
                self.fixed_labels[name] = array.item()
            elif node_id in self.calculation.matrices:
                if array.ndim != 2 or not array.shape[1]:
                    raise _Unavailable(f"{name} must have rows and feature columns.")
                width = array.shape[1]
                dim = _dimension(node, 1)
                for coefficient in self.calculation.matrices[node_id]:
                    if coefficient is None:
                        continue
                    if coefficient["shape"][0] not in (None, width):
                        raise _Unavailable(f"Coefficient shape does not match {name}.")
                    coefficient_dim = _dimension(coefficient, 0)
                    if dim is not None and coefficient_dim is not None and dim != coefficient_dim:
                        raise _Unavailable(f"Coefficient coordinates do not match {name}.")
                self.matrix_columns[node_id] = _coordinates(node, 1, width, self.coords)
                self._record_labels(dim, width)
            elif array.ndim != 1:
                raise _Unavailable(f"Cannot identify one predictor per row of {name}.")

    def _configure_axes(self, fixed, allow_data):
        candidates = {}
        feature_columns = defaultdict(list)
        names = {
            entry["name"]: node_id
            for node_id, entry in self.graph.items()
            if node_id in self.calculation.refs
        }
        for name, node_id in names.items():
            if node_id in self.fixed or node_id in self.calculation.group_indices:
                continue
            if node_id in self.matrix_columns:
                coordinates = self.matrix_columns[node_id]
                dim = _dimension(self.graph[node_id], 1)
                labels = list(map(str, self.publication.labels(coordinates, dim)))
                if len(set(labels)) != len(labels):
                    labels = [f"Column {i} · {label}" for i, label in enumerate(labels, 1)]
                for column, coordinate in enumerate(coordinates):
                    identity = coordinate_identity(coordinate)
                    if identity is not None:
                        feature_columns[name, identity].append(column)
                    candidates[name, column] = (node_id, column, labels[column])
            elif node_id in self.data:
                candidates[name] = (node_id, None, self.graph[node_id].get("axis_label", name))

        def feature_key(name, coordinate):
            columns = feature_columns.get((name, coordinate_identity(coordinate)), ())
            if len(columns) > 1:
                raise ValueError(f"Feature {(name, coordinate)!r} matches multiple design columns")
            return (name, columns[0]) if columns else None

        # Public overrides identify features by coordinate. Grid inputs always identify
        # columns by position, including when several columns share one coordinate.
        for key, setting in fixed.items():
            if isinstance(key, str) and names.get(key) in self.fixed:
                continue
            candidate = feature_key(*key) if isinstance(key, tuple) and len(key) == 2 else None
            if candidate not in candidates:
                raise ValueError("fixed input is outside this relationship or feature coordinates")
            node_id, column, label = candidates.pop(candidate)
            value = _number(setting)
            if value.ndim:
                raise ValueError(f"fixed feature {key[1]} must be a scalar")
            self.fixed[node_id, column] = value[()]
            self.fixed_labels[f"{key[0]}[{label}]"] = value.item()

        if self.axis_specs is None:
            domains = {key: None for key in candidates}
        else:
            domains = {}
            for spec in self.axis_specs:
                if (
                    not isinstance(spec, Mapping)
                    or "variable" not in spec
                    or set(spec) - {"variable", "feature", "range"}
                ):
                    raise ValueError("each axis requires variable and accepts feature and range")
                name = spec["variable"]
                key = name
                if "feature" in spec:
                    feature = (name, spec["feature"])
                    key = feature_key(*feature)
                    if key not in candidates:
                        raise ValueError(f"{feature!r} is unavailable as a predictor axis")
                elif name not in candidates:
                    node_id = names.get(name)
                    if node_id not in self.unresolved or self.graph[node_id]["shape"] != []:
                        raise ValueError(f"{name} is unavailable as a predictor axis")
                    candidates[name] = (node_id, None, name)
                    self.unresolved.remove(node_id)
                if key in domains:
                    raise ValueError("relationship axes must be distinct")
                domains[key] = spec.get("range")
            if set(candidates) - domains.keys():
                raise ValueError("supply fixed values for every remaining data predictor")
        if not domains:
            if self.calculation.group_indices.keys() - self.fixed.keys():
                raise _GroupOnly(
                    "This relationship uses group membership and has no independent predictor "
                    "to vary."
                )
            raise _Unavailable("Choose a predictor axis for this calculation.")
        if len(domains) > 2:
            raise _Unavailable("Choose one or two predictor axes and fix the remaining inputs.")
        if len({candidates[key][2] for key in domains}) < len(domains):
            for key in domains:
                node_id, column, label = candidates[key]
                name = self.graph[node_id]["name"]
                candidates[key] = (node_id, column, f"{name} · {label}")
        count = 81 if len(domains) == 1 else 25
        for key, domain in domains.items():
            node_id, column, label = candidates[key]
            array = self.data.get(node_id)
            if array is not None and column is not None:
                array = array[:, column]
            dtype = np.dtype(self.graph[node_id]["dtype"])
            discrete = dtype.kind in "biu"
            values = _axis_values(array if allow_data else None, domain, discrete, count, label)
            if len(values) == 1 and len(domains) > 1:
                self.fixed[node_id if column is None else (node_id, column)] = values[0]
                self.fixed_labels[label] = values[0].item()
            else:
                self.axes.append(_Axis(node_id, column, label, values, discrete))
        if not self.axes:
            key = next(iter(domains))
            node_id, column, label = candidates[key]
            value = self.fixed.pop(node_id if column is None else (node_id, column))
            self.fixed_labels.pop(label)
            self.axes.append(_Axis(node_id, column, label, np.array([value]), False))

    def _configure_group(self):
        for node_id, coefficient_ids in self.calculation.group_indices.items():
            array = self.data[node_id]
            _check_group_indices(array)
            labels = _group_labels(self.graph, coefficient_ids, self.coords)
            dim = _published_group_dim(self.graph, coefficient_ids, self.publication)
            display_labels = describe_coordinates(self.publication.labels(labels, dim))["labels"]
            self._record_labels(dim, 1 if node_id in self.fixed else len(labels))
            if node_id in self.fixed:
                value = self.fixed[node_id]
                if value != int(value) or not 0 <= int(value) < len(labels):
                    raise ValueError("fixed group index is outside the coefficient axis")
                self.fixed[node_id] = int(value)
                self.fixed_labels[self.graph[node_id]["name"]] = display_labels[int(value)]
                continue
            _check_group_bounds(array, labels)
            if self.group_id is not None:
                raise _Unavailable("Fix additional group inputs to leave one group selector.")
            self.group_id = node_id
            self.group_coordinates = labels
            self.group_values = list(enumerate(display_labels))

    def _record_labels(self, dim, count):
        if self.coords.get(dim) is not None and self.publication.allows("coordinate_labels", dim):
            self.coordinate_labels[dim] = max(self.coordinate_labels.get(dim, 0), count)

    def evaluate(self, sample, group):
        bindings = {key: value for key, value in self.fixed.items() if isinstance(key, str)}
        bindings.update(sample)
        if self.group_id is not None:
            bindings[self.group_id] = group
        columns = {
            node_id: np.array(
                [self.fixed.get((node_id, index), 0) for index in range(len(labels))],
                dtype=float,
            )
            for node_id, labels in self.matrix_columns.items()
        }
        bindings.update(columns)
        values = []
        with np.errstate(all="ignore"):
            for point in itertools.product(*(axis.values for axis in reversed(self.axes))):
                for axis, value in zip(self.axes, reversed(point), strict=True):
                    if axis.column is None:
                        bindings[axis.node_id] = value
                    else:
                        columns[axis.node_id][axis.column] = value
                result = np.asarray(self.calculation.evaluate(bindings))
                if result.ndim != 0 or result.dtype.kind not in "biuf":
                    raise _Unavailable("The calculation must return one number at each setting.")
                values.append(float(result) if np.isfinite(result) else None)
        if len(self.axes) == 2:
            width = len(self.axes[0].values)
            return [values[index : index + width] for index in range(0, len(values), width)]
        return values

    def sources(self, inference_groups, limit):
        sources = {}
        missing = set()
        nonfinite_sources = []
        if not self.unresolved:
            sources["model"] = {
                "total": 1,
                "values": [[self.evaluate({}, group) for group, _ in self.group_values]],
            }
            return sources, missing, nonfinite_sources
        for source in ("posterior", "prior"):
            dataset = inference_groups.get(source)
            if not limit or dataset is None:
                continue
            samples = {}
            total = 0
            for node_id in self.unresolved:
                node = self.graph[node_id]
                selection = _source_samples(dataset, node, self.alignment, limit)
                if selection is None:
                    missing.add(node["name"])
                    continue
                total, samples[node_id] = selection
            if len(samples) != len(self.unresolved):
                continue
            values = [
                [
                    self.evaluate(dict(zip(samples, sample, strict=True)), group)
                    for group, _ in self.group_values
                ]
                for sample in zip(*samples.values(), strict=True)
            ]
            groups = (curve for sample in values for curve in sample)
            rows = groups if len(self.axes) == 1 else (row for curve in groups for row in curve)
            if any(value is not None for row in rows for value in row):
                sources[source] = {"total": total, "values": values}
            else:
                nonfinite_sources.append(source)
        if not sources and not missing and not nonfinite_sources:
            missing.update(self.graph[key]["name"] for key in self.unresolved)
        return sources, missing, nonfinite_sources


def _row_matches(dataset, node, values, alignment):
    if node["name"] not in dataset.data_vars:
        return False
    array = dataset[node["name"]]
    scalar_dim = generated_dim(node, 0)
    if values.ndim == 0 and array.dims == (scalar_dim,):
        # ArviZ's dict converter can store a scalar on a generated length-one axis.
        labels = axis_coordinates(array, scalar_dim)
        if model_positions(labels) == [0]:
            array = array.isel({scalar_dim: 0}, drop=True)
    # Check predictor values in model order. Sampled outcomes will be attached
    # to these rows, so an ambiguous row/feature mapping cannot verify them.
    dims = model_order(axis_positions(array, node, shape=values.shape))
    if dims is None:
        return False
    array = array.transpose(*dims)
    if not np.array_equal(array.values, values, equal_nan=True):
        return False
    for index, (dim, length) in enumerate(zip(dims, values.shape, strict=True)):
        if alignment.axis(array, node, dim, index).model_rows != list(range(length)):
            return False
    return True


def _predictive_data_matches(grid, model, node, inputs):
    observed = model.named_vars[node["name"]].owner
    data_nodes = {
        model.named_vars[entry["name"]]: entry
        for entry in grid.graph.values()
        if entry["role"] == "Data"
    }
    parameters = observed.op.dist_params(observed)
    for var in ancestors(parameters, blockers=set(model.free_RVs) | data_nodes.keys()):
        if var in data_nodes:
            data_node = data_nodes[var]
            values = data_array(var)
            if values is None or not _row_matches(inputs, data_node, values, grid.alignment):
                return False
            if (
                values.ndim == 0
                and data_node["id"] in grid.fixed
                and values != grid.fixed[data_node["id"]]
            ):
                return False
        elif isinstance(var, SharedVariable):
            # Unnamed shared inputs have no matching entry in constant_data.
            return False
    return True


def _fixed_draws_match(grid, draw_group, predictive_group, outcome, limit):
    for key, value in grid.fixed.items():
        if not isinstance(key, str) or grid.graph[key]["role"] != "Free":
            continue
        node = grid.graph[key]
        # Use the saved predictive value when the prediction resampled this input.
        source = predictive_group if node["name"] in predictive_group.data_vars else draw_group
        samples = _source_samples(
            source,
            node,
            grid.alignment,
            limit,
            match=None if source is predictive_group else outcome,
        )
        if samples is None:
            return False
        _, values = samples
        if values.shape[1:] != value.shape or not np.all(values == value):
            return False
    return True


def _predictive_layers(grid, model, node, family, inference_groups, limit):
    inputs = inference_groups.get("constant_data")
    if (
        inputs is None
        or grid.rows is None
        or tuple(node["shape"] or ()) != (grid.rows,)
        or any(axis.node_id not in grid.row_inputs for axis in grid.axes)
        or family not in {"Normal", "Bernoulli"}
        or not _predictive_data_matches(grid, model, node, inputs)
    ):
        return {}

    locations = []
    for axis in grid.axes:
        values = grid.data[axis.node_id]
        locations.append(values if axis.column is None else values[:, axis.column])
    keep = np.logical_and.reduce([np.isfinite(values) for values in locations])
    for key, value in grid.fixed.items():
        if isinstance(key, tuple):
            name, column = key
            keep &= grid.data[name][:, column] == value
        elif key in grid.row_inputs:
            keep &= grid.data[key] == value
    if not keep.any():
        return {}
    if grid.group_id is not None:
        group_lookup = {position: index for index, (position, _) in enumerate(grid.group_values)}
        groups = [group_lookup[int(value)] for value in grid.data[grid.group_id][keep]]
    else:
        groups = [0] * int(np.sum(keep))
    layers = {}
    for source in ("posterior", "prior"):
        dataset = inference_groups.get(source + "_predictive")
        if dataset is None or node["name"] not in dataset.data_vars:
            continue
        outcome = dataset[node["name"]]
        axes = model_order(draw_axis_positions(outcome, node))
        if (
            axes is None
            or len(axes) != 1
            or any(not outcome.get_index(dim).is_unique for dim in ("chain", "draw"))
        ):
            continue
        row_dim = _dimension(node, 0)
        if row_dim is not None and grid.row_dim is not None and row_dim != grid.row_dim:
            continue
        related_dims = (grid.row_dim,) if grid.row_dim is not None else ()
        axis = grid.alignment.axis(outcome, node, axes[0], 0, related_dims=related_dims)
        if axis.model_rows != list(range(grid.rows)):
            continue
        if not _fixed_draws_match(grid, inference_groups.get(source), dataset, outcome, limit):
            continue
        selection = select_draws(outcome, axes, limit)
        if selection is None:
            continue
        total, values = selection
        keep_rows = np.flatnonzero(keep)
        layer = {"total": total, "retained": len(values), "rows": []}
        bernoulli = {}
        for row, group in zip(keep_rows, groups, strict=True):
            column = values[:, row]
            finite = column[np.isfinite(column)]
            if not len(finite):
                continue
            point = {"x": [float(axis[row]) for axis in locations], "group": group}
            if family == "Bernoulli":
                if not np.isin(finite, [0, 1]).all():
                    continue
                key = (tuple(point["x"]), group)
                successes, trials = bernoulli.get(key, (0, 0))
                bernoulli[key] = (successes + int(np.sum(finite)), trials + len(finite))
                continue
            else:
                lo, mid, hi = np.quantile(finite, [0.05, 0.5, 0.95], method="linear")
                if not np.isfinite([lo, mid, hi]).all():
                    continue
                point.update(value=float(mid), lower=float(lo), upper=float(hi))
            layer["rows"].append(point)
        layer["rows"].extend(
            {"x": list(x), "group": group, "value": successes / trials}
            for (x, group), (successes, trials) in bernoulli.items()
        )
        if layer["rows"]:
            layers[source] = layer
    return layers


def _root_expression(tree, graph, overrides, option_key):
    while tree["op"] == "ref":
        node = graph[tree["id"]]
        if "formula_tree" not in node:
            break
        if option_key is None and node["name"] in overrides:
            option_key = node["name"]
        tree = node["formula_tree"]
    return tree, option_key


def _validate_target(grid, node):
    if grid.rows is None:
        return
    shape = node["shape"]
    dim = _dimension(node, 0)
    if shape is None or len(shape) != 1 or shape[0] not in (None, grid.rows):
        raise _Unavailable("The model output must have one value per predictor row.")
    if dim is not None and grid.row_dim is not None and dim != grid.row_dim:
        raise _Unavailable("The outcome and predictors must share an observation dimension.")


def _uses_data(tree, graph):
    pending = list(_node_ids(tree))
    visited = set()
    while pending:
        node_id = pending.pop()
        node = graph[node_id]
        if node["role"] == "Data":
            return True
        if node_id not in visited and "formula_tree" in node:
            visited.add(node_id)
            pending.extend(_node_ids(node["formula_tree"]))
    return False


def _target_expressions(nodes):
    for node in nodes:
        if node["role"] == "Deterministic" and "formula_tree" in node:
            yield node, None, node["formula_tree"], None
        distribution = node["distribution"]
        if distribution is None:
            continue
        family = distribution["family"]
        for param in distribution["parameters"] or ():
            if "tree" in param:
                yield node, param["name"], param["tree"], family


def _prediction_payload(grid, model, node, family, inference_groups, limit):
    try:
        return _predictive_layers(grid, model, node, family, inference_groups, limit)
    except (ValueError, TypeError, IndexError, OverflowError, NotImplementedError):
        # xarray may accept coordinates or data types that cannot be aligned to
        # model rows. The model-function plot is independent of that layer.
        return {}


def _unnamed_predictor(tree, node, graph, constants):
    """Recognize scalar intercept + scalar slope * a single row vector."""
    if node["role"] != "Observed" or tree["op"] != "add" or len(tree["args"]) != 2:
        return None

    def scalar_parameter(term):
        return (
            term["op"] == "ref"
            and graph[term["id"]]["role"] == "Free"
            and graph[term["id"]]["shape"] == []
        )

    for intercept, product in (tree["args"], tree["args"][::-1]):
        if not scalar_parameter(intercept) or product["op"] != "mul" or len(product["args"]) != 2:
            continue
        for slope, predictor in (product["args"], product["args"][::-1]):
            values = array_constant(predictor, constants)
            if (
                scalar_parameter(slope)
                and values is not None
                and values.ndim == 1
                and values.shape == tuple(node["shape"] or ())
                and values.dtype.kind in "iuf"
            ):
                return product, predictor, values
    return None


def _binomial_proportions(variable, observed):
    owner = variable.owner
    trials, _ = owner.op.dist_params(owner)
    trials = data_array(without_padding(trials, ()))
    if trials is None or trials.shape not in ((), (1,), observed.shape):
        return None
    valid = (trials > 0) & (trials < 2**53) & (observed >= 0) & (observed <= trials)
    return np.divide(observed, trials, out=np.full(observed.shape, np.nan), where=valid)


def _observed_points(grid, model, node, family):
    if grid.rows is None or len(grid.axes) != 1:
        return []
    axis = grid.axes[0]
    if axis.node_id not in grid.row_inputs:
        return []
    variable = model.named_vars[node["name"]]
    observed = data_array(model.rvs_to_values[variable])
    if observed is None or observed.shape != (grid.rows,) or observed.dtype.kind not in "biuf":
        return []
    if family == "Binomial":
        if grid.publication.selective:
            parameter = next(
                term for term in node["distribution"]["parameters"] if term["name"] == "n"
            ).get("tree", {})
            if parameter.get("op") == "ref":
                if not grid.publication.full_rows(grid.graph[parameter["id"]]):
                    return []
            elif parameter.get("op") != "literal":
                return []
        observed = _binomial_proportions(variable, observed)
        if observed is None:
            return []
    x = grid.row_inputs[axis.node_id]
    if axis.column is not None:
        x = x[:, axis.column]
    keep = np.isfinite(x) & np.isfinite(observed)
    if observed.dtype.kind in "iu":
        keep &= np.abs(observed.astype(float)) < 2**53
    for key, value in grid.fixed.items():
        if isinstance(key, tuple):
            name, column = key
            keep &= grid.data[name][:, column] == value
        elif key in grid.row_inputs:
            keep &= grid.data[key] == value
    groups = grid.row_inputs.get(grid.group_id)
    return [
        {"x": x[rows].tolist(), "y": observed[rows].tolist()}
        for position, _ in grid.group_values
        for rows in [keep if groups is None else keep & (groups == position)]
    ]


def _published_group_dim(graph, coefficient_ids, publication):
    dims = [_dimension(graph[node_id], 0) for node_id in sorted(coefficient_ids)]
    if all(publication.allows("coordinate_labels", dim) for dim in dims):
        return dims[0]


@dataclass
class _GroupSummary:
    payload: dict
    labels: tuple
    dim: str | None


def _describe_groups(model, graph, expressions, include_counts, describe_axis, publication):
    lookups = {}
    pending = list(expressions)
    while pending:
        tree = pending.pop()
        if lookup := _group_lookup(tree, graph):
            group_id, coefficient_id, _ = lookup
            lookups.setdefault(group_id, set()).add(coefficient_id)
        pending.extend(arg for arg in tree.get("args", ()) if arg is not None)

    summaries = {}
    for group_id, coefficients in lookups.items():
        name = graph[group_id]["name"]
        counts = include_counts and publication.allows("summaries", name)
        if (
            publication.selective
            and not counts
            and not any(
                publication.allows("posterior", graph[coefficient]["name"])
                for coefficient in coefficients
            )
        ):
            continue
        # Keep an established coefficient vector axis when the index also
        # addresses matrices whose first axes may have different labels.
        vectors = sorted(node_id for node_id in coefficients if len(graph[node_id]["shape"]) == 1)
        try:
            ordered = vectors or sorted(coefficients)
            labels = _group_labels(graph, ordered, model.coords)
            if counts or not publication.selective:
                indices = data_array(model.named_vars[name])
                _check_group_indices(indices)
                _check_group_bounds(indices, labels)
        except _Unavailable:
            continue
        dim = _published_group_dim(graph, ordered, publication)
        summary = {"coefficients": vectors, **describe_axis(labels, dim=dim)}
        matrices = []
        for node_id in sorted(coefficients - set(vectors)):
            try:
                matrix_labels = _group_labels(graph, [node_id], model.coords)
            except _Unavailable:
                continue
            if coordinates_match(matrix_labels, labels):
                matrices.append(node_id)
        if matrices:
            summary["matrices"] = matrices
        if counts:
            summary["counts"] = np.bincount(indices.astype(np.intp), minlength=len(labels)).tolist()
        summaries[group_id] = _GroupSummary(summary, labels, dim)
    return summaries


def _shares_group_summary(summary, labels, coefficients):
    return summary is not None and (
        coefficients.intersection(summary.payload["coefficients"])
        or coordinates_match(summary.labels, labels)
    )


def describe_relationships(
    model,
    nodes,
    inference_groups,
    max_draws,
    max_values,
    overrides,
    predictive,
    observed_points,
    constants,
    describe_axis,
    alignment,
    publication,
):
    graph = {node["id"]: node for node in nodes}
    category_notes = category_relationship_notes(graph)
    plots, targets, cache, plot_labels = {}, {}, {}, {}
    expressions = list(_target_expressions(nodes))
    plot_expressions = [
        entry
        for entry in expressions
        if entry[1] is None or entry[1] in _PARAMETERS.get(entry[3], ())
    ]
    # Keep an established group if another parameter uses its index with incompatible labels.
    group_summaries = _describe_groups(
        model,
        graph,
        (tree for _, _, tree, _ in plot_expressions),
        max_values > 0,
        describe_axis,
        publication,
    )
    group_summaries.update(
        _describe_groups(
            model,
            graph,
            (tree for _, _, tree, _ in expressions),
            max_values > 0,
            describe_axis,
            publication,
        )
    )
    if overrides is not None and not isinstance(overrides, Mapping):
        raise TypeError("relationships must map targets to their axis and fixed-input overrides")
    overrides = overrides or {}
    pending = set(overrides)
    for node, param, tree, family in plot_expressions:
        key = node["name"] if param is None else (node["name"], param)
        tree, option_key = _root_expression(
            tree, graph, overrides, key if key in overrides else None
        )
        settings = overrides.get(option_key, {})
        pending.discard(key)
        fixed_arrays = {}
        if option_key is None and not _uses_data(tree, graph):
            predictor = _unnamed_predictor(tree, node, graph, constants) if max_values else None
            if predictor is None:
                continue
            product, leaf, values = predictor
            predictor_id = f"predictor-{node['id']}"
            name = predictor_id
            while name in model.named_vars:
                name += "-"
            graph[predictor_id] = {
                "role": "Data",
                "name": name,
                "axis_label": "Predictor",
                "dims": [],
                "dtype": values.dtype,
            }
            fixed_arrays[predictor_id] = values
            product_ref = {
                **product,
                "args": [
                    {"op": "ref", "id": predictor_id} if arg is leaf else arg
                    for arg in product["args"]
                ],
            }
            tree = {
                **tree,
                "args": [product_ref if arg is product else arg for arg in tree["args"]],
            }

        target = {"parameter": param}
        cache_key = (json.dumps(tree, sort_keys=True), option_key)
        try:
            if cache_key in cache:
                plot_id, grid = cache[cache_key]
                _validate_target(grid, node)
            else:
                calculation = _Calculation(tree, graph)
                grid = _Grid(
                    calculation,
                    model,
                    graph,
                    settings,
                    max_values > 0,
                    alignment,
                    fixed_arrays,
                    publication,
                )
                _validate_target(grid, node)
                limit = min(max_draws, 8 if len(grid.axes) == 2 else 40)
                sources, missing, nonfinite_sources = grid.sources(inference_groups, limit)
                plot = {
                    "axes": [axis.payload() for axis in grid.axes],
                    "fixed": grid.fixed_labels,
                    "groups": {
                        "label": graph[grid.group_id]["name"],
                        "values": [label for _, label in grid.group_values],
                    }
                    if grid.group_id
                    else None,
                    "sources": sources,
                }
                if nonfinite_sources:
                    plot["nonfinite_sources"] = nonfinite_sources
                if grid.group_id is not None and _shares_group_summary(
                    group_summaries.get(grid.group_id),
                    grid.group_coordinates,
                    calculation.group_indices[grid.group_id],
                ):
                    plot["group_input"] = grid.group_id
                    plot["group_positions"] = [index for index, _ in grid.group_values]
                if not sources and not max_draws:
                    plot["note"] = (
                        "This report was exported without samples. To see the plot, "
                        "export again with samples and set max_draws above 0."
                    )
                elif not sources and not nonfinite_sources:
                    names = sorted(missing)
                    parameters = " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))
                    plot["note"] = (
                        f"This plot needs matched draws for {parameters}. "
                        "Supply prior or posterior draws whose dimensions and coordinates "
                        "identify the model inputs."
                    )
                plot_id = f"relationship-{len(plots)}"
                plots[plot_id] = plot
                plot_labels[plot_id] = grid.coordinate_labels
                cache[cache_key] = plot_id, grid
            target["plot"] = plot_id
            if node["role"] == "Observed" and (
                publication.full_rows(node)
                if publication.selective
                else observed_points and max_values > 0
            ):
                points = _observed_points(grid, model, node, family)
                if any(point["x"] for point in points):
                    target["observed_points"] = points
                    if family == "Binomial":
                        target["observed_points_label"] = "Observed proportions"
            if (
                (predictive or publication.selective)
                and max_values > 0
                and max_draws
                and node["role"] == "Observed"
            ):
                layers = (
                    {}
                    if grid.fixed_arrays
                    else _prediction_payload(grid, model, node, family, inference_groups, max_draws)
                )
                if layers:
                    target["predictive"] = layers
        except _Withheld:
            continue
        except _NonFiniteData as error:
            target["note"] = str(error)
        except _Unavailable as error:
            if key in overrides:
                raise ValueError(f"{key}: {error}") from error
            target["note"] = (
                category_notes.get(node["id"], str(error)) if param is None else str(error)
            )
            if isinstance(error, _GroupOnly):
                group_names = []
                for group_id, coefficient_ids in sorted(calculation.group_indices.items()):
                    summary = group_summaries.get(group_id)
                    if summary is None or "counts" not in summary.payload:
                        continue
                    try:
                        labels = _group_labels(graph, coefficient_ids, model.coords)
                    except _Unavailable:
                        continue
                    if _shares_group_summary(summary, labels, coefficient_ids):
                        group_names.append(graph[group_id]["name"])
                if group_names:
                    target["note"] += f" Open {', '.join(group_names)} for observations by group."
        except (ValueError, TypeError, IndexError, OverflowError) as error:
            if key in overrides:
                raise ValueError(f"{key}: {error}") from error
            target["note"] = "Could not evaluate this calculation on a grid."

        if publication.selective:
            plot = plots.get(target.get("plot"), {})
            if not (
                plot.get("sources") or target.get("observed_points") or target.get("predictive")
            ):
                continue
        targets.setdefault(node["id"], []).append(target)
    if publication.selective:
        visible = {target["plot"] for entries in targets.values() for target in entries}
        plots = {plot_id: plot for plot_id, plot in plots.items() if plot_id in visible}
    if pending:
        raise ValueError(f"Unknown or unsupported relationship target {next(iter(pending))!r}")
    for group_id, summary in group_summaries.items():
        if model.coords.get(summary.dim) is not None:
            publication.record_relationship_labels(group_id, {summary.dim: len(summary.labels)})
    for node_id, entries in targets.items():
        for entry in entries:
            if dims := plot_labels.get(entry.get("plot")):
                publication.record_relationship_labels(node_id, dims)
    return (
        {
            "plots": plots,
            "targets": targets,
            "group_summaries": {
                group_id: summary.payload for group_id, summary in group_summaries.items()
            },
        }
        if targets or group_summaries
        else {}
    )
