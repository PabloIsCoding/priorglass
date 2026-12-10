"""Resolve horizontal axes before writing an offline report."""

from collections import defaultdict
from collections.abc import Mapping
from fractions import Fraction

import numpy as np
from pymc.distributions.timeseries import RandomWalkRV

from ._coordinates import (
    _ATTOSECONDS,
    axis_coordinates,
    coordinate_identity,
    coordinate_keys,
    coordinates_match,
    describe_calendar_axis,
    model_positions,
)
from ._expressions import differential_equation
from ._model import data_array

_TIME_NAMES = {"time", "year", "elapsed_time"}


def _linear_axis(values):
    if len(values) < 2:
        return None
    keys = [coordinate_identity(value) for value in values]
    unit = None
    if all(isinstance(key, str) and key.startswith("number:") for key in keys):
        try:
            x = [float(value) for value in values]
        except (OverflowError, ValueError):
            return None
        if any(
            key.endswith("/1") and int(value) != int(number)
            for key, value, number in zip(keys, values, x, strict=True)
            if np.isfinite(number)
        ):
            return None
    elif all(isinstance(key, str) and key.startswith("duration:") for key in keys):
        try:
            durations = [int(key.split(":")[1]) for key in keys]
        except ValueError:
            return None
        x = [float(Fraction(ticks, _ATTOSECONDS)) for ticks in durations]
        unit = "seconds"
    elif all(isinstance(key, str) and key.startswith("months:") for key in keys):
        x = [int(key.split(":")[1]) for key in keys]
        unit = "months"
    else:
        return None
    if not np.isfinite(x).all() or len(set(x)) != len(x):
        return None
    order = sorted(range(len(x)), key=x.__getitem__)
    return {"x": [x[index] for index in order], "rows": order, "scale": "numeric", "unit": unit}


def _marked_clock(array, dim):
    if array is None:
        return []
    return [
        coord
        for coord in array.coords.values()
        if coord.dims == (dim,)
        and (coord.attrs.get("axis") == "T" or coord.attrs.get("standard_name") == "time")
    ]


class TimeAxes:
    def __init__(self, model, nodes, options, include_rows, inference_groups, publication):
        self.model = model
        self.include_rows = include_rows
        self.publication = publication
        self.published_rows = {node["name"] for node in nodes if publication.full_rows(node)}
        self.constant_data = inference_groups.get("constant_data")
        self.data_dims = {node["name"]: node["dims"] for node in nodes if node["role"] == "Data"}
        self.declarations = self._declarations(options, nodes)
        self.structural = {}
        evidence = defaultdict(list)
        for node in nodes:
            variable = model[node["name"]]
            solver = differential_equation(variable) if node["role"] == "Deterministic" else None
            op = variable.owner.op if variable.owner else None
            if solver is not None:
                position, clock = 0, tuple(solver.times)
            elif isinstance(op, RandomWalkRV):
                position, clock = variable.ndim - op.ndim_supp, None
            else:
                continue
            self.structural[node["id"]] = position, clock
            if position < len(node["dims"]) and (dim := node["dims"][position]):
                evidence[dim].append(clock)
        self.shared = {}
        for dim, clocks in evidence.items():
            grids = {clock for clock in clocks if clock is not None}
            if len(grids) <= 1:
                self.shared[dim] = next(iter(grids), None)

    def _declarations(self, options, nodes):
        if options is None:
            return {}
        if not isinstance(options, Mapping):
            raise TypeError("time_axes must map model dimension names to settings")
        declarations = {}
        for dim, settings in options.items():
            message = f"time_axes[{dim!r}]"
            if dim not in self.model.dim_lengths or dim in {"chain", "draw"}:
                raise ValueError(f"{message}: unknown or reserved model dimension")
            if settings is False:
                declarations[dim] = False
                continue
            if not isinstance(settings, Mapping) or settings.keys() - {"label", "unit", "data"}:
                raise ValueError(f"{message}: expected a mapping with label, unit or data")
            if any(not isinstance(value, str) or not value.strip() for value in settings.values()):
                raise ValueError(f"{message}: label, unit and data must be nonempty strings")
            clock = self.model.coords.get(dim)
            if name := settings.get("data"):
                node = next((node for node in nodes if node["name"] == name), None)
                if not node or node["role"] != "Data" or node["dims"] != [dim]:
                    raise ValueError(f"{message}: {name!r} must be a data vector on {dim!r}")
                clock = data_array(self.model[name])
                if (
                    clock is None
                    or clock.ndim != 1
                    or (
                        self.model.coords.get(dim) is not None
                        and len(clock) != len(self.model.coords[dim])
                    )
                ):
                    raise ValueError(
                        f"{message}: {name!r} must be a data vector aligned to {dim!r}"
                    )
            if clock is not None and not (describe_calendar_axis(clock) or _linear_axis(clock)):
                raise ValueError(f"{message}: expected at least two unique, finite time values")
            declarations[dim] = (clock, settings)
        return declarations

    def _saved_clock_matches(self, array, dim, name, clock, model_rows):
        if array is not None and name in array.coords:
            coord = array.coords[name]
            expected = [clock[index] for index in np.argsort(model_rows)]
            if coord.dims != (dim,) or not coordinates_match(coord.data, expected):
                return False
        if self.constant_data is not None and name in self.constant_data:
            saved = self.constant_data[name]
            if saved.dims != (dim,):
                return False
            labels = axis_coordinates(saved, dim, allow_positions=False)
            order = (
                model_positions(labels, self.model.coords.get(dim))
                if labels is not None
                else (list(range(len(clock))) if self.model.coords.get(dim) is None else None)
            )
            if order is None or len(order) != len(clock) or len(saved) != len(clock):
                return False
            return coordinates_match(saved.values[order], clock)
        return True

    def _choice(self, node, axis, labels, size, model_rows, array, *, aligned_series):
        position, name = axis["position"], axis["name"]
        declared = position is not None and position < len(node["dims"])
        dim = node["dims"][position] if declared else None
        declaration = self.declarations.get(dim)
        if name in {"chain", "draw"}:
            return None
        local_position, local_clock = self.structural.get(node["id"], (None, None))
        structural = (position is not None and position == local_position) or dim in self.shared
        grid = (
            local_clock
            if position is not None and position == local_position
            else (self.shared.get(dim))
        )
        clock, settings = declaration or (None, {})
        data = settings.get("data")
        if self.publication.selective:
            if data and data not in self.published_rows:
                return None
            if not data and not self.publication.allows("coordinate_labels", dim):
                if not aligned_series or position is None or model_rows is None or size < 2:
                    return None
                if not (
                    declaration
                    or structural
                    or (dim or "").lower() in _TIME_NAMES
                    or (labels is not None and describe_calendar_axis(labels))
                ):
                    return None
                return {
                    "rows": list(model_rows),
                    "x": list(range(size)),
                    "axis": name,
                    "label": "Position",
                    "scale": "numeric",
                }, 2 if declaration else int(declaration is not False)
            # Solver grids and ancillary saved metadata can contain unnamed arrays.
            grid = None
        marked = [
            coord
            for coord in _marked_clock(array, name)
            if (
                coord.name == dim or coord.name in self.published_rows
                if self.publication.selective
                else self.include_rows or not self._is_data_clock(coord.name)
            )
        ]
        metadata = len(marked) == 1
        if data and not (self.include_rows or self.publication.selective):
            return None
        if clock is None:
            clock = grid
        if declaration and not data and array is not None and labels is not None:
            # An axis declaration can label the draw source's own coordinate.
            clock = None
        uses_metadata = clock is None and metadata and (not declaration or labels is None)
        if clock is None and labels is None and structural and not uses_metadata:
            clock = self.model.coords.get(dim)
            if clock is None:
                clock = range(size)
        if clock is not None:
            if model_rows is None or len(clock) != size:
                return None
            if grid is not None and clock is grid and not aligned_series:
                return None
            if (
                data
                and array is not None
                and not self._saved_clock_matches(array, name, data, clock, model_rows)
            ):
                return None
            values = clock
        elif uses_metadata:
            coord = marked[0]
            if coord.name in self.data_dims:
                model_clock = data_array(self.model[coord.name])
                if (
                    self.data_dims[coord.name] != [dim]
                    or model_rows is None
                    or model_clock is None
                    or model_clock.shape != (size,)
                    or not self._saved_clock_matches(
                        array, name, coord.name, model_clock, model_rows
                    )
                ):
                    return None
            values = labels if coord.name == name else coord.data
        elif labels is not None:
            values = labels
        else:
            return None

        calendar = describe_calendar_axis(values)
        plot = calendar or _linear_axis(values)
        if plot is None:
            return None
        duration = plot.get("unit") is not None
        inferred = (
            calendar or duration or structural or metadata or (dim or "").lower() in _TIME_NAMES
        )
        ordinal = (
            structural
            and grid is None
            and self.model.coords.get(dim) is None
            and not uses_metadata
            and (
                labels is None
                or isinstance(labels, range)
                or (
                    model_rows is not None
                    and model_positions(labels) is not None
                    and not (calendar or duration or metadata)
                )
            )
        )
        default_label = str(marked[0].name) if uses_metadata else name
        label = settings.get("label", "Time step" if ordinal else default_label)
        unit = plot.pop("unit", None) or settings.get("unit")
        if unit is None and uses_metadata and not calendar and not self.publication.selective:
            saved_unit = marked[0].attrs.get("units")
            unit = saved_unit if isinstance(saved_unit, str) else None
        if unit:
            label += f" ({unit})"
        order = plot["rows"]
        if calendar:
            plot["labels"] = [str(values[index]) for index in order]
        if clock is not None:
            plot["rows"] = [model_rows[index] for index in order]
        plot.update(axis=name, label=label)
        priority = 2 if declaration else int(bool(inferred and declaration is not False))
        return plot, priority

    def _is_data_clock(self, name):
        return name in self.data_dims or (
            self.constant_data is not None and name in self.constant_data.data_vars
        )

    def describe(self, node, descriptors, axes, sizes, array=None, *, exclude=None):
        if len({axis["name"] for axis in descriptors}) != len(descriptors):
            return None
        choices, priorities = [], []
        ambiguous = set()
        for axis in descriptors:
            keys = coordinate_keys(axis)
            if None in keys or len(set(keys)) != len(keys):
                ambiguous.add(axis["name"])
        unmatched = {
            axis["name"]
            for axis, (_, rows) in zip(descriptors, axes, strict=True)
            if rows is None
            and axis["name"] in node["dims"]
            and self.model.coords.get(axis["name"]) is not None
        }
        for index, (axis, (labels, rows), size) in enumerate(
            zip(descriptors, axes, sizes, strict=True)
        ):
            if index == exclude:
                continue
            name = axis["name"]
            if ambiguous - {name}:
                continue
            choice = self._choice(
                node, axis, labels, size, rows, array, aligned_series=not (unmatched - {name})
            )
            if choice is not None:
                plot, priority = choice
                choices.append(plot)
                priorities.append(priority)
        if not choices:
            return None
        best = max(priorities)
        default = priorities.index(best) if best and priorities.count(best) == 1 else None
        return {"choices": choices, "default": default, "explicit": best == 2}

    def describe_recorded(self, nodes, describe_axis, masks):
        if not (self.include_rows or self.publication.selective):
            return
        by_name = {node["name"]: node for node in nodes}
        for node in nodes:
            if (
                node["role"] not in {"Data", "Observed"}
                or not node["shape"]
                or (self.publication.selective and node["name"] not in self.published_rows)
            ):
                continue
            variable = self.model[node["name"]]
            source, present = node, None
            if node["role"] == "Observed":
                # PyMC registers the compressed observations without dimensions.
                if not node["dims"] and (reconstruction := masks.get(variable)):
                    combined, _, present = reconstruction
                    if self.publication.selective and present.size > self.publication.max_values:
                        continue
                    source = by_name[combined.name]
                variable = self.model.rvs_to_values[variable]
            if source["id"] not in self.structural and not any(
                self.model.coords.get(dim) is not None
                or dim in self.shared
                or self.declarations.get(dim)
                for dim in source["dims"]
            ):
                continue
            values = data_array(variable)
            if values is None or values.dtype.kind not in "biuf" or not values.size:
                continue
            shape = values.shape if present is None else present.shape
            if present is not None and values.shape != (np.count_nonzero(present),):
                continue
            descriptors, axes = [], []
            for position, size in enumerate(shape):
                dim = source["dims"][position] if position < len(source["dims"]) else None
                labels = self.model.coords.get(dim)
                if labels is not None and len(labels) != size:
                    break
                descriptors.append(
                    {
                        "position": position,
                        "name": dim or f"Axis {position + 1}",
                        **describe_axis(range(size) if labels is None else labels, dim=dim),
                    }
                )
                axes.append((labels, range(size)))
            else:
                time = self.describe(source, descriptors, axes, shape)
                if time is not None:
                    numeric, valid = numeric_values(values.reshape(-1))
                    if valid.any():
                        if present is not None:
                            # Rejoin only measured values and leave the imputed cells empty.
                            restored = np.full(present.size, np.nan)
                            restored[np.flatnonzero(present)[valid]] = numeric[valid]
                            numeric, valid = restored, np.isfinite(restored)
                        node["time_values"] = {
                            "time": time,
                            "axes": descriptors,
                            "values": nullable_values(numeric[:, None], valid[:, None]),
                        }


def numeric_values(raw):
    numeric = raw.astype(np.float64, copy=False)
    valid = np.isfinite(numeric)
    if raw.dtype.kind in "iu" and raw.itemsize >= 8:
        valid &= np.abs(numeric) < 2**53
    return numeric, valid


def nullable_values(numeric, valid):
    if not valid.all():
        numeric = numeric.astype(object)
        numeric[~valid] = None
    return numeric.tolist()
