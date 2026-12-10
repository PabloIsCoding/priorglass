"""Validate selective exports and inventory the content written to the file."""

from collections.abc import Iterable, Mapping

import numpy as np

from ._model import data_array
from ._time import nullable_values, numeric_values

_LAYERS = (
    "prior",
    "posterior",
    "summaries",
    "rows",
    "prior_predictive",
    "posterior_predictive",
    "coordinate_labels",
)


class Publication:
    def __init__(self, model, options, max_values, observed_points, predictive):
        self.selective = options is not None
        self.max_values = max_values
        self.layers = {}
        self.relationship_labels = {}
        if not self.selective:
            return
        if not isinstance(options, Mapping):
            raise ValueError("publish must map layer names to allowlists")
        if observed_points:
            raise ValueError("Use publish['rows'] instead of include_observed_points")
        if predictive:
            raise ValueError(
                "Use publish['prior_predictive'] or publish['posterior_predictive'] "
                "instead of include_predictive"
            )
        if unknown := options.keys() - set(_LAYERS):
            raise ValueError(f"Unknown publish key {next(iter(unknown))!r}")

        draws = set(model.free_RVs) | set(model.deterministics)
        observed = set(model.observed_RVs)
        data = set(model.named_vars.values()) - draws - observed - set(model.potentials)
        allowed_draws = all_names(model, draws)
        allowed_observed = all_names(model, observed)
        allowed_records = all_names(model, data | observed)
        allowed_names = {
            "prior": allowed_draws,
            "posterior": allowed_draws,
            "summaries": allowed_records,
            "rows": allowed_records,
            "prior_predictive": allowed_observed,
            "posterior_predictive": allowed_observed,
            "coordinate_labels": model.dim_lengths,
        }
        for layer in _LAYERS:
            names = options.get(layer, ())
            if not isinstance(names, Iterable) or isinstance(names, str | bytes | Mapping):
                raise ValueError(f"publish[{layer!r}] must contain exact names")
            self.layers[layer] = selected = set()
            for name in names:
                if not isinstance(name, str) or name not in allowed_names[layer]:
                    raise ValueError(f"Unknown or ineligible name {name!r} in publish[{layer!r}]")
                selected.add(name)

    def allows(self, layer, name):
        return not self.selective or name in self.layers[layer]

    def labels(self, values, dim):
        return values if self.allows("coordinate_labels", dim) else range(len(values))

    def record_relationship_labels(self, node_id, dims):
        labels = self.relationship_labels.setdefault(node_id, {})
        for dim, count in dims.items():
            labels[dim] = max(labels.get(dim, 0), count)

    def inference(self, groups):
        if not self.selective:
            return groups
        return {
            name: dataset[list(sorted(dataset.data_vars.keys() & selected))]
            for name, dataset in groups.items()
            if (selected := self.layers.get("rows" if name == "constant_data" else name))
        }

    def permits_rows(self, name, size):
        return 0 < self.max_values and size <= self.max_values and self.allows("rows", name)

    def full_rows(self, node):
        shape = node["shape"]
        return (
            shape is not None
            and None not in shape
            and self.permits_rows(node["name"], int(np.prod(shape, dtype=object)))
        )

    def describe_rows(self, model, nodes):
        if not self.selective or self.max_values == 0:
            return
        for node in nodes:
            if not self.allows("rows", node["name"]):
                continue
            var = model[node["name"]]
            if node["role"] == "Observed":
                var = model.rvs_to_values[var]
            values = data_array(var)
            if values is None or values.size == 0:
                continue
            retained = values.ravel()[: self.max_values]
            if retained.dtype.kind in "iu":
                cells = [
                    int(value) if abs(int(value)) < 2**53 else str(value) for value in retained
                ]
            elif retained.dtype.kind in "bf":
                numeric, valid = numeric_values(retained)
                cells = nullable_values(numeric, valid)
            elif retained.dtype.kind in "mMUS":
                cells = [str(value) for value in retained]
            else:
                continue
            node["recorded_values"] = {"values": cells, "total": values.size}


def all_names(model, variables):
    return {name for name, var in model.named_vars.items() if var in variables}


def _embedded_labels(node, draws, configured, model_coords, publication):
    labels = dict(publication.relationship_labels.get(node["id"], {}))
    labels.update({dim: configured[dim] for dim in node["dims"] if dim in configured})
    summary = node["summary"] or {}
    chart = node["chart"] or {}
    recorded = node.get("time_values", {})
    model_axes = [
        *chart.get("axes", ()),
        *node.get("categories", {}).get("axes", ()),
        *recorded.get("axes", ()),
        node.get("measurements", {}).get("axis"),
        summary.get("category_totals"),
    ]
    for axis in filter(None, model_axes):
        dim = axis["name"]
        coords = model_coords.get(dim)
        if (
            publication.allows("coordinate_labels", dim)
            and coords is not None
            and len(coords) == len(axis["labels"])
        ):
            labels[dim] = max(labels.get(dim, 0), len(coords))
    for group in draws.values():
        for axis in group["axes"]:
            dim = axis["name"]
            if axis.get("saved_keys", ()) is not None and publication.allows(
                "coordinate_labels", dim
            ):
                labels[dim] = max(labels.get(dim, 0), len(axis["labels"]))
    for group in (recorded, *draws.values()):
        for clock in group.get("time", {}).get("choices", ()):
            dim = clock["axis"]
            if "labels" in clock and publication.allows("coordinate_labels", dim):
                labels[dim] = max(labels.get(dim, 0), len(clock["labels"]))
    return labels


def export_inventory(description, size, publication, model_coords):
    draws = description.get("draws", {})
    relationships = description.get("relationships", {})
    targets = relationships.get("targets", {})
    plots = relationships.get("plots", {})
    groups = relationships.get("group_summaries", {})
    variables = {}
    dimensions = description.get("coordinate_labels", {})
    configured = {dim: len(axis["labels"]) for dim, axis in dimensions.items()}
    labeled = configured.copy()
    for node in description["nodes"]:
        name, node_id = node["name"], node["id"]
        entries = targets.get(node_id, ())
        content = {}
        if chart := node["chart"]:
            source = "model_likelihood" if node["role"] == "Observed" else "model_prior"
            content[source] = {"curves": len(chart.get("curves", [chart]))}
        if summary := node["summary"]:
            content["summary"] = {
                "finite_values": summary["stats"]["count"],
                "histogram_bins": len((summary["histogram"] or {}).get("x", [])),
                **(
                    {"category_totals": len(summary["category_totals"]["counts"])}
                    if "category_totals" in summary
                    else {}
                ),
                **({"censoring": sorted(summary["censoring"])} if "censoring" in summary else {}),
            }
        if "counts" in groups.get(node_id, {}):
            content["group_counts"] = len(groups[node_id]["counts"])
        row_counts = {}
        if recorded := node.get("recorded_values"):
            row_counts["recorded"] = len(recorded["values"])
            content["source_values"] = recorded["total"]
            if omitted := recorded["total"] - row_counts["recorded"]:
                content["omitted_recorded_values"] = omitted
        if time := node.get("time_values"):
            row_counts["time"] = sum(row[0] is not None for row in time["values"])
        if ordered := node.get("ordered_observations"):
            row_counts["ordered"] = sum(value is not None for value in ordered["y"])
        if measurements := node.get("measurements"):
            row_counts["measurements"] = len(measurements["observed"])
        if count := sum(
            len(group["y"]) for entry in entries for group in entry.get("observed_points", ())
        ):
            row_counts["relationships"] = count
        if row_counts:
            content["rows"] = row_counts

        by_source = {}
        for source, draw in draws.get(node_id, {}).items():
            values = draw["values"]
            by_source[source] = {
                "coordinates": len(values),
                "retained_per_coordinate": len(values[0]),
                "sample_entries": sum(len(row) for row in values),
                "supplied_per_coordinate": draw["total"],
            }
            if forest := draw.get("forest"):
                by_source[source]["forest_intervals"] = len(forest["rows"])
            if grouped := draw.get("group_comparison", {}).get("rows"):
                by_source[source]["forest_intervals"] = sum(row is not None for row in grouped)
            if time := draw.get("time"):
                by_source[source]["time_axes"] = [axis["axis"] for axis in time["choices"]]
        if by_source:
            content["draws"] = by_source
        published_dims = _embedded_labels(
            node, draws.get(node_id, {}), configured, model_coords, publication
        )
        if published_dims:
            content["coordinate_labels"] = published_dims
            for dim, count in published_dims.items():
                labeled[dim] = max(labeled.get(dim, 0), count)
        for key in ("categories", "measurements"):
            if sources := node.get(key, {}).get("sources"):
                content[key + "_sources"] = sorted(sources)
        published_predictive = set()
        for entry in entries:
            if layers := entry.get("predictive"):
                predictive = content.setdefault("predictive", {})
                for source, layer in layers.items():
                    published_predictive.add(source + "_predictive")
                    predictive.setdefault(source, []).append(
                        {
                            "parameter": entry["parameter"],
                            "rows": len(layer["rows"]),
                            "retained_per_coordinate": layer["retained"],
                            "supplied_per_coordinate": layer["total"],
                        }
                    )
            if plot_sources := plots.get(entry.get("plot"), {}).get("sources"):
                content.setdefault("relationships", []).append(
                    {
                        "parameter": entry["parameter"],
                        "sources": {
                            source: len(samples["values"])
                            for source, samples in plot_sources.items()
                        },
                    }
                )
        if publication.selective:
            available = set(by_source) | published_predictive
            if row_counts:
                available.add("rows")
            if summary or "group_counts" in content:
                available.add("summaries")
            unavailable = [
                layer
                for layer in _LAYERS[:-1]
                if publication.allows(layer, name) and layer not in available
            ]
            if unavailable:
                content["unavailable"] = unavailable
        variables[name] = content
    return {
        "html_bytes": size,
        "variables": variables,
        "coordinate_labels": labeled,
        "unavailable_coordinate_labels": (
            sorted(publication.layers["coordinate_labels"] - labeled.keys())
            if publication.selective
            else []
        ),
    }
