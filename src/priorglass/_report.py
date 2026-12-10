"""Build a standalone HTML report from a PyMC model."""

import json
import operator
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from string import Template

from pymc import Model
from xarray import DataTree

from ._categories import describe_categories, probability_events
from ._coordinates import describe_coordinates, describe_model_coordinates
from ._draws import DrawAlignment, describe_draws, describe_forests
from ._expressions import ExpressionArrays, coefficient_feature_dims
from ._layout import describe_layout
from ._measurements import describe_measurements
from ._model import describe_model, imputation_masks
from ._previews import describe_previews
from ._publication import Publication, export_inventory
from ._relationships import describe_relationships
from ._time import TimeAxes
from ._views import describe_switch_views

_ASSETS = files("priorglass").joinpath("assets")


def _mark_fitted_nodes(nodes, draws, relationships):
    targets = relationships.get("targets", {})
    plots = relationships.get("plots", {})
    for node in nodes:
        posterior = draws.get(node["id"], {}).get("posterior", {})
        if (
            posterior.get("forest")
            or "posterior" in node.get("categories", {}).get("sources", {})
            or "posterior" in node.get("measurements", {}).get("sources", {})
            or any(value is not None for row in posterior.get("values", []) for value in row)
            or any(
                "posterior" in entry.get("predictive", {})
                or "posterior" in plots.get(entry.get("plot"), {}).get("sources", {})
                for entry in targets.get(node["id"], [])
            )
        ):
            node["has_posterior"] = True


def export_html(
    model: Model,
    path: str | Path,
    *,
    max_values: int = 50,
    idata: DataTree | None = None,
    max_draws: int = 500,
    relationships: Mapping | None = None,
    include_predictive: bool = False,
    include_observed_points: bool = False,
    time_axes: Mapping | None = None,
    publish: Mapping | None = None,
) -> Path:
    """Write an offline report and return its path.

    Positive `max_values` includes histograms and summary statistics over all
    finite entries in data and observed variables. Use zero to omit summaries.
    An `xarray.DataTree` supplied as `idata` adds prior and posterior draws for
    matching variables. `max_draws` caps the number per group and
    coordinate across all chains. Set it to zero to omit inference draws.
    `relationships` overrides axes and fixed inputs for a deterministic name
    or a (distribution variable, parameter) pair. Set `include_predictive`
    to embed matched predictor locations and predictive outcome summaries.
    Set `include_observed_points` to embed aligned observation rows for
    supported relationships, ordered observation plots, and measurement comparisons.
    `time_axes` maps model dimensions to time-axis settings (`label`, `unit`,
    and an optional `data` clock) or False to disable automatic selection.
    Plotting recorded rows or using a data clock requires `include_observed_points`.
    Pass `publish` to allowlist named variables and dimensions for shared reports.
    An empty mapping publishes model structure only. Existing files are overwritten.
    """
    report, _, _ = _build_report(
        model,
        max_values,
        idata,
        max_draws,
        relationships,
        include_predictive,
        include_observed_points,
        time_axes,
        publish,
    )
    output = Path(path)
    output.write_bytes(report)
    return output


def preview_export(
    model: Model,
    *,
    max_values: int = 50,
    idata: DataTree | None = None,
    max_draws: int = 500,
    relationships: Mapping | None = None,
    include_predictive: bool = False,
    include_observed_points: bool = False,
    time_axes: Mapping | None = None,
    publish: Mapping | None = None,
) -> dict:
    """Return embedded content and UTF-8 HTML size without writing a report."""
    report, description, publication = _build_report(
        model,
        max_values,
        idata,
        max_draws,
        relationships,
        include_predictive,
        include_observed_points,
        time_axes,
        publish,
    )
    return export_inventory(description, len(report), publication, model.coords)


def _build_report(
    model,
    max_values,
    idata,
    max_draws,
    relationships,
    include_predictive,
    include_observed_points,
    time_axes,
    publish,
):
    max_values = operator.index(max_values)
    max_draws = operator.index(max_draws)
    if max_values < 0:
        raise ValueError("max_values must be nonnegative")
    if max_draws < 0:
        raise ValueError("max_draws must be nonnegative")
    publication = Publication(
        model, publish, max_values, include_observed_points, include_predictive
    )
    if idata is not None and not isinstance(idata, DataTree):
        raise TypeError("idata must be an xarray.DataTree")
    inference_groups = (
        {name: group.dataset for name, group in idata.children.items()} if idata is not None else {}
    )
    inference_groups = publication.inference(inference_groups)
    constants = ExpressionArrays(visible=not publication.selective)
    object_keys = {}

    def model_axis(values, *, dim=None):
        return describe_model_coordinates(publication.labels(values, dim), object_keys)

    def draw_axis(values):
        return describe_coordinates(values, object_keys)

    masks = imputation_masks(model)
    description = describe_model(model, max_values, constants, model_axis, masks, publication)
    if publication.selective:
        description["selective"] = True
        description["coordinate_labels"] = {
            dim: model_axis(labels, dim=dim)
            for dim, labels in model.coords.items()
            if labels is not None and publication.allows("coordinate_labels", dim)
        }
        publication.describe_rows(model, description["nodes"])
    clocks = TimeAxes(
        model,
        description["nodes"],
        time_axes,
        include_observed_points and max_values > 0,
        inference_groups,
        publication,
    )
    clocks.describe_recorded(description["nodes"], model_axis, masks)
    describe_switch_views(
        model, description["nodes"], constants, include_observed_points and max_values > 0, masks
    )
    feature_dims = (
        coefficient_feature_dims(model, description["nodes"]) if idata is not None else {}
    )
    alignment = DrawAlignment(model.coords, feature_dims)
    draws = describe_draws(
        description["nodes"],
        inference_groups,
        max_draws,
        alignment,
        draw_axis,
        clocks,
        publication,
        probability_events(model, description["nodes"]),
    )
    describe_categories(
        model, description["nodes"], draws, inference_groups, alignment, model_axis, publication
    )
    if publication.selective or (include_observed_points and max_values > 0):
        describe_measurements(
            model,
            description["nodes"],
            draws,
            inference_groups,
            alignment,
            constants,
            model_axis,
            publication,
        )
    if draws:
        description["draws"] = draws
    functions = describe_relationships(
        model,
        description["nodes"],
        inference_groups,
        max_draws,
        max_values,
        relationships,
        include_predictive,
        include_observed_points,
        constants,
        model_axis,
        alignment,
        publication,
    )
    describe_forests(
        description["nodes"],
        draws,
        inference_groups,
        functions.get("group_summaries", {}),
        alignment,
    )
    _mark_fitted_nodes(description["nodes"], draws, functions)
    if functions:
        description["relationships"] = functions
    describe_previews(description)
    description["layout"] = describe_layout(description)
    predictive_plots = {
        target["plot"]
        for targets in functions.get("targets", {}).values()
        for target in targets
        if target.get("predictive")
    }
    surfaces = any(
        len(plot["axes"]) == 2
        and not any(axis["discrete"] for axis in plot["axes"])
        and (plot["sources"] or plot_id in predictive_plots)
        for plot_id, plot in functions.get("plots", {}).items()
    )
    payload = json.dumps(description, allow_nan=False).replace("<", "\\u003c")
    template = Template(_ASSETS.joinpath("report.html").read_text(encoding="utf-8"))
    bundle = "plotly-strict.min.js" if surfaces else "plotly-cartesian.min.js"
    vendor = _ASSETS.joinpath("vendor")
    report = template.substitute(
        plotly_license=vendor.joinpath("plotly.LICENSE").read_text(encoding="utf-8"),
        payload=payload,
        cytoscape=vendor.joinpath("cytoscape.min.js").read_text(encoding="utf-8"),
        plotly=vendor.joinpath(bundle).read_text(encoding="utf-8"),
        styles=_ASSETS.joinpath("report.css").read_text(encoding="utf-8"),
        equations=_ASSETS.joinpath("equations.js").read_text(encoding="utf-8"),
        views=_ASSETS.joinpath("views.js").read_text(encoding="utf-8"),
        arrays=_ASSETS.joinpath("arrays.js").read_text(encoding="utf-8"),
        relationships=_ASSETS.joinpath("relationships.js").read_text(encoding="utf-8"),
        graph=_ASSETS.joinpath("graph.js").read_text(encoding="utf-8"),
        previews=_ASSETS.joinpath("previews.js").read_text(encoding="utf-8"),
        script=_ASSETS.joinpath("report.js").read_text(encoding="utf-8"),
    )
    return report.encode("utf-8"), description, publication
