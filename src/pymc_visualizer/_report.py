"""Build a standalone HTML report from a PyMC model."""

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from string import Template

from arviz import InferenceData
from pymc import Model

from ._draws import describe_draws, describe_forests
from ._layout import describe_layout
from ._model import describe_model
from ._previews import describe_previews
from ._relationships import describe_relationships
from ._views import describe_switch_views

_ASSETS = files("pymc_visualizer").joinpath("assets")


def export_html(
    model: Model,
    path: str | Path,
    *,
    max_values: int = 50,
    idata: InferenceData | None = None,
    max_draws: int = 500,
    relationships: Mapping | None = None,
    include_predictive: bool = False,
    include_observed_points: bool = False,
) -> Path:
    """Write an offline report and return its path.

    Positive `max_values` includes histograms and summary statistics over all
    finite entries in data and observed variables. Use zero to omit summaries.
    If supplied, `idata` adds prior and posterior
    draws for matching variables. `max_draws` caps the number per group and
    coordinate across all chains. Set it to zero to omit inference draws.
    `relationships` overrides axes and fixed inputs for a deterministic name
    or a (distribution variable, parameter) pair. Set `include_predictive`
    to embed matched predictor locations and predictive outcome summaries.
    Set `include_observed_points` to embed aligned observation rows for
    supported relationship and ordered observation plots.
    Existing files at `path` are overwritten.
    """
    constants = {}
    description = describe_model(model, max_values, constants)
    describe_switch_views(
        model, description["nodes"], constants, include_observed_points and max_values > 0
    )
    draws = describe_draws(description["nodes"], idata, max_draws)
    if draws:
        description["draws"] = draws
    functions = describe_relationships(
        model,
        description["nodes"],
        idata,
        max_draws,
        max_values,
        relationships,
        include_predictive,
        include_observed_points,
        constants,
    )
    describe_forests(description["nodes"], draws, idata, functions.get("group_summaries", {}))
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
        relationships=_ASSETS.joinpath("relationships.js").read_text(encoding="utf-8"),
        graph=_ASSETS.joinpath("graph.js").read_text(encoding="utf-8"),
        previews=_ASSETS.joinpath("previews.js").read_text(encoding="utf-8"),
        script=_ASSETS.joinpath("report.js").read_text(encoding="utf-8"),
    )
    output = Path(path)
    output.write_text(report, encoding="utf-8")
    return output
