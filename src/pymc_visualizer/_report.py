"""Build a standalone HTML report from a PyMC model."""

import json
from importlib.resources import files
from pathlib import Path
from string import Template

from arviz import InferenceData
from pymc import Model

from ._draws import describe_draws
from ._model import describe_model

_ASSETS = files("pymc_visualizer").joinpath("assets")


def export_html(
    model: Model,
    path: str | Path,
    *,
    max_values: int = 50,
    idata: InferenceData | None = None,
    max_draws: int = 500,
) -> Path:
    """Write an offline report and return its path.

    Positive `max_values` includes histograms and summary statistics over all
    finite entries in data and observed variables. Use zero to omit summaries.
    If supplied, `idata` adds prior and posterior
    draws for matching variables. `max_draws` caps the number per group and
    coordinate across all chains. Set it to zero to omit inference draws.
    Existing files at `path` are overwritten.
    """
    description = describe_model(model, max_values)
    draws = describe_draws(description["nodes"], idata, max_draws)
    if draws:
        description["draws"] = draws
    payload = json.dumps(description, allow_nan=False).replace("<", "\\u003c")
    template = Template(_ASSETS.joinpath("report.html").read_text(encoding="utf-8"))
    chart_bundle = _ASSETS.joinpath("vendor/plotly-cartesian.min.js").read_text(encoding="utf-8")
    report = template.substitute(
        plotly_license=_ASSETS.joinpath("vendor/plotly.LICENSE").read_text(encoding="utf-8"),
        payload=payload,
        cytoscape=_ASSETS.joinpath("vendor/cytoscape.min.js").read_text(encoding="utf-8"),
        plotly=chart_bundle,
        styles=_ASSETS.joinpath("report.css").read_text(encoding="utf-8"),
        equations=_ASSETS.joinpath("equations.js").read_text(encoding="utf-8"),
        script=_ASSETS.joinpath("report.js").read_text(encoding="utf-8"),
    )
    output = Path(path)
    output.write_text(report, encoding="utf-8")
    return output
