"""Build a standalone HTML report from a PyMC model."""

import json
from importlib.resources import files
from pathlib import Path
from string import Template

from pymc import Model

from ._model import describe_model

_ASSETS = files("pymc_visualizer").joinpath("assets")


def export_html(model: Model, path: str | Path, *, max_values: int = 50) -> Path:
    """Write an offline report and return its path.

    Embed at most `max_values` entries per observed or data variable. Set it
    to zero to omit those entries. Existing files at `path` are overwritten.
    """
    payload = json.dumps(describe_model(model, max_values), allow_nan=False).replace("<", "\\u003c")
    template = Template(_ASSETS.joinpath("report.html").read_text(encoding="utf-8"))
    chart_bundle = _ASSETS.joinpath("vendor/plotly-cartesian.min.js").read_text(encoding="utf-8")
    report = template.substitute(
        plotly_license=_ASSETS.joinpath("vendor/plotly.LICENSE").read_text(encoding="utf-8"),
        payload=payload,
        cytoscape=_ASSETS.joinpath("vendor/cytoscape.min.js").read_text(encoding="utf-8"),
        plotly=chart_bundle,
        styles=_ASSETS.joinpath("report.css").read_text(encoding="utf-8"),
        script=_ASSETS.joinpath("report.js").read_text(encoding="utf-8"),
    )
    output = Path(path)
    output.write_text(report, encoding="utf-8")
    return output
