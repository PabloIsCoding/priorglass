"""Export recorded values and supplied paths on a fractional-year axis."""

import sys
from pathlib import Path

import numpy as np
import pymc as pm
from arviz import from_dict

from pymc_visualizer import export_html


def write_report(path):
    times = [0.0, 0.125, 0.75]
    sites = ["North", "South"]
    readings = np.array([[2.5, 6.0], [2.0, 5.5], [3.0, 4.0]])
    dims = ("visit", "site")
    with pm.Model(coords={"visit": times, "site": sites}) as model:
        level = pm.Normal("level", dims=dims)
        pm.Normal("reading", mu=level, sigma=0.5, observed=readings, dims=dims)
    draws = from_dict(
        {"posterior": {"level": np.array([[readings - 0.15, readings + 0.2]])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"level": list(dims)},
    )
    return export_html(
        model,
        path,
        idata=draws,
        time_axes={"visit": {"label": "Time since baseline", "unit": "years"}},
        include_observed_points=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.gallery.build import build_feature_examples

    build_feature_examples("fractional_years")
