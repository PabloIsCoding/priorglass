"""Export recorded values and supplied paths on a fractional-year axis."""

from pathlib import Path

import numpy as np
import pymc as pm
from arviz import from_dict

from pymc_visualizer import export_html

times = [0.0, 0.125, 0.75]
sites = ["North", "South"]
readings = np.array([[2.5, 6.0], [2.0, 5.5], [3.0, 4.0]])
dims = ("visit", "site")
with pm.Model(coords={"visit": times, "site": sites}) as model:
    level = pm.Normal("level", dims=dims)
    pm.Normal("reading", mu=level, sigma=0.5, observed=readings, dims=dims)
draws = from_dict(
    posterior={"level": [[readings - 0.15, readings + 0.2]]},
    coords=model.coords,
    dims={"level": list(dims)},
)
output = Path("reports")
output.mkdir(exist_ok=True)
print(
    export_html(
        model,
        output / "fractional_years.html",
        idata=draws,
        time_axes={"visit": {"label": "Time since baseline", "unit": "years"}},
        include_observed_points=True,
    )
)
