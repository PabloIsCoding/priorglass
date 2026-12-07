"""Export a grouped logistic regression before fitting."""

from pathlib import Path

import numpy as np
import pymc as pm

from pymc_visualizer import export_html


def build_model():
    group_names = ["North", "Central", "South"]
    groups = np.repeat(np.arange(len(group_names)), 10)
    outcomes = np.array([0] * 8 + [1] * 2 + [0] * 5 + [1] * 5 + [0] * 2 + [1] * 8)

    with pm.Model(coords={"group": group_names, "row": range(outcomes.size)}) as model:
        group_index = pm.Data("group_index", groups, dims="row")
        alpha = pm.Normal("alpha")
        sigma = pm.HalfNormal("sigma")
        group_effect = pm.Normal("group_effect", alpha, sigma, dims="group")
        probability = pm.Deterministic(
            "probability", pm.math.sigmoid(group_effect[group_index]), dims="row"
        )
        pm.Bernoulli("observed", p=probability, observed=outcomes, dims="row")
        pm.Potential("penalty", -0.5 * (group_effect**2).sum())
    return model


if __name__ == "__main__":
    path = Path("reports/hierarchical_model.html")
    path.parent.mkdir(exist_ok=True)
    print(export_html(build_model(), path))
