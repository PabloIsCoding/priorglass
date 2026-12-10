"""Export a grouped logistic regression before fitting."""

import sys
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


def write_report(path):
    return export_html(build_model(), path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.gallery.build import build_feature_examples

    build_feature_examples("hierarchical_model")
