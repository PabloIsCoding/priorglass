import numpy as np
import pymc as pm
import pytest

PROBABILITY = "p<img src=x>"


@pytest.fixture
def hierarchical_model():
    def build(repeats=1):
        outcomes = np.tile([0, 1, 0, 1, 1], repeats)
        groups = np.tile([0, 1, 1, 0, 1], repeats)
        with pm.Model(coords={"group": ["north", "<south>"], "row": range(len(outcomes))}) as model:
            group_index = pm.Data("group_index", groups, dims="row")
            center = pm.Normal("center")
            scale = pm.HalfNormal("scale")
            offset = pm.Normal("offset", center, scale, dims="group")
            p = pm.Deterministic(PROBABILITY, pm.math.sigmoid(offset[group_index]), dims="row")
            pm.Deterministic("p", p[:2])
            pm.Bernoulli("observed", p=p, observed=outcomes, dims="row")
            pm.Potential("regularizer", -0.5 * (offset**2).sum())
            pm.Deterministic("reshaped", offset.reshape((1, 2)))
            pm.CustomDist(
                "custom",
                offset,
                logp=lambda value, mean: pm.logp(pm.Normal.dist(mean, 1), value),
                dims="group",
            )
        return model

    return build


@pytest.fixture
def probability_name():
    return PROBABILITY
