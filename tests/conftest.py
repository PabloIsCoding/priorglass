import numpy as np
import pymc as pm
import pytensor.tensor as pt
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


@pytest.fixture(scope="module")
def rounding_model():
    with pm.Model() as model:
        tilt = pm.Normal("tilt", 2.718281828459045, 0.1 + 0.2)
        adjustments = np.array(
            [[-0.12345678901234, 6.789123456789e-11], [8.765432198765e42, 0.125]]
        )
        pm.Deterministic("adjusted", tilt + adjustments)
        channel = pm.Normal("channel_1.234567890123")
        pm.Deterministic("tagged", channel + 9007199254740993)
        predictor = pm.Data("predictor", [-1.25, 0.75])
        pm.Deterministic("scaled", predictor * 2.718281828459045)
    return model


@pytest.fixture(scope="module")
def forecast_model():
    with pm.Model(coords={"year": [1, 3, 5]}) as model:
        mode = pm.Bernoulli("mode", 0.4)
        center = pt.as_tensor_variable([0.31234, 0.67891])[mode]
        for label, mean in (("fixed", 0.4), ("conditional", center)):
            probability = pm.Uniform(
                f"{label}_probability",
                lower=0.5 * pt.erfc((mean + 0.2) / 0.3),
                upper=0.5 * pt.erfc((mean - 0.8) / 0.3),
            )
            pm.Deterministic(f"{label}_level", mean + 0.3 * pt.erfinv(2 * probability - 1))

        flow = pm.Normal("flow", dims="year")
        start = pm.Normal("start")
        pm.Deterministic("change", pt.expm1(start))
        pm.Deterministic("path", pt.exp(pt.cumsum(pt.log1p(pt.abs(flow)))), dims="year")
        vector = pt.concatenate([start[None], flow])
        moves = pt.concatenate([(start - 7)[None], pt.diff(vector)])
        adjustment = pt.switch(moves >= 0, moves, 0.3 * moves)
        pm.Deterministic("net", vector - adjustment - (adjustment + vector) / (1 + start))
    return model
