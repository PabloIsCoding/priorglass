"""Compare the exported report with inputs and draws from the gallery models."""

import numpy as np
import pymc as pm
from arviz import hdi


def observed_summary(node, observed):
    assert node["role"] == "Observed"
    assert node["shape"] == list(observed.shape)
    stats = node["summary"]["stats"]
    assert stats["count"] == observed.size
    assert stats["excluded"] == 0
    assert sum(node["summary"]["histogram"]["y"]) == observed.size
    expected = [
        observed.mean(),
        np.median(observed),
        observed.std(ddof=1),
        observed.min(),
        observed.max(),
    ]
    np.testing.assert_allclose(
        [stats[key] for key in ("mean", "median", "std", "min", "max")], expected
    )


def draw_histogram(exported, samples, limit, dimension=None):
    raw = samples.values
    series = raw.reshape(-1, raw.shape[-1]).T if dimension else raw.reshape(1, -1)
    retained = np.linspace(0, series.shape[1] - 1, min(series.shape[1], limit), dtype=int)
    assert exported["total"] == series.shape[1]
    expected_axes = (
        [{"position": 0, "name": dimension, "labels": list(samples[dimension].values)}]
        if dimension
        else []
    )
    assert exported["axes"] == expected_axes
    np.testing.assert_array_equal(exported["values"], series[:, retained])


def check_report(key, payload, observations, idata, limit):
    nodes = {node["name"]: node for node in payload["nodes"]}
    names = {node["id"]: name for name, node in nodes.items()}
    edges = {(names[edge["source"]], names[edge["target"]]) for edge in payload["edges"]}
    relationships = payload.get("relationships", {})
    results = []

    def node_id(name):
        return nodes[name]["id"]

    def edge_set(expected):
        assert edges == expected, f"Expected edges {sorted(expected)}. Got {sorted(edges)}."

    def draws(name, source):
        return payload["draws"][node_id(name)][source]

    def relationship(name):
        (target,) = relationships["targets"][node_id(name)]
        return target, relationships["plots"][target["plot"]]

    def verified(message):
        results.append(("verified", message))

    if key.startswith("linear-regression"):
        expected = {(name, "y") for name in ("Intercept", "slope", "sigma")}
        if key == "linear-regression-data":
            expected.add(("x", "y"))
        edge_set(expected)
        assert nodes["y"]["distribution"]["family"] == "Normal"
        assert nodes["slope"]["distribution"]["family"] == "Normal"
        assert nodes["slope"]["dims"] == nodes["y"]["dims"] == []
        assert nodes["slope"]["chart"]["kind"] == "density"
        for source in ("prior", "posterior"):
            draw_histogram(draws("slope", source), getattr(idata, source)["slope"], limit)
        observed_summary(nodes["y"], observations)
        verified(
            "Open slope for the Normal prior and switch between prior and posterior draws. "
            "Select Compare prior and posterior to see them on one density axis. "
            "Open y for the Normal likelihood, observation histogram, and summary."
        )
        if key == "linear-regression":
            assert "x" not in nodes
            mean = nodes["y"]["distribution"]["parameters"][0]
            assert mean["expression"] == (
                f"Intercept + slope * fixed array (shape {len(observations)})"
            )
            verified("On y, the mean formula includes the fixed NumPy predictor by shape.")
        else:
            assert nodes["x"]["shape"] == [len(observations)]
            assert nodes["x"]["dims"] == []
        target, plot = relationship("y")
        (axis,) = plot["axes"]
        assert axis["label"] == ("Predictor" if key == "linear-regression" else "x")
        x = np.asarray(axis["values"])
        np.testing.assert_allclose(x[[0, -1]], [0, 1])
        for source, functions in plot["sources"].items():
            group = getattr(idata, source)
            expected_endpoints = (
                group["Intercept"].isel(chain=0, draw=0).item()
                + group["slope"].isel(chain=0, draw=0).item() * x[[0, -1]]
            )
            np.testing.assert_allclose(
                np.asarray(functions["values"])[0, 0, [0, -1]], expected_endpoints
            )
        assert set(plot["sources"]) == {"prior", "posterior"}
        (points,) = target["observed_points"]
        np.testing.assert_array_equal(points["x"], np.linspace(0, 1, len(observations)))
        np.testing.assert_array_equal(points["y"], observations)
        verified(
            "On y, open Relationship and switch sources. The lines show uncertainty in "
            "the mean. Enable Observed points to see the measured outcomes."
        )
    elif key == "radon":
        edge_set(
            {("mu_a", "alpha"), ("sigma_a", "alpha")}
            | {(name, "y_like") for name in ("alpha", "beta", "sd_y", "county_idx", "floor_idx")}
        )
        assert nodes["alpha"]["distribution"]["family"] == "Normal"
        assert nodes["y_like"]["distribution"]["family"] == "Normal"
        assert nodes["y_like"]["dims"] == ["obs_id"]
        assert nodes["alpha"]["dims"] == ["county"]
        posterior = idata.posterior
        assert nodes["alpha"]["shape"] == [posterior.sizes["county"]]
        draw_histogram(draws("alpha", "posterior"), posterior["alpha"], limit, "county")
        draw_histogram(draws("alpha", "prior"), idata.prior["alpha"], limit, "county")
        forest = draws("alpha", "posterior")["forest"]
        assert forest["group"] == node_id("county_idx") and forest["probability"] == 0.94
        assert [row["index"] for row in forest["rows"]] == list(range(posterior.sizes["county"]))
        for row in forest["rows"]:
            samples = posterior["alpha"].isel(county=row["index"]).values.ravel()
            np.testing.assert_allclose([row["lower"], row["upper"]], hdi(samples, hdi_prob=0.94))
            np.testing.assert_allclose(row["median"], np.median(samples))
        observed_summary(nodes["y_like"], observations)
        verified(
            "Follow mu_a → alpha → y_like. Select Aitkin and Anoka on alpha to compare "
            "their prior and posterior draws. Open y_like for the observed log-radon."
        )
        target, plot = relationship("y_like")
        counties = list(posterior["county"].values)
        assert plot["groups"] == {"label": "county_idx", "values": counties}
        groups = relationships["group_summaries"][node_id("county_idx")]
        assert groups["labels"] == counties and groups["coefficients"] == [node_id("alpha")]
        actual_counts = np.bincount(idata.constant_data["county_idx"].values)
        np.testing.assert_array_equal(groups["counts"], actual_counts)
        assert len(set(groups["counts"])) > 1
        verified(
            "On county_idx, see the number of sampled homes in each county. "
            "On alpha, select a county in the 94% HDI forest plot. "
            "The same selection carries through to y_like."
        )
        (axis,) = plot["axes"]
        assert axis == {"label": "floor_idx", "values": [0, 1], "discrete": True}
        for source, functions in plot["sources"].items():
            first_draw = getattr(idata, source).isel(chain=0, draw=0)
            alpha = first_draw["alpha"].values
            slope = first_draw["beta"].item()
            np.testing.assert_allclose(
                functions["values"][0], np.stack([alpha, alpha + slope], axis=1)
            )
        assert set(plot["sources"]) == {"prior", "posterior"}
        outcomes = idata.posterior_predictive["y_like"]
        observed_settings = idata.constant_data
        observations = outcomes.sizes["obs_id"]
        replicated = outcomes.values.reshape(-1, observations)
        retained = np.linspace(0, len(replicated) - 1, min(len(replicated), limit), dtype=int)
        layer = target["predictive"]["posterior"]
        assert layer["retained"] == len(retained)
        assert len(layer["rows"]) == observations
        row = layer["rows"][0]
        assert row["x"] == [observed_settings["floor_idx"].values[0]]
        assert row["group"] == observed_settings["county_idx"].values[0]
        np.testing.assert_allclose(
            [row["lower"], row["value"], row["upper"]],
            np.quantile(replicated[retained, 0], [0.05, 0.5, 0.95]),
        )
        verified(
            "On y_like, open Relationship and change county_idx. Floor 0 is basement and "
            "floor 1 is first floor. Enable Posterior predictive to see 90% intervals. "
            "The group values and first predictive interval match the saved draws."
        )
    elif key == "coal-disasters":
        edge_set(
            {
                (name, child)
                for name in ("early_rate", "late_rate", "switchpoint")
                for child in ("disasters_observed", "disasters_unobserved")
            }
            | {(name, "disasters") for name in ("disasters_observed", "disasters_unobserved")}
        )
        chart = nodes["switchpoint"]["chart"]
        assert nodes["switchpoint"]["distribution"]["family"] == "DiscreteUniform"
        assert chart["kind"] == "mass"
        np.testing.assert_array_equal(chart["x"], np.arange(1851, 1962))
        np.testing.assert_allclose(chart["y"], 1 / 111)
        measured = nodes["disasters_observed"]
        missing = nodes["disasters_unobserved"]
        assert measured["distribution"]["family"] == missing["distribution"]["family"] == "Poisson"
        assert measured["dims"] == missing["dims"] == nodes["disasters"]["dims"] == []
        assert missing["role"] == "Free" and missing["shape"] == [2]
        assert missing["summary"] is None
        assert nodes["disasters"]["role"] == "Deterministic"
        assert nodes["disasters"]["shape"] == [111]
        observed_summary(measured, observations)
        verified(
            "Open switchpoint for equal prior mass across 1851–1961. Follow early_rate and "
            "late_rate to the two Poisson nodes. disasters_observed summarizes the "
            "109 measured counts. disasters_unobserved is a free variable for the two gaps."
        )
        for node in (measured, missing):
            parameter = node["distribution"]["parameters"][0]
            assert (
                "early_rate if switchpoint >= row coordinate else late_rate"
                in (parameter["expression"])
            )
            assert parameter["tree"]["args"][0]["op"] == "switch"
        ordered = measured["ordered_observations"]
        assert ordered["x"] == list(range(1851, 1962))
        assert [x for x, y in zip(ordered["x"], ordered["y"], strict=True) if y is None] == [
            1890,
            1934,
        ]
        np.testing.assert_array_equal([v for v in ordered["y"] if v is not None], observations)
        verified(
            "On disasters_observed, read the piecewise rate and inspect the annual "
            "counts. The plot marks 1890 and 1934 as missing."
        )
        note = nodes["disasters"]["formula_note"]
        assert "AdvancedIncSubtensor" in note
        results.append(("unsupported", f"disasters, reconstruction formula. {note}"))
    elif key == "zero-inflated-poisson":
        edge_set({("ap", "y_obs"), ("al", "y_obs")})
        node = nodes["y_obs"]
        assert node["dims"] == []
        observed_summary(node, observations)
        histogram = node["summary"]["histogram"]
        assert histogram["y"][histogram["x"].index(0)] == np.count_nonzero(observations == 0)
        distribution = node["distribution"]
        assert distribution["family"] == "ZeroInflatedPoisson"
        assert [(param["name"], param["expression"]) for param in distribution["parameters"]] == [
            ("Structural-zero probability", "sigmoid(ap)"),
            ("Poisson weight", "1 - sigmoid(ap)"),
            ("Poisson rate", "exp(al)"),
        ]
        probability = np.exp(pm.logp(pm.ZeroInflatedPoisson.dist(psi=0.75, mu=2), 0).eval())
        np.testing.assert_allclose(probability, 0.25 + 0.75 * np.exp(-2))
        verified(
            "Open y_obs. Follow ap and al into the two component weights and the Poisson rate. "
            "With structural-zero probability 0.25 and rate 2, the total probability of zero "
            f"is 0.25 + 0.75 × exp(−2) ≈ {probability:.4f}. The histogram shows recorded counts."
        )
    elif key == "censored-normal":
        edge_set({("mu", "obs"), ("sigma", "obs")})
        node = nodes["obs"]
        assert node["dims"] == []
        observed_summary(node, observations)
        distribution = node["distribution"]
        assert distribution["family"] == "Censored"
        base, lower, upper = distribution["parameters"]
        assert base["expression"] == "Normal(mu=mu, sigma=sigma)"
        assert (lower["name"], lower["expression"]) == ("Lower bound", "-1")
        assert (upper["name"], upper["expression"]) == ("Upper bound", "1")
        assert node["summary"]["censoring"] == {
            "lower": np.count_nonzero(observations == -1),
            "upper": np.count_nonzero(observations == 1),
        }
        verified(
            "Open obs for the base Normal, the two censoring bounds, and their recording rule. "
            "The summary shows four readings, with two at the lower bound and one at the upper."
        )
    elif key.startswith("forest-counts"):
        counts = nodes["counts"]
        observed_summary(counts, observations)
        assert counts["dims"] == ["forest", "species"]
        assert counts["summary"]["category_totals"] == {
            "name": "species",
            "labels": ["pine", "oak", "ebony"],
            "counts": observations.sum(axis=0).tolist(),
        }
        family = counts["distribution"]["family"]
        parameters = {
            param["name"]: param["expression"] for param in counts["distribution"]["parameters"]
        }
        assert parameters["n"] == "10"
        if key == "forest-counts-explicit":
            edge_set({("frac", "p"), ("conc", "p"), ("p", "counts")})
            assert family == "Multinomial" and parameters["p"] == "p"
            assert nodes["p"]["distribution"]["parameters"][0]["expression"] == "frac * conc"
            verified(
                "Follow frac and conc into the Dirichlet p, then p into the Multinomial counts."
            )
            if idata is not None:
                posterior = draws("p", "posterior")
                forest, species = posterior["axes"]
                assert (forest["name"], species["name"]) == ("forest", "species")
                assert posterior["values"][
                    forest["labels"].index("South") * 3 + species["labels"].index("oak")
                ] == [0.55, 0.4]
                verified(
                    "On p after fitting, select South and oak to see the known draws 0.55 and 0.40."
                )
        else:
            edge_set({("frac", "counts"), ("conc", "counts")})
            assert family == "DirichletMultinomial" and parameters["a"] == "frac * conc"
            assert "p" not in nodes
            verified(
                "Open counts and follow frac and conc into its Dirichlet-multinomial concentration."
            )
        verified("The six count entries sum to 9 pine, 7 oak, and 4 ebony trees in both models.")
    elif key == "ordinal-trolley":
        outcome = nodes["resp_obs"]
        observed_summary(outcome, observations)
        assert observations.tolist() == [0, 3, 6]
        assert outcome["distribution"]["family"] == "Categorical"
        assert outcome["distribution"]["parameters"][0]["expression"] == "p"
        edge_set(
            {(name, "phi") for name in ("bA", "bI", "bC", "action", "intention", "contact")}
            | {("a", "p_cum"), ("phi", "p_cum"), ("p_cum", "p"), ("p", "resp_obs")}
        )
        assert "sigmoid" in nodes["p_cum"]["formula"]
        assert nodes["p"]["formula"] == "p_cum[:, 1:] - p_cum[:, :-1]"
        categories = outcome["categories"]
        assert categories["axes"][-1]["labels"] == list("1234567")
        verified(
            "On resp_obs, read the 1–7 response labels and their 0–6 Categorical indices. "
            "Trace p back to the cumulative probabilities p_cum, cutpoints a, and predictor phi."
        )
        if idata is None:
            assert not categories["sources"]
        else:
            cutpoints = np.array([-2.0, -1.2, -0.4, 0.3, 1.1, 2.4])
            predictor = -0.75 + 0.25
            cumulative = 1 / (1 + np.exp(-(cutpoints - predictor)))
            expected = np.diff(np.r_[0, cumulative, 1])
            row, order = categories["sources"]["posterior"]
            values = np.asarray(draws("p", "posterior")["values"]).reshape(3, 7, -1)
            actual = values[row[1], order, 0]
            np.testing.assert_allclose(actual, expected)
            np.testing.assert_allclose(actual.sum(), 1)
            verified(
                "Select Action and intention on resp_obs. Draw 1 shows all seven probabilities "
                f"from the adjacent cumulative differences, with endpoints {actual[0]:.6f} "
                f"and {actual[-1]:.6f} and a total of 1."
            )
    elif key == "measurement-error":
        edge_set(
            {(name, "div_est") for name in ("A", "a", "bA", "bR", "sigma", "mar_est")}
            | {
                ("mar_est", "mar_obs"),
                ("mar_sd", "mar_obs"),
                ("div_est", "div_obs"),
                ("div_sd", "div_obs"),
            }
        )
        prior = nodes["mar_est"]
        assert prior["distribution"]["family"] == "Flat"
        assert "improper" in prior["distribution"]["probability_note"]
        assert prior["chart"] is None
        verified(
            "Open mar_est for the Flat prior explanation. Follow mar_est into mar_obs and "
            "div_est, then follow div_est into div_obs."
        )
        for observed, latent, scale, central_error in (
            ("mar_obs", "mar_est", "mar_sd", 0.45),
            ("div_obs", "div_est", "div_sd", 0.7),
        ):
            node = nodes[observed]
            observed_summary(node, observations[observed])
            assert node["distribution"]["family"] == "Normal"
            assert [param["expression"] for param in node["distribution"]["parameters"]] == [
                latent,
                scale,
            ]
            measured = node["measurements"]
            assert measured["axis"]["labels"] == ["Coast", "Central", "Highlands"]
            assert measured["latent"] == node_id(latent)
            assert measured["observed"] == observations[observed].tolist()
            assert measured["standard_errors"][1] == central_error
            if idata is None:
                assert not measured["sources"]
                continue
            samples = draws(latent, "posterior")
            row = measured["sources"]["posterior"][1]
            expected = idata.posterior[latent].sel(region="Central").values[0]
            np.testing.assert_array_equal(samples["values"][row], expected)
            verified(
                f"On {observed}, select Central. Draw 1 gives {expected[0]:g} for {latent}, "
                f"alongside the recorded {measured['observed'][1]:g} "
                f"and standard error {central_error:g}."
            )
    elif key == "cafe-waiting-times":
        edge_set(
            {
                ("chol_cov", "chol"),
                ("chol", "ab_cafe"),
                ("chol", "sigma_cafe"),
                ("chol", "Rho"),
                ("sigma_cafe", "Rho"),
                ("ab", "ab_cafe"),
                ("ab_cafe", "wait"),
                ("afternoon", "wait"),
                ("cafe_idx", "wait"),
                ("sigma", "wait"),
            }
        )
        observed_summary(nodes["wait"], observations)
        prior = nodes["chol_cov"]["distribution"]
        assert prior["family"] == "LKJCholeskyCov"
        assert [param["expression"] for param in prior["parameters"]] == [
            "2",
            "2",
            "HalfCauchy(beta=2)",
        ]
        assert nodes["chol"]["formula"] == "expand_packed_triangular(2, chol_cov)"
        effects = nodes["ab_cafe"]
        assert effects["dims"] == ["café", "coefficient"] and effects["shape"] == [2, 2]
        assert effects["distribution"]["family"] == "MvNormal"
        assert [param["expression"] for param in effects["distribution"]["parameters"]] == [
            "ab",
            "chol @ transpose(chol)",
        ]
        assert nodes["wait"]["distribution"]["parameters"][0]["expression"] == (
            "ab_cafe[:, 0][cafe_idx] + ab_cafe[:, 1][cafe_idx] * afternoon"
        )
        verified("Follow the LKJ prior chol_cov through chol and ab_cafe into wait.")
        _, means = relationship("wait")
        assert means["axes"][0]["values"] == [0, 1]
        assert means["groups"]["values"] == ["Harbor", "Market"]
        if idata is None:
            assert not means["sources"]
        else:
            saved = idata.posterior["ab_cafe"]
            assert saved.dims == ("chain", "draw", "coefficient", "café")
            expected = np.stack(
                [
                    saved.sel(coefficient="Intercept").values[0],
                    saved.sum("coefficient").values[0],
                ],
                axis=-1,
            )
            np.testing.assert_allclose(means["sources"]["posterior"]["values"], expected)
            verified(
                "Open the mean relationship on wait. The retained draw gives Harbor means of "
                "4.5 in the morning (0) and 3.25 in the afternoon (1). Market's are 8.5 and 10.75."
            )
    elif key == "spatial-tool-counts":
        edge_set(
            {(name, "g") for name in ("Dmatsq", "etasq", "rhosq")}
            | {(name, "log_rate") for name in ("g", "a", "bp", "logpop", "society_idx")}
            | {("log_rate", "total_tools")}
        )
        observed_summary(nodes["total_tools"], observations)
        assert nodes["total_tools"]["distribution"]["family"] == "Poisson"
        assert (
            nodes["total_tools"]["distribution"]["parameters"][0]["expression"] == "exp(log_rate)"
        )
        g = nodes["g"]
        assert g["distribution"]["family"] == "MvNormal"
        assert g["dims"] == ["society"] and g["shape"] == [3]
        assert g["distribution"]["parameters"][1]["expression"] == (
            "etasq * (exp(neg(rhosq) * Dmatsq) + 0.01 * eye(3))"
        )
        assert nodes["log_rate"]["formula"] == "(a + g[society_idx]) + bp * logpop"
        verified(
            "Open g to see the distance-based covariance. Follow g and society_idx into "
            "log_rate, then open total_tools for the Poisson likelihood and three recorded counts."
        )
        _, plot = relationship("log_rate")
        _, poisson = relationship("total_tools")
        groups = plot["groups"]
        assert groups == {"label": "society_idx", "values": ["Harbor", "Reef", "Atoll"]}
        assert plot["axes"][0]["label"] == "logpop"
        if idata is None:
            assert not plot["sources"] and not poisson["sources"]
        else:
            saved = idata.posterior
            draw_histogram(draws("g", "posterior"), saved["g"], limit, "society")
            grid = np.asarray(plot["axes"][0]["values"])
            a, bp = saved["a"].values.reshape(-1, 1, 1), saved["bp"].values.reshape(-1, 1, 1)
            effects = saved["g"].sel(society=groups["values"]).values[0]
            expected = a + effects[..., None] + bp * grid
            np.testing.assert_allclose(plot["sources"]["posterior"]["values"], expected)
            np.testing.assert_allclose(poisson["sources"]["posterior"]["values"], np.exp(expected))
            verified(
                "Open the relationship on log_rate and choose Reef. At logpop 1.5 the two "
                "joint draws give log rates 1.875 and 2.575. Try Harbor and Atoll to compare "
                "their indexed effects. The Poisson mean on total_tools uses exp(log_rate)."
            )
    elif key == "marginal-gp-regression":
        edge_set({(name, "y") for name in ("X", "ell", "eta", "sigma")})
        assert set(nodes) == {"X", "ell", "eta", "sigma", "y"}
        observed_summary(nodes["y"], observations)
        distribution = nodes["y"]["distribution"]
        assert distribution["family"] == "MvNormal"
        assert "integrates out the training function" in distribution["explanation"]
        assert [param["expression"] for param in distribution["parameters"]] == [
            "0",
            "eta ** 2 * Matern52(X, ell) + (sigma ** 2 + 1e-06) * eye(rows(X))",
        ]
        assert idata is None
        verified(
            "Open y. Follow ell and eta into the Matérn 5/2 covariance and sigma into its "
            "diagonal noise term. The training function is integrated into the likelihood "
            "covariance. Compare this with the selectable g in Spatial tool counts."
        )
    elif key == "black-box-likelihood":
        edge_set({("m", "likelihood"), ("c", "likelihood")})
        observed_summary(nodes["likelihood"], observations)
        distribution = nodes["likelihood"]["distribution"]
        assert distribution["family"] == "CustomDist"
        assert "custom log-likelihood calculation is unavailable" in distribution["explanation"]
        assert idata is None
        for name in ("m", "c"):
            assert nodes[name]["distribution"]["family"] == "Uniform"
            assert nodes[name]["chart"]["kind"] == "density"
        verified(
            "Open likelihood to see its observed summary and CustomDist inputs. "
            "Open m and c for the model's Uniform prior densities."
        )
        results.append(("unsupported", "The custom log-likelihood calculation is unavailable."))
    elif key == "lotka-volterra":
        edge_set(
            {(name, "trajectory") for name in ("alpha", "beta", "gamma", "delta", "xto", "yto")}
            | {("trajectory", "Y_obs"), ("sigma", "Y_obs")}
        )
        observed_summary(nodes["Y_obs"], observations)
        trajectory = nodes["trajectory"]
        assert trajectory["dims"] == nodes["Y_obs"]["dims"] == ["time", "species"]
        assert trajectory["shape"] == [4, 2]
        assert trajectory["formula"] == (
            "DifferentialEquation([xto, yto], [alpha, beta, gamma, delta])"
        )
        distribution = nodes["Y_obs"]["distribution"]
        assert distribution["family"] == "Normal"
        assert [p["expression"] for p in distribution["parameters"]] == ["trajectory", "sigma"]
        verified(
            "Open Y_obs for the time-by-species observations and the Normal mean. Open "
            "trajectory and follow both initial populations and the four rates into the solver."
        )
        if idata is None:
            assert "draws" not in payload
        else:
            saved = idata.posterior["trajectory"].sortby("time")
            group = draws("trajectory", "posterior")
            options = group["time"]
            time = options["choices"][options["default"]]
            np.testing.assert_array_equal(time["x"], saved["time"])
            assert time["scale"] == "numeric"
            assert group["axes"][1]["labels"] == list(saved["species"].values)
            for index, species in enumerate(group["axes"][1]["labels"]):
                expected = saved.sel(species=species).isel(chain=0).transpose("time", "draw")
                np.testing.assert_array_equal(
                    [group["values"][row * 2 + index] for row in time["rows"]], expected
                )
            verified(
                "Open trajectory to see Hare and Lynx together and toggle either species. "
                "Each line shows a supplied posterior trajectory in chronological order."
            )
        recorded = nodes["Y_obs"]["time_values"]
        time = recorded["time"]["choices"][recorded["time"]["default"]]
        np.testing.assert_array_equal(time["x"], [0, 0.5, 1.25, 2])
        np.testing.assert_array_equal(np.array(recorded["values"]).reshape(4, 2), observations)
    else:
        edge_set(
            {
                ("step_size", "volatility"),
                ("nu", "returns"),
                ("volatility", "returns"),
                ("volatility", "exp_volatility"),
            }
        )
        assert nodes["volatility"]["distribution"]["family"] in {"RandomWalk", "GaussianRandomWalk"}
        assert nodes["returns"]["distribution"]["family"] == "StudentT"
        assert nodes["volatility"]["dims"] == nodes["returns"]["dims"] == ["time"]
        assert nodes["volatility"]["shape"] == [len(observations)]
        draw_histogram(draws("volatility", "prior"), idata.prior["volatility"], limit, "time")
        draw_histogram(
            draws("exp_volatility", "prior"), idata.prior["exp_volatility"], limit, "time"
        )
        np.testing.assert_allclose(
            draws("exp_volatility", "prior")["values"],
            np.exp(draws("volatility", "prior")["values"]),
        )
        observed_summary(nodes["returns"], observations)
        recorded = nodes["returns"]["time_values"]
        np.testing.assert_array_equal(np.array(recorded["values"]).ravel(), observations)
        assert not relationships.get("targets")
        verified(
            "Open volatility for prior log-volatility paths, then open "
            "exp_volatility for those same draws on the Student-t scale. Each line is "
            "one draw across all dates. Open returns for the observed series and likelihood."
        )
        parameters = nodes["volatility"]["distribution"]["parameters"]
        assert [(parameter["name"], parameter["expression"]) for parameter in parameters] == [
            ("Initial value", "Normal(mu=0, sigma=100)"),
            ("Increment", "Normal(mu=0.0, sigma=step_size)"),
            ("Length", str(len(observations))),
        ]
        assert all("note" not in parameter for parameter in parameters)
        verified("Read the initial value distribution, increment distribution, and walk length.")
        _, _, scale = nodes["returns"]["distribution"]["parameters"]
        log_volatility = {"op": "ref", "id": node_id("volatility")}
        precision = {
            "op": "exp",
            "args": [{"op": "mul", "args": [{"op": "literal", "text": "-2"}, log_volatility]}],
        }
        assert scale["name"] == "sigma"
        assert "note" not in scale
        assert scale["tree"] == {
            "op": "mul",
            "args": [
                {
                    "op": "pow",
                    "args": [{"op": "abs", "args": [precision]}, {"op": "literal", "text": "-0.5"}],
                },
                {"op": "sign", "args": [precision]},
            ],
        }
        verified("On returns, the Student-t scale sigma shows the conversion from model precision.")
    return results
