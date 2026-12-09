"""Source references and data provenance for the gallery index."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import models


@dataclass(frozen=True)
class Entry:
    title: str
    build: Callable
    source: str
    citation: str
    data: str
    known_draws: Callable | None = None


LINEAR_URL = (
    "https://www.pymc.io/projects/docs/en/v5.23.0/learn/core_notebooks/"
    "GLM_linear.html#estimating-the-model"
)
LINEAR_CITATION = "PyMC v5.23.0 · GLM: Linear regression · Estimating the model · Thomas Wiecki"
LINEAR_DATA = "The tutorial's 200 simulated observations (seed 8927, normal noise SD 0.5)."
FOREST_URL = (
    "https://www.pymc.io/projects/examples/en/latest/mixture_models/"
    "dirichlet_mixture_of_multinomials.html"
)
FOREST_CITATION = "PyMC Examples · Dirichlet mixtures of multinomials · October 5, 2023 revision"
FOREST_DATA = (
    "PyMC 5 adaptation with the tutorial priors and synthetic counts for two forests and three "
    "species. The species dimension is named species."
)

ENTRIES = {
    "linear-regression": Entry(
        "Linear regression",
        models.linear_regression,
        LINEAR_URL,
        LINEAR_CITATION,
        LINEAR_DATA + " Uses the original NumPy predictor.",
    ),
    "linear-regression-data": Entry(
        "Linear regression with a named predictor",
        partial(models.linear_regression, named_predictor=True),
        LINEAR_URL,
        LINEAR_CITATION,
        LINEAR_DATA + " Adaptation using pm.Data for x.",
    ),
    "radon": Entry(
        "Multilevel radon regression",
        models.radon,
        "https://www.pymc.io/projects/examples/en/stable/generalized_linear_models/"
        "multilevel_modeling.html",
        "PyMC Examples 2026.02.0 · Multilevel Modeling · Varying intercepts",
        "Synthetic log-radon (seed 8927) for 14, 24, 30, and 28 homes by county. "
        "Half of each county's measurements are from the basement. "
        "County intercepts are 0.3, 0.8, 1.25, and 1.7. "
        "The simulated floor effect is −0.6 and the normal noise SD is 0.4.",
    ),
    "coal-disasters": Entry(
        "Coal mine disasters",
        models.coal_disasters,
        "https://www.pymc.io/projects/docs/en/v5.16.1/learn/core_notebooks/"
        "pymc_overview.html#case-study-2-coal-mining-disasters",
        "PyMC v5.16.1 · Introductory Overview · Coal mining disasters",
        "Jarrett’s UK annual counts from the tutorial (1851–1961). "
        "A NumPy mask preserves the two missing years.",
    ),
    "stochastic-volatility": Entry(
        "Stochastic volatility",
        models.stochastic_volatility,
        "https://www.pymc.io/projects/examples/en/stable/time_series/stochastic_volatility.html",
        "PyMC Examples 2026.02.0 · Stochastic Volatility · Build Model",
        "28 synthetic daily returns (seed 8927) starting May 5, 2008. "
        "A normal random walk with step SD 0.08 sets the log scale of Student-t noise "
        "with 8 degrees of freedom and baseline scale 0.01. The report names "
        "exp_volatility to show the Student-t scale separately from log-volatility.",
    ),
    "zero-inflated-poisson": Entry(
        "Zero-inflated Poisson",
        models.zero_inflated_poisson,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_11.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 11 · Model m11_4 (Code 11.22)",
        "PyMC 5 adaptation with the original priors and inline sigmoid and exponential. "
        "Eight synthetic counts include three recorded zeros.",
    ),
    "censored-normal": Entry(
        "Censored Normal",
        models.censored_normal,
        "https://www.pymc.io/projects/examples/en/latest/survival_analysis/"
        "censored_data.html#model-2-unimputed-censored-model-of-censored-data",
        "PyMC Examples · Censored Data Models · Model 2 · April 25, 2026 revision",
        "PyMC 5 adaptation with four synthetic recorded values (−1, −1, 0.3, 1) "
        "and censoring bounds −1 and 1. The prior scales follow the tutorial's bound spacing.",
    ),
    "forest-counts-explicit": Entry(
        "Forest counts with explicit probabilities",
        models.forest_counts,
        FOREST_URL + "#dirichlet-multinomial-model-explicit-mixture",
        FOREST_CITATION + " · Explicit mixture",
        FOREST_DATA,
        models.forest_draws,
    ),
    "forest-counts-marginalized": Entry(
        "Marginalized forest counts",
        partial(models.forest_counts, marginalized=True),
        FOREST_URL + "#dirichlet-multinomial-model-marginalized",
        FOREST_CITATION + " · Marginalized",
        FOREST_DATA,
    ),
    "ordinal-trolley": Entry(
        "Ordinal trolley responses",
        models.ordinal_trolley,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_11.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 11 · Model m11_2 (Code 11.13)",
        "PyMC 5 adaptation with three synthetic survey responses. Uses fixed increasing initial "
        "cutpoints and names the predictor phi, the cumulative probabilities p_cum, and the "
        "category probabilities p. Response labels 1–7 map to Categorical indices 0–6.",
        models.trolley_draws,
    ),
    "measurement-error": Entry(
        "Measurement error in marriage and divorce rates",
        models.measurement_error,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_14.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 14 · Model m_14_2 (Code 14.5)",
        "PyMC 5 adaptation with the original priors and both measurement likelihoods. "
        "Uses synthetic values for three regions and names age, both standard error vectors, "
        "and the region dimension. As in the original, both latent vectors start at the "
        "recorded values for fitting.",
        models.measurement_draws,
    ),
    "cafe-waiting-times": Entry(
        "Café waiting times",
        models.cafe_waiting_times,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_13.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 13 · Model m_13_1 (Code 13.12)",
        "PyMC 5 adaptation with eight synthetic visits across two cafés. Names the café, "
        "coefficient, and visit axes and saves the expanded Cholesky factor as chol. "
        "Computes the original standard deviations and correlation from the Cholesky rows.",
        models.cafe_draws,
    ),
    "spatial-tool-counts": Entry(
        "Spatial tool counts",
        models.spatial_tool_counts,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_13.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 13 · Centered model m_13_7",
        "PyMC 5 adaptation with the original priors and squared-distance covariance. "
        "Uses three synthetic island societies, names the distance matrix and predictor inputs, "
        "and saves the original Poisson log rate as log_rate. The counts and supplied draws "
        "serve as separate numerical fixtures.",
        models.spatial_draws,
    ),
    "marginal-gp-regression": Entry(
        "Marginal Gaussian process regression",
        models.marginal_gp_regression,
        "https://www.pymc.io/projects/examples/en/latest/gaussian_processes/GP-Marginal.html"
        "#example-regression-with-white-gaussian-noise",
        "PyMC Examples · Marginal Likelihood Implementation · Regression with white, Gaussian "
        "noise · July 2023 PyMC 5 revision",
        "PyMC 5 adaptation with the tutorial's Matérn 5/2 kernel, white observation noise and "
        "priors. Names the training inputs X and uses four synthetic observations. "
        "Shows the training likelihood before the tutorial adds its predictive conditional.",
    ),
    "black-box-likelihood": Entry(
        "Black-box likelihood",
        models.black_box_likelihood,
        "https://www.pymc.io/projects/examples/en/latest/howto/"
        "blackbox_external_likelihood_numpy.html#model-definition",
        "PyMC Examples · Using a black box likelihood function · No-gradient model definition · "
        "March 2024 revision",
        "PyMC 5 adaptation with the tutorial's Uniform priors, no-gradient NumPy log likelihood, "
        "and ten simulated measurements (seed 716743).",
    ),
    "lotka-volterra": Entry(
        "Lotka–Volterra predator–prey model",
        models.lotka_volterra,
        "https://www.pymc.io/projects/examples/en/latest/ode_models/"
        "ODE_Lotka_Volterra_multiple_ways.html#pymc-ode-module",
        "PyMC Examples · ODE Lotka-Volterra With Bayesian Inference in Multiple Ways · "
        "PyMC ODE Module · March 2023 revision",
        "PyMC 5 adaptation using DifferentialEquation with four rates and two initial states. "
        "Uses synthetic measurements at four times and centers the priors on synthetic inputs. "
        "Names the time and species dimensions and saves the solution as trajectory.",
        models.lotka_volterra_draws,
    ),
}
