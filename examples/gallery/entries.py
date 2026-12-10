"""Source references and data provenance for the gallery index."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from examples import (
    fitted_regression,
    hierarchical_regression,
    linear_regression,
    relationship_regression,
    time_series,
)

from . import models


@dataclass(frozen=True)
class Entry:
    title: str
    build: Callable
    source: str
    citation: str
    data: str
    known_draws: Callable | None = None
    walkthrough: str = field(kw_only=True)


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
    "PyMC 6 adaptation with the tutorial priors and synthetic counts for two forests and three "
    "species. The species dimension is named species."
)

ENTRIES = {
    "linear-regression": Entry(
        "Linear regression",
        models.linear_regression,
        LINEAR_URL,
        LINEAR_CITATION,
        LINEAR_DATA + " Uses the original NumPy predictor.",
        walkthrough=(
            "Open slope to compare prior and posterior draws. Open y for the observed histogram "
            "and the mean relationship over the fixed NumPy predictor, labeled Predictor."
        ),
    ),
    "linear-regression-data": Entry(
        "Linear regression with a named predictor",
        partial(models.linear_regression, named_predictor=True),
        LINEAR_URL,
        LINEAR_CITATION,
        LINEAR_DATA + " Adaptation using pm.Data for x.",
        walkthrough=(
            "Open y and its mean relationship to switch between prior and posterior lines and show "
            "observed points. Follow the named x node into y."
        ),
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
        walkthrough=(
            "Open alpha to compare county intercepts in the forest plot. Select a county, then "
            "open the mean relationship on y_like to compare floors and show predictive intervals. "
            "Open sigma_a and sd_y to see the Exponential prior scales."
        ),
    ),
    "coal-disasters": Entry(
        "Coal mine disasters",
        models.coal_disasters,
        "https://www.pymc.io/projects/docs/en/v5.16.1/learn/core_notebooks/"
        "pymc_overview.html#case-study-2-coal-mining-disasters",
        "PyMC v5.16.1 · Introductory Overview · Coal mining disasters",
        "Jarrett’s UK annual counts from the tutorial (1851–1961). "
        "A NumPy mask preserves the two missing years.",
        walkthrough=(
            "Open switchpoint for the prior over 1851–1961 and early_rate or late_rate for the "
            "Exponential scales. Open disasters to see how recorded and missing counts fit "
            "together, and disasters_observed to see the gaps in 1890 and 1934."
        ),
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
        walkthrough=(
            "Compare the prior paths on volatility and exp_volatility. Open returns to see the "
            "recorded series and how log-volatility sets the Student-t scale. Open step_size "
            "and nu for their Exponential prior scales."
        ),
    ),
    "zero-inflated-poisson": Entry(
        "Zero-inflated Poisson",
        models.zero_inflated_poisson,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_11.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 11 · Model m11_4 (Code 11.22)",
        "PyMC 6 adaptation with the original priors and inline sigmoid and exponential. "
        "Eight synthetic counts include three recorded zeros.",
        walkthrough=(
            "Open y_obs to see the structural zero and how a Poisson draw can also produce zero. "
            "Trace the component weights and rate back to ap and al."
        ),
    ),
    "censored-normal": Entry(
        "Censored Normal",
        models.censored_normal,
        "https://www.pymc.io/projects/examples/en/latest/survival_analysis/"
        "censored_data.html#model-2-unimputed-censored-model-of-censored-data",
        "PyMC Examples · Censored Data Models · Model 2 · April 25, 2026 revision",
        "PyMC 6 adaptation with four synthetic recorded values (−1, −1, 0.3, 1) "
        "and censoring bounds −1 and 1. The prior scales follow the tutorial's bound spacing.",
        walkthrough=(
            "Open obs to see the base Normal, recording bounds, and the number of readings at each "
            "bound."
        ),
    ),
    "forest-counts-explicit": Entry(
        "Forest counts with explicit probabilities",
        models.forest_counts,
        FOREST_URL + "#dirichlet-multinomial-model-explicit-mixture",
        FOREST_CITATION + " · Explicit mixture",
        FOREST_DATA,
        models.forest_draws,
        walkthrough=(
            "Open counts for observed species totals. Open p for side-by-side probability bars. "
            "Try Draw 2, select the South / oak bar for its histogram, or open Exact values."
        ),
    ),
    "forest-counts-marginalized": Entry(
        "Marginalized forest counts",
        partial(models.forest_counts, marginalized=True),
        FOREST_URL + "#dirichlet-multinomial-model-marginalized",
        FOREST_CITATION + " · Marginalized",
        FOREST_DATA,
        walkthrough=(
            "Open counts for observed species totals and trace the Dirichlet-multinomial "
            "concentration back to frac and conc."
        ),
    ),
    "ordinal-trolley": Entry(
        "Ordinal trolley responses",
        models.ordinal_trolley,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_11.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 11 · Model m11_2 (Code 11.13)",
        "PyMC 6 adaptation with three synthetic survey responses. Uses fixed increasing initial "
        "cutpoints and names the predictor phi, the cumulative probabilities p_cum, and the "
        "category probabilities p. Response labels 1–7 map to Categorical indices 0–6.",
        models.trolley_draws,
        walkthrough=(
            "In After fitting, open phi and change intention to see how action affects the "
            "predictor at contact = 0. Open p to compare all three scenarios across seven "
            "responses for one draw. Open resp_obs to see the likelihood indices. "
            "In Before fitting, open a to see how the ordered cutpoints constrain the prior."
        ),
    ),
    "measurement-error": Entry(
        "Measurement error in marriage and divorce rates",
        models.measurement_error,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_14.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 14 · Model m_14_2 (Code 14.5)",
        "PyMC 6 adaptation with the original priors and both measurement likelihoods. "
        "Uses synthetic values for three regions and names age, both standard error vectors, "
        "and the region dimension. As in the original, both latent vectors start at the "
        "recorded values for fitting.",
        models.measurement_draws,
        walkthrough=(
            "Open mar_est to compare the three latent values from one draw and see its Flat "
            "prior. Open mar_obs or div_obs for measurements with standard-error bars and latent "
            "estimates across regions. Choose Central for exact values."
        ),
    ),
    "cafe-waiting-times": Entry(
        "Café waiting times",
        models.cafe_waiting_times,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_13.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 13 · Model m_13_1 (Code 13.12)",
        "PyMC 6 adaptation with eight synthetic visits across two cafés. Names the café, "
        "coefficient, and visit axes and saves the expanded Cholesky factor as chol. "
        "Computes the original standard deviations and correlation from the Cholesky rows.",
        models.cafe_draws,
        walkthrough=(
            "Open cafe_idx and select Market in Observations by group. Open the mean "
            "relationship on wait to compare Market’s morning and afternoon waiting times. "
            "Open ab_cafe for separate intercept and afternoon slope panels."
        ),
    ),
    "spatial-tool-counts": Entry(
        "Spatial tool counts",
        models.spatial_tool_counts,
        "https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/"
        "blob/079b0d7a7c0c943d1f53c1559b519589daaa4dc5/Chp_13.ipynb",
        "Statistical Rethinking with Python and PyMC3 · Chapter 13 · Centered model m_13_7",
        "PyMC 6 adaptation with the original priors and squared-distance covariance. "
        "Uses three synthetic island societies, names the distance matrix and predictor inputs, "
        "and saves the original Poisson log rate as log_rate. The counts and supplied draws "
        "serve as separate numerical fixtures.",
        models.spatial_draws,
        walkthrough=(
            "Open g to see the distance-based covariance. Open log_rate and choose Reef, then open "
            "total_tools to see how the log rate becomes the Poisson mean."
        ),
    ),
    "marginal-gp-regression": Entry(
        "Marginal Gaussian process regression",
        models.marginal_gp_regression,
        "https://www.pymc.io/projects/examples/en/latest/gaussian_processes/GP-Marginal.html"
        "#example-regression-with-white-gaussian-noise",
        "PyMC Examples · Marginal Likelihood Implementation · Regression with white, Gaussian "
        "noise · July 2023 PyMC 5 revision",
        "PyMC 6 adaptation with the tutorial's Matérn 5/2 kernel, white observation noise and "
        "priors. Names the training inputs X and uses four synthetic observations. "
        "Shows the training likelihood before the tutorial adds its predictive conditional.",
        walkthrough=(
            "Open y to see the Matérn 5/2 covariance with observation noise on the diagonal. The "
            "likelihood integrates out the training function. Open ell for the Gamma prior's "
            "shape and scale."
        ),
    ),
    "black-box-likelihood": Entry(
        "Black-box likelihood",
        models.black_box_likelihood,
        "https://www.pymc.io/projects/examples/en/latest/howto/"
        "blackbox_external_likelihood_numpy.html#model-definition",
        "PyMC Examples · Using a black box likelihood function · No-gradient model definition · "
        "March 2024 revision",
        "PyMC 6 adaptation with the tutorial's Uniform priors, no-gradient NumPy log likelihood, "
        "and ten simulated measurements (seed 716743).",
        walkthrough=(
            "Open likelihood to see its observations and inputs. The custom calculation is "
            "unavailable. Open m and c for their Uniform prior densities."
        ),
    ),
    "lotka-volterra": Entry(
        "Lotka–Volterra predator–prey model",
        models.lotka_volterra,
        "https://www.pymc.io/projects/examples/en/latest/ode_models/"
        "ODE_Lotka_Volterra_multiple_ways.html#pymc-ode-module",
        "PyMC Examples · ODE Lotka-Volterra With Bayesian Inference in Multiple Ways · "
        "PyMC ODE Module · March 2023 revision",
        "PyMC 6 adaptation using DifferentialEquation with four rates and two initial states. "
        "Uses synthetic measurements at four times and centers the priors on synthetic inputs. "
        "Names the time and species dimensions and saves the solution as trajectory.",
        models.lotka_volterra_draws,
        walkthrough=(
            "Open Y_obs for recorded measurements and trajectory for supplied solver paths. Toggle "
            "Hare or Lynx to follow one species."
        ),
    ),
}


@dataclass(frozen=True)
class Feature:
    title: str
    write: Callable
    data: str
    draws: str
    walkthrough: str


FEATURES = {
    "linear_regression": Feature(
        "Linear regression before fitting",
        linear_regression.write_report,
        "Six synthetic predictor and response pairs.",
        "Model only.",
        "Follow beta → mu → y. Open beta for its model prior and y for the recorded responses.",
    ),
    "hierarchical_model": Feature(
        "Hierarchical logistic regression",
        hierarchical_regression.write_report,
        "Thirty synthetic binary outcomes across three groups.",
        "Model only.",
        "Open group_index for observation counts by group. Follow probability and observed to "
        "see how group membership determines each row's probability. Open penalty for its "
        "log-probability contribution.",
    ),
    "fitted_regression": Feature(
        "Two-feature regression",
        fitted_regression.write_report,
        "Thirty synthetic responses with length and width predictors.",
        "Short seeded prior and posterior runs.",
        "Open beta to compare the length and width intervals. Select width to see its draws, "
        "then switch to Before fitting for the shared prior. Open mu to switch between a surface "
        "and a two-dimensional slice.",
    ),
    "linear_relationships": Feature(
        "Linear relationships",
        lambda path: relationship_regression.write_report(
            relationship_regression.linear_model(), path
        ),
        "Thirty synthetic responses over a single numeric predictor.",
        "Short seeded prior, posterior, and posterior predictive runs.",
        "Open mu for its relationship lines, then expand the inline mean on y to compare them. "
        "Open x_squared for a curve computed from the predictor alone.",
    ),
    "grouped_relationships": Feature(
        "Grouped logistic relationships",
        lambda path: relationship_regression.write_report(
            relationship_regression.grouped_model(), path
        ),
        "Seventy-two synthetic binary outcomes across three groups.",
        "Short seeded prior, posterior, and posterior predictive runs.",
        "Open log_odds and probability. Change groups to see how the same predictor relates "
        "to each group’s outcomes.",
    ),
    "fractional_years": Feature(
        "Fractional years",
        time_series.write_report,
        "Three irregularly spaced synthetic measurements at each of two sites.",
        "Two supplied synthetic trajectories.",
        "Open level for the supplied North and South paths. Open reading for the observations "
        "at the same fractional years.",
    ),
}
