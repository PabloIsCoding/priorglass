# Roadmap

Milestones 1–5 are implemented. The relationship inspector evaluates supported PyTensor expressions over predictor grids.

## 1. Export one model end to end

Use a tiny linear regression as the first fixture. Give it a data container `x`, free variables `alpha`, `beta` and `sigma`, a named deterministic `mu = alpha + beta * x`, and an observed Normal variable `y` with mean `mu` and scale `sigma`.

- The exporter derives directed dependencies from PyMC's model graph and keeps stable IDs separate from the original variable names.
- The inspector shows distribution families and their parameters, simple symbolic expressions, shapes, dimension names, and summaries of data and observations.
- The report packages [Cytoscape.js](https://js.cytoscape.org/) for layout, pan, zoom and node selection. [Plotly.js](https://plotly.com/javascript/getting-started/) renders charts for supported scalar priors and histograms of observations.

**Acceptance check.** From an installed wheel, export the fixture before sampling and move the HTML to an empty directory. Open it from disk with the network disabled. Follow `beta → mu → y`. Click `mu` to read the regression formula and `y` to inspect its histogram, summary statistics, and Normal likelihood. Verify that dismissing the popup returns to the graph.

## 2. Show distributions and observations

Root variables show model density or probability mass before fitting, with shared or coordinate-specific marginal plots for arrays. For parameters that depend on other variables, the inspector shows the symbolic parameterization.

The exporter accepts optional ArviZ `InferenceData` for prior and posterior draws. The inspector labels each source and exposes coordinate selectors for arrays. The [fitted regression example](examples/fitted_regression.py) writes both reports with a configurable draw limit.

**Acceptance check.** Export the same model with and without draws. Its graph and symbolic likelihood appear in both files. The fitted export also shows a labeled posterior for `beta`. Verify the observation summary against the fixture and the plotted draws against the selected coordinate.

## 3. Broaden model coverage and test the artifact

The tests cover a hierarchical Bernoulli model with vector-valued group effects, named coordinates, a potential, and a custom distribution. They assert node identity and dependency direction from the exported graph data. The inspector renders group indexing and sums and identifies unsupported formula operations alongside the affected node.

CI opens a report from the installed wheel in offline Chromium and checks graph clicks, keyboard access, literal variable names, and a large observed array. The test prints the report size and load time. In a local run, the 100,000-observation report was 1,811,603 bytes and loaded in 731 ms.

## 4. Typeset the model in the inspector

Clicking a deterministic node should reveal an equation such as `μ = α + βx`. Clicking an observed Normal node should show the model statement with its mean and scale identified. Put equations in the existing formula and distribution sections. Keep the graph canvas and the observed histogram and statistics in their current positions.

Use native MathML. The required notation fits the browser’s built-in math layout, which works in a single HTML file without a typesetting bundle or downloaded fonts. Keep a keyboard-accessible plain-text form with the exact PyMC names, also available for copying and as a rendering fallback. [MathML browser support](https://developer.mozilla.org/en-US/docs/Web/MathML/Reference/Element/math)

- Refactor the Python expression visitor to return structured operations with ordered operands, constants, and references by node ID. Derive the existing text and the mathematical notation from the same structure. Carry axes, slices, shape-sensitive operations and sum dtype overrides through the conversion. Preserve parentheses and distinguish elementwise products from dot products.
- Cover the operations already rendered in text, plus the matrix–vector product in the existing two-feature regression example. Render a potential as its contribution to log probability. For known distributions use a model statement with named parameters, e.g. `Normal(μ = …, σ = …)`. For unfamiliar operator signatures retain the family and positional parameter details. Show the existing limitation message at the affected expression.
- Use Greek glyphs for unambiguous conventional names such as `alpha` and `beta`. Keep other identifiers literal, including model prefixes and underscores. Resolve display-name collisions by showing the original names. Construct MathML elements from a fixed vocabulary and insert user names as text nodes.

**Acceptance.** From an installed wheel, open the scalar, matrix and hierarchical regression reports offline. Verify grouping in a fraction and a power, indexing, the matrix product, a sum with axis and dtype, a likelihood and a potential. Check that unusual names remain literal and distinguishable, long equations fit or scroll inside the inspector, and the text form is accessible by keyboard. An unsupported operation should leave the rest of the report usable.

## 5. Explore functions inside a model

Click `mu` in the one-predictor regression report and open **Relationship** to see how its value changes with `x`. Each faint line uses one joint draw of the intercept and slope. Switch between prior and posterior with the same axis ranges. In the two-feature example the axes are `length` and `width`, and the height is `mu`. In a logit model, inspecting the linear predictor shows log-odds and inspecting the inverse link shows probability.

### Find the local calculation

- Start at a named deterministic or at a supported distribution parameter, including an inline expression such as `pm.Normal("y", mu=a+b*x, …)`. Inspect the local ancestors even when the rest of the model contains unsupported operations. Follow deterministic intermediates and stop at random variables, constants and data. For a named parameter expression, reuse its relationship from the likelihood inspector. Label each plot with its actual target, e.g. `y · μ` or `y · p`.
- First support scalar output at each predictor setting, pointwise arithmetic, powers, log, exp, sigmoid, and affine matrix–vector products. Include simple calculations such as `x²` and interactions such as `x1*x2`. Two inputs give a plane only for an affine function. A sigmoid of a plane gives a curved probability surface. Treat reductions across observations and unknown operations as ineligible unless their meaning on the grid is implemented.
- Infer predictor axes from one or two numeric data inputs or the feature columns of a two-column design matrix. Identify the observation and feature axes by dimensions and validated shapes. Match coefficients to the feature coordinates. A group index selects a group-specific coefficient. Expose that group as a discrete selector. A row ID does not define a continuous predictor.
- Provide an optional per-target export override specifying axes by PyMC variable name and optional feature coordinate, plus numeric ranges and fixed inputs. Resolve those names to node IDs during export. This enables functions of latent inputs and slices of larger expressions. For more than two candidate axes or an ambiguous role, require explicit axis choices and values for the remaining predictors. Label every fixed value. Default numeric ranges come from finite predictor values. Label the rectangular two-input grid as a model evaluation over marginal ranges, since some predictor combinations may be unobserved. Use distinct settings for discrete axes and collapse constant axes.

### What a draw means

| Available input | Inspector behavior |
| --- | --- |
| All other operands fixed | Show one **Model function** immediately, including before fitting. |
| Uncertain operands with joint draws in `idata.prior` or `idata.posterior` | Show **Prior functions** or **Posterior functions**. Default to posterior when both are supplied. Without the necessary draws, show the equation and identify the missing inputs. The example should collect prior draws before fitting to demonstrate prior lines. |
| Replicated outcomes in `prior_predictive` or `posterior_predictive` | Offer a separately labeled **Predictive outcomes** layer for supported likelihoods at matching predictor rows. For continuous outcomes use pointwise predictive intervals, and for Bernoulli outcomes show the replicated fraction of ones at a setting. This layer requires explicit inclusion of row-level predictor locations at export. |

For `y ~ Normal(μ(x), σ)`, the regression lines show uncertainty in `μ(x)`. A new observation also varies with `σ`. For Bernoulli regression the smooth curve is a probability, while a single replicated outcome is zero or one. A function inside a larger graph can be plotted even when no outcome is attached. [PyMC forward sampling](https://www.pymc.io/projects/docs/en/v5.23.0/api/generated/pymc.sample_posterior_predictive.html)

### Evaluation and display

- Compute grids in Python from the recognized expression and fixed or sampled operands. For each source select a bounded, reproducible set of **joint** `(chain, draw)` coordinates from the original dataset, matching by labels across every required parameter. Reuse each tuple across the entire grid. Recompute any predictor-dependent intermediates. Independent marginal histograms and stored deterministic draws at training rows cannot supply new grid values. Keep export free of implicit sampling or changes to the caller’s model or data.
- For one predictor, start with 81 grid positions and at most 40 translucent draw curves. For two continuous predictors, start with a 25 × 25 grid and up to eight actual draw surfaces. Display one surface at a time with a draw selector and a 2D slice control that can show all retained draws at the chosen second-axis value. The slice also works without WebGL. Use labeled points or per-category curves for discrete settings. Leave invalid function values as gaps. Show the source and retained draw count.
- Put the plot inside the inspector with an expand control for more space. Generate a single self-contained Plotly bundle with the existing trace types and `surface` for reports that use 3D. Keep the current Cartesian bundle for other reports. Test under the existing offline content security policy, including the 2D fallback. [Plotly 3.1.0 bundle contents](https://github.com/plotly/plotly.js/blob/v3.1.0/dist/README.md)
- Honor `max_draws` for all sample-based layers, including predictive outcomes. With `max_values=0`, require caller-specified domains for data axes and suppress data-derived overlays. Share grid values across targets that refer to the same relationship. Verify predictor rows against the inference dataset before attaching predictive outcomes, including coordinates and predictor values after a data update. Omit a layer when alignment cannot be established.

**Acceptance.** Produce offline example HTML for scalar linear, two-feature linear and grouped logistic regressions. Include a regression embedded in a larger graph, an inline likelihood parameter, and a fixed nonlinear function with no draws. Use known, deliberately correlated coefficient tuples to check the plotted numbers, including a plane corner and a probability-scale slice. Test permuted feature coordinates, missing draws, invalid domains and both export limits. In Chromium exercise source, draw and group selection, expansion, and the WebGL fallback. Record report size and load time for 2D-only and 3D exports. Each milestone’s handoff should link a local example report and name the nodes to open.

The installed-wheel Chromium check measured 1,836,598 bytes and 1,089 ms for its 2D curve fixture, and 5,614,614 bytes and 2,718 ms for its surface fixture.
