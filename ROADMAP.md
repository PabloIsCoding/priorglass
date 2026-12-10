# Roadmap

Milestones 1–28 are complete. The [offline gallery](README.md#offline-model-gallery) includes sixteen tutorial models and six feature examples built with PyMC 6.

The latest milestone shortens numeric literals in graph previews and inspector equations. [Milestone 28](#28-round-numbers-in-equations)

## Project history

| Milestone | What shipped and why |
| --- | --- |
| 1 · Offline graph | A single HTML file lets someone explore a PyMC model before fitting it. The graph fills the window, with variable details a click away so larger models have room. |
| 2 · Distributions and data | Root variables gained prior curves or probability masses. Observations and predictors gained histograms and descriptive statistics. Labeled prior and posterior draws make it clear which information comes from fitting. |
| 3 · Hierarchical models | Indexed group effects and sums made hierarchical formulas readable. Browser tests opened reports from an installed wheel with the network disabled to check the file a recipient actually gets. |
| 4 · Typeset equations | Native MathML made expressions such as indexed coefficients and matrix products easier to read offline. The plain-text version preserves the PyMC names for copying. |
| 5 · Relationships | Curves, surfaces, and slices show how a calculation inside a larger model responds to its inputs. Each sampled curve uses one joint parameter draw. A separate predictive layer shows how individual outcomes can vary. |
| 6 · Tutorial gallery | Five reports from four official PyMC examples checked coverage beyond our own fixtures. They exposed a missing endpoint in a discrete prior, which we fixed, and a missing relationship plot for the original regression’s unnamed predictor. |
| 7 · Groups, regression, and time | The radon inspector links county sample sizes, effects, and floor comparisons. The original regression shows prior and posterior lines for its unnamed predictor. Time paths and dated observations preserve the order of the volatility and coal series, including gaps in the coal record. |
| 8 · Graph layout | Dagre places variables in dependency order and routes long arrows between rows. The radon graph opens with all four previous crossings removed, so readers can follow the county effects into the likelihood before dragging a node. |
| 9 · Layout selection | The exporter scores candidate arrow paths and embeds the chosen layout in the report. In the coal model, this removes all three crossings so readers can trace both arrows from each input. The other four gallery reports retain zero crossings. |
| 10 · Posterior forest plots | Grouped coefficients open with medians and 94% HDIs from the full supplied posterior. In the radon report, readers can compare county intercepts on one scale and select a county to inspect its draws. |
| 11 · Graph previews | Readers can see priors, dimensions, and observed data directly on graph nodes. In radon, the graph shows how the four county intercepts share a conditional prior and how their posterior intervals differ after fitting. Large graphs draw previews as visible nodes become legible. |
| [12 · Before and after fitting](#12-switch-the-whole-graph-between-before-and-after-fitting) | One click switches the whole graph between fitting views in a single offline report. Readers can also switch one node to compare a selected coefficient’s prior and posterior in place. |
| [13 · Readable equations](#13-make-equations-readable-in-the-inspector) | The inspector widens so readers can see both coal disaster rates and the switchpoint condition together. On phones, long formulas wrap and distribution parameters can appear on separate lines, with subscripts where their names overlap model variables. |
| [14 · Zero-inflated and censored observations](#14-explain-zero-inflated-and-censored-observations) | Before fitting, readers can see both ways a zero arises in a zero-inflated Poisson model. For censored Normal observations, the inspector shows the base distribution, the recording bounds, and how many readings lie at each limit. |
| [15 · Category probabilities and counts](#15-trace-category-probabilities-and-counts) | Readers can compare the same observed species totals in the explicit and marginalized forest models. The trolley inspector maps survey responses 1–7 to likelihood indices 0–6 and shows all seven probabilities for a selected scenario and draw. |
| [16 · Measurement error and correlated group effects](#16-inspect-measurement-error-and-correlated-group-effects) | Readers can compare a region’s recorded measurement and standard error with its latent estimate from a selected draw. In the café report, they can trace the LKJ covariance prior to the paired intercept and slope that determine each café’s morning and afternoon means. |
| [17 · Explicit and marginalized Gaussian processes](#17-follow-explicit-and-marginalized-gaussian-processes) | In the spatial report, readers can select a society and trace its latent effect into the Poisson log rate. In the marginal regression, the likelihood equation shows how the training function contributes Matérn 5/2 covariance across observations and how measurement noise adds to the diagonal. |
| [18 · External likelihoods and ODE solvers](#18-inspect-models-with-external-likelihoods-and-ode-solvers) | Readers can inspect a black-box likelihood’s observations and trace its inputs to their priors before sampling. In the predator–prey report, they can trace six inputs through the ODE solver to the observation mean and select either species to inspect its supplied trajectories in time order. |
| [19 · Time on the horizontal axis](#19-put-time-on-the-horizontal-axis) | Reports recognize time coordinates, and authors can declare numeric times such as fractional years to preserve irregular spacing. Small sets of series open together so readers can compare paths, then hide individual series to follow one in detail. |
| [20 · Offline gallery](#20-organize-the-gallery-and-clean-up-old-reports) | One index links sixteen tutorial models and six feature examples, with a node to open in every report. Numerical checks run in pytest and rebuild metadata stays beside the gallery, so readers can share just the HTML. |
| Predator–prey prior plots | The exporter now handles the lower bound of a truncated Normal when choosing a plotting range. All six predator–prey parameter priors can be inspected before sampling. |
| [21 · Missing gallery details](#21-restore-missing-details-in-the-gallery) | The coal report shows both switchpoint bounds and how it restores missing counts. Named distribution parameters, café visit counts and a fitted trolley slice expose values already present in the models and draws. The inspectors explain where to find grouped and categorical results. |
| [22 · PyMC 6 migration](#22-migrate-the-exporter-to-pymc-6) | Modelers can export a PyMC 6.4 model before sampling or pass its sampled `xarray.DataTree` to the same API. All 22 rebuilt reports preserve the graph, model distributions, formulas and data summaries used to explain the model offline. |
| [23 · Selective sharing](#23-choose-what-goes-into-a-shared-report) | Authors can choose which draws, summaries, recorded values, predictive overlays and coordinate labels to share, then preview the contents and exact file size. The radon example shares county intervals and an observed histogram while keeping individual household readings out of the file. |
| [24 · Prior Glass](#24-rename-the-project-to-prior-glass) | The package, examples and reports now share the Prior Glass name. Modelers use `import priorglass as pg` to preview and export. Existing offline galleries can be rebuilt under the new name. |
| [25 · Small array comparisons](#25-compare-small-arrays-when-opening-a-variable) | Readers can compare a small array on first click and select a cell to inspect its draws. The forest model shows the full species mix for both forests in one retained draw, and the café model shows both coefficients for both cafés. |
| [26 · Plot selection](#26-choose-the-opening-plot-from-what-the-values-represent) | Model operators and coordinate roles determine the opening plot. Readers can compare category probabilities across forests in one draw, inspect regional measurements with their errors, and see a verified model function before sampling. |
| [27 · Forecast equations](#27-recover-the-missing-forecast-equations) | Readers can inspect prior bounds that depend on model inputs, inverse CDF transforms, cumulative operations, and longer deterministic equations. |
| [28 · Rounded equations](#28-round-numbers-in-equations) | Graph previews and inspectors show long floating-point values to four significant digits. Shorter equations leave more room for the graph, and readers can copy the original precision from **Plain text**. |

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

Click `mu` in the one-predictor regression report and open **Relationship** to see how its value changes with `x`. Each faint line uses one joint draw of the intercept and slope. The outcome axis fits the selected layers. Use **Shared across layers** to switch between prior and posterior with the same axis ranges. In the two-feature example the axes are `length` and `width`, and the height is `mu`. In a logit model, inspecting the linear predictor shows log-odds and inspecting the inverse link shows probability.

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

## 6. Validate the visualizer against official PyMC models

Build a local gallery that answers “What can I see when I export a model from the PyMC docs?” Open `reports/gallery/index.html` to choose a model, read which nodes to inspect, and see which checks passed or exposed a limitation. Each entry opens an ordinary standalone report with the graph filling the window.

[Milestone 20](#20-organize-the-gallery-and-clean-up-old-reports) updates this layout and moves the numerical checks into pytest.

### First four models

| Model to reproduce | What to inspect and verify |
| --- | --- |
| **Linear regression.** Use the hand-written PyMC model in “Estimating the model”, including its inline Normal mean and NumPy predictor. [PyMC GLM tutorial](https://www.pymc.io/projects/docs/en/v5.23.0/learn/core_notebooks/GLM_linear.html#estimating-the-model) | Open `slope` for its Normal prior and posterior draws, then `y` for the observed histogram and summary. Record what the exporter can recover about the inline mean. The source has no named `x` node. Include a second, explicitly labeled adaptation that changes only the predictor to `pm.Data("x", …)`. At two grid positions, compare a displayed line with the intercept and slope from the same saved draw. |
| **Multilevel radon regression.** Use the varying-intercept, common-slope model with the county and floor inputs. [PyMC multilevel primer](https://www.pymc.io/projects/examples/en/stable/generalized_linear_models/multilevel_modeling.html) | Follow `mu_a → alpha → y_like`. Inspect two county coordinates on `alpha`. On `y_like`, switch county and compare the expected log-radon values at basement and first floor with that draw’s county intercept and common slope. Enable predictive outcomes and check one interval against the replicated observations for the matching row. |
| **Coal mine disasters.** Use the discrete switchpoint model, including its missing annual counts. [PyMC introductory overview](https://www.pymc.io/projects/docs/en/v5.16.1/learn/core_notebooks/pymc_overview.html) | Open `switchpoint` for its prior mass over integer years. Trace `early_rate` and `late_rate` to the Poisson likelihood through PyMC’s imputation graph. Locate the observed counts and check their summary against the unmasked years. Inspect how the report explains the switch expression and distinguishes observed from imputed values. |
| **Stochastic volatility.** Use the Gaussian random walk with a Student-t likelihood on returns. [PyMC stochastic volatility example](https://www.pymc.io/projects/examples/en/stable/time_series/stochastic_volatility.html) | Follow `step_size → volatility → returns` and `nu → returns`. Open two time coordinates on `volatility` and compare their draw summaries with the saved samples. Inspect the returns histogram and likelihood. Time indexes the latent walk. A regression curve over dates would misrepresent this model. |

### Reproduction and gallery output

- Keep small, attributable model builders under `examples/gallery/`. Record the upstream notebook section and tag or commit, the origin of the observations, and any changes beside each entry. Preserve the priors, likelihood, named variables, and model operations that the example exercises. Report a gap against the source form even if an adaptation displays more.
- Use the tutorial's seeded data generator where available. For radon and returns, use a small reproducible subset of the upstream observations where redistribution permits, or a clearly labeled seeded synthetic replacement with the same dimensions and indexing. Preserve the mask in the disasters case. Record subset and preprocessing rules so the numerical checks can reconstruct the inputs.
- Document one command to rebuild the complete gallery locally from a clean checkout and one way to rerun a single entry. Keep generated HTML under the ignored `reports/gallery/` directory. Use relative report links so the directory can be moved and opened from disk. Identify any one-time data download separately from rebuilding with local inputs.
- Produce one report per model form. Include real prior and posterior draws together for the two regression examples, with matched posterior predictive draws for radon. Prior draws suffice for the random walk and the model alone suffices for the switchpoint check. Label the actual draw groups on the index. Record seeds and sampling settings. Keep the small deterministic fixtures used by automated tests separate from gallery fits.

### Acceptance and handoff

1. Generate the complete gallery using the installed wheel. Rebuild one entry independently. Move the gallery to an empty directory, open the index in offline Chromium, follow every report link, select the listed nodes, and exercise the applicable coordinate, source, and relationship controls. Verify the browser loads only local files.
2. Check the exported edges, distribution families, and dimensions against the model builders. Compute the numerical expectations above directly from input arrays and retained draw coordinates. Check at least one observation summary, regression line, county comparison, predictive interval, and time-coordinate draw histogram.
3. Mark each check **verified**, **unsupported**, or **failed** on the index. For a limitation, name the affected node and what the reader will see. For a failure, include the reproduction. An unsupported operation can pass its fallback check when the inspector identifies the limitation and the rest of the graph works. A crash, incorrect value, misleading plot, or broken report link blocks completion. Add a focused regression test for each such fix. Deliver the local index link and summarize remaining coverage gaps for the next milestone.

The gallery exposed a missing lower endpoint in the DiscreteUniform prior plot. The exporter now evaluates the mass over a grid built from the inclusive bounds. The linear regression equation displays the shape of the fixed NumPy predictor. The named predictor version supplies the relationship plot. The stochastic volatility report shows how PyMC converts the precision specified by the model into the Student-t scale. The index records the remaining expression gap in the coal model's reconstruction.

## 7. Explore groups, fitted relationships, and time in the gallery

Keep the views in the node inspector and make the units of comparison visible. Use supplied draws and keep the report useful before fitting.

- **Radon.** Compare county effects in a posterior forest plot on `alpha`. On `county_idx`, read observation counts by county. Choose a county and open `y_like` to compare its expected basement and first-floor outcomes. Verify the counts with unequal group sizes and the intervals against retained draws.
- **Linear regression.** Recover the single fixed vector in the original tutorial likelihood and display it as **Predictor**. Check prior and posterior lines against joint draws. Allow aligned observed points as a separate layer when individual rows are enabled at export.
- **Stochastic volatility.** Show prior paths on `volatility` and `exp_volatility`. Check that each line uses one saved draw across the dates and that the second view shows the same path on the Student-t scale.
- **Coal disasters.** Show the piecewise rate on the Poisson likelihood before fitting. Plot the measured annual counts with the two missing years marked as gaps when individual rows are enabled.
- **Prior and posterior.** Compare both marginals on a shared scale for `slope` and for a selected county on `alpha`.

**Acceptance.** Regenerate the gallery, run the numerical checks, and exercise each view in the moved gallery with offline Chromium. Check that the exporter omits individual observations when row export is disabled.

### Review follow-up

The five gallery reports build from the installed wheel. The review findings below have regression coverage.

| Model to exercise | Expected behavior |
| --- | --- |
| Normal likelihood with `pt.add(a, b*x, c)` or `a + pt.mul(b, c, x)` and fixed NumPy `x` | Export a readable formula for both expressions. Recognize an unnamed predictor only in the supported two-operand form. |
| Binomial regression with ten trials per row and observed counts of 5, 7, and 9 | Keep the observation layer on the scale of the plotted quantity. On a probability axis, show labeled observed proportions using aligned trial counts, or omit the layer. |
| Varying-intercept model with `mu=alpha[county_idx]` and unequal county sizes | Show county counts and the posterior forest plot even when the county index is the only input to the mean. |
| Poisson switchpoint model surveying only even years | Treat deliberately excluded years as outside the survey. Label years as missing when the model provides evidence of missing observations, as in the coal imputation example. |

The four follow-up cases passed review. A deterministic containing fixed arrays and an unsupported operation left array entries behind when expression inspection failed. Python reused a discarded expression node’s object ID for a scalar parameter in a later likelihood. For `mu = a + b*c` with a saved draw of `a=1, b=2, c=3`, the report displayed a predictor from 8 to 19 and a mean rising from 17 to 39.

**Regression check.** The exporter records fixed arrays only after an expression is successfully inspected. The scalar-only likelihood shows its formula without a predictor plot. A paired test checks that a real fixed array still produces the expected line from the same saved draws. The original tutorial regression exercises that behavior in the gallery.

## 8. Reduce crossings in the default graph layout

Open the radon report and follow `mu_a` and `sigma_a` into `alpha`, then `alpha` into `y_like`. Both branches should be clear before the first drag. With the previous directed `breadthfirst` layout at 1280 × 900 in offline Chromium, the two arrows into `alpha` each crossed both `county_idx → y_like` and `floor_idx → y_like`. The coal report had three crossing edge pairs. The two linear regression reports and stochastic volatility had zero.

**Design.** Keep Cytoscape.js and evaluate Dagre as the first candidate for top-to-bottom layered layout. It assigns nodes to ranks and reorders nodes within ranks to reduce crossings. Supply the actual node dimensions and a stable input order. Check the routes drawn by Cytoscape, especially where an edge spans several ranks. If node placement alone leaves an arrow running behind another variable, use the layout’s bend points where needed and verify the route when a node moves. Bundle any new browser asset with its version and license so reports remain self-contained. [Dagre layout documentation](https://github.com/dagrejs/dagre/wiki)

**Acceptance checks**

- In the regenerated radon report, eliminate all four crossings with zero node overlaps or arrows passing through unrelated nodes. Compare the other four gallery reports against the baseline above. Count intersecting edge pairs on their displayed paths, excluding shared endpoints. Record before and after counts and flag any increase.
- On a synthetic graph with a long dependency and a disconnected component, verify that every variable is visible after **Fit** and that arrows point to their original targets. Reopen the same report to check that the arrangement is repeatable.
- From an installed wheel, open the gallery offline. Drag a node, select it, open and close its inspector, and use **Fit**. The arrows should follow the node and its new position should persist through those interactions. Hand off the local radon report for visual review.

**Implementation results**

The report uses Dagre 3.1.1 for placement and takes its bend points for arrows that span several ranks. When a node is dragged, its incident arrows reconnect directly. Fit adjusts the viewport around the current positions.

| Gallery report | Breadth-first crossings | Dagre crossings |
| --- | ---: | ---: |
| Multilevel radon regression | 4 | 0 |
| Coal mine disasters | 3 | 3 |
| Linear regression | 0 | 0 |
| Linear regression with a named predictor | 0 | 0 |
| Stochastic volatility | 0 | 0 |

Offline Chromium verified zero node overlaps and zero arrows passing through unrelated nodes in radon. The installed-wheel checks also verified repeatable placement, a routed long dependency, and Fit after dragging on a synthetic model with a disconnected variable. On the local radon report, dragging `alpha` moved its arrows and the new position persisted after opening the inspector and using Fit.

## 9. Choose a graph layout at export

Open the coal report and trace both arrows from `late_rate` before dragging anything. All eight dependencies can be drawn without a crossing. One feasible arrangement stacks the three inputs down the middle, places `disasters_observed` and `disasters_unobserved` below them on opposite sides, and puts `disasters` at the bottom.

**Layout selection.** During export, evaluate a small, deterministic set of candidates. Include the milestone 8 Dagre layout and at least one candidate that can stagger nodes or route edges around a row. Generate candidates from graph structure so the same approach works on models with different variable names. Embed the winning node positions and edge routes in the standalone HTML and use them when the report opens.

Score candidates in this order, using the node dimensions and arrow paths that Cytoscape will display.

1. Prefer layouts with clear, individually traceable arrows. Penalize overlapping node boxes, arrows through unrelated nodes, and paths that lie on top of one another.
2. Minimize the number of crossing edge pairs along the displayed routes, including bends. Two arrows meeting at their common endpoint is expected. If those arrows cross elsewhere, count the pair.
3. Break ties using downward dependency flow, fewer bends, and readable labels at the fitted zoom. Use a stable final tie-break so repeated exports give the same result.

**Acceptance checks**

- From an installed wheel, regenerate the five reports and open them in offline Chromium at 1280 × 900. Coal must improve from three crossing pairs to zero. Verify all eight arrows are individually traceable, all six labels are readable at the default zoom, and the other four reports retain zero crossings.
- Check a synthetic model with the same dependencies and different variable names. Compare the selected geometry with the paths actually drawn, including a case with a bent edge. Repeat the export and check that positions and routes agree.
- Drag a node, inspect it, and use **Fit**. Verify that arrows still follow the node and Fit preserves the edit. Hand off the local coal report with the before-and-after crossing counts.

## 10. Compare posterior intervals across coordinates

Open `alpha` in the radon report to see a forest plot of county intercepts on one axis. Each row shows the posterior median and a 94% highest-density interval (HDI). Select a point to inspect that county's posterior histogram. The county selector also highlights its row and carries the selection to the group and relationship views.

Open the forest plot by default when the model uses a validated group index and the posterior coordinates match the group labels. Offer it in a collapsed section for other one-dimensional posterior variables with distinct coordinate labels, except for dimensions used by observed variables. Keep time paths ahead of the optional comparison for dated coordinates.

Compute each interval in Python from the supplied posterior across chains before thinning the draws used for histograms. Use one contiguous interval per coordinate. Show the comparison when at least two coordinates each have two or more usable draws. Export before fitting or with `max_draws=0` to see the model without posterior summaries.

**Acceptance checks**

- Open the installed-wheel radon report offline. Verify that the forest plot is visible when opening `alpha`, each county has its own row, and selections stay in sync with the histogram and likelihood relationship.
- Compare the exported endpoints and medians with the supplied posterior for skewed synthetic draws. Change `max_draws` and verify that the forest plot values stay the same.
- Check that a labeled vector with no known group offers a collapsed comparison and that a scalar, a prior-only vector, and an export with draws disabled have no forest plot.

## 11. Preview distributions and model structure on the graph

Open the radon report and follow `mu_a → alpha → y_like` without opening the inspector. See the model priors on the hyperparameters, the conditional Normal and county count on `alpha`, and measured values on `y_like`. On the fitted report, compare the four county intercepts on the same axis using posterior medians and 94% highest-density intervals. Use `county_idx` to see how many homes each county contributes.

- Use the model density or probability mass whenever a fixed marginal is available. Label a shared marginal and identify the displayed coordinate when marginals vary. Include the horizontal plotting range. Scalar priors without a model curve can show a labeled histogram of supplied draws.
- Show named dimensions with their lengths, and use validated group mappings for group counts. Show a compact conditional distribution or formula where it explains the node. Bound the group previews and use the inspector for larger comparisons, coordinate controls, and relationship plots.
- Draw static previews using values already exported. Show them when their cards are visible and legible, with one hit target per card and a text summary in the Variables menu. Use the same card geometry for export-time routing and browser rendering. Keep that geometry stable while zooming.

**Acceptance checks**

- Open radon before and after fitting from an installed wheel with the browser offline. Verify curve sources, county counts and posterior intervals against the exported model and draws. Plot labels distinguish model probabilities, counts of observed values, and supplied draws. Honor `max_values=0` and `max_draws=0`.
- Keep every arrow traceable in the five gallery reports. Verify that Fit, drag, click and keyboard navigation work when previews appear and disappear.
- Compare startup and panning on the 600-node chain and a wide graph with hundreds of eligible model priors. Previews should add little work at overview zoom. Zooming into a wide graph should draw previews within the viewport.

**Implementation checks.** All five gallery graphs retained zero crossings, overlaps, and arrows through unrelated boxes in offline Chromium. At 1280 × 900, Fit created zero previews for the 600-node chain and for a wide graph with 240 model priors. Zooming into the wide graph created five previews. Compared with the same reports with preview rendering disabled, median pan frames stayed at about 33 ms on the chain and 17 ms on the wide graph. Median startup was 1.85 versus 1.97 seconds on the chain and about 1.0 seconds in both runs on the wide graph. Each condition used three fresh browser runs.

## 12. Switch the whole graph between before and after fitting

Every report generated by `export_html` uses the same model-view controls. Beside **Variables**, place two directly clickable options, **Before fitting** and **After fitting**. One click applies the chosen view to every node, including nodes outside the viewport. It updates graph previews, Variables menu summaries and the open inspector in place. Readers can use it with the inspector closed or open. Preserve pan, zoom, dragged positions, edge routes and the selected node.

**Individual nodes.** Nodes follow the graph by default. When a node has fitted content, its inspector offers **Follow graph**, **Before fitting** and **After fitting**. Choosing the other view updates that node’s card, menu summary and inspector, and persists when the reader inspects another node. Each relationship plot uses the view of the node that displays it, even when an input node shows a different view. Keep related draws from the same source together.

Mark a node showing the other view with its effective view label, and show the number of exceptions beside the graph control. **Follow graph** restores one node. Clicking either graph option clears every exception and applies that view everywhere, even when the reader clicks the already selected option. Both graph and node controls expose their selection to keyboard and screen-reader users.

| Content | Before fitting | After fitting |
| --- | --- | --- |
| Parameters | Show the model density or mass where available and the conditional formula where appropriate. Label supplied prior draws separately. | Prefer posterior histograms or eligible grouped forest plots. Keep the model specification and the explicit **Compare prior and posterior** option in the inspector. |
| Relationships, paths and predictions | Show fixed calculations, supplied prior functions or paths, and eligible prior predictive outcomes. Use only these sources and any displayed observations for axis ranges. | Select posterior functions or paths where available. Offer exported posterior predictive outcomes. Where only model or prior information exists, keep its source label. |
| Observations and inputs | Show exported measurements, predictors and group counts. | Show the same measured values and counts, with predictive outcomes labeled separately. |

Determine availability from displayable results after variable matching and export limits. Open in **After fitting** if any node has posterior content, including a usable posterior predictive layer. Otherwise show a static **Before fitting** label. Match compatible coordinate and slice selections across views by label. Use the existing `export_html(model, path, idata=idata)` call to write one model description and one layout in a standalone file. Update the fitted regression example and README walkthrough to demonstrate a single export.

**Acceptance checks**

- From an installed wheel, open a standalone fitted regression report offline. With a coefficient inspector open, switch the graph in one click. Verify the coefficient preview, another parameter’s card, the Variables summaries and a subsequently opened relationship all use the selected sources. Switch back by keyboard and check the graph geometry, focus and selected coordinate.
- In a synthetic model with two fitted parameters, override both nodes, reopen one and choose **Follow graph**. Verify that only its exception clears. Click the already selected graph option to reset the other node. Repeat with the opposite graph option. Check that the cards, inspector, exception count and relationship draws agree throughout.
- Exercise distinct model structures. For a grouped model such as radon, check a selected group’s posterior interval and its labeled prior information. For a dated vector with supplied prior and posterior draws, verify a time path against each source. On a likelihood with a posterior predictive overlay enabled, switch to **Before fitting** and check both the traces and the axis range.
- Check model-only, prior-only, posterior-only, posterior-predictive-only and partially matched exports. Verify that `max_draws=0` yields the before-fitting view and `max_values=0` omits observation summaries and individual observations in either view. Hand off local reports from two different model structures with the nodes to inspect.

## 13. Make equations readable in the inspector

Before this milestone, the Poisson statement on `disasters_unobserved` in the coal report measured about 731 CSS pixels across at 1280 × 900 in offline Chromium. The equation had 358 pixels of visible width inside a 400-pixel inspector. A reader had to scroll from the variable name to the switchpoint condition and the selected-row index to understand one statement.

**Size the inspector to the equation on opening.** Start at the current compact width for a short expression. For longer math, use the rendered width of the widest visible equation plus the panel padding. On desktop, grow up to roughly two thirds of the viewport so the graph stays in view. A reader opening the coal node should see the whole statement at its usual type size in one glance. Apply this behavior to distributions, deterministic formulas and potential terms. Opening another node computes its own width. Resizing the window recomputes the available space.

**Use vertical space when the expression still runs wide.** On a narrow screen, give the inspector the available width. Lay long distributions out as a model statement with named parameter definitions underneath when that helps. Allow long formulas to continue on indented lines at operator boundaries. Keep fractions, exponents, indices and each case paired with its condition. Preserve grouping and the exact PyMC names in the existing **Plain text** disclosure. An indivisible term wider than the viewport can scroll within its equation using touch or keyboard. Keep the inspector heading and Close control reachable.

**Acceptance checks**

- Open the installed-wheel coal report offline at 1280 × 900. On the first click, the variable name, Poisson family, both rates, switchpoint condition and selected-row index are visible together at normal equation size. Verify the math fits the equation region horizontally. Open `early_rate` and check that its short distribution uses the compact inspector.
- Check a synthetic deterministic with a long indexed sum or product and a potential with a nested expression. At a phone viewport of 390 × 844, verify that breakable expressions use multiple lines, that a reader can trace grouping and subscripts, and that any horizontal scrolling for an exceptionally long identifier stays inside the equation. Verify keyboard access to the full identifier, plain text and Close.
- With a fitted node open, resize the window and switch fitting views. Open and close an expanded relationship plot. Verify that equations settle at the appropriate width, plots fit their container, and the selected coordinate, graph zoom and dragged node positions survive resizing. Hand off the coal report and one unrelated model with a long formula for visual review.

## Sources and review for milestones 14–18

> **Deprecated PyMC3 notebooks.** The authors mark the linked *Statistical Rethinking* repository as deprecated and point readers to a successor. Chapter links below identify the exact models reviewed. Port their mathematical definitions to the PyMC 5 version in `uv.lock` with small synthetic data. Translate Theano tensor operations, ordered transforms and initial values, and check distribution argument meanings against the installed PyMC API. Label each gallery entry as a PyMC 5 adaptation and record changes that affect interpretation, such as a named dimension or a saved deterministic. [Original deprecation notice and successor link](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3#readme)

For official PyMC examples, record the tutorial section and version or revision used. For each fixture, export before sampling, then supply labeled draws where the check calls for them. Use known joint draws when checking exact numbers. At handoff, link the local report under `reports/`, name the node to open, and verify the stated outcome from an installed wheel with the browser offline. Follow the [gallery review criteria](#acceptance-and-handoff) for verified, unsupported, and failed checks.

## 14. Explain zero-inflated and censored observations

Both fixtures already exported before sampling in a PyMC 5.28.5 probe. Graph edges and observation counts survived. The zero-inflated likelihood appeared as a generic mixture with three unsupported expressions. The censored likelihood exposed numbered bounds and an unsupported base Normal. A reader should be able to explain how the recorded observations arise in each model.

- **Zero-inflated Poisson.** Open `y_obs` in the port of `m11_4`. Identify the structural zero, its probability `sigmoid(ap)`, and the Poisson component with weight `1 − sigmoid(ap)` and rate `exp(al)`. A Poisson draw can also be zero. Confirm both parent edges and the observed counts. With structural-zero probability 0.25 and Poisson rate 2, check that the displayed parameterization implies `P(Y=0) = 0.25 + 0.75 × exp(−2)`. Unequal weights catch a reversed interpretation of PyMC’s `psi`. [Rethinking, chapter 11](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/blob/master/Chp_11.ipynb)
- **Censored Normal.** Open `obs` in the tutorial’s `pm.Censored` model. Identify the base Normal, its `mu` and `sigma`, and the lower and upper censoring bounds. Use recorded values `[-1, -1, 0.3, 1]` and bounds −1 and 1. Check that the summary counts four readings and that a reader can tell why two are recorded at the lower limit and one at the upper limit. [PyMC, Censored Data Models](https://www.pymc.io/projects/examples/en/latest/survival_analysis/censored_data.html)

## 15. Trace category probabilities and counts

- **Explicit and marginalized forest counts.** Build both tutorial formulations from the same forest-by-species count matrix. In the explicit report, follow `frac` and `conc` into the per-forest Dirichlet probabilities `p`, then follow `p → counts`. In the marginalized report, open the Dirichlet-multinomial `counts` and trace its concentration back to `frac` and `conc`. Check that the intermediate `p` occurs only in the explicit graph and that both observed summaries agree with the fixture. In the explicit fitted report, select one forest and species and verify its probability against a known draw saved with reordered coordinate labels. [PyMC, Dirichlet mixtures of multinomials](https://www.pymc.io/projects/examples/en/latest/mixture_models/dirichlet_mixture_of_multinomials.html)
- **Ordinal trolley responses.** Preserve the explicit `Categorical` construction of `m11_2`. Open `resp_obs` and trace how six ordered cutpoints and the row’s linear predictor produce seven category probabilities. For a known draw and row, compute the six cumulative probabilities as `sigmoid(cutpoint − predictor)`, add endpoints 0 and 1, and take adjacent differences. Check the displayed category order, both endpoint probabilities, and that all seven entries sum to one. Preserve the notebook’s mapping from survey responses 1–7 to likelihood indices 0–6. [Rethinking, chapter 11](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/blob/master/Chp_11.ipynb)

## 16. Inspect measurement error and correlated group effects

- **Measurement error in both predictor and outcome.** Use `m_14_2` as a positive control. The unsampled probe preserved the fork from `mar_est` to `mar_obs` and `div_est`, the edge `div_est → div_obs`, and each measurement’s error scales. Follow both paths. The improper `Flat` prior on `mar_est` should explain why a prior density is unavailable. With labeled draws and observation rows enabled, pick one region and check its latent estimate, recorded measurement, and measurement standard error against three distinct fixture values. [Rethinking, chapter 14](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/blob/master/Chp_14.ipynb)
- **Café waiting times.** In `m_13_1`, trace the LKJ Cholesky covariance prior into `ab_cafe`, then into the observed `wait`. Use two cafés and two labeled coefficients per café. Supply a joint draw with distinct values and transpose the two length-two axes in the saved draws. Select one café in the report. Its morning mean must equal its intercept, and its afternoon mean must equal that same intercept plus its slope. Repeat for the second café to catch a silent axis swap. [Rethinking, chapter 13](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/blob/master/Chp_13.ipynb)

## 17. Follow explicit and marginalized Gaussian processes

- **Spatial tool counts.** In `m_13_7`, distances between island societies determine the covariance of the latent vector `g`. Follow the kernel parameters `etasq` and `rhosq` into `g`, then the society index into the Poisson likelihood `total_tools`. With a small asymmetric arrangement of societies and a known joint draw, select a society and verify its log rate against its indexed `g`, log population, intercept, and slope. [Rethinking, chapter 13](https://github.com/aloctavodia/Statistical-Rethinking-with-Python-and-PyMC3/blob/master/Chp_13.ipynb)
- **Marginal GP regression.** Use the Matérn 5/2 example with `gp.Marginal`. Open the observed `y` before adding any prediction nodes. Verify that the length scale `ell`, amplitude `eta`, and observation noise `sigma` all reach the likelihood. Compare the two offline reports by identifying where each represents the training function. The spatial model has a selectable latent `g`. The marginal regression integrates out the function, so only its effect on the likelihood covariance belongs in that report. [PyMC, Marginal Likelihood Implementation](https://www.pymc.io/projects/examples/en/latest/gaussian_processes/GP-Marginal.html)

## 18. Inspect models with external likelihoods and ODE solvers

- **Black-box likelihood.** Use the no-gradient `CustomDist` example backed by a NumPy log likelihood. Before sampling, open `likelihood`, verify the observed summary and the edges from `m` and `c`, and identify the custom likelihood. A local explanation that its calculation is unavailable is sufficient. Verify that the reader can still open both parameter inspectors and their prior plots offline. [PyMC, Using a black box likelihood function](https://www.pymc.io/projects/examples/en/latest/howto/blackbox_external_likelihood_numpy.html)
- **Lotka–Volterra predator–prey model.** Use the built-in `DifferentialEquation` formulation with four rates and two initial populations. Open `Y_obs` and trace all six inputs through the solver to the observation mean. Use a short synthetic time grid with clearly different hare and lynx series. Verify the observed shape is time by two species. Save the solver output as a named deterministic in the fitted fixture, supply labeled draws, and select each species. Check values against the corresponding trajectory in chronological order and distinguish the supplied trajectory draws from the recorded observations. [PyMC, ODE Lotka–Volterra With Bayesian Inference in Multiple Ways](https://www.pymc.io/projects/examples/en/latest/ode_models/ODE_Lotka_Volterra_multiple_ways.html)

## 19. Put time on the horizontal axis

Opening `trajectory` in the predator–prey gallery should immediately show Hare and Lynx together on the solver’s time grid. A reader can turn off Hare to follow Lynx, then turn Hare back on. Opening `Y_obs` should show the two recorded series, including before fitting. Make **Over time** the first visible plot on eligible nodes. On draw nodes, **At one coordinate** answers “what was the distribution for Lynx at 1.25?” with its histogram and an available prior comparison. On observations and inputs, **All values** leads to the aggregate histogram and statistics.

### Recognize a time axis

Use one Python resolver for recorded arrays and supplied draws. Consider every value dimension, in any position. Reserve `chain` and `draw` for identifying samples. Share a verified model time axis across nodes carrying the same dimension and aligned coordinates. Evidence found only in saved draws applies to that source. For each eligible choice, give the renderer the dimension, axis scale, label, X values and corresponding row indices. Identify which view to open.

| Evidence | Horizontal axis |
| --- | --- |
| Typed dates or datetimes, or a coordinate consisting entirely of valid ISO dates or timestamps | Calendar time. Preserve original labels on hover and the existing handling of time zones and submillisecond spacing. |
| Typed durations with a common unit | Elapsed time, labeled with that unit. |
| A verified ODE solver grid or a random walk’s identified step dimension | Use the solver times or the walk’s time coordinates. With only verified ordinal steps, label the axis **Time step**. |
| Finite numeric coordinates on a declared dimension named `time`, `year` or `elapsed_time` (case-insensitive), or on a coordinate marked `axis="T"` or `standard_name="time"` | Use the actual numbers on a linear scale, including fractional and irregularly spaced values. |

Open the time plot when one dimension qualifies and the source has plottable values. Require at least two time coordinates, all present, comparable and unique within each series. An increasing index, a vector of plausible years, or a variable name by itself leaves the ordinary inspector in place. If two dimensions qualify, let the reader choose. If the dimension also supplies the levels of a validated group effect, open its group comparison. A **Plot over…** control lets the offline reader choose an axis for that node, including a numeric coordinate with a neutral name, using values already in the report.

### Declare time at export

Add a keyword-only `time_axes` mapping keyed by model dimension. A declaration applies to every node carrying that dimension. A single explicit time dimension on a node takes precedence over inferred defaults. For example, if `visit` holds year fractions, these settings label the horizontal axis **Time since baseline (years)**.

```python
with pm.Model(coords={"visit": [0.0, 0.125, 0.75]}) as model:
    pm.Normal("reading", 0, 1, observed=[2.5, 2.0, 3.0], dims="visit")

export_html(
    model,
    "followup.html",
    time_axes={"visit": {"label": "Time since baseline", "unit": "years"}},
    include_observed_points=True,
)
```

If `visit` holds row IDs and the fractions live in `pm.Data("yearfraction", ..., dims="visit")`, add `"data": "yearfraction"` to that declaration and set `include_observed_points=True`. Use the IDs for alignment and the fractions for X. Labels and units describe the supplied values without converting them. A value of `False` excludes a dimension from automatic time selection. Report an invalid declaration at export with the dimension and reason, including an unknown name, a clock on a different dimension of the same length, or repeated or nonfinite clock values.

### Draw and control the series

- Bind each source by dimension and typed coordinate identity. A saved time coordinate can describe its own draws. Using a model clock for draws requires matching the rows. If a saved data clock contradicts the model’s clock, or the mapping is ambiguous, use coordinate inspection for that source. Sort times with their corresponding values, reusing the exported draw array through a row mapping. Hold `(chain, draw)` fixed along a path and share the overview tuples across series. Leave gaps for missing Y values.
- A series is one combination of the remaining value coordinates, such as a species or a (site, sensor) pair. Count the series with plottable values. Show a single series directly. For two through six, show all on shared axes with a labeled checkbox per series. For seven or more, start with the first plottable series in model coordinate order (saved order for a source with only saved labels) and offer a searchable chooser to add or remove any series. Build traces for enabled series only.
- Give each series a stable color and a keyboard-operable toggle covering all of its draws. For a single series, keep the existing limit of 20 paths. For multiple series, start with up to three evenly spaced retained draws and favor broader coverage if those draws leave any series empty. Show one additional draw for a checked series that is still empty, with a dashed line or open markers. Six series open with at most 18 paths. Label the source and draw count. Hiding a series preserves the draw selection and time range. If all are hidden, show **Select a series to display** beside the controls. Remember the selection when reopening the node or switching fitting views, matching series by identity.
- Show **Observed values** and **Data values** from exported rows. Row-level values, including a data-backed clock, require `include_observed_points=True` and `max_values > 0`. Coordinate-based draw paths follow `max_draws`. Before fitting, show supplied prior paths when available. After fitting, prefer supplied posterior paths. A node with only a model distribution or formula opens its existing inspector. Opt the volatility and predator–prey gallery reports into observed rows so readers can see both uses.

### Acceptance checks

- Open the installed-wheel predator–prey report offline. On the first click, `trajectory` shows both species on `[0, 0.5, 1.25, 2]` despite the saved axes and labels being permuted. The two joint draws start at (Hare 20, Lynx 7) and (Hare 23, Lynx 5). Toggle Hare by keyboard and verify both Lynx paths keep their values. In an unsampled export, `Y_obs` shows Hare 35 and Lynx 7 at 1.25.
- Open `volatility` and `exp_volatility` on their dated prior paths and `returns` on the recorded returns. Check that exponentiation agrees draw by draw. Verify the gaps at 1890 and 1934 on `disasters_observed`, the county forest on radon’s `alpha`, the trolley response selector and the observed summary on the café’s `wait` despite its numbered visits.
- Use a synthetic `visit` coordinate with year fractions `[0.0, 0.125, 0.75]`. Check the ordinary default, the reader’s manual choice, and the automatic time view after declaring `visit`. Verify that the second interval is five times the first. The same numbers on a dimension named `time` should qualify automatically. Repeat with three sensors and three visits, row IDs and a separate data clock, transposed axes, and reordered prior and posterior labels. Check plotted values against the original arrays.
- Exercise six and seven series, including a node with two non-time dimensions. Test hiding all, restoring one, reopening, and switching fitting views. Cover competing time axes, an explicit opt-out, duplicate instants, an unmatched draw coordinate and a missing Y. With row export off or `max_values=0`, verify that the exported time plots omit row-level data and observation arrays, including data-backed times. With `max_draws=0`, verify the observed series in both a model-only export and one supplied with draws. At handoff, update the README and gallery walkthroughs and link the local predator–prey and fractional-year reports with the nodes to open.

## 20. Organize the gallery and clean up old reports

Open `reports/gallery/index.html` to choose a tutorial model such as radon or a feature example such as fractional years. Both sections travel with the index, and each report also opens on its own.

| Location | What belongs there |
| --- | --- |
| `examples/` | Runnable feature examples. Keep the tutorial model builders, source credits, license, and gallery builder in `examples/gallery/`. Tests can reuse these models. |
| `reports/gallery/` | One index with **Tutorial models** and **Feature examples** sections. Link to standalone reports using relative paths into `tutorials/` and `features/`. Each entry names the model, its data and draw sources, a node to open, what to look for, and any known limitation. |
| `tests/` | Synthetic edge cases, expected values, numerical assertions, and offline browser checks. Generate test HTML in pytest temporary directories. |
| `reports/review/<milestone>/` | Temporary handoff reports for visual checks that need a dedicated fixture. Retire them when the review closes and any regression has a test. |

Move the assertions in `examples/gallery/checks.py` into the test suite. Give the gallery entries their own walkthrough text so the index can be built without running tests. Keep detailed check results and failure reproductions with the test run. Keep any metadata needed for single-entry rebuilds outside the shareable HTML directory.

Trace existing reports, scripts, and templates back to their producers and consumers in the README, CI, tests, and gallery builder. Remove obsolete generators and superseded project outputs such as `regression_before_fitting.html` and `regression_after_fitting.html`, now covered by `fitted_regression.html`. Retire old milestone probes and duplicate gallery builds once their review cases are accounted for. Preserve personal exports and files of unknown origin. Update the README commands, CI wheel check, and contributor handoff paths together.

**Acceptance checks**

- Starting with empty output, build the gallery from the installed wheel with one documented command. The index links all sixteen tutorial reports and six feature reports exactly once. Rebuild radon alone and verify the other entries still open.
- Move just the gallery directory and open it offline. Follow every report link. Inspect `alpha` in radon and `level` in fractional years, then open either report on its own. The HTML files contain everything needed to explore the model.
- Run the source and wheel checks against temporary output. Verify the reader’s gallery has the same files and contents afterward. Check the existing checkout for retired outputs as well as checking a fresh build. Hand off the local index and list what was removed and why.

## 21. Restore missing details in the gallery

**Completed.** The coal switchpoint shows its 1851–1961 bounds. The café index shows four visits each for Harbor and Market. In the fitted trolley report, readers can vary action and intention at fixed contact and compare both supplied draws. The table records the original findings and their resolution.

**Audit scope.** Starting from the [gallery index](reports/gallery/index.html), the review covered all 15 other tutorials and all six feature reports. Lotka–Volterra had just been verified separately. In offline Chromium at 1280 × 900, the reviewer opened all 129 nodes in Before fitting and again in the 12 reports offering After fitting, for 217 node/view inspections. After opening disclosures, all 270 inspected plot instances had visible marks. There were no JavaScript errors or remote requests. A further 51 control changes across ten reports checked coordinate selection, comparisons, overlays, groups, time axes and surface/slice switching.

The exported data provided a separate check on what the browser could draw. All 57 exported root-prior plots matched SciPy at their plotted coordinates, including the coal switchpoint’s endpoint masses. The other three root variables were the Flat prior, the LKJ covariance prior and the ordered trolley cutpoints. All 43 data and observation nodes had a populated histogram in the export. The findings below concern information missing from otherwise working reports.

| Report and node to open | Display at the time of the audit | Cause at the time of the audit | Milestone 21 outcome |
| --- | --- | --- | --- |
| [Coal disasters](reports/gallery/tutorials/coal-disasters.html) · `switchpoint` → Model distribution | The prior mass plot works. Both bounds say “Unsupported operation: floor.” | PyMC wraps the bounds in a floor operation that the expression visitor omits. The DiscreteUniform operator also falls back to positional parameter names. | Show named lower and upper bounds of 1851 and 1961 in the equation and its plain text. Preserve the 111 equally probable years. |
| [Radon](reports/gallery/tutorials/radon.html) · `sigma_a`, `sd_y`<br>[Coal](reports/gallery/tutorials/coal-disasters.html) · `early_rate`, `late_rate`<br>[Volatility](reports/gallery/tutorials/stochastic-volatility.html) · `step_size`, `nu`<br>[Marginal GP](reports/gallery/tutorials/marginal-gp-regression.html) · `ell` | Six Exponential nodes and one Gamma node show “Parameter 1” or “Parameter 2”. The named equation and its plain-text disclosure are missing. | The top-level operator map omits both families. The renderer uses the positional list in that case. The nested Exponential handler already labels the backend argument as scale. | Give Exponential its scale and Gamma its shape and scale. Preserve the reciprocal when PyMC was called with a rate. In volatility, the scales of `step_size` and `nu` are 0.1 and 10 respectively. |
| [Coal disasters](reports/gallery/tutorials/coal-disasters.html) · `disasters` → Formula | The combined series shows “Unsupported operation: AdvancedIncSubtensor.” Its two input nodes are visible. | PyMC reconstructs the series with two indexed writes. The exporter already recognizes this pair of complementary masks for the observed time plot, but the formula visitor only recognizes a different indexed-write pattern. | Use the verified mask pair to explain in the existing Formula section that recorded rows come from `disasters_observed` and missing rows from `disasters_unobserved`, in original order. Keep the recorded series’ gaps at 1890 and 1934. Limit recognition to this verified operation. |
| [Café waiting times](reports/gallery/tutorials/cafe-waiting-times.html) · `cafe_idx` | The histogram shows 0 and 1. The index inspector omits the café names and their visit counts, although the `wait` relationship knows both names. | Group lookup recognizes `ab_cafe[:, column][cafe_idx]`, but the group-summary builder skips column lookups and requests labels only for coefficient vectors. | Use the existing **Observations by group** panel to show Harbor 4 and Market 4 before and after fitting. Selecting Market should carry through to the `wait` relationship. Preserve the separate coefficient selector on `ab_cafe` and the existing count-export limit. |
| [Ordinal trolley](reports/gallery/tutorials/ordinal-trolley.html) · After fitting → `phi` → Relationship | The inspector asks the reader to choose axes and has no plot. Both joint coefficient draws are present. | The model has three predictors, automatic grids accept up to two, and the gallery builder supplies no slice. | Configure the example’s existing `relationships` option to vary `action` and `intention` at fixed `contact=0`. A temporary export verified this works with the existing renderer and both draws. Show the fixed value. At action = intention = 1 the two fitted values are −0.5 and −0.75. |
| [Ordinal trolley](reports/gallery/tutorials/ordinal-trolley.html) · Before fitting → `a` → Prior distribution | A generic unavailable-plot message sits beneath an ordinary-looking Normal specification. | The exporter deliberately suppresses the ordinary marginal for an ordered vector. It records the increasing constraint in Model distribution, but supplies no reason to the prior-plot section. | Give that section a specific explanation that the six cutpoints are ordered and the report has no per-cutpoint model density. The fitted coordinate histograms remain available. |
| [Hierarchical logistic regression](reports/gallery/features/hierarchical_model.html) · `probability`, `observed` → Relationship<br>[Ordinal trolley](reports/gallery/tutorials/ordinal-trolley.html) · `p_cum`, `p` → Relationship | The hierarchical report tells an offline reader to choose a predictor axis. The trolley report exposes grid-evaluator messages about `concatenate` and `index`. | The hierarchical calculation has only a group lookup and no independent predictor to sweep. The trolley calculations join and difference a category axis. Generic grid-builder exceptions reach the reader even though formulas and the fitted probability table already display. | Use the existing explanation area to identify the limitation and the available inspection path. Point to `group_index` for group counts and, after fitting, `resp_obs` for the scenario’s seven probabilities. Keep the existing formulas. |

### Acceptance and handoff

- The six original audit cases now run in the regular [export](tests/test_export.py), [relationship](tests/test_relationships.py) and [gallery](tests/gallery_report.py) suites. Offline browser tests exercise the rebuilt reports. Review also covered partial cells in multidimensional masks, forecasts combined with fully observed values, group indices shared by labeled vectors and unlabeled matrices, and the imputation wrapper used by PyMC 5.23.
- Rebuild the affected gallery reports from the installed wheel and inspect the table entries offline. Check both fitting views wherever available. Use a non-unit Gamma rate to catch a scale/rate swap, a synthetic masked series with distinct recorded values to check row order, and a negative case with unrelated indexed writes. With `max_values=0`, check that group counts and recorded rows remain omitted.
- Verify the café relationship for Market gives 8.5 in the morning and 10.75 in the afternoon. Check the trolley slice at all four settings against each joint draw, including zero at baseline. In a model-only trolley export, the `phi` formula should remain available with an explanation that draws are needed for its curves.
- Check the explanatory text in the **Prior distribution** and **Relationship** sections themselves. Verify that the ordered Normal still has no ordinary shared prior curve and the fitted category table still sums to one. Run the existing README checks and hand off links to the affected reports with the nodes to open.

### Candidates for later milestones

| Possible follow-up | Decision or extra information needed |
| --- | --- |
| Probability curves for ordered cutpoints or a joint LKJ covariance prior | Choose which quantity a curve should represent, such as a particular ordered cutpoint, pairwise correlation or scale. The displayed Flat prior in measurement error is improper and has no normalized density. |
| Trolley category-probability relationships and group-only response plots | Choose how readers would compare categories, groups and scenarios across predictor settings. Milestone 21 covers the scalar `phi` slice and makes the existing fitted probability table easier to find. |
| Other missing relationship curves | The model-only linear example supplies no coefficient draws. The measurement-error `div_est` relationship lacks joint draws for `a`, `bA` and `bR`. The spatial example supplies posterior draws only. Additional curves would require a decision about which draws to supply. |
| General indexed-write formulas and external black-box likelihoods | Other indexed writes may add to or overwrite arbitrary rows and need their own semantics. The black-box example exposes inputs and observations, but its external NumPy log-likelihood has no symbolic expression to render. |

## 22. Migrate the exporter to PyMC 6

**Completed.** The installed wheel passed review on PyMC 6.4.0, PyTensor 3.3.8, ArviZ 1.3.0 and NumPy 2.5.5. All 206 source tests and 74 installed-wheel checks passed. In the [radon report](reports/gallery/tutorials/radon.html), `alpha` shows the county intervals and `y_like` shows the fitted means and posterior predictive intervals offline.

Install the visualizer in a current PyMC 6 environment, export an unsampled model, then pass the result of `pm.sample()` to the same `export_html(model, path, idata=...)` API. A recipient can open either HTML file from disk and inspect model assumptions, observed values and fitted results with the network disconnected. PyMC 6 is the sole supported PyMC major version for this milestone.

### Acceptance and handoff

- Update the dependencies, lockfile, examples, tests and installation instructions for PyMC 6, PyTensor 3 and ArviZ 1. Bootstrap the source and wheel environments and verify the installed package on the locked stack.
- Use a small labeled model to check the model-only export and a fitted export with actual PyMC sampling results. Verify coordinate-specific plotted values against the returned `xarray.DataTree`, including prior and posterior predictive results where offered. Preserve the existing 94% highest-density intervals, joint draws and source labels.
- Run the README checks and rebuild all sixteen tutorial reports and six feature reports from the installed wheel. Retain the existing numerical and offline browser checks, including rate/scale conventions, imputation, time and coordinate ordering. Use known inputs and draws as the reference when sampler results differ between versions.
- Hand off the rebuilt gallery index and the radon report. In offline Chromium, inspect `alpha` by county and the mean relationship and posterior predictive intervals on `y_like`.

## 23. Choose what goes into a shared report

**Completed.** The [selective radon report](reports/review/23/radon-selective.html) retains all eight nodes. Open `alpha` for posterior draws and intervals by county, then `y_like` for the histogram of 96 readings. The 2,000-coordinate check measured 2,152,895 bytes with both parameters and 1,891,885 bytes with the scalar alone. The preview matched both file sizes, and the scalar draws were identical.

A radon analyst wants a colleague to compare county intercepts and see the overall distribution of observed radon. The colleague needs the county names, the fitted `alpha` values and an observed histogram. Individual household readings and draws for every other parameter would add detail the analyst has chosen to omit. Let the analyst preview the contents and size, then send one HTML file with exactly those selections.

### Author workflow

Add an optional `publish` mapping to `export_html`. Use exact PyMC names, including model prefixes, for variables and dimension names for coordinate labels. The radon handoff would use this selection.

```python
publish = {
    "posterior": ["alpha"],
    "summaries": ["y_like"],
    "coordinate_labels": ["county"],
}
contents = preview_export(model, idata=idata, publish=publish)
path = export_html(model, "radon-review.html", idata=idata, publish=publish)
```

- With a `publish` mapping, each omitted selection starts empty. Support separate allowlists for `prior` and `posterior` draws, `summaries` for data and observed variables, `rows` for individual data and observed values, `prior_predictive` and `posterior_predictive` for existing predictive overlays, and `coordinate_labels` for dimensions. Model-specified prior curves are distinct from supplied prior draws.
- An empty mapping publishes the graph with node names, roles, dimensions and lengths, symbolic formulas and model-specified distributions. Document that names, scalar constants written into formulas, and explicitly selected aggregates can themselves reveal information. Refer to a withheld data input by name in a formula. Suppress literal observation or predictor arrays, data-derived ranges and numerical prior curves that would expose a withheld input.
- Existing calls without `publish` retain their behavior and `export_html` returns the path. In selective mode the allowlists opt into their respective layers directly. `max_draws` and `max_values` still bound the export, including their zero settings. Reject a legacy blanket opt-in (`include_observed_points=True` or `include_predictive=True`) combined with `publish`, with a message naming the replacement keys. Reject unknown names, keys and ineligible variable roles before writing to the destination.
- `preview_export` accepts the same content options and writes no file. Show what will actually be embedded per variable and source, including summaries, row counts, retained draw counts per coordinate, labeled dimensions, and total standalone HTML bytes including browser assets. Distinguish requested layers that could not be produced. Derive the inventory from the same filtered content as the file, so an author can trust it before sharing.

### What the recipient can inspect

Apply the selection during Python export. Account for values copied into graph previews, forest intervals, category tables, time paths and clocks, measurement comparisons, relationship grids and predictive overlays. A derived layer needs permission for each source it represents. A summary permits an aggregate histogram but does not permit a time plot of individual readings. A fitted relationship that reconstructs its mean from a withheld coefficient must omit that curve. An explicitly selected saved deterministic can still show its own draws. Predictive intervals located at recorded predictor rows need permission for those predictor locations as well as for the predictive outcome.

For dimensions whose labels are withheld, use consistent positional labels across allowed views after matching the original coordinates in Python. Omit a linked view if the match is ambiguous. Withhold original labels from serialized keys, tooltips, plain text, and calendar axes as well as selectors. Offer only fitting views and controls that have content. Keep omitted nodes in the dependency graph so the recipient can still follow the model.

### Acceptance and handoff

1. Export the same labeled hierarchical model three ways: ordinary defaults, `publish={}`, and the radon selection above. In installed-wheel offline Chromium, verify the county forest, coordinate-specific posterior draws, and observed histogram against the inputs. Verify the structure-only report opens before fitting and the selective report offers only its published results.
2. Use synthetic distinctive labels, readings and draws; inspect the serialized report and the rendered views. Check both direct fields and copied layers, including a withheld coefficient used in a relationship, a time coordinate, and predictor locations used for a predictive overlay. Exercise permuted draw coordinates, a model-only export, and global zero limits. An invalid selection must leave an existing destination intact.
3. Use a fitted parameter with 2,000 coordinates beside a selected scalar. Preview and export with and without that parameter's draws. Verify the inventory against the payload and the file's byte count, confirm the scalar retains the same draws, and record the two file sizes. The omitted sample matrix must contribute zero entries to the selective file.
4. Run the README checks, add the selective-export example to the README, and hand off the default and selective radon files under `reports/review/23/` with `alpha` and `y_like` as the nodes to open.

## 24. Rename the project to Prior Glass

**Completed.** The installed wheel rebuilt all 22 gallery reports. Open `alpha` in the [radon report](reports/review/24/radon.html) to inspect the four county intercepts offline.

Install the `priorglass` distribution and use `import priorglass as pg` in a PyMC notebook. Call `pg.export_html(model, path)` before sampling, or pass fitted draws and use `pg.preview_export` to see what the recipient will get. The README, examples, browser tab and gallery should all identify the same tool.

### Acceptance and handoff

- From the installed wheel outside the checkout, run the documented import, preview and export. Verify that the preview's byte count matches the file, the MIT notice is present, and a recipient can open the report offline and inspect a variable.
- Verify that rebuilding a gallery created under the earlier name preserves its links and existing protections for unrelated files. Rebuild the public gallery and hand off the radon report with `alpha` as the node to open.

## 25. Compare small arrays when opening a variable

**Completed.** Open `p` in the [forest counts handoff](reports/review/25/forest-counts-explicit.html) to compare species probabilities in North and South. The inspector opens on **Posterior draw 1 of 2 retained**. In the [café handoff](reports/review/25/cafe-waiting-times.html), open `ab_cafe` to compare the intercepts and afternoon slopes. Offline review verified all 12 forest probabilities across both draws and all four café coefficients.

| Forest | pine | oak | ebony |
| --- | ---: | ---: | ---: |
| North | 0.60 | 0.30 | 0.10 |
| South | 0.15 | 0.55 | 0.30 |

Put the comparison at the top of the inspector on first click. Select **Draw 2** to update the whole table, or select **South / oak** to inspect its histogram with values 0.55 and 0.40. Returning to the table restores the draw and cell. Choose the view from the node's published sources, dimension identities and sizes. An author should get this behavior with an ordinary export.

### Choose the opening view

1. **Prefer an existing comparison that explains the dimensions.** Recognized time axes open on paths. Validated grouped effects open on their linked forest plot. For other fitted vectors of up to 12 coordinates, open an available posterior forest plot unless the vector represents one set of category probabilities. Those probabilities use the joint-draw view below. Keep the category, measurement and observed-count sections for their respective quantities. A shared model marginal still needs only one curve.
2. **Show the whole array when it fits.** Display length-one axes as fixed labels. With one or two varying axes and at most **12 coordinate combinations**, show a list or a row-by-column table. Count the product of the axis lengths, including missing cells. Use model order when verified and the source's saved order otherwise. Export the verified model-to-saved position mapping for ordinary draw axes as needed, as the time view already does. Let rows stack under their labels on narrow screens. A cell opens its coordinate detail in one action, including any available prior/posterior comparison. Scalars keep their distribution view.
3. **Show a slice when the whole array is too large.** For more than 12 cells or more than two varying axes, display one axis of up to 12 entries and provide a coordinate choice for every other varying axis. Among eligible axes, prefer a verified category axis, then the last dimension in the established order. Start on the first populated slice. If no axis fits, open the individual-coordinate view.
4. **Size the control to the choice.** Wherever the reader still picks one coordinate, including for a coordinate-specific model prior, show a fixed label for one option, visible radio choices for two through six, and a compact picker with keyboard lookup above six. Keep the coordinate and drill-down state when reopening a node. Carry a selection across fitting views only where the coordinate can be matched.

### What a cell shows

Use the draws available in the active fitting view. Label each overview with its source and how many of the supplied draws were retained. With only a model specification, open the model distribution or formula.

- **One to three retained draws.** Show exact values from the first draw with a finite value in the slice. Two or three draws get visible draw choices. Changing the draw updates every cell together. Keep missing entries in place.
- **Probability vectors.** Use a single retained draw even for larger samples, with a draw-number control for longer lists. Recognize a Dirichlet event axis or a verified probability parameter of a categorical or multinomial likelihood in Python. Apply the existing probability-vector check only across the full category axis for a fixed setting of all other coordinates. A slice across forests at fixed species shows that species' probability in each forest. Flag incomplete or invalid vectors and preserve their supplied values in coordinate detail.
- **Other arrays with more draws.** When no existing comparison takes priority, show each cell's median across its finite retained draws and offer the single-draw view. Label the statistic, source, and retained and total draw counts. A cell with zero finite draws shows a missing value. Use the published draw array for this calculation. Forest plots keep their 94% HDIs from the full supplied posterior.

### Gallery outcomes

| Report and node | Before milestone 25 | First interaction after milestone 25 |
| --- | --- | --- |
| [Café waiting times](reports/gallery/tutorials/cafe-waiting-times.html) · `ab_cafe` | Two selectors lead to a histogram of one value. | Show both cafés and both coefficient columns. Market's intercept is 8.5 and its afternoon slope is 2.25. One supplied draw needs no draw picker. Keep the coefficients labeled separately. |
| [Two-feature regression](reports/gallery/features/fitted_regression.html) · `beta` | The feature selector opens on one coefficient. The existing posterior forest is folded. | Open the length and width intervals together in **After fitting**. Selecting width leads to its draws. **Before fitting** still identifies the shared Normal model prior. |
| [Ordinal trolley](reports/gallery/tutorials/ordinal-trolley.html) · `p`, `resp_obs` | On `p`, selecting a scenario and response gives one probability. The outcome already shows seven probabilities for a selected scenario and draw. | The 3 × 7 array opens on one scenario with all seven responses and three visible scenario choices. Keep likelihood indices 0–6 alongside response labels 1–7 on `resp_obs`. |
| [Measurement error](reports/gallery/tutorials/measurement-error.html) · `mar_est`, `mar_obs` | Latent draws and the measurement comparison each have a three-region dropdown. | Show all three latent values for one draw on `mar_est`. On `mar_obs`, make the three region choices visible beside the existing measurement, standard error and latent estimate. |
| [Radon](reports/gallery/tutorials/radon.html) · `alpha`, [Lotka–Volterra](reports/gallery/tutorials/lotka-volterra.html) · `trajectory`, [marginalized forest counts](reports/gallery/tutorials/forest-counts-marginalized.html) · `counts` | These already open on meaningful comparisons. | Keep four linked county intervals, both species' time paths, and the observed species totals of 9, 7 and 4, respectively. The marginalized model has no sampled `p`. |

### Acceptance and handoff

- In installed-wheel offline Chromium, check the forest table on first click and verify all six cells for **both** draws against the original model-order fixture. Its saved axes are transposed and both sets of labels are permuted. Check the café matrix against all four inputs, the fitted regression intervals against the existing forest rows, and the trolley slice against the seven probabilities on `resp_obs` for the same scenario and draw. A renamed synthetic array must follow the same rules.
- Exercise the boundaries with shapes including 1 × 3, 3 × 4, 3 × 5, 2 × 2 × 2 and a vector of 2,000 coordinates. Check controls at six and seven choices. Larger cases must build only the active view and keep every coordinate reachable. Cover one, three and four retained draws, missing cells and a thinned posterior whose retained median differs from its full-posterior median.
- Use a Dirichlet vector eligible for a forest plot whose componentwise posterior medians do not sum to one. Verify that it opens on a complete vector from one draw. With two groups and 13 categories, verify that the slice compares the two groups at a labeled, fixed category.
- Check state after keyboard drill-down, return, node reopening and switching between reordered prior and posterior coordinates. Repeated labels must remain individually selectable within a source. Use typed coordinate identity for cross-source matches and retain the existing unavailable state for ambiguous matches.
- Check the unsampled explicit forest model, `max_draws=0`, and selective exports with draws or labels withheld. The overview uses only released values and labels, respects positional display and treats label text literally. Check both desktop and narrow layouts for readable headings, visible focus and access to each value. Run the README checks, update the affected gallery walkthroughs and hand off the forest and café HTML files under `reports/review/25/` with `p` and `ab_cafe` as the nodes to open.

## 26. Choose the opening plot from what the values represent

**Completed.** Open `p` in the [forest handoff](reports/review/26/forest-counts-explicit.html) to compare North and South on one probability axis. In retained posterior draw 1, the pine bars read 0.60 and 0.15. Selecting draw 2 moves them to 0.65 and 0.30. Selecting a bar opens the draws for that forest and species. **Exact values** opens the accessible table at the same draw and coordinates. In the [trolley handoff](reports/review/26/ordinal-trolley.html), `p` compares the seven responses across three scenarios.

All 16 preselected cases passed review. Thirteen opened on the expected plot, one opened on its model-only specification and two used the bounded-array fallback. Offline Chromium checks verified all 12 forest and 42 trolley probabilities across two retained draws at a 390-pixel viewport. Review also verified that an unsampled deterministic square opens directly on its model curve and remembers when the reader closes it.

### How to choose

First determine **which quantity the reader is inspecting** and **what varies along each axis**. Use the actual model operator, its parameter or index relationships, verified coordinate mappings, and the sources released in this fitting view. Then choose a visual encoding. Use shape and cardinality last to decide what fits. A value in [0, 1], a row sum of one, an integer coordinate, or a name like `p` supplies insufficient evidence on its own.

| Evidence available for this quantity | Comparison to show first |
| --- | --- |
| A verified time axis with aligned paths or recorded rows | Plot value against time at its actual spacing. The series identify the remaining selected coordinates. This takes precedence for a time-varying probability vector. Expose its category comparison at a selected time. |
| A Dirichlet event axis, or a named probability parameter of a verified Categorical or Multinomial operator, with aligned draws | Plot a probability mass for each category. A batch coordinate identifies a separate distribution, so encode it as a series. Every bar in one view comes from the same retained draw. A single distribution gets one series. |
| Observed category totals, or a measurement with a known standard error | For totals, use bars labeled in counts. For measurements of the same quantity across regions, use points and explicitly labeled ±1 standard-error bars. Show an available latent draw as a separately labeled mark. |
| An aligned group effect or fitted vector with full-posterior intervals | Compare estimates with the existing median and 94% HDI plot. For a group-by-coefficient matrix with a verified group axis, compare groups **within each coefficient**. A single retained draw gives one point per group. Use separate panels for intercepts and slopes, whose units can differ. |
| A scalar distribution, a selected cell, or a model function over verified predictors | Use the existing model density or discrete mass, empirical draw histogram, or relationship curve/surface appropriate to that inspection. Label the source. |
| Array axes with unresolved meaning or an unverified mapping between quantities | Open the bounded array overview from milestone 25. Preserve source-specific coordinate inspection where a cross-source match is ambiguous. |

Make the choice deterministic. In Python identify the eligible views and the evidence for their axis roles. A browser receiving the same description must choose the same opening view for that source. An explicit reader choice takes precedence while it remains available. Keep model distributions, recorded observations and predictive outcomes distinct from parameter draws. In a model-only forest export the conditional Dirichlet specification is available on `p`; a numeric species mix requires a supplied draw.

### Fit and verification

- For category comparisons, start with all distributions together when there are at most four series, 12 categories and 24 bars. These are initial readability limits. They let trolley's three scenarios share seven response categories as well as letting the forest pair share three species. Beyond those limits, select the series or a labeled range of categories, keep the same probability axis, and retain every original probability. Validate each full category vector before filtering. Keep a valid forest visible if the other forest has an invalid vector, identify the affected forest, and offer its supplied values. A filtered set of categories must never be rescaled to sum to one.
- Reuse the published draw arrays and milestone 25 coordinate identities for plots, tables, tooltips and drill-down. Switching from plot to table and back must preserve selected coordinates, source and draw. Verify keyboard access, direct access to exact values, readable legends on a narrow screen, selective exports and zero draw limits.
- Before implementation, record the expected first view and reason for representative nodes across the gallery. In installed-wheel offline Chromium, check both forest draws, trolley `p` against the probability table on `resp_obs`, forest `counts` against observed totals 9, 7 and 4, café `ab_cafe` against the four supplied coefficients, and the existing radon intervals and Lotka–Volterra paths. Check the region measurement against its supplied standard error. Run the same decisions on renamed fixtures with permuted storage axes. Include an ordinary matrix with identical numbers to forest `p`, a custom distribution named Dirichlet, numeric category IDs, an invalid probability vector and a genuine time-by-category model.
- At review, report how many preselected node/view cases opened on the expected plot, how many used the intended fallback, and which choices need correction. Include a set of independent Bernoulli probabilities that happen to sum to one as a negative control. Verify the plotted numbers independently of chart selection. Run the README checks and hand off the forest and trolley reports under `reports/review/26/`.

### Opening views selected before implementation

Count one case per row on a fresh opening. Use After fitting unless another source is specified. The last two cases are intentional bounded-array fallbacks.

| Report and quantity | Expected opening | Basis for the choice |
| --- | --- | --- |
| Explicit forest, `p` | Grouped probability bars | The Dirichlet event axis is species. Each forest supplies a distribution in the same retained draw. |
| Explicit forest, `counts` | Observed count bars | The Multinomial records species counts. The observed totals are 9, 7 and 4. |
| Marginalized forest, `counts` | Observed count bars | The Dirichlet-multinomial records the same counts without a sampled species mix. |
| Trolley, `p` | Three series of probability bars across seven responses | The Categorical likelihood uses this named probability matrix. |
| Café, `ab_cafe` | Group points in separate coefficient panels | The café index selects a group. Intercepts and afternoon slopes have separate meanings and only one draw was supplied. |
| Measurement error, `mar_obs` | Regional measurements with ±1 standard error and a latent mark | The Normal likelihood has an aligned latent mean and supplied measurement errors. |
| Radon, `alpha` | Four county medians and 94% HDIs | The county index links the fitted intercepts to the observations. |
| Lotka–Volterra, `trajectory` | Hare and lynx paths | The solver times identify a shared, unevenly spaced time axis. |
| Two-feature regression, `beta` | Feature medians and 94% HDIs | The fitted coefficient vector has full-posterior intervals. |
| Model-only explicit forest, `p` | Conditional Dirichlet specification | The model supplies the concentration expression. No retained distribution was sampled. |
| Renamed Dirichlet matrix, numeric category IDs and permuted storage | Grouped probability bars in model category order | The event axis and both coordinate mappings are verified. |
| Mixed-validity Dirichlet matrix | Valid series on the probability axis and an identified invalid series | Only one group's full vector is valid in the current draw. |
| Time-by-category Dirichlet | Paths at the declared times, with the category comparison available | Both axes have verified roles and the time view takes precedence. |
| Custom distribution named Dirichlet, fitted vector | Coefficient medians and 94% HDIs | The custom operator supplies no evidence of a category event. |
| Ordinary matrix with the forest values | Bounded array overview | The matrix has matching shape and values without a probability or group-effect role. |
| Independent Bernoulli probabilities with the forest values | Bounded array overview | Each probability parameterizes a separate Bernoulli outcome. Row sums of one are incidental. |

## 27. Recover the missing forecast equations

**Completed.** Open `conditional_probability` for bounds that depend on the selected mode, `conditional_level` for the inverse CDF transform, or `path` for the cumulative equation and its supplied prior paths. Open `net` to see the longer equation with shared intermediate calculations. [Synthetic forecast](reports/review/27/synthetic_forecast.html)

The exporter displays `erfc`, `erfinv`, `expm1`, and `log1p` in model equations. It shows the axis for cumulative sums and products, including when a calculation flattens its input. Raising the expression traversal limit from 100 to 200 visits allows longer equations to render and keeps expansion bounded.

### Verification

- The unsampled synthetic export shows both bounds for fixed and conditional Uniform variables and the formulas for their transforms. The regressions check cumulative axes, the size limit for much larger expressions, and selective exports that withhold array values and draws.
- From an installed wheel, offline Chromium at phone width shows both MathML and copyable plain text for the conditional bounds, inverse transform, cumulative path, and longer equation. The plotted path matches the supplied draws.

## 28. Round numbers in equations

**Completed.** Open `tilt` in the [synthetic report](reports/review/28/rounded_equations.html) to see `Normal(μ=2.718, σ=0.3)` in a 400 px inspector. The graph card uses the same values. **Plain text** gives the original mean of `2.718281828459045` and scale of `0.30000000000000004`. Open `adjusted` for a signed array with scientific notation or `scaled` for a relationship plot computed at full precision.

- Use up to four significant digits for long floating-point literals. Keep short numbers legible, preserve signs, and use scientific notation for very small or large magnitudes. Apply this to model formulas, distribution parameters and published small arrays, including nested expressions. Preserve integers, indices, shape dimensions, variable names and string labels exactly.
- Use the displayed equation to size the inspector. Preserve wrapping, parameter stacking and keyboard scrolling for equations that still need the space. The reader can reach the full expression offline, including on a phone and in the plain-text browser fallback.
- Format only the display. Probability curves, function plots, draw values and exact expressions must continue to use the model’s original precision. Shape-only array descriptions must keep withheld entries out of both compact and exact text.
- Verify scalar parameters and a two-dimensional array with positive, negative and scientific-notation values in a synthetic offline report. Check graph previews, desktop panel width, phone layout, exact copy and selective export. Hand off that report under `reports/review/28/` with the prior and the deterministic node to open.
