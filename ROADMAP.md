# Roadmap

Milestones 1 and 2 are complete. Milestone 3 is next.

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

Exercise hierarchical, discrete and vector-valued models, named coordinates, potentials and custom distributions. Check node identity and dependency direction independently of graph layout. Record any limits on formula recovery alongside the affected node.

Automate the offline click-through using a report built from the wheel. Cover unusual variable names, keyboard access to the inspector and a large observed array. Measure file size and load time before choosing larger chart bundles or a different graph layout.
