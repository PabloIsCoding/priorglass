# PyMC Visualizer

Export a PyMC model to one HTML file you can open offline and share. The dependency graph fills the window. Click a node or use the searchable **Variables** menu to open its inspector. Data and observed variables show a histogram and summary statistics. Observed variables also show the likelihood details.

The graph previews model priors, observed values, and small group comparisons directly on the nodes. Named dimensions and short formulas help explain the variables before fitting. Zoom in on a dense graph to reveal previews. Every node opens its inspector for exact values, coordinate selection, and full plots.

## Usage

```python
import pymc as pm

from pymc_visualizer import export_html

with pm.Model() as model:
    rate = pm.Beta("rate", alpha=2, beta=2)
    pm.Bernoulli("outcome", p=rate, observed=[1, 0, 1, 1])

path = export_html(model, "model.html")
```

Open `model.html` in a browser. Before sampling, click a root random variable to see the density or discrete probability mass specified by the model. For example, both coefficients of `pm.Normal("beta", 0, 1, dims="feature")` share one standard Normal prior curve. When the marginals differ, the inspector offers coordinate selectors. The fitted report keeps these model probabilities alongside the draw histograms.

The exporter evaluates PyMC’s log probability on a grid using its inverse CDF or CDF to choose the plotting range. For a distribution that only provides a log probability, it tries a grid around the support point and checks how much probability it covers. It also supports coordinate marginals for MvNormal, Dirichlet, and Multinomial variables. The inspector reports when a one-dimensional probability plot is unavailable, including for improper priors and unsupported joint or custom distributions.

For a zero-inflated Poisson likelihood, the inspector shows the probability of a structural zero, the weight of the Poisson component, and its rate. A censored likelihood shows its base distribution and recording bounds. The observed summary counts readings at each bound when its values are available at export.

Data histograms and statistics use all finite entries across the variable's dimensions. The inspector typesets formulas and known distributions using the browser's native math layout. It widens to fit longer equations while keeping the graph visible. On narrow screens, long formulas wrap and distributions can show their parameter definitions on separate lines. Focus an equation to scroll horizontally when a term is wider than the panel. Open **Plain text** to copy an expression with its original PyMC names. The inspector identifies unsupported operations alongside the affected expression.

Pass `max_values=0` to omit data and observation summaries when sharing a report. You can try the regression example after setting up the development environment.

```sh
uv run python examples/linear_regression.py
```

The example writes `reports/linear_regression.html`. See the [roadmap](ROADMAP.md) for planned model coverage.

Run `uv run python examples/hierarchical_regression.py` to see indexed group effects and a log-probability contribution in `reports/hierarchical_model.html`.

### Prior and posterior draws

Pass the ArviZ `InferenceData` returned by PyMC as `idata`.

```python
idata = pm.sample(model=model)
export_html(model, "fitted_model.html", idata=idata, max_draws=200)
```

Use **Before fitting** and **After fitting** beside **Variables** to switch the whole graph in one click. The report opens on **After fitting** when fitted results are available. An inspector with fitted results can show its node in either view while you explore the rest of the graph. Use **Follow graph** to restore that node. Clicking either graph option applies it to all nodes.

Click a variable to see a histogram of its posterior or prior draws. If both are present, the inspector starts on the posterior and offers a source selector. Array variables have a selector for each dimension. The exporter matches variables by name, shape, and declared dimension names and displays the coordinate labels from the inference result. When a model dimension has a length but no coordinate labels, the report matches complete zero-based or one-based integer ranges to the corresponding model elements, including when the draws are reordered.

Select **Compare prior and posterior** to see both on the same density or probability axis. The comparison uses the model's prior curve when available and prior draws otherwise. Switching views keeps a selected coordinate when the dimension and label identify it in both views. If a label occurs twice, you can inspect either saved row within each source. A comparison that depends on distinguishing those rows is unavailable.

Grouped coefficients open with a forest plot of posterior medians and 94% highest-density intervals. Select a point to see that group's histogram. The group index node shows observation counts by label, and the selection carries across the coefficient and relationship views. Other labeled one-dimensional parameters may offer **Open forest plot**. The exporter computes each interval from the full supplied posterior, independently of the histogram's draw limit. One-dimensional draws with ordered date coordinates offer a time path view with up to 20 retained draws.

`max_draws` defaults to 500 per variable, group, and coordinate. When a group has more samples, the exporter takes evenly spaced draws across the flattened chains. Use zero to omit draws from the HTML.

The example below writes `reports/fitted_regression.html`. Open `beta`, select `width`, and switch the graph between views to compare the model prior and fitted draws for that coefficient.

```sh
uv run python examples/fitted_regression.py
```

### Relationship plots

Select a deterministic variable or a supported likelihood parameter and open **Relationship**. Each prior or posterior curve uses a joint draw of the input parameters. The plot recomputes deterministic intermediates over the displayed predictor grid. Fixed calculations such as `x**2` are available before sampling. The inspector identifies the inputs when joint draws are needed.

For an expression such as `weights[1, 0] * x`, the exporter uses a draw only when it can identify the corresponding model axes and coordinates. For example, declaring `dims=("origin", "destination")` on a square matrix lets the exporter identify the same coefficient after the saved draws are transposed. If the mapping is ambiguous, you can still inspect the draws by their saved dimension names. The report omits the affected relationship curve.

When a coefficient vector has no declared dimension, the exporter can identify its feature order from a design matrix, including through elementwise calculations such as `X @ (2 * weights)`. For example, saving those weights under the design matrix's feature dimension lets the report match reordered feature labels. If labels are missing or a custom axis admits multiple orders, the report omits curves that depend on that order. This can happen when the integers `[1, 0]` could be either feature labels or positions.

Run `uv run python examples/relationship_regression.py` for `reports/linear_relationships.html` and `reports/grouped_relationships.html`. In the first, open `mu`, the inline mean on `y`, and `x_squared`. In the grouped report, open `log_odds` and `probability` and choose a group. For the two-feature regression, open `mu` in `reports/fitted_regression.html` and switch between a surface and a 2D slice.

The exporter recognizes one or two numeric predictors, row-by-feature design matrices in matrix–vector products, grouped coefficients, and pointwise operations such as arithmetic, powers, logs, and sigmoid. Reductions over the observation axis are unavailable on a grid. Integer predictors use discrete settings. The report uses finite data ranges by default.

The outcome axis fits the selected function source and any enabled predictive or observed layers. Its range stays fixed as you switch groups, slices, or surface draws. Choose **Shared across layers** under **Outcome scale** to compare prior and posterior functions on the same axis.

An inline likelihood expression of the form `intercept + slope * x` can also use a fixed, row-aligned numeric vector as `x`. The report labels an unnamed vector **Predictor**. Set `include_observed_points=True` to embed aligned observation rows for supported one-axis relationships and ordered counts in masked Poisson switchpoint models. On a Binomial probability plot, the observed layer shows successes divided by the trial count for each row when those counts are available. In a switchpoint survey subset, the chart plots the sampled coordinates. When PyMC reconstructs imputed rows, the chart marks those coordinates as gaps. `max_values=0` omits the row-level observations.

You can select a slice with the `relationships` export option. Map a deterministic name or a `(variable, parameter)` pair to settings with `axes` and `fixed`. Each axis names a PyMC variable and can specify a feature coordinate and range. Fixed inputs use variable names or `(variable, feature)` pairs. The plot uses column numbers for repeated labels within a design matrix and variable names when two inputs share an axis label. An override that selects or fixes a column by label requires that typed coordinate to identify a single column. This example varies the `length` column of the two-feature regression and fixes the `width` column.

```python
export_html(
    model,
    "length_slice.html",
    idata=idata,
    relationships={
        "mu": {
            "axes": [{"variable": "x", "feature": "length", "range": [-2, 2]}],
            "fixed": {("x", "width"): 0.0},
        },
    },
)
```

Give a range for each data axis when using `max_values=0`. Set `include_predictive=True` to embed locations for matching predictor rows and offer a **Predictive outcomes** overlay for Normal and Bernoulli likelihoods. For a design matrix, the exporter identifies the row and feature axes in `idata.constant_data`, then verifies the saved predictor values and coordinates against the model. The overlay requires an unambiguous axis mapping. A fixed parameter must match its value in the saved draws used for the overlay. The overlay shows 90% intervals for Normal outcomes and the fraction of replicated ones for Bernoulli outcomes.

### Gallery of PyMC examples

After `uv sync --locked`, build the gallery and open `reports/gallery/index.html`. The inputs are bundled with the example builders. The index lists the tutorial sources, nodes to inspect, and results of the numerical checks.

```sh
uv run python examples/gallery/build.py
uv run python examples/gallery/build.py radon
```

The second command regenerates just the radon report and updates its index entry. Where the gallery uses draws, it verifies the visualizations with short, seeded runs. You can move the gallery directory and open it offline.

In **Zero-inflated Poisson**, open `y_obs` to see the two ways a zero can arise. In **Censored Normal**, open `obs` to see how measurements outside the bounds are recorded. Both reports use synthetic observations and open before fitting.

With the locked development dependencies, use `PYTENSOR_FLAGS=cxx=,mode=NUMBA` to build the gallery on systems without Python C headers.

## Development

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run these commands from the repository root.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build
```

The development environment lives in `.venv/`. The build produces a wheel and source archive in `dist/`. To export the example using the wheel in a fresh environment, run the following after building.

```sh
uv run --isolated --no-project --with dist/*.whl python -I examples/linear_regression.py
```

Run the browser checks after building the wheel. They open standalone reports in offline Chromium and verify graph and keyboard interaction, equation layout, and the plain-text fallback. The check with 100,000 observations prints the report size and load time. CI runs the same checks.

```sh
uv run --no-project --with-requirements tests/browser-requirements.txt \
  playwright install --only-shell chromium
uv run --isolated --no-project --with dist/*.whl --with pytest \
  --with-requirements tests/browser-requirements.txt python -I -m pytest -s tests/offline_report.py
```

Package sources live in `src/pymc_visualizer/` and tests in `tests/`. See the [contributor guidance](AGENTS.md) for conventions.

To check the gallery with the installed wheel and offline Chromium, run these after building the wheel and installing Chromium as above.

```sh
uv run --isolated --no-project --with dist/*.whl python examples/gallery/build.py
uv run --isolated --no-project --with dist/*.whl --with pytest \
  --with-requirements tests/browser-requirements.txt python -I -m pytest tests/offline_gallery.py
```
