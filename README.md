# PyMC Visualizer

Export a PyMC model to one HTML file you can open offline and share. The dependency graph fills the window. Click a node or use the searchable **Variables** menu to open its inspector. Data and observed variables show a histogram and summary statistics. Observed variables also show the likelihood details.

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

Data histograms and statistics use all finite entries across the variable's dimensions. The inspector typesets formulas and known distributions using the browser's native math layout. Open **Plain text** to copy an expression with its original PyMC names. The inspector identifies unsupported operations alongside the affected expression.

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

Click a variable to see a histogram of its posterior or prior draws. If both are present, the inspector starts on the posterior and offers a source selector. Array variables have a selector for each dimension. The exporter matches variables by name, shape, and declared dimension names and uses the coordinate labels from the inference result.

`max_draws` defaults to 500 per variable, group, and coordinate. When a group has more samples, the exporter takes evenly spaced draws across the flattened chains. Use zero to omit draws from the HTML.

The example below exports once before sampling to demonstrate what the model alone provides. Open `reports/regression_after_fitting.html` to compare the prior and posterior in one report. Click `beta` to see the shared prior curve, then switch between `length` and `width` in the draw histograms.

```sh
uv run python examples/fitted_regression.py
```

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
