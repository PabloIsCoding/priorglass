# PyMC Visualizer

Export a PyMC model to one HTML file you can open offline and share. The dependency graph fills the window. Click a node or use the searchable **Variables** menu to open its inspector. A regression mean shows its formula, and an observed likelihood shows its distribution and a preview of the response.

## Usage

```python
import pymc as pm

from pymc_visualizer import export_html

with pm.Model() as model:
    rate = pm.Beta("rate", alpha=2, beta=2)
    pm.Bernoulli("outcome", p=rate, observed=[1, 0, 1, 1])

path = export_html(model, "model.html")
```

Open `model.html` in a browser. The exporter works before sampling and shows prior charts for scalar Normal, HalfNormal, and Bernoulli variables with constant parameters. Observed numeric values get a histogram of the exported preview. For symbolic likelihoods, the inspector shows parameter references. If the formula renderer encounters an unsupported operation, the variable remains in the graph and its inspector marks the formula as unavailable.

The HTML contains up to 50 raw entries per observed or data variable by default. Pass `max_values=0` to omit the raw entries when sharing a report. You can try the regression example after setting up the development environment.

```sh
uv run python examples/linear_regression.py
```

The example writes `reports/linear_regression.html`. See the [roadmap](ROADMAP.md) for additional model coverage and inference draws.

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

Package sources live in `src/pymc_visualizer/` and tests in `tests/`. See the [contributor guidance](AGENTS.md) for conventions.
