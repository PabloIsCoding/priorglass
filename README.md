# Prior Glass

Prior Glass began as a way to check whether an AI had built the model you asked for. You can follow the graph from inputs to outcomes and inspect the priors and likelihood before sampling.

The same report helps anyone inspect a PyMC model or explain it to a colleague. Export it to a single HTML file that a colleague can open offline, without Python. Click a node or use the searchable **Variables** menu to open its inspector. Data and observed variables show a histogram and summary statistics. Observed variables also show the likelihood details.

The graph previews model priors, observed values, and small group comparisons directly on the nodes. Named dimensions and short formulas help explain the variables before fitting. Zoom in on a dense graph to reveal previews. Every node opens its inspector for exact values, coordinate selection, and full plots.

## Usage

The exporter requires Python 3.12 or later and supports PyMC 6 starting at 6.4. Install the `priorglass` distribution from this checkout with `pip install .`. The package brings in PyTensor 3 (3.3.8 or later) and ArviZ 1 (1.3 or later).

```python
import priorglass as pg
import pymc as pm

with pm.Model() as model:
    rate = pm.Beta("rate", alpha=2, beta=2)
    pm.Bernoulli("outcome", p=rate, observed=[1, 0, 1, 1])

path = pg.export_html(model, "model.html")
```

Open `model.html` in a browser. Before sampling, click a root random variable to see the density or discrete probability mass specified by the model. For example, both coefficients of `pm.Normal("beta", 0, 1, dims="feature")` share one standard Normal prior curve. When the marginals differ, the inspector offers coordinate selectors. The fitted report keeps these model probabilities alongside the draw histograms.

The exporter evaluates PyMC’s log probability on a grid using its inverse CDF or CDF to choose the plotting range. For a distribution that only provides a log probability, it tries a grid around the support point and checks how much probability it covers. It also supports coordinate marginals for MvNormal, Dirichlet, and Multinomial variables. The inspector reports when a one-dimensional probability plot is unavailable, including for improper priors and unsupported joint or custom distributions.

For a zero-inflated Poisson likelihood, the inspector shows the probability of a structural zero, the weight of the Poisson component, and its rate. A censored likelihood shows its base distribution and recording bounds. The observed summary counts readings at each bound when its values are available at export.

Multinomial and Dirichlet-multinomial observations with labeled categories show the observed totals by category. For a Categorical likelihood with a named, dimensioned probability vector or row-by-category matrix, the inspector lists category labels in likelihood index order. When that probability variable has aligned draws, select a row and retained draw to see the full vector.

Data histograms and statistics use all finite entries across the variable's dimensions. The inspector typesets formulas and known distributions using the browser's native math layout. Equations and graph previews show up to four significant digits for long floating-point literals. Open **Plain text** to copy the expression with full precision and the original PyMC names. The inspector widens to fit longer equations while keeping the graph visible. On narrow screens, long formulas wrap and distributions can show their parameter definitions on separate lines. Focus an equation to scroll horizontally when a term is wider than the panel. The inspector identifies unsupported operations alongside the affected expression.

Pass `max_values=0` to omit data and observation summaries when sharing a report. You can try the regression example after setting up the development environment.

```sh
uv run python examples/linear_regression.py
```

The example writes `reports/gallery/features/linear_regression.html`. See the [roadmap](ROADMAP.md) for planned model coverage.

Run `uv run python examples/hierarchical_regression.py` to see indexed group effects and a log-probability contribution in `reports/gallery/features/hierarchical_model.html`.

### Prior and posterior draws

Pass the `xarray.DataTree` returned by PyMC 6 as `idata`.

```python
idata = pm.sample(model=model)
pg.export_html(model, "fitted_model.html", idata=idata, max_draws=200)
```

Add the `prior` and `prior_predictive` groups from `pm.sample_prior_predictive()` if you want to compare prior and fitted draws. Use `pm.sample_posterior_predictive(idata, model=model, extend_inferencedata=True)` to add posterior predictive outcomes.

Use **Before fitting** and **After fitting** beside **Variables** to switch the whole graph in one click. The report opens on **After fitting** when fitted results are available. An inspector with fitted results can show its node in either view while you explore the rest of the graph. Use **Follow graph** to restore that node. Clicking either graph option applies it to all nodes.

Click a variable to inspect its posterior or prior draws. If both are present, the inspector starts on the posterior and offers a source selector. Verified category probabilities open as grouped bars on a shared 0–1 axis. All bars come from one retained draw. Larger comparisons offer series or category range controls. Choose **Exact values** to read the plotted values and any supplied entries from invalid distributions.

When the exporter cannot verify a comparison, small arrays show up to 12 coordinate combinations together. Larger arrays can show a slice when an axis has at most 12 entries. An overview shows one retained draw at a time for sources with up to three retained draws and can show medians for longer sources. Select a bar or table cell for its histogram and use **Back to overview** to return. Coordinate controls show a fixed label for one choice, radio choices for two to six, or a picker with keyboard lookup for longer lists. Missing entries keep their place. The exporter matches variables by name, shape, and declared dimensions and uses model order where verified, including reordered zero-based or one-based positions on dimensions declared with a length only.

Select **Compare prior and posterior** to see both on the same density or probability axis. The comparison uses the model's prior curve when available and prior draws otherwise. Switching views keeps a selected coordinate when the dimension and label identify it in both views. If a label occurs twice, you can inspect either saved row within each source. A comparison that depends on distinguishing those rows is unavailable.

Grouped coefficient vectors and other eligible fitted vectors of up to 12 coordinates open with a forest plot of posterior medians and 94% highest-density intervals. A verified group-by-coefficient matrix shows groups in separate panels for each coefficient, with points when only one draw was retained. Select a point to see its histogram. Group selection carries between linked coefficients, group counts and relationship plots. Longer labeled vectors may offer **Open forest plot**. Time paths take priority when a time axis is recognized. The exporter computes intervals from the full supplied posterior.

`max_draws` defaults to 500 per variable, group, and coordinate. When a group has more samples, the exporter takes evenly spaced draws across the flattened chains. Use zero to omit draws from the HTML.

The example below writes `reports/gallery/features/fitted_regression.html`. Open `beta` in **After fitting** to compare the length and width intervals. Select the width point to inspect its posterior draws and switch to **Before fitting** to see the shared model prior.

```sh
uv run python examples/fitted_regression.py
```

### Choose what to share

Use `publish` to choose which results a recipient can inspect in the offline HTML.
For the gallery's fitted radon model, publish the county intercepts and the
histogram of observed log-radon.

```python
import priorglass as pg

publish = {
    "posterior": ["alpha"],
    "summaries": ["y_like"],
    "coordinate_labels": ["county"],
}
contents = pg.preview_export(model, idata=idata, publish=publish)
print(contents["html_bytes"], contents["variables"]["alpha"])
pg.export_html(model, "radon-review.html", idata=idata, publish=publish)
```

Open `alpha` for the county forest and posterior histograms. Open `y_like` for
the observed histogram and statistics. The report still includes the whole
dependency graph. `pg.preview_export` accepts the same content options as
`pg.export_html`. It returns an inventory of what was embedded, requested layers
that were unavailable, and the total size in bytes including browser assets.

Use exact PyMC names, including model prefixes, for the `prior` and `posterior`
draws, `summaries` and `rows` for data and observed values, and
`prior_predictive` and `posterior_predictive` for predictive overlays. The latter
also need `rows` permission for the predictors at which outcomes are plotted.
`coordinate_labels` takes model dimension names. The report uses positions for
other coordinates and omits linked views whose positions cannot be aligned.

With a `publish` mapping, every omitted list starts empty. Use `publish={}` to
share model structure and probability curves for priors defined by scalar model
constants. Review variable and dimension names, scalar
constants in formulas, and selected aggregates before sharing. They can reveal
information. For the existing export behavior, leave out `publish`.

`max_draws` still limits draws. In a selective report, `max_values` limits the
number of recorded entries published per variable, in array order. A derived
view that needs a complete recorded array requires the array to fit that limit.
Selected summaries use all finite values. Zero disables the corresponding
results. Use the allowlists in place of `include_observed_points=True` and
`include_predictive=True` when sharing selectively.

### Time series

The inspector opens on **Over time** when it can identify a single time axis. It recognizes dates, durations, solver time grids, random-walk steps, and numeric coordinates on declared dimensions such as `time`, `year`, and `elapsed_time`. Use **Plot over…** to choose a coordinate when the report has multiple plausible axes or a numeric coordinate with a neutral name. Use **At one coordinate** to see a draw histogram or compare prior and posterior distributions. For a time-varying probability vector, **Category probabilities at one time** shows one distribution across categories.

Up to six series open together. Each checkbox controls all lines for its series, and the report remembers checkbox choices when you switch fitting views. Larger collections start with one series and offer a search field. Each line uses one retained draw across the full time axis. The plot shows up to 20 paths for a single series, or up to three shared draws across multiple series. If a checked series is empty in every shared draw, the plot shows one additional retained draw for that series and marks it with a dashed line or open markers.

To mark a model dimension containing fractional years, pass `time_axes` when you export. The plot uses the actual numeric spacing.

```python
pg.export_html(
    model,
    "model.html",
    idata=idata,
    time_axes={"visit": {"label": "Time since baseline", "unit": "years"}},
    include_observed_points=True,
)
```

When `visit` contains IDs and the times are in a one-dimensional `pm.Data` variable on `visit`, add `"data": "yearfraction"` to its settings. Set a dimension's entry to `False` to skip automatic selection. Recorded observations, data values, and data-backed clocks require `include_observed_points=True` and a positive `max_values`. Open **All values** for the aggregate histogram and statistics.

Run `uv run python examples/time_series.py` and open `reports/gallery/features/fractional_years.html`. Open `level` to compare supplied paths for North and South and `reading` to compare the recorded series.

### Relationship plots

Select a deterministic variable to open its verified relationship curve or surface when the active fitting view has the needed inputs. Time paths, category probabilities and grouped estimates take priority when available. On a likelihood node, open its parameter’s **Relationship**. Each prior or posterior curve uses a joint draw of the input parameters. The plot recomputes deterministic intermediates over the displayed predictor grid. Fixed calculations such as `x**2` are available before sampling. The inspector identifies the inputs when joint draws are needed.

For an expression such as `weights[1, 0] * x`, the exporter uses a draw only when it can identify the corresponding model axes and coordinates. For example, declaring `dims=("origin", "destination")` on a square matrix lets the exporter identify the same coefficient after the saved draws are transposed. If the mapping is ambiguous, you can still inspect the draws by their saved dimension names. The report omits the affected relationship curve.

When a coefficient vector has no declared dimension, the exporter can identify its feature order from a design matrix, including through elementwise calculations such as `X @ (2 * weights)`. For example, saving those weights under the design matrix's feature dimension lets the report match reordered feature labels. If labels are missing or a custom axis admits multiple orders, the report omits curves that depend on that order. This can happen when the integers `[1, 0]` could be either feature labels or positions.

Run `uv run python examples/relationship_regression.py` for `reports/gallery/features/linear_relationships.html` and `reports/gallery/features/grouped_relationships.html`. In the first, open `mu`, the inline mean on `y`, and `x_squared`. In the grouped report, open `log_odds` and `probability` and choose a group. For the two-feature regression, open `mu` in `reports/gallery/features/fitted_regression.html` and switch between a surface and a 2D slice.

The exporter recognizes one or two numeric predictors, row-by-feature design matrices in matrix–vector products, grouped coefficients, and pointwise operations such as arithmetic, powers, logs, and sigmoid. Reductions over the observation axis are unavailable on a grid. Integer predictors use discrete settings. The report uses finite data ranges by default.

The outcome axis fits the selected function source and any enabled predictive or observed layers. Its range stays fixed as you switch groups, slices, or surface draws. Choose **Shared across layers** under **Outcome scale** to compare prior and posterior functions on the same axis.

An inline likelihood expression of the form `intercept + slope * x` can also use a fixed, row-aligned numeric vector as `x`. The report labels an unnamed vector **Predictor**. Set `include_observed_points=True` to embed aligned observation rows for supported one-axis relationships and ordered counts in masked Poisson switchpoint models. On a Binomial probability plot, the observed layer shows successes divided by the trial count for each row when those counts are available. In a switchpoint survey subset, the chart plots the sampled coordinates. When PyMC reconstructs imputed rows, the chart marks those coordinates as gaps. `max_values=0` omits the row-level observations.

The same option adds a measurement comparison to a one-dimensional Normal likelihood whose mean is a named latent variable on the observation dimension and whose standard errors are a fixed vector. The plot shows recorded measurements with ±1 standard error and a separately labeled latent mark from a selected retained draw when available. Choose a coordinate for exact values.

You can select a slice with the `relationships` export option. Map a deterministic name or a `(variable, parameter)` pair to settings with `axes` and `fixed`. Each axis names a PyMC variable and can specify a feature coordinate and range. Fixed inputs use variable names or `(variable, feature)` pairs. The plot uses column numbers for repeated labels within a design matrix and variable names when two inputs share an axis label. An override that selects or fixes a column by label requires that typed coordinate to identify a single column. This example varies the `length` column of the two-feature regression and fixes the `width` column.

```python
pg.export_html(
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

### Offline model gallery

[Browse the interactive model gallery](https://pabloiscoding.github.io/priorglass/) in your browser. For an offline copy, sign in to GitHub and open a successful run in [CI](https://github.com/PabloIsCoding/priorglass/actions/workflows/ci.yml). Under **Artifacts**, download **priorglass-gallery**, extract the ZIP, and open `index.html`.

After development setup, build the gallery and open `reports/gallery/index.html`. Choose a tutorial model or a feature example. Each entry describes its data and draws, tells you which node to inspect, and links to the original tutorial where applicable. The builders include all the inputs.

```sh
uv run python examples/gallery/build.py
uv run python examples/gallery/build.py radon
```

The second command regenerates just radon and refreshes the index. The reports live in `tutorials/` and `features/` beneath the index. You can move the whole gallery and browse it offline, or share an individual report. Pass `--output PATH` to build elsewhere.

Running a feature example directly also refreshes the index. When rebuilding an older gallery, the builder brings linked tutorial exports into `tutorials/`. It retires a flat export and its old build record when it can verify the report against a gallery export. Otherwise it keeps the original file. A conflict with an unrelated index or report stops publication. Use a fresh `--output` directory to build alongside those files.

The builder stores report fingerprints and descriptions in a hidden SQLite file beside the gallery. You can browse the gallery offline without that file. After moving just the HTML, a rebuild keeps the existing links and marks data and sampling details as unavailable for untouched reports. Keep the database beside the gallery if you plan to replace existing reports with exports that have different contents.

In **Zero-inflated Poisson**, open `y_obs` to see the two ways a zero can arise. In **Censored Normal**, open `obs` to see how measurements outside the bounds are recorded. Both reports use synthetic observations and open before fitting.

In **Coal mine disasters**, open `switchpoint` for the prior over 1851–1961. Open `disasters` to see how the recorded and imputed counts are combined, and `disasters_observed` to see the gaps in 1890 and 1934.

In the two forest reports, open `counts` for observed species count bars. In the explicit report, open `p` for side-by-side probability bars. Choose **Draw 2** to compare the second retained distributions, select the **South / oak** bar for its histogram, or open **Exact values** for the table. In **Ordinal trolley responses**, open `p` for all three scenarios across seven responses. The probability table on `resp_obs` shows the corresponding likelihood indices for a selected scenario and draw. In **Before fitting**, open `a` for the ordered prior explanation.

In **Measurement error in marriage and divorce rates**, open `mar_est` to compare latent values for three regions in one draw. Open `mar_obs` or `div_obs` for each region’s measurement, standard-error bars and latent estimate. Select **Central** to read its exact values. In **Café waiting times**, open `ab_cafe` for separate intercept and afternoon slope panels. Select **Market** in a coefficient panel or on `cafe_idx`, then open the mean relationship on `wait` to compare Market’s morning and afternoon means.

In **Spatial tool counts**, open `g` to see how squared distances set the covariance of the latent society effects. Open the relationship on `log_rate` and choose **Reef** to see the log rate across log population for the supplied draws. Open `total_tools` to see how the log rate becomes the Poisson mean. In **Marginal Gaussian process regression**, open `y` to see the training function integrated into the Matérn 5/2 covariance, with observation noise on the diagonal.

In **Black-box likelihood**, open `likelihood` to see the observed summary and the inputs to the external NumPy calculation. Open `m` and `c` for their model priors. In **Lotka–Volterra predator–prey model**, open `Y_obs` for the two recorded series. Follow its mean into `trajectory` to see the supplied draws on the solver's time grid. Toggle **Hare** or **Lynx** to follow one species. In **Stochastic volatility**, compare the prior paths on `volatility` and `exp_volatility` with the recorded series on `returns`.

## Development

Use Bash and [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.13 to match CI. The checkout selects Python 3.12 via `.python-version`. Source the environment from the repository root in each new shell, including before running examples.

```bash
source ./env.sh
./bootstrap.sh
```

Run the bootstrap on first setup and after dependency changes. It uses `uv.lock` to prepare the editable project in `.venv/` and the test dependencies in a separate `.cache/wheel-venv/`. It installs the matching Playwright Chromium headless shell and FFmpeg. Repeating the bootstrap reuses installed packages and browser binaries.

`env.sh` keeps uv downloads and managed Python, Playwright browsers, PyTensor compiled modules, Matplotlib, Numba, ArviZ data, and temporary files under the checkout's ignored `.cache/`. It preserves existing `PYTENSOR_FLAGS`, including explicit compilation paths. The shell can be in any directory when sourcing the file by path.

### Checks

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv build --offline
```

The build produces a wheel and source archive in `dist/`. Install the freshly built wheel into the separate test environment after each build or bootstrap. If `dist/` contains multiple versions, pass the path to the wheel you just built.

```bash
wheel_python=.cache/wheel-venv/bin/python
uv pip install --offline --python "$wheel_python" --reinstall-package priorglass dist/priorglass-*.whl
"$wheel_python" -I -m pytest -s tests/offline_report.py tests/gallery_report.py tests/offline_gallery.py
```

The checks export into pytest temporary directories. They verify the tutorial reports against the original inputs and draws, rebuild radon on its own, and browse the gallery offline after moving it. The standalone report tests cover graph and keyboard interaction, equation layout, and the plain-text fallback. The check with 100,000 observations prints the report size and load time. CI runs the same checks.

To build the gallery for browsing from the installed wheel, run this in the same shell.

```bash
"$wheel_python" -I examples/gallery/build.py
```

On systems without Python C headers, you can select the Numba backend by prefixing the gallery build or gallery tests with `PYTENSOR_FLAGS="${PYTENSOR_FLAGS:+$PYTENSOR_FLAGS,}cxx=,mode=NUMBA"`. Save dedicated visual review exports in `reports/review/<milestone>/` and retire them when review closes.

### Sandbox permissions and system packages

- **Downloads.** A cold bootstrap or dependency update needs network access to the Python package index, package files, the Playwright CDN, and potentially a uv-managed Python distribution. Approve network access for that operation if your sandbox blocks it. Once populated, the checkout supports `UV_OFFLINE=1 ./bootstrap.sh` and the checks above with the network disconnected. Ad hoc `uv run --isolated --no-project --with` environments can still need registry metadata to resolve their own dependencies.
- **Chromium launch.** Some Linux sandboxes block the local socket operations Chromium needs at startup. If Chromium exits with `Operation not permitted`, run just the browser test command on an approved runner that permits Chromium. The reports still open offline.
- **System packages.** For native PyTensor compilation, provide a C++ toolchain and headers matching the selected Python. On Debian/Ubuntu with system Python 3.12, install `build-essential` and `python3.12-dev` manually if missing. For missing Chromium libraries or fonts on a supported Linux host, run `uv run --locked playwright install-deps --dry-run chromium-headless-shell` to list the distribution packages for your administrator to install. Bootstrap only installs workspace dependencies.

Package sources live in `src/priorglass/` and tests in `tests/`. See the [contributor guidance](AGENTS.md) for conventions.

## License

Prior Glass uses the [MIT License](LICENSE). The [browser bundles](src/priorglass/assets/vendor/README.md) and [adapted PyMC examples](examples/gallery/LICENSE.pymc-examples) carry their own notices.
