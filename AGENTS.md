# Working on PyMC Visualizer

Read [README.md](README.md) for setup and [ROADMAP.md](ROADMAP.md) for the next implementation milestone. The user-facing artifact is a single HTML file that a recipient can open from disk with the network disconnected.

- Keep PyMC inspection in Python. Give the renderer a JSON-serializable description with stable node IDs and directed edges. Keep display labels separate from IDs so similarly named variables remain distinguishable.
- Distinguish the distribution specified by the model, values supplied as observations, and draws supplied by the caller. Exporting a model must work before sampling. Label plots with their source.
- Use synthetic models and data in tests. Put generated reports in `reports/` during development. Treat embedded labels and observed strings as data when writing HTML or updating the DOM.
- Keep Python code in `src/pymc_visualizer/` and put tests under `tests/`. Add runtime dependencies when their first consumer lands. Update `uv.lock` with `uv lock` after changing dependencies.
- Run the checks in the README before handing off changes. When browser assets are introduced, verify that an installed wheel can produce the same offline report as the source checkout.
