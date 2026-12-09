# Working on PyMC Visualizer

Read [README.md](README.md) for setup and [ROADMAP.md](ROADMAP.md) for the next implementation milestone. The user-facing artifact is a single HTML file that a recipient can open from disk with the network disconnected.

- Source `env.sh` in Bash before running development or testing commands in each new shell, including lint, build, wheel checks, and gallery commands. Run `./bootstrap.sh` on first setup and after dependency changes. See the README for system prerequisites and operations that may need sandbox approval.
- Keep PyMC inspection in Python. Give the renderer a JSON-serializable description with stable node IDs and directed edges. Keep display labels separate from IDs so similarly named variables remain distinguishable.
- Distinguish the distribution specified by the model, values supplied as observations, and draws supplied by the caller. Exporting a model must work before sampling. Label plots with their source.
- Use synthetic models and data in tests. Put generated reports in `reports/` during development. Treat embedded labels and observed strings as data when writing HTML or updating the DOM.
- Keep Python code in `src/pymc_visualizer/` and put tests under `tests/`. Add runtime dependencies when their first consumer lands. Update `uv.lock` with `uv lock` after changing dependencies.
- Run the checks in the README before handing off changes. When browser assets are introduced, verify that an installed wheel can produce the same offline report as the source checkout.

## Milestone workflow

One AI model handles planning milestones and reviewing their implementation, while another handles implementation itself.

- Implementer. Build the agreed change, run the checks, and hand over a local report with the node to inspect.
- Designer/reviewer. Define what the user should be able to see or do. At review, verify that outcome and explain what passes or needs fixing and add tests that the implementer will need to pass.
- When a milestone passes review, add a short entry explaining what shipped and why in the [project history](ROADMAP.md#project-history). Commit when requested.
