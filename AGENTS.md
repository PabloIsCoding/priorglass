# Working on PyMC Visualizer

Read [README.md](README.md) for setup and [ROADMAP.md](ROADMAP.md) for the next implementation milestone. The user-facing artifact is a single HTML file that a recipient can open from disk with the network disconnected.

- Source `env.sh` in Bash before running development or testing commands in each new shell, including lint, build, wheel checks, and gallery commands. Run `./bootstrap.sh` on first setup and after dependency changes. See the README for system prerequisites and operations that may need sandbox approval.
- Keep PyMC inspection in Python. Give the renderer a JSON-serializable description with stable node IDs and directed edges. Keep display labels separate from IDs so similarly named variables remain distinguishable.
- Distinguish the distribution specified by the model, values supplied as observations, and draws supplied by the caller. Exporting a model must work before sampling. Label plots with their source.
- Use synthetic models and data in tests. Generate automated test reports in pytest temporary directories. Build public examples under `reports/gallery/` and put dedicated visual handoff reports under `reports/review/<milestone>/`. Treat embedded labels and observed strings as data when writing HTML or updating the DOM.
- Keep Python code in `src/pymc_visualizer/` and put tests under `tests/`. Add runtime dependencies when their first consumer lands. Update `uv.lock` with `uv lock` after changing dependencies.
- Run the checks in the README before handing off changes. When browser assets are introduced, verify that an installed wheel can produce the same offline report as the source checkout.

## Milestone workflow

One AI model handles planning milestones and reviewing their implementation, while another handles implementation itself.

- Implementer. Build the agreed change, run the checks, and hand over a local report with the node to inspect.
- Designer/reviewer. Define what the user should be able to see or do. At review, verify that outcome and explain what passes or needs fixing and add tests that the implementer will need to pass.
- When a milestone passes review, add a short entry explaining what shipped and why in the [project history](ROADMAP.md#project-history). Commit when requested.

When the user says **review and fix** for a milestone, coordinate the following loop in the current checkout. A request for review alone still ends with the findings.

1. If there are open review findings for this milestone in the thread, hand them and their regression tests directly to Sol. Otherwise start with an Astra review.
2. Delegate implementation and fixes to GPT-6.2 Sol (`gpt-6.2-sol`) and review to GPT-6.2 Astra (`gpt-6.2-astra`). For both roles, explicitly set `reasoning_effort` to `high` when spawning the agent unless the user requests a different level. Give each agent the milestone, its acceptance criteria, and the previous handoff. Run one agent at a time so the reviewer sees the completed changes.
3. Sol returns the changes, check results, and local report to inspect. Astra verifies the acceptance criteria and returns either a pass or concrete findings with reproductions or regression tests. Send outstanding findings back to Sol automatically.
4. Finish on Astra’s sign-off and report the evidence and gallery link to the user. If a fix and re-review make no progress on the same finding, or a decision requires the user, stop and explain the blocker.
