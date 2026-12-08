"""Choose the initial browser graph geometry during export."""

import json
from functools import cache
from importlib.resources import files

from quickjs import Context

_ASSETS = files("pymc_visualizer").joinpath("assets")


@cache
def _layout_script():
    return "\n".join(
        [
            # Invalid edge warnings are accounted for when scoring candidates.
            "globalThis.console = { warn() {} };",
            # Cytoscape requests animation frames even in its headless core.
            "globalThis.setTimeout = () => {};",
            # Dagre clones its plain graph attributes.
            "globalThis.structuredClone = value => JSON.parse(JSON.stringify(value));",
            *(
                _ASSETS.joinpath(asset).read_text(encoding="utf-8")
                for asset in (
                    "vendor/cytoscape.min.js",
                    "vendor/dagre.min.js",
                    "graph.js",
                    "layout.js",
                )
            ),
        ]
    )


def describe_layout(description):
    nodes, edges = description["nodes"], description["edges"]
    if not nodes:
        return {"positions": {}, "routes": []}
    context = Context()
    context.eval(_layout_script())
    graph = {
        "nodes": [
            {
                key: n[key]
                for key in ("id", "name", "card", "fitted_card", "has_posterior")
                if key in n
            }
            for n in nodes
        ],
        "edges": edges,
    }
    return json.loads(context.get("selectGraphLayout")(json.dumps(graph)))
