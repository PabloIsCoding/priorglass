import json

import pytest
from quickjs import Context

from pymc_visualizer._layout import _layout_script


@pytest.mark.parametrize(
    ("second_path", "blocked", "crossings"),
    [
        ([(0, 0), (2, 4), (3, 8)], 0, 0),
        ([(0, 0), (0, 2), (2, 4), (3, 8)], 1, 0),
        ([(0, 0), (0, 2), (2, 4), (-2, 8)], 1, 1),
        ([(0, 0), (0, 2), (2, 4), (0, 6), (-2, 8)], 1, 1),
    ],
)
def test_crossing_score_beyond_shared_segments(second_path, blocked, crossings):
    context = Context()
    context.eval(_layout_script())
    context.set("secondPath", json.dumps(second_path))
    score = json.loads(
        context.eval("""
          const firstPath = [[0, 0], [0, 2], [-2, 4], [2, 8]];
          const paths = [firstPath, JSON.parse(secondPath)]
            .map(path => path.map(([x, y]) => ({ x, y })));
          const edges = [{ source: "root", target: "left" }, { source: "root", target: "right" }];
          const layout = {
            positions: { root: paths[0][0], left: paths[0].at(-1), right: paths[1].at(-1) },
            routes: [null, null],
          };
          JSON.stringify(graphScore(edges, layout, { boxes: [], paths }));
        """)
    )
    assert score[:3] == [0, blocked, crossings]
