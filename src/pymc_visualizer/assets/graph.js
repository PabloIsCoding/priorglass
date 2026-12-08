"use strict";

const graphFontSize = 14;
const graphMaxZoom = 2.5;
const graphPadding = (width, height) => Math.min(60, width * 0.16, height * 0.2);
const graphStyle = [
  { selector: "node", style: {
    "font-size": graphFontSize, "font-weight": 600,
    "text-valign": "center", "text-halign": "center", "text-wrap": "ellipsis",
    width: "data(width)", height: "data(height)", shape: "round-rectangle",
    "text-margin-y": "data(labelOffset)", "border-width": 1.5,
    "text-max-width": "data(labelWidth)",
  }},
  { selector: "edge", style: {
    width: 1.7, "curve-style": "straight", "line-color": "#657d7e",
    "target-arrow-shape": "triangle", "target-arrow-color": "#657d7e",
  }},
];

function cardHeight(preview) {
  if (!preview) return 42;
  const textHeight = 24 + 12 * preview.lines.length;
  if (preview.kind === "forest" || preview.kind === "counts") return textHeight + 62;
  return textHeight + (preview.kind ? 44 : 4);
}

function graphElements(nodes, edges, positions = {}) {
  return [
    ...nodes.map(node => {
      const minWidth = node.card ? 152 : 136;
      const width = Math.max(minWidth, Math.min(256, Array.from(node.name).length * 9 + 18));
      const height = Math.max(cardHeight(node.card), cardHeight(node.fitted_card ?? node.card))
        + (node.has_posterior ? 16 : 0);
      return {
        data: { id: node.id, label: node.name, width, height, labelWidth: width - 16,
          labelOffset: node.card ? 12 - height / 2 : 0 },
        position: positions[node.id],
      };
    }),
    ...edges.map((edge, index) => ({ data: { ...edge, id: "edge-" + index } })),
  ];
}

function applyGraphRoutes(graph, routes) {
  graph.batch(() => {
    routes.forEach((route, index) => {
      if (!route) return;
      graph.getElementById("edge-" + index).style({
        "curve-style": "segments", "edge-distances": "node-position",
        "segment-weights": route.weights.join(" "),
        "segment-distances": route.distances.join(" "),
      });
    });
  });
}
