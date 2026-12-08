"use strict";

const graphFontSize = 14;
const graphMaxZoom = 2.5;
const graphPadding = (width, height) => Math.min(60, width * 0.16, height * 0.2);
const graphStyle = [
  { selector: "node", style: {
    "font-size": graphFontSize, "font-weight": 600,
    "text-valign": "center", "text-halign": "center", "text-wrap": "ellipsis",
    width: "data(width)", height: 42, shape: "round-rectangle",
    "text-max-width": "data(labelWidth)",
  }},
  { selector: "edge", style: {
    width: 1.7, "curve-style": "straight", "line-color": "#657d7e",
    "target-arrow-shape": "triangle", "target-arrow-color": "#657d7e",
  }},
];

function graphElements(nodes, edges, positions = {}) {
  return [
    ...nodes.map(node => {
      const width = Math.max(136, Math.min(256, Array.from(node.name).length * 9 + 18));
      return {
        data: { id: node.id, label: node.name, width, labelWidth: width - 16 },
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
