"use strict";

const nodeGap = 36;
const rankGap = 72;
const epsilon = 1e-6;

function dagreCandidate(nodes, edges, ranker, ranksep = rankGap) {
  const graph = new dagre.graphlib.Graph()
    .setGraph({ rankdir: "TB", nodesep: nodeGap, ranksep, ranker })
    .setDefaultEdgeLabel(() => ({}));
  for (const [id, size] of nodes) graph.setNode(id, { ...size });
  for (const { source, target } of edges) graph.setEdge(source, target);
  try {
    dagre.layout(graph);
  } catch (error) {
    if (error instanceof RangeError && error.message === "Maximum call stack size exceeded") {
      return null;
    }
    throw error;
  }
  return {
    positions: Object.fromEntries([...nodes.keys()].map(id => {
      const { x, y } = graph.node(id);
      return [id, { x, y }];
    })),
    bends: edges.map(({ source, target }) => {
      const { points } = graph.edge(source, target);
      return points.length > 3 ? points.slice(1, -1) : [];
    }),
  };
}

function staggeredCandidate(nodes, edges, baseline) {
  const destinations = new Map([...nodes.keys()].map(id => [id, []]));
  const hasParent = new Set();
  for (const { source, target } of edges) {
    destinations.get(source).push(target);
    hasParent.add(target);
  }
  const groups = new Map();
  for (const [id, targets] of destinations) {
    if (hasParent.has(id) || targets.length !== 2) continue;
    const key = targets.slice().sort().join(",");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(id);
  }
  // Two branches sharing several roots can cross in any two-row ordering.
  const roots = [...groups.values()].sort((a, b) => b.length - a.length)[0];
  if (!roots || roots.length < 2) return null;

  const [left, right] = destinations.get(roots[0]).sort(
    (a, b) => baseline.positions[a].x - baseline.positions[b].x,
  );
  const center = (baseline.positions[left].x + baseline.positions[right].x) / 2;
  const halfSpan = Math.max(...[...roots, left, right].map(id => nodes.get(id).width)) + rankGap;
  const top = Math.min(...roots.map(id => baseline.positions[id].y));
  const gap = Math.max(...roots.map(id => nodes.get(id).height)) + nodeGap;
  const stretch = (roots.length - 1) * gap;
  const positions = Object.fromEntries(Object.entries(baseline.positions).map(
    ([id, { x, y }]) => [id, { x, y: y > top ? y + stretch : y }],
  ));
  const branchY = Math.max(positions[left].y, positions[right].y, top + stretch + gap);
  positions[left] = { x: center - halfSpan, y: branchY };
  positions[right] = { x: center + halfSpan, y: branchY };
  const order = new Map(roots.map((id, index) => [id, index]));
  roots.forEach((id, index) => { positions[id] = { x: center, y: top + index * gap }; });
  const bends = edges.map(({ source, target }, edgeIndex) => {
    const index = order.get(source);
    if (index === undefined) {
      const shift = positions[source].y - baseline.positions[source].y;
      const movedTogether = shift === positions[target].y - baseline.positions[target].y &&
        positions[source].x === baseline.positions[source].x &&
        positions[target].x === baseline.positions[target].x;
      return movedTogether ? baseline.bends[edgeIndex].map(({ x, y }) => ({ x, y: y + shift })) : [];
    }
    if (index === roots.length - 1) return [];
    // Outer paths leave higher roots first, then turn down outside the central stack.
    const fraction = index / (roots.length - 1);
    const x = positions[target].x + (center - positions[target].x) * fraction;
    return [{ x, y: positions[source].y + 10 }];
  });
  return { positions, bends };
}

function graphRoutes(edges, { positions, bends }) {
  return {
    positions,
    routes: edges.map(({ source, target }, index) => {
      if (!bends[index].length) return null;
      const start = positions[source];
      const dx = positions[target].x - start.x;
      const dy = positions[target].y - start.y;
      const length = Math.hypot(dx, dy);
      if (!length) return null;
      const weights = [];
      const distances = [];
      // Cytoscape takes a fraction along the centerline and a signed offset per bend.
      for (const point of bends[index]) {
        const x = point.x - start.x;
        const y = point.y - start.y;
        weights.push((x * dx + y * dy) / (length * length));
        distances.push((y * dx - x * dy) / length);
      }
      return { weights, distances };
    }),
  };
}

function measureGraph(graph, layout) {
  graph.nodes().positions(node => layout.positions[node.id()]);
  graph.edges().removeStyle();
  applyGraphRoutes(graph, layout.routes);

  // Run the canvas renderer's geometry without event listeners, drawing, or DOM text metrics.
  const geometry = Object.create(cytoscape("renderer", "base").prototype);
  geometry.registerCalculationListeners = () => {};
  geometry.init({ cy: graph });
  geometry.recalculateRenderedStyle(graph.edges(), false);
  return {
    boxes: graph.nodes().map(node => ({
      id: node.id(),
      ...node.boundingBox({ includeLabels: false, includeOverlays: false, useCache: false }),
    })),
    paths: graph.edges().map(edge => [
      geometry.getSourceEndpoint(edge), ...(geometry.getSegmentPoints(edge) ?? []),
      geometry.getTargetEndpoint(edge),
    ]),
  };
}

function bounds(a, b) {
  return {
    x1: Math.min(a.x, b.x), x2: Math.max(a.x, b.x),
    y1: Math.min(a.y, b.y), y2: Math.max(a.y, b.y),
  };
}

function boxesMeet(a, b, margin = 0) {
  return a.x1 <= b.x2 + margin && b.x1 <= a.x2 + margin &&
    a.y1 <= b.y2 + margin && b.y1 <= a.y2 + margin;
}

function side(a, b, p) {
  const area = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
  return Math.abs(area) < epsilon ? 0 : Math.sign(area);
}

function samePoint(a, b) {
  return Math.abs(a.x - b.x) < epsilon && Math.abs(a.y - b.y) < epsilon;
}

function pointOnSegment(point, a, b) {
  return side(a, b, point) === 0 && boxesMeet(bounds(a, b), bounds(point, point), epsilon);
}

function segmentMeeting(a, b, c, d) {
  if (!boxesMeet(bounds(a, b), bounds(c, d), epsilon)) return null;
  const [p, q, r, s] = [side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)];
  if (p * q > 0 || r * s > 0) return null;
  if (p === 0 && q === 0 && r === 0 && s === 0) {
    for (const axis of ["x", "y"]) {
      const low = Math.max(Math.min(a[axis], b[axis]), Math.min(c[axis], d[axis]));
      const high = Math.min(Math.max(a[axis], b[axis]), Math.max(c[axis], d[axis]));
      if (high - low > epsilon) return "overlap";
    }
  }
  return "point";
}

function segments(points) {
  return points.slice(1).map((point, index) => [points[index], point]);
}

function pathMeetsBox(path, box) {
  const { x1, x2, y1, y2 } = box;
  const corners = [
    { x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }, { x: x1, y: y1 },
  ];
  const sides = segments(corners);
  return path.some(([a, b]) => boxesMeet(bounds(a, b), box) && (
    (a.x >= x1 && a.x <= x2 && a.y >= y1 && a.y <= y2) ||
    sides.some(([c, d]) => segmentMeeting(a, b, c, d))
  ));
}

function pathMeeting(first, second) {
  if (!boxesMeet(first.bounds, second.bounds, epsilon)) return null;
  const overlaps = [];
  const touches = [];
  let crossing = false;
  for (const [a, b] of first.segments) {
    for (const [c, d] of second.segments) {
      const meeting = segmentMeeting(a, b, c, d);
      if (meeting === "overlap") {
        overlaps.push([a, b, c, d]);
      } else if (meeting === "point") {
        const touch = [a, b, c, d].find(point =>
          pointOnSegment(point, a, b) && pointOnSegment(point, c, d),
        );
        if (touch) touches.push(touch);
        else crossing = true;
      }
    }
  }
  // Count a touch away from a shared attachment or an already counted overlap.
  crossing ||= touches.some(point =>
    !first.ends.some(([id, end]) => samePoint(point, end) &&
      second.ends.some(([other, end]) => id === other && samePoint(point, end))) &&
    !overlaps.some(([a, b, c, d]) => pointOnSegment(point, a, b) && pointOnSegment(point, c, d)),
  );
  return { overlap: overlaps.length > 0, crossing };
}

function graphScore(edges, layout, { boxes, paths }) {
  let blocked = 0;
  for (const [index, a] of boxes.entries()) {
    for (let j = index + 1; j < boxes.length; j++) {
      if (boxesMeet(a, boxes[j], -epsilon)) blocked++;
    }
  }
  let missing = 0;
  let crossings = 0;
  const visible = [];
  for (const [index, points] of paths.entries()) {
    if (points.some(point => !Number.isFinite(point?.x) || !Number.isFinite(point?.y))) {
      missing++;
      continue;
    }
    const { source, target } = edges[index];
    const pathBounds = points.map(point => bounds(point, point)).reduce(mergeBounds);
    const path = {
      segments: segments(points),
      ends: [[source, points[0]], [target, points.at(-1)]],
      bounds: pathBounds,
    };
    for (const box of boxes) {
      if (box.id !== source && box.id !== target && boxesMeet(pathBounds, box) &&
          pathMeetsBox(path.segments, box)) blocked++;
    }
    for (const other of visible) {
      const meeting = pathMeeting(path, other);
      if (meeting?.overlap) blocked++;
      if (meeting?.crossing) crossings++;
    }
    visible.push(path);
  }
  const { positions, routes } = layout;
  const againstFlow = edges.filter(({ source, target }) =>
    positions[source].y >= positions[target].y,
  ).length;
  const bendCount = routes.reduce((count, route) => count + (route?.weights.length ?? 0), 0);
  // Compare fitted font sizes at the reference viewport. Labels fit within their node boxes.
  const width = 1280;
  const height = 900;
  const inset = 2 * graphPadding(width, height);
  const extent = [...boxes, ...visible.map(path => path.bounds)].reduce(mergeBounds);
  const fittedFont = graphFontSize * Math.min(
    graphMaxZoom, (width - inset) / (extent.x2 - extent.x1),
    (height - inset) / (extent.y2 - extent.y1),
  );
  return [missing, blocked, crossings, againstFlow, bendCount, -fittedFont];
}

function mergeBounds(a, b) {
  return {
    x1: Math.min(a.x1, b.x1), x2: Math.max(a.x2, b.x2),
    y1: Math.min(a.y1, b.y1), y2: Math.max(a.y2, b.y2),
  };
}

function selectGraphLayout(input) {
  const { nodes, edges } = JSON.parse(input);
  const graph = cytoscape({
    headless: true, styleEnabled: true, style: graphStyle,
    layout: { name: "preset", fit: false }, elements: graphElements(nodes, edges),
  });
  const sizes = new Map(graph.nodes().map(node => [
    node.id(), { width: node.outerWidth(), height: node.outerHeight() },
  ]));
  const baseline = dagreCandidate(sizes, edges, "network-simplex");
  const candidates = [
    baseline,
    dagreCandidate(sizes, edges, "longest-path"),
    baseline && staggeredCandidate(sizes, edges, baseline),
  ];
  let best;
  let bestScore;
  function consider(candidate) {
    if (!candidate) return;
    const layout = graphRoutes(edges, candidate);
    const score = graphScore(edges, layout, measureGraph(graph, layout));
    const difference = bestScore && score.findIndex((value, index) => value !== bestScore[index]);
    if (!bestScore || (difference !== -1 && score[difference] < bestScore[difference])) {
      best = layout;
      bestScore = score;
    }
  }
  candidates.forEach(consider);
  // Steeper routes can clear neighboring boxes when a rank has mixed heights or many parents.
  for (const extra of [24, 48, 96]) {
    if (bestScore?.[0] !== 0 || bestScore[1] === 0) break;
    consider(dagreCandidate(sizes, edges, "network-simplex", rankGap + extra));
  }
  // Dagre uses insertion order to resolve ties within ranks. Try the other
  // order when the initial routes still meet or cross.
  if (bestScore?.[0] === 0 && (bestScore[1] || bestScore[2])) {
    const reversed = new Map([...sizes].reverse());
    consider(dagreCandidate(reversed, edges, "network-simplex", rankGap));
    if (bestScore[1] || bestScore[2]) {
      consider(dagreCandidate(reversed, edges, "network-simplex", rankGap + 24));
    }
  }
  if (bestScore?.[0] === 0) return JSON.stringify(best);

  // Deep graphs can exhaust Dagre's stack. Keep the report usable with a directed
  // breadth-first layout if no candidate could draw every edge.
  graph.layout({
    name: "breadthfirst", directed: true, fit: false, spacingFactor: 1.25,
    boundingBox: { x1: 0, y1: 0, w: 0, h: 0 },
  }).run();
  return JSON.stringify({
    positions: Object.fromEntries(graph.nodes().map(node => [node.id(), node.position()])),
    routes: edges.map(() => null),
  });
}
