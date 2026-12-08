"use strict";

const model = JSON.parse(document.getElementById("model-data").textContent);
const colors = {
  Free: "#005fcc",
  Observed: "#aa4100",
  Deterministic: "#6e35a6",
  Data: "#087446",
  Potential: "#b31b64",
};
const labels = {
  Free: "Free variable",
  Observed: "Observed variable",
  Deterministic: "Deterministic",
  Data: "Data",
  Potential: "Potential",
};
const nodes = new Map(model.nodes.map(node => [node.id, node]));
const equationNames = mathLabels(model.nodes);
const graphElement = document.getElementById("graph");
const inspector = document.getElementById("inspector");
const details = document.getElementById("details");
const variablePanel = document.getElementById("variable-panel");
const variableToggle = document.getElementById("variable-toggle");
const variableFilter = document.getElementById("variable-filter");
let opener;

function append(parent, tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function swatch(parent, role) {
  append(parent, "span", undefined, "swatch").style.backgroundColor = colors[role];
}

function section(title) {
  const element = append(details, "section");
  append(element, "h3", title);
  return element;
}

function description(parent, entries, className) {
  const list = append(parent, "dl", undefined, className);
  for (const [label, value] of entries) {
    append(list, "dt", label);
    append(list, "dd", value);
  }
}

function renderChart(target, chart) {
  const histogram = chart.kind === "histogram";
  const mass = chart.kind === "mass";
  const binned = chart.kind === "binned";
  const trace = {
    x: chart.x,
    y: chart.y,
    type: histogram ? "histogram" : mass || binned ? "bar" : "scatter",
    ...(binned && chart.width ? { width: chart.width } : {}),
    mode: "lines",
    line: { color: chart.color ?? colors.Free, width: 2.5 },
    marker: { color: chart.color ?? colors.Free },
  };
  const layout = {
    margin: { t: 10, r: 12, b: 45, l: 64 },
    font: { family: "system-ui, sans-serif", color: "#172f32" },
    xaxis: { title: { text: "Value" }, ...(mass && chart.x.length <= 12 ? { tickvals: chart.x } : {}) },
    yaxis: { title: { text: histogram || binned ? "Count" : mass ? "Probability" : "Density" } },
    bargap: binned && chart.width ? 0 : 0.1,
  };
  Plotly.react(target, [trace], layout, { responsive: true, displayModeBar: false });
}

function clearCharts() {
  for (const plot of details.querySelectorAll(".js-plotly-plot")) Plotly.purge(plot);
}

function drawSelector(parent, label, options) {
  const field = append(parent, "label", undefined, "draw-field");
  append(field, "span", label);
  const select = append(field, "select");
  select.setAttribute("aria-label", label);
  options.forEach((text, index) => {
    append(select, "option", text).value = String(index);
  });
  return select;
}

function showModelChart(node) {
  const panel = section(node.role === "Free" ? "Prior distribution" : "Likelihood distribution");
  const chart = node.chart;
  if (!chart) {
    append(panel, "p", "A model probability plot is unavailable for this distribution.", "muted");
    return;
  }
  if (!chart.axes) {
    if (node.shape?.length) append(panel, "p", "Same marginal for each coordinate.", "muted");
    renderChart(append(panel, "div", undefined, "plot"), chart);
    return;
  }
  const coordinates = append(panel, "div", undefined, "draw-coordinates");
  const selectors = chart.axes.map(axis => drawSelector(coordinates, axis.name, axis.labels));
  const plot = append(panel, "div", undefined, "plot");
  function selectMarginal() {
    const row = selectors.reduce((index, select) =>
      index * select.options.length + select.selectedIndex, 0);
    renderChart(plot, chart.curves[chart.indices[row]]);
  }
  selectors.forEach(select => select.addEventListener("change", selectMarginal));
  selectMarginal();
}

function showDraws(node, groups, groupEntry) {
  const sources = Object.keys(groups);
  const titles = { posterior: "Posterior draws", prior: "Prior draws" };
  const panel = section(sources.length > 1 ? "Inference draws" : titles[sources[0]]);
  const source = sources.length > 1
    ? drawSelector(panel, "Draw source", sources.map(key => titles[key]))
    : null;
  const canCompare = Boolean(groups.posterior && (node.chart || groups.prior));
  let compare;
  if (canCompare) {
    const label = append(panel, "label");
    compare = append(label, "input");
    compare.type = "checkbox";
    append(label, "span", " Compare prior and posterior");
  }
  const coordinates = append(panel, "div", undefined, "draw-coordinates");
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  const plot = append(panel, "div", undefined, "plot");
  const selectedLabels = new Map();

  function selectSource() {
    const data = groups[compare?.checked ? "posterior" : sources[source?.selectedIndex ?? 0]];
    if (source) source.parentElement.hidden = Boolean(compare?.checked);
    coordinates.replaceChildren();
    const selectors = data.axes.map(axis => {
      const select = drawSelector(coordinates, axis.name, axis.labels);
      const [groupId, group] = groupEntry ?? [];
      const linked = group && data.axes.length === 1;
      if (linked) select.classList.add("group-coordinate");
      const current = linked ? group.labels[groupSelection.get(groupId)] : undefined;
      const previous = axis.labels.indexOf(current ?? selectedLabels.get(axis.name));
      if (previous !== -1) select.selectedIndex = previous;
      selectedLabels.set(axis.name, axis.labels[select.selectedIndex]);
      select.addEventListener("change", () => {
        selectedLabels.set(axis.name, axis.labels[select.selectedIndex]);
        if (linked) {
          const index = group.labels.indexOf(axis.labels[select.selectedIndex]);
          if (index >= 0) {
            groupSelection.set(groupId, index);
            details.querySelector(".forest-plot")?.dispatchEvent(new Event("group-selection"));
          }
        }
        selectCoordinate();
      });
      return select;
    });
    function selectCoordinate() {
      // The exporter stores one sample series per coordinate in row-major order.
      const row = selectors.reduce(
        (index, select, dim) => index * data.axes[dim].labels.length + select.selectedIndex, 0,
      );
      const values = data.values[row].filter(Number.isFinite);
      if (compare?.checked) {
        const selected = selectors.map((select, dim) => data.axes[dim].labels[select.selectedIndex]);
        const prior = matchingPrior(node.chart, data.axes, selected);
        const saved = groups.prior;
        const priorRow = saved?.axes.length === data.axes.length
          ? saved.axes.reduce((offset, axis, dim) => {
            const index = axis.name === data.axes[dim].name ? axis.labels.indexOf(selected[dim]) : -1;
            return offset < 0 || index < 0 ? -1 : offset * axis.labels.length + index;
          }, 0) : -1;
        const priorValues = saved?.values[priorRow]?.filter(Number.isFinite);
        const discrete = prior ? prior.kind === "mass" : /^(?:u?int|bool)/.test(node.dtype);
        const available = Boolean(values.length && (prior || priorValues?.length));
        plot.hidden = !available;
        status.textContent = available
          ? values.length + " of " + data.total + " posterior draws shown"
          : "Prior and posterior values are needed at this coordinate.";
        if (available) {
          Plotly.react(plot, comparisonTraces(prior, priorValues, values, discrete), {
            barmode: "overlay",
            margin: { t: 10, r: 12, b: 45, l: 64 },
            xaxis: { title: { text: "Value" } },
            yaxis: { title: { text: discrete ? "Probability" : "Density" } },
            legend: { orientation: "h" },
          }, chartConfig);
        } else if (plot.classList.contains("js-plotly-plot")) {
          Plotly.purge(plot);
        }
        return;
      }
      status.textContent = values.length
        ? values.length + " of " + data.total + " draws shown"
        : "No plottable draws at this coordinate.";
      plot.hidden = values.length === 0;
      if (values.length) {
        renderChart(plot, { kind: "histogram", x: values });
      } else if (plot.classList.contains("js-plotly-plot")) {
        Plotly.purge(plot);
      }
    }

    selectCoordinate();
  }

  source?.addEventListener("change", selectSource);
  compare?.addEventListener("change", selectSource);
  selectSource();
}

function showDataSummary(node) {
  const summary = node.summary;
  const histogram = section(node.role === "Observed" ? "Observed data" : "Data");
  let plot;
  if (summary?.histogram) {
    plot = append(histogram, "div", undefined, "plot");
  } else {
    const message = summary ? "No finite values to plot." : "Summary unavailable.";
    append(histogram, "p", message, "muted");
  }
  if (summary) {
    const stats = summary.stats;
    const metrics = [
      ["Mean", stats.mean],
      ["Median", stats.median],
      ["Sample SD", stats.std],
      ["Minimum", stats.min],
      ["Maximum", stats.max],
    ];
    const magnitude = Math.max(...metrics.map(([, value]) => Math.abs(value ?? 0)));
    const scientific = (magnitude > 0 && magnitude < 0.001) || magnitude >= 1e8;
    const format = new Intl.NumberFormat(undefined, node.dtype?.startsWith("float") ? {
      minimumFractionDigits: 3,
      maximumFractionDigits: 3,
      notation: scientific ? "scientific" : "standard",
    } : { maximumFractionDigits: 6 });
    const number = value => value == null ? "—" : format.format(value);
    description(section("Summary statistics"), [
      ["Count", stats.count.toLocaleString()],
      ...(stats.excluded ? [["Non-finite", stats.excluded.toLocaleString()]] : []),
      ...metrics.map(([label, value]) => [label, number(value)]),
    ], "summary-stats");
  }
  return plot;
}

function showDistribution(node) {
  const panel = section("Model distribution");
  const { family, parameters } = node.distribution;
  if (parameters?.length && parameters.every(parameter => !parameter.name.startsWith("Parameter "))) {
    const args = parameters.map(parameter => mathRow(
      mathIdentifier(greekNames.get(parameter.name) ?? parameter.name), mathOperator("="),
      parameter.tree ? mathExpression(parameter.tree, equationNames) : mathOperator("?"),
    ));
    const text = parameters.map(parameter => parameter.name + "=" + (parameter.expression ?? "?"));
    showEquation(panel,
      mathRow(mathIdentifier(equationNames.get(node.id)), mathOperator("∼"), mathCall(family, args)),
      node.name + " ~ " + family + "(" + text.join(", ") + ")",
    );
    const limitations = parameters.filter(parameter => parameter.note);
    if (limitations.length) {
      description(panel, limitations.map(parameter => [parameter.name, parameter.note]));
    }
    return;
  }

  append(panel, "p", family);
  if (parameters?.length) {
    description(panel, parameters.map(parameter =>
      [parameter.name, parameter.expression ?? parameter.note ?? "Expression unavailable"]));
  } else if (parameters === null) {
    append(panel, "p", "Parameter expressions unavailable", "muted");
  }
}

function showFormula(node) {
  const panel = section(node.role === "Potential" ? "Log-probability contribution" : "Formula");
  if (node.formula === null) {
    append(panel, "p", node.formula_note ?? "Formula unavailable.", "muted");
    return;
  }
  showEquation(panel, mathRow(
    mathIdentifier(equationNames.get(node.id)),
    mathOperator("="),
    mathExpression(node.formula_tree, equationNames),
  ), node.name + " = " + node.formula);
}

function showNode(node, trigger) {
  opener = trigger;
  clearCharts();
  inspector.classList.remove("relationship-expanded");
  details.replaceChildren();
  document.getElementById("inspector-title").textContent = node.name;
  const role = document.getElementById("inspector-role");
  role.textContent = labels[node.role];
  role.style.color = colors[node.role];
  const groups = model.relationships?.group_summaries ?? {};
  const ownGroup = groups[node.id];
  if (ownGroup?.counts) showGroupCounts(node.id, ownGroup);
  const dataPlot = !ownGroup?.counts && (node.role === "Observed" || node.role === "Data")
    ? showDataSummary(node) : null;
  description(details, [
    ["Type", node.dtype ?? "Unavailable"],
    ["Shape", node.shape === null ? "Unavailable" : node.shape.length
      ? node.shape.map(size => size ?? "?").join(" × ") : "Scalar"],
    ...(node.dims.length ? [["Dimensions", node.dims.map(dim => dim ?? "—").join(", ")]] : []),
  ]);
  if (node.distribution) showDistribution(node);
  if (node.role === "Deterministic" || node.role === "Potential") showFormula(node);

  const parents = model.edges.filter(edge => edge.target === node.id);
  if (parents.length) {
    const dependencies = section("Depends on");
    append(dependencies, "p", parents.map(edge => nodes.get(edge.source).name).join(", "));
  }

  if (!inspector.open) inspector.show();
  if (dataPlot) renderChart(dataPlot, {
    kind: "binned", ...node.summary.histogram, color: colors[node.role],
  });
  if (node.ordered_observations) showOrderedObservations(node);
  if (node.distribution && !parents.length) showModelChart(node);
  for (const entry of model.relationships?.targets[node.id] ?? []) {
    showRelationship(node, entry, model.relationships);
  }
  const draws = model.draws?.[node.id];
  if (draws) {
    const groupEntry = Object.entries(groups).find(([, group]) =>
      group?.coefficients.includes(node.id));
    if (groupEntry) showForest(node, draws.posterior, ...groupEntry);
    showPaths(node, draws);
    showDraws(node, draws, groupEntry);
  }
  inspector.scrollTop = 0;
}

function closeInspector() {
  inspector.close();
  clearCharts();
  opener?.focus();
}

document.getElementById("close").addEventListener("click", closeInspector);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && inspector.open && !variablePanel.matches(":popover-open")) {
    event.preventDefault();
    closeInspector();
  }
});

document.title = model.title + " · PyMC Visualizer";
const count = model.nodes.length;
document.getElementById("model-count").textContent =
  count + (count === 1 ? " variable" : " variables") + " · " +
  model.edges.length + (model.edges.length === 1 ? " dependency" : " dependencies");

const presentRoles = new Set(model.nodes.map(node => node.role));
for (const role of Object.keys(labels)) {
  if (!presentRoles.has(role)) continue;
  const item = append(document.getElementById("legend"), "li");
  swatch(item, role);
  append(item, "span", labels[role]);
}
const variableList = document.getElementById("variables");
const variableItems = model.nodes.map(node => {
  const item = append(variableList, "li");
  const button = append(item, "button", undefined, "variable");
  button.type = "button";
  swatch(button, node.role);
  append(button, "span", node.name);
  button.addEventListener("click", () => {
    variablePanel.hidePopover();
    showNode(node, variableToggle);
    document.getElementById("close").focus();
  });
  return { item, searchName: node.name.toLowerCase() };
});

variableFilter.addEventListener("input", () => {
  const query = variableFilter.value.trim().toLowerCase();
  let anyMatches = false;
  for (const { item, searchName } of variableItems) {
    item.hidden = !searchName.includes(query);
    if (!item.hidden) anyMatches = true;
  }
  variableList.scrollTop = 0;
  document.getElementById("no-matches").hidden = anyMatches;
});

function layoutGraph(graph) {
  const layout = new dagre.graphlib.Graph()
    .setGraph({ rankdir: "TB", nodesep: 36, ranksep: 72 })
    .setDefaultEdgeLabel(() => ({}));
  // Use exported order for deterministic tie breaks and actual rendered node dimensions.
  for (const node of graph.nodes()) {
    layout.setNode(node.id(), { width: node.outerWidth(), height: node.outerHeight() });
  }
  for (const { source, target } of model.edges) layout.setEdge(source, target);
  dagre.layout(layout);

  graph.batch(() => {
    graph.nodes().positions(node => layout.node(node.id()));
    for (const edge of graph.edges()) {
      const source = layout.node(edge.data("source"));
      const target = layout.node(edge.data("target"));
      const { points } = layout.edge(edge.data("source"), edge.data("target"));
      const dx = target.x - source.x;
      const dy = target.y - source.y;
      const length = Math.hypot(dx, dy);
      if (points.length <= 3 || !length) continue;

      // Cytoscape takes bend points as a fraction along the centerline and a signed offset.
      const weights = [];
      const distances = [];
      for (const point of points.slice(1, -1)) {
        const x = point.x - source.x;
        const y = point.y - source.y;
        weights.push((x * dx + y * dy) / (length * length));
        distances.push((y * dx - x * dy) / length);
      }
      edge.style({
        "curve-style": "segments", "edge-distances": "node-position",
        "segment-weights": weights.join(" "), "segment-distances": distances.join(" "),
      });
    }
  });
  graph.on("drag", "node", event => {
    // The automatic route belongs to the initial layout. Let the dragged edge follow its node.
    event.target.connectedEdges().removeStyle();
  });
}

function buildGraph() {
  graphElement.tabIndex = 0;
  const graph = cytoscape({
    container: graphElement,
    elements: [
      ...model.nodes.map(node => ({
        data: { id: node.id, label: node.name, color: colors[node.role] },
      })),
      ...model.edges.map(edge => ({ data: edge })),
    ],
    layout: { name: "preset", fit: false },
    minZoom: 0.01,
    maxZoom: 2.5,
    boxSelectionEnabled: false,
    style: [
      { selector: "node", style: {
        label: "data(label)", color: "#fff", "font-size": 14, "font-weight": 600,
        "text-valign": "center", "text-halign": "center", "text-wrap": "ellipsis",
        "text-max-width": 120, width: 136, height: 42, shape: "round-rectangle",
        "background-color": "data(color)", "text-outline-width": 0,
      }},
      { selector: "edge", style: {
        width: 1.7, "curve-style": "bezier", "line-color": "#657d7e",
        "target-arrow-shape": "triangle", "target-arrow-color": "#657d7e",
      }},
    ],
  });
  layoutGraph(graph);
  graph.on("tap", "node", event => showNode(nodes.get(event.target.id()), graphElement));
  function fitGraph() {
    graph.resize();
    graph.fit(undefined, Math.min(60, graph.width() * 0.16, graph.height() * 0.2));
  }
  document.getElementById("fit").addEventListener("click", fitGraph);
  fitGraph();
  new ResizeObserver(fitGraph).observe(graphElement);
  for (const [id, factor] of [["zoom-in", 1.2], ["zoom-out", 1 / 1.2]]) {
    document.getElementById(id).addEventListener("click", () => graph.zoom({
      level: graph.zoom() * factor,
      renderedPosition: { x: graph.width() / 2, y: graph.height() / 2 },
    }));
  }
}

if (count) {
  buildGraph();
} else {
  graphElement.hidden = true;
  document.getElementById("empty").hidden = false;
  variableToggle.disabled = true;
  for (const button of document.querySelectorAll(".controls button")) button.disabled = true;
}
