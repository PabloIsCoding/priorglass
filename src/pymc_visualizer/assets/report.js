"use strict";

const model = JSON.parse(document.getElementById("model-data").textContent);
const colors = {
  Free: "#00685f",
  Observed: "#894822",
  Deterministic: "#504b96",
  Data: "#375671",
  Potential: "#7c3867",
};
const labels = {
  Free: "Free variable",
  Observed: "Observed variable",
  Deterministic: "Deterministic",
  Data: "Data",
  Potential: "Potential",
};
const nodes = new Map(model.nodes.map(node => [node.id, node]));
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

function description(parent, entries) {
  const list = append(parent, "dl");
  for (const [label, value] of entries) {
    append(list, "dt", label);
    append(list, "dd", value);
  }
}

function renderChart(target, chart) {
  const histogram = chart.kind === "histogram";
  const mass = chart.kind === "mass";
  const trace = {
    x: chart.x,
    y: chart.y,
    type: histogram ? "histogram" : mass ? "bar" : "scatter",
    mode: "lines",
    line: { color: "#00685f", width: 2.5 },
    marker: { color: "#00685f" },
  };
  const layout = {
    margin: { t: 10, r: 12, b: 45, l: 64 },
    font: { family: "system-ui, sans-serif", color: "#172f32" },
    xaxis: { title: { text: "Value" }, ...(mass ? { tickvals: [0, 1] } : {}) },
    yaxis: { title: { text: histogram ? "Count" : mass ? "Probability" : "Density" } },
    bargap: 0.1,
  };
  Plotly.newPlot(target, [trace], layout, { responsive: true, displayModeBar: false });
}

function clearChart() {
  const plot = details.querySelector(".plot");
  if (plot) Plotly.purge(plot);
}

function showNode(node, trigger) {
  opener = trigger;
  clearChart();
  details.replaceChildren();
  document.getElementById("inspector-title").textContent = node.name;
  document.getElementById("inspector-role").textContent = labels[node.role];
  description(details, [
    ["Type", node.dtype ?? "Unavailable"],
    ["Shape", node.shape === null ? "Unavailable" : node.shape.length
      ? node.shape.map(size => size ?? "?").join(" × ") : "Scalar"],
    ...(node.dims.length ? [["Dimensions", node.dims.map(dim => dim ?? "—").join(", ")]] : []),
  ]);
  if (node.distribution) {
    const distribution = section("Model distribution");
    append(distribution, "p", node.distribution.family);
    if (node.distribution.parameters?.length) {
      description(distribution, node.distribution.parameters.map(parameter =>
        [parameter.name, parameter.expression ?? "Expression unavailable"]));
    } else if (node.distribution.parameters === null) {
      append(distribution, "p", "Parameter expressions unavailable", "muted");
    }
  }
  if (node.role === "Deterministic" || node.role === "Potential") {
    const formula = section("Formula");
    if (node.formula === null) {
      append(formula, "p", "A readable formula is unavailable for this expression.", "muted");
    } else {
      append(formula, "code", node.name + " = " + node.formula);
    }
  }

  const parents = model.edges.filter(edge => edge.target === node.id);
  if (parents.length) {
    const dependencies = section("Depends on");
    append(dependencies, "p", parents.map(edge => nodes.get(edge.source).name).join(", "));
  }

  let chart = node.chart;
  let plot;
  if (chart) plot = append(section("Prior distribution"), "div", undefined, "plot");
  if (node.role === "Observed" || node.role === "Data") {
    const preview = section(node.role === "Observed" ? "Observed data" : "Data");
    if (node.preview === null) {
      append(preview, "p", "Values unavailable", "muted");
    } else {
      append(preview, "p", node.preview.length + " of " + node.value_count + " values", "muted");
      if (node.preview.length) append(preview, "code", JSON.stringify(node.preview));
      const numbers = node.preview.filter(Number.isFinite);
      if (node.role === "Observed" && numbers.length) {
        chart = { kind: "histogram", x: numbers };
        plot = append(section("Histogram of previewed observations"), "div", undefined, "plot");
      }
    }
  }
  if (!inspector.open) inspector.show();
  inspector.scrollTop = 0;
  if (chart) renderChart(plot, chart);
}

function closeInspector() {
  inspector.close();
  clearChart();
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
    layout: { name: "breadthfirst", directed: true, padding: 48, spacingFactor: 1.35 },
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
  graph.on("tap", "node", event => showNode(nodes.get(event.target.id()), graphElement));
  function fitGraph() {
    graph.resize();
    graph.fit(undefined, Math.min(60, graph.width() * 0.16, graph.height() * 0.2));
  }
  document.getElementById("fit").addEventListener("click", fitGraph);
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
