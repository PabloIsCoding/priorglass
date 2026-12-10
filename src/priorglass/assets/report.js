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
const modelView = document.getElementById("model-view");
const nodeView = document.getElementById("node-view");
const exceptions = document.getElementById("view-exceptions");
const fitLabels = { before: "Before fitting", after: "After fitting" };
const drawTitles = { posterior: "Posterior", prior: "Prior" };
const nodeViews = new Map();
const nodeControls = new Map();
const fitted = model.nodes.some(node => node.has_posterior);
let graphView = fitted ? "after" : "before";
let graph, openNode;
let opener;

function viewFor(node) {
  return nodeViews.get(node.id) ?? graphView;
}

function activeCard(node) {
  return viewFor(node) === "after" ? node.fitted_card ?? node.card : node.card;
}

function usableDraws(draws) {
  return draws && (draws.forest || draws.values.some(row => row.some(Number.isFinite)));
}

function viewOverride(node) {
  const view = nodeViews.get(node.id);
  return view !== graphView ? fitLabels[view] : undefined;
}

function setPressed(control, selected) {
  for (const button of control.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === selected));
  }
}

function selectView(view, node) {
  const previousInspectorView = inspector.open ? viewFor(openNode) : null;
  if (!node) {
    graphView = view;
    nodeViews.clear();
  } else if (view === "follow") {
    nodeViews.delete(node.id);
  } else {
    nodeViews.set(node.id, view);
  }

  setPressed(modelView, graphView);
  const count = [...nodeViews.values()].filter(selected => selected !== graphView).length;
  exceptions.hidden = !count;
  exceptions.textContent = count + (count === 1 ? " override" : " overrides");
  graph?.batch(() => {
    for (const affected of node ? [node] : nodes.values()) {
      updateVariableSummary(affected);
      graph.getElementById(affected.id).toggleClass("view-override", Boolean(viewOverride(affected)));
    }
  });
  graph?.forceRender();
  if (!inspector.open) return;
  if (viewFor(openNode) !== previousInspectorView) showNode(openNode, opener, true);
  else setPressed(nodeView, nodeViews.get(openNode.id) ?? "follow");
}

modelView.hidden = !fitted;
document.getElementById("static-view").hidden = fitted;
setPressed(modelView, graphView);
for (const button of modelView.querySelectorAll("button")) {
  button.addEventListener("click", () => selectView(button.dataset.view));
}
for (const button of nodeView.querySelectorAll("button")) {
  button.addEventListener("click", () => selectView(button.dataset.view, openNode));
}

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

function section(title, parent = details) {
  const element = append(parent, "section");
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

let coordinatePickerCount = 0;

function coordinateLabels(axis) {
  const counts = new Map();
  for (const label of axis.labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  if (counts.size === axis.labels.length) return axis.labels;
  const seen = new Map();
  return axis.labels.map(label => {
    if (counts.get(label) === 1) return label;
    const occurrence = (seen.get(label) ?? 0) + 1;
    seen.set(label, occurrence);
    return label + " (" + occurrence + " of " + counts.get(label) + ")";
  });
}

function coordinatePicker(parent, axis, onChange) {
  const { name } = axis;
  const labels = coordinateLabels(axis);
  const order = axis.model_order ?? labels.map((_, index) => index);
  if (labels.length === 1) {
    const field = append(parent, "div", undefined, "draw-field");
    append(field, "span", name);
    const label = append(field, "span", labels[0]);
    label.tabIndex = -1;
    const choose = document.createElement("button");
    choose.textContent = "Use " + labels[0];
    choose.type = "button";
    let selected = 0;
    const picker = {
      get selectedIndex() { return selected; },
      set selectedIndex(index) {
        selected = index;
        if (index < 0) label.replaceWith(choose);
        else choose.replaceWith(label);
      },
    };
    choose.addEventListener("click", () => {
      picker.selectedIndex = 0;
      onChange(0);
      label.focus();
    });
    return picker;
  }
  if (labels.length > 6) {
    // Native select provides keyboard lookup and a compact collapsed list.
    const select = drawSelector(parent, name, order.map(index => labels[index]));
    select.addEventListener("change", () => onChange(order[select.selectedIndex]));
    return {
      get selectedIndex() { return order[select.selectedIndex] ?? -1; },
      set selectedIndex(index) { select.selectedIndex = order.indexOf(index); },
    };
  }
  const field = append(parent, "fieldset", undefined, "coordinate-choices");
  append(field, "legend", name);
  const choices = append(field, "div");
  const group = "coordinate-" + ++coordinatePickerCount;
  let selected = -1;
  const inputs = order.map(index => {
    const label = append(choices, "label");
    const input = append(label, "input");
    input.type = "radio";
    input.name = group;
    append(label, "span", labels[index]);
    input.addEventListener("change", () => {
      selected = index;
      onChange(index);
    });
    return input;
  });
  return {
    get selectedIndex() { return selected; },
    set selectedIndex(index) {
      selected = index;
      inputs.forEach((input, i) => { input.checked = order[i] === index; });
    },
  };
}

function coordinateSelection(coordinates, modelAxes, savedDraws, [groupId, group] = []) {
  const sources = Object.values(savedDraws).map(draws => draws.axes);
  if (modelAxes) sources.push(modelAxes);
  const isGroupAxis = axis => group && axis.position === 0;
  const matrix = savedDraws.posterior?.group_comparison ? savedDraws.posterior.axes[0] : null;
  const groupRow = (axis, index) => axis === matrix ? axisOrder(axis)[index] ?? -1
    : coordinateIndex(axis, group, index);

  function select(axes, dim, index, explicit) {
    for (const target of sources) {
      const saved = axes !== modelAxes && target !== modelAxes;
      const matches = matchingAxes(target, axes, saved);
      const match = matches.indexOf(dim);
      if (match >= 0) {
        const axis = target[match];
        if (!explicit && coordinates.has(axis)) continue;
        const selected = coordinateIndex(axis, axes[dim], index, saved);
        if (explicit || selected >= 0) coordinates.set(axis, selected);
      } else if (explicit) {
        // The selected axis could correspond to any unmatched axis in this source.
        target.forEach((axis, i) => { if (matches[i] < 0) coordinates.set(axis, -1); });
      }
    }
  }
  return {
    index(axis, fallback = axis.model_order?.[0] ?? 0) {
      if (isGroupAxis(axis) && groupSelection.has(groupId)) {
        return groupRow(axis, groupSelection.get(groupId));
      }
      if (coordinates.has(axis)) return coordinates.get(axis);
      return isGroupAxis(axis) ? Math.max(0, groupRow(axis, 0)) : fallback;
    },
    set(axes, dim, index) {
      select(axes, dim, index, true);
      if (isGroupAxis(axes[dim])) {
        const groupIndex = axes[dim] === matrix ? axisOrder(matrix).indexOf(index)
          : coordinateIndex(group, axes[dim], index);
        if (groupIndex >= 0) groupSelection.set(groupId, groupIndex);
        else groupSelection.delete(groupId);
      }
    },
    remember(axes, dim, index) {
      if (index >= 0 && !coordinates.has(axes[dim])) select(axes, dim, index, false);
    },
  };
}

const unavailableCoordinate = "The selected coordinate is unavailable in this source. Choose a coordinate.";

function syncCoordinateSelectors(axes, selectors, selection) {
  axes.forEach((axis, index) => {
    const current = selection.index(axis);
    selectors[index].selectedIndex = current;
    selection.remember(axes, index, current);
  });
}

function coordinateRow(axes, indices) {
  // The exporter stores one sample series or marginal per coordinate in row-major order.
  return indices.reduce((row, index, dimension) =>
    row < 0 || index < 0 ? -1 : row * axes[dimension].labels.length + index, 0);
}

function hideCoordinatePlot(plot) {
  plot.hidden = true;
  if (plot.classList.contains("js-plotly-plot")) Plotly.purge(plot);
}

function showModelChart(node, selection, syncDraws, parent) {
  const panel = section(node.role === "Free" ? "Prior distribution" : "Likelihood distribution",
    parent);
  const chart = node.chart;
  if (!chart) {
    const note = node.distribution.probability_note
      ?? "A model probability plot is unavailable for this distribution.";
    append(panel, "p", note, "muted");
    return;
  }
  if (!chart.axes) {
    if (node.shape?.length) append(panel, "p", "Same marginal for each coordinate.", "muted");
    renderChart(append(panel, "div", undefined, "plot"), chart);
    return;
  }
  const coordinates = append(panel, "div", undefined, "draw-coordinates");
  const selectors = chart.axes.map((axis, dim) => coordinatePicker(coordinates, axis, index => {
    selection.set(chart.axes, dim, index);
    selectMarginal();
    syncDraws();
  }));
  const status = append(panel, "p", unavailableCoordinate, "muted");
  status.setAttribute("role", "status");
  const plot = append(panel, "div", undefined, "plot");
  function selectMarginal() {
    const row = coordinateRow(chart.axes, selectors.map(select => select.selectedIndex));
    status.hidden = row >= 0;
    if (row < 0) {
      hideCoordinatePlot(plot);
      return;
    }
    plot.hidden = false;
    renderChart(plot, chart.curves[chart.indices[row]]);
  }
  function syncCoordinates() {
    syncCoordinateSelectors(chart.axes, selectors, selection);
    selectMarginal();
  }
  syncCoordinates();
  return syncCoordinates;
}

function showDraws(node, groups, highlightCoordinate, selection, syncPrior, parent, state) {
  const sources = Object.keys(groups);
  const panel = section(sources.length > 1 ? "Inference draws" : drawTitles[sources[0]] + " draws", parent);
  panel.classList.add("draw-details");
  panel.firstElementChild.tabIndex = -1;
  const source = sources.length > 1
    ? drawSelector(panel, "Draw source", sources.map(key => drawTitles[key] + " draws"))
    : null;
  if (source && sources.includes(state.source)) source.selectedIndex = sources.indexOf(state.source);
  const canCompare = groups.posterior && (
    (node.chart && (!model.selective || !node.chart.axes ||
      canCompareDrawAxes(node.chart.axes, groups.posterior.axes, false))) ||
    (groups.prior && (!model.selective ||
      canCompareDrawAxes(groups.prior.axes, groups.posterior.axes, true)))
  );
  let compare;
  if (canCompare) {
    const label = append(panel, "label");
    compare = append(label, "input");
    compare.type = "checkbox";
    compare.checked = Boolean(state.compare);
    append(label, "span", " Compare prior and posterior");
  }
  const coordinates = append(panel, "div", undefined, "draw-coordinates");
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  const plot = append(panel, "div", undefined, "plot");
  let syncCoordinates;

  function selectSource() {
    const data = groups[compare?.checked ? "posterior" : sources[source?.selectedIndex ?? 0]];
    if (source) source.parentElement.hidden = Boolean(compare?.checked);
    coordinates.replaceChildren();
    const selectors = data.axes.map((axis, dim) => coordinatePicker(coordinates, axis, index => {
      selection.set(data.axes, dim, index);
      selectCoordinate();
      syncPrior?.();
    }));
    function selectCoordinate() {
      const selected = selectors.map(select => select.selectedIndex);
      if (highlightCoordinate) {
        highlightCoordinate(coordinateIndex(
          groups.posterior.axes[0], data.axes[0], selected[0], true,
        ));
      }
      const row = coordinateRow(data.axes, selected);
      if (row < 0) {
        status.textContent = unavailableCoordinate;
        hideCoordinatePlot(plot);
        return;
      }
      const values = data.values[row].filter(Number.isFinite);
      if (compare?.checked) {
        const prior = matchingPrior(node.chart, data.axes, selected);
        const saved = groups.prior;
        const priorRow = saved ? matchingCoordinateRow(saved.axes, data.axes, selected, true) : -1;
        const priorValues = saved?.values[priorRow]?.filter(Number.isFinite);
        const discrete = prior ? prior.kind === "mass" : /^(?:u?int|bool)/.test(node.dtype);
        const available = Boolean(values.length && (prior || priorValues?.length));
        plot.hidden = !available;
        status.textContent = available
          ? values.length + " of " + data.total + " posterior draws shown"
          : "Matched prior and posterior values are needed at this coordinate. You can inspect each source separately.";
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

    syncCoordinates = () => {
      syncCoordinateSelectors(data.axes, selectors, selection);
      selectCoordinate();
    };
    syncCoordinates();
  }

  source?.addEventListener("change", () => {
    state.source = sources[source.selectedIndex];
    selectSource();
  });
  compare?.addEventListener("change", () => {
    state.compare = compare.checked;
    selectSource();
  });
  selectSource();
  return {
    syncCoordinates: () => syncCoordinates(),
    selectPosteriorCoordinate(index) {
      state.source = "posterior";
      state.compare = false;
      if (source) source.selectedIndex = sources.indexOf("posterior");
      if (compare) compare.checked = false;
      selection.set(groups.posterior.axes, 0, index);
      selectSource();
      syncPrior?.();
    },
  };
}

function showDataSummary(node, parent) {
  const summary = node.summary;
  const histogram = section(node.role === "Observed" ? "Observed data" : "Data", parent);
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
    description(section("Summary statistics", parent), [
      ["Count", stats.count.toLocaleString()],
      ...(stats.excluded ? [["Non-finite", stats.excluded.toLocaleString()]] : []),
      ...["lower", "upper"].flatMap(bound => {
        const count = summary.censoring?.[bound];
        return count == null ? [] : [[`At ${bound} bound`, count.toLocaleString()]];
      }),
      ...metrics.map(([label, value]) => [label, number(value)]),
    ], "summary-stats");
  }
  return plot;
}

function showPublishedDetails(node, controls) {
  if (node.recorded_values) {
    const { values, total } = node.recorded_values;
    const label = node.role === "Observed" ? "Observed values" : "Data values";
    const panel = plotDisclosure(label + " · " + values.length + " of " + total, controls, "rows");
    if (panel.open) showValues();
    panel.addEventListener("toggle", () => {
      if (panel.open) showValues();
    });
    function showValues() {
      if (panel.querySelector("dl")) return;
      description(panel, values.map((value, index) => [String(index), value == null ? "—" : String(value)]));
    }
  }

  const dimensions = [...new Set(node.dims)].filter(dim => Object.hasOwn(model.coordinate_labels, dim));
  if (dimensions.length) {
    const panel = plotDisclosure("Coordinate labels", controls, "publishedLabels");
    if (panel.open) showLabels();
    panel.addEventListener("toggle", () => {
      if (panel.open) showLabels();
    });
    function showLabels() {
      if (panel.querySelector("dl")) return;
      description(panel, dimensions.map(dim => [dim, model.coordinate_labels[dim].labels.join(", ")]));
    }
  }
}

function retainedDrawInput(controls, retained, state) {
  if (retained <= 1) return null;
  const field = append(controls, "label", undefined, "draw-field");
  append(field, "span", "Retained draw");
  const draw = append(field, "input");
  draw.type = "number";
  draw.min = "1";
  draw.max = String(retained);
  draw.value = String(Math.min(state.draw ?? 1, retained));
  return draw;
}

function showMeasurements(node, before, state) {
  const { axis, latent, observed, standard_errors, sources } = node.measurements;
  const source = !before && sources.posterior ? "posterior" : "prior";
  const order = sources[source];
  const data = order && model.draws[latent][source];
  const retained = data?.values[0].length ?? 0;
  const panel = section("Measurement by " + axis.name);
  const plot = append(panel, "div", undefined, "plot measurement-plot");
  const legend = append(panel, "ul", undefined, "comparison-legend");
  const guide = (text, color, symbol) => {
    const item = append(legend, "li");
    const marker = append(item, "span", symbol);
    marker.style.color = color;
    marker.setAttribute("aria-hidden", "true");
    append(item, "span", text);
  };
  const title = drawTitles[source];
  guide("Recorded measurement ±1 standard error", colors.Observed, "●");
  if (data) guide(title + " latent draw", colors.Free, "◆");
  const controls = append(panel, "div", undefined, "draw-coordinates");
  const row = coordinatePicker(controls, axis, update);
  row.selectedIndex = state.row ?? 0;
  const draw = retainedDrawInput(controls, retained, state);
  const values = append(panel, "dl");
  values.setAttribute("aria-live", "polite");
  const cell = label => {
    append(values, "dt", label);
    return append(values, "dd");
  };
  const recorded = cell("Recorded measurement · " + node.name);
  const error = cell("Measurement standard error");
  const estimate = cell("Latent estimate · " + nodes.get(latent).name);
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  function update() {
    const index = row.selectedIndex;
    const drawIndex = draw?.valueAsNumber ?? 1;
    const value = data?.values[order[index]]?.[drawIndex - 1];
    recorded.textContent = observed[index] ?? "—";
    error.textContent = standard_errors[index];
    estimate.textContent = value ?? "—";
    if (!data) {
      status.textContent = "No aligned latent draws in this view.";
    } else if (value == null) {
      status.textContent = "No latent estimate for this coordinate and retained draw.";
    } else {
      status.textContent = title + " draw " + drawIndex + " of " + retained + " retained";
    }
    state.row = index;
    if (Number.isInteger(drawIndex) && drawIndex >= 1 && drawIndex <= retained) state.draw = drawIndex;
    const x = coordinateLabels(axis).map(plotLabel);
    const traces = [{
      type: "scatter", mode: "markers", x, y: observed,
      name: "Recorded measurement",
      error_y: { type: "data", array: standard_errors, visible: true, color: colors.Observed },
      marker: { color: colors.Observed, size: x.map((_, region) => region === index ? 10 : 7) },
      customdata: standard_errors,
      hovertemplate: "%{x}<br>Recorded %{y}<br>Standard error %{customdata}<extra></extra>",
    }];
    if (data) traces.push({
      type: "scatter", mode: "markers", x,
      y: order.map(row => data.values[row][drawIndex - 1] ?? null),
      name: title + " latent draw",
      marker: { color: colors.Free, symbol: "diamond-open", size: x.map((_, region) => region === index ? 11 : 8) },
      hovertemplate: "%{x}<br>%{y}<extra>%{fullData.name}</extra>",
    });
    Plotly.react(plot, traces, {
      showlegend: false, margin: { t: 10, r: 12, b: 45, l: 45 },
      xaxis: { type: "category", categoryorder: "array", categoryarray: x,
        title: { text: plotLabel(axis.name) }, automargin: true },
      yaxis: { title: { text: plotLabel(node.name) }, automargin: true },
    }, chartConfig);
  }
  draw?.addEventListener("input", update);
  update();
  plot.on("plotly_click", event => {
    const index = event.points[0]?.pointNumber;
    if (index == null) return;
    row.selectedIndex = index;
    update();
  });
}

function probabilityVectorTotal(values) {
  if (!values.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) return null;
  const total = values.reduce((sum, value) => sum + value, 0);
  return Math.abs(total - 1) < 1e-6 ? total : null;
}

function showCategories(node, before, state) {
  const { variable, axes, sources } = node.categories;
  const category = axes.at(-1);
  const row = axes.length === 2 ? axes[0] : null;
  const source = !before && sources.posterior ? "posterior" : "prior";
  const order = sources[source];
  const data = order && model.draws[variable][source];
  const panel = section("Category probabilities");
  const controls = append(panel, "div", undefined, "draw-coordinates");
  const rowSelect = data && row && coordinatePicker(controls, row, update);
  if (rowSelect) rowSelect.selectedIndex = state.row ?? 0;
  const retained = data?.values[0].length ?? 0;
  const draw = retainedDrawInput(controls, retained, state);
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  const table = append(panel, "table", undefined, "category-table");
  table.setAttribute("aria-label", "Category probabilities");
  const headers = append(append(table, "thead"), "tr");
  for (const label of [category.name, "Likelihood index", ...(data ? ["Probability"] : [])]) {
    append(headers, "th", label).scope = "col";
  }
  const body = append(table, "tbody");
  const cells = category.labels.map((label, index) => {
    const entry = append(body, "tr");
    append(entry, "th", label).scope = "row";
    append(entry, "td", String(index));
    return data ? append(entry, "td") : null;
  });
  if (!data) {
    status.textContent = "No aligned probability draws in this view.";
    return;
  }
  const footer = append(append(table, "tfoot"), "tr");
  const totalLabel = append(footer, "th", "Total");
  totalLabel.scope = "row";
  totalLabel.colSpan = 2;
  const totalCell = append(footer, "td");
  function update() {
    const index = draw?.valueAsNumber ?? 1;
    const rowIndex = rowSelect?.selectedIndex ?? 0;
    const start = row ? order[0][rowIndex] * category.labels.length : 0;
    const values = order.at(-1).map(offset => data.values[start + offset][index - 1]);
    const total = probabilityVectorTotal(values);
    const valid = total !== null;
    const title = source === "posterior" ? "Posterior" : "Prior";
    status.textContent = valid
      ? title + " draw " + index + " of " + retained + " retained"
      : "This retained draw and coordinate do not have a complete probability vector.";
    cells.forEach((cell, i) => { cell.textContent = valid ? values[i].toPrecision(8) : "—"; });
    totalCell.textContent = valid ? total.toPrecision(8) : "—";
    state.row = rowIndex;
    if (Number.isInteger(index) && index >= 1 && index <= retained) state.draw = index;
  }
  draw?.addEventListener("input", update);
  update();
}

function mathDistributionParameter(parameter) {
  return mathRow(
    mathIdentifier(mathParameterLabel(parameter)), mathOperator("="), mathDistributionValue(parameter),
  );
}

function mathParameterLabel(parameter) {
  return greekNames.get(parameter.name) ?? parameter.name;
}

function mathDistributionValue(parameter) {
  if (parameter.tree) {
    return mathExpression(parameter.tree, equationNames);
  }
  if (parameter.distribution) {
    const { family, parameters } = parameter.distribution;
    return parameters
      ? mathCall(family, parameters.map(mathDistributionParameter))
      : mathIdentifier(family);
  }
  return mathOperator("?");
}

function showDistribution(node, parents) {
  const panel = section("Model distribution");
  const { family, parameters, explanation, display_name: displayName = family } = node.distribution;
  if (parameters?.length && parameters.every(parameter => !parameter.name.startsWith("Parameter "))) {
    const nodeLabel = equationNames.get(node.id);
    const statement = args => mathRow(
      mathIdentifier(nodeLabel), mathOperator("∼", "after"), mathCall(family, args),
    );
    const text = compact => {
      const args = parameters.map(parameter => {
        const expression = compact ? parameter.compact_expression ?? parameter.expression : parameter.expression;
        return parameter.name + "=" + (expression ?? "?");
      });
      return node.name + " ~ " + family + "(" + args.join(", ") + ")";
    };
    showEquation(panel,
      statement(parameters.map(mathDistributionParameter)),
      text(false), text(true),
      () => {
        const modelLabels = new Set([nodeLabel, ...parents.map(edge => equationNames.get(edge.source))]);
        const parameterName = parameter => {
          const label = mathParameterLabel(parameter);
          const symbol = mathIdentifier(label);
          return modelLabels.has(label)
            ? mathElement("msub", [symbol, mathIdentifier(family)])
            : symbol;
        };
        return [
          statement(parameters.map(parameterName)),
          ...parameters.map(parameter => mathRow(
            parameterName(parameter), mathOperator("=", "after"), mathDistributionValue(parameter),
          )),
        ];
      },
    );
    if (explanation) append(panel, "p", explanation);
    const limitations = parameters.filter(parameter => parameter.note);
    if (limitations.length) {
      description(panel, limitations.map(parameter => [parameter.name, parameter.note]));
    }
    return;
  }

  append(panel, "p", displayName);
  if (parameters?.length) {
    description(panel, parameters.map(parameter =>
      [parameter.name, parameter.compact_expression ?? parameter.expression
        ?? parameter.note ?? "Expression unavailable"]));
    const rounded = parameters.filter(parameter => parameter.compact_expression !== undefined);
    if (rounded.length) {
      showPlainText(panel, rounded.map(parameter => parameter.name + " = " + parameter.expression).join("\n"));
    }
  } else if (parameters === null) {
    append(panel, "p", "Parameter expressions unavailable", "muted");
  }
  if (explanation) append(panel, "p", explanation);
}

function showFormula(node) {
  const panel = section(node.role === "Potential" ? "Log-probability contribution" : "Formula");
  if (node.formula === null) {
    append(panel, "p", node.formula_note ?? "Formula unavailable.", "muted");
    return;
  }
  showEquation(panel, mathRow(
    mathIdentifier(equationNames.get(node.id)),
    mathOperator("=", "after"),
    mathExpression(node.formula_tree, equationNames),
  ), node.name + " = " + node.formula, node.name + " = " + (node.compact_formula ?? node.formula));
  if (node.formula_note) append(panel, "p", node.formula_note);
}

function plotDisclosure(label, controls, key) {
  const fold = append(details, "details", undefined, "plot-disclosure");
  append(fold, "summary", label);
  fold.open = Boolean(controls[key]);
  fold.addEventListener("toggle", () => {
    if (!fold.isConnected) return;
    controls[key] = fold.open;
    if (fold.open) {
      for (const plot of fold.querySelectorAll(".js-plotly-plot")) {
        Plotly.Plots.resize(plot).catch(() => {});
      }
    }
  });
  return fold;
}

function showNode(node, trigger, switching = false) {
  openNode = node;
  opener = trigger;
  const scroll = switching ? inspector.scrollTop : 0;
  clearCharts();
  if (!switching) inspector.classList.remove("relationship-expanded");
  details.replaceChildren();
  nodeView.hidden = !node.has_posterior;
  setPressed(nodeView, nodeViews.get(node.id) ?? "follow");
  if (!nodeControls.has(node.id)) {
    nodeControls.set(node.id, {
      coordinates: new Map(), relationships: new Map(), paths: {}, draws: {}, overviews: new Map(),
    });
  }
  const controls = nodeControls.get(node.id);
  const before = viewFor(node) === "before";
  document.getElementById("inspector-title").textContent = node.name;
  const role = document.getElementById("inspector-role");
  role.textContent = labels[node.role];
  role.style.color = colors[node.role];
  const groups = model.relationships?.group_summaries ?? {};
  const savedDraws = model.draws?.[node.id] ?? {};
  const draws = Object.fromEntries(Object.entries(savedDraws).filter(
    ([source, group]) => (!before || source === "prior") && usableDraws(group),
  ));
  const forest = draws.posterior?.forest;
  const groupId = savedDraws.posterior?.group_comparison?.group ?? savedDraws.posterior?.forest?.group;
  const groupEntry = groupId != null ? [groupId, groups[groupId]]
    : Object.entries(groups).find(([, group]) => group?.coefficients.includes(node.id));
  const selection = coordinateSelection(controls.coordinates, node.chart?.axes, savedDraws, groupEntry);
  const source = Object.hasOwn(draws, controls.draws.source) ? controls.draws.source : Object.keys(draws)[0];
  const projectedTime = draws[source]?.opening === "probabilities"
    ? draws[source].time?.choices.find(choice => choice.axis === controls.categoryTime)
    : undefined;
  const refocus = target => {
    showNode(node, opener, true);
    details.querySelector(target)?.focus();
  };
  if (!inspector.open) inspector.show();
  const timePlot = projectedTime ? null : showTimePlot(node, draws, controls.paths, source, (key, axis) => {
    controls.draws.source = key;
    controls.categoryTime = axis;
    controls.arrayDetail = false;
    refocus(".probability-comparison .probability-plot, .probability-comparison .draw-detail-link");
  });
  const hasTime = timePlot?.hasPlot;
  const opening = hasTime ? null : draws[source]?.opening;
  const forestOpen = opening === "forest";
  const probabilities = opening === "probabilities";
  const grouped = opening === "group_coefficients";
  const dimensions = source && !hasTime && !forestOpen ? overviewDimensions(draws[source]) : [];
  const hasOverview = dimensions.length || probabilities || grouped;
  const relationships = model.relationships;
  const targets = relationships?.targets[node.id] ?? [];
  for (const entry of targets) {
    if (!controls.relationships.has(entry)) controls.relationships.set(entry, {});
  }
  const primaryRelationship = node.role === "Deterministic" && !hasTime && !opening && !controls.arrayDetail
    ? targets.find(entry => entry.plot && !entry.parameter && !entry.note &&
      controls.relationships.get(entry).open !== false &&
      Object.keys(relationshipSources(relationships.plots[entry.plot], before)).length)
    : undefined;
  if (primaryRelationship) {
    showRelationship(node, primaryRelationship, relationships, before,
      controls.relationships.get(primaryRelationship), true);
  }
  let coordinateParent = details;
  let drawControls, highlightCoordinate;
  const changeSource = next => {
    controls.draws.source = next;
    controls.paths.source = next;
    refocus(".draw-field select[aria-label='Draw source'], .probability-comparison .probability-plot");
  };
  const inspect = selected => {
    if (Object.keys(draws).length > 1) controls.draws.source = selected;
    controls.draws.compare = false;
    controls.arrayDetail = true;
    refocus(".coordinate-detail .draw-details > h3");
  };
  const onForestSelect = index => {
    controls.arrayDetail = true;
    if (drawControls) {
      drawControls.selectPosteriorCoordinate(index);
      inspector.querySelector(".draw-details > h3")?.focus();
    } else {
      selection.set(draws.posterior.axes, 0, index);
      inspect("posterior");
    }
  };
  if (forestOpen) {
    highlightCoordinate = showForest(node, draws.posterior, onForestSelect, true);
  }
  if (hasTime && source) {
    coordinateParent = plotDisclosure("At one coordinate", controls, "atCoordinate");
  } else if (hasOverview) {
    if (!controls.overviews.has(source)) controls.overviews.set(source, {});
    const state = controls.overviews.get(source);
    if (projectedTime) {
      const backToTime = append(details, "button", "Over time", "draw-detail-link");
      backToTime.type = "button";
      backToTime.addEventListener("click", () => {
        controls.categoryTime = undefined;
        controls.paths.source = source;
        refocus(".time-series button");
      });
    }
    if (controls.arrayDetail) {
      coordinateParent = append(details, "div", undefined, "coordinate-detail");
      const back = append(coordinateParent, "button", "Back to overview");
      back.type = "button";
      back.addEventListener("click", () => {
        controls.arrayDetail = false;
        refocus(".draw-overview [aria-current='true'], .probability-comparison [aria-current='true'], "
          + ".probability-plot:not([hidden]), .draw-overview .draw-detail-link, .coefficient-comparison button");
      });
    } else if (probabilities) {
      showProbabilityComparison(draws, source, selection, state, projectedTime, changeSource, inspect);
    } else if (grouped && !state.exact) {
      showGroupedCoefficients(draws, selection, state, changeSource, inspect, () => {
        if (!dimensions.length) return inspect(source);
        state.exact = true;
        refocus(".draw-overview [aria-current='true'], .draw-overview button");
      });
    } else {
      showDrawOverview(draws, source, dimensions, selection, state, changeSource, inspect);
      if (grouped) {
        const plot = append(details, "button", "Coefficient plots", "draw-detail-link");
        plot.type = "button";
        plot.addEventListener("click", () => {
          state.exact = false;
          refocus(".coefficient-comparison button");
        });
      }
    }
  }
  const ownGroup = groups[node.id];
  if (ownGroup?.counts) showGroupCounts(node.id, ownGroup);
  if (node.measurements) showMeasurements(node, before, controls.measurements ??= {});
  const totals = node.summary?.category_totals;
  if (totals) showCategoryTotals(totals, controls.categoryTotals ??= {});
  const dataPlot = !ownGroup?.counts && (node.role === "Observed" || node.role === "Data")
    && (!model.selective || node.summary)
    ? showDataSummary(node, hasTime || node.measurements || totals
      ? plotDisclosure("All values", controls, "allValues") : details) : null;
  description(details, [
    ["Type", node.dtype ?? "Unavailable"],
    ["Shape", node.shape === null ? "Unavailable" : node.shape.length
      ? node.shape.map(size => size ?? "?").join(" × ") : "Scalar"],
    ...(node.dims.length ? [["Dimensions", node.dims.map(dim => dim ?? "—").join(", ")]] : []),
  ]);
  if (model.selective) showPublishedDetails(node, controls);
  const parents = model.edges.filter(edge => edge.target === node.id);
  if (node.distribution) showDistribution(node, parents);
  if (node.role === "Deterministic" || node.role === "Potential") showFormula(node);

  if (parents.length) {
    const dependencies = section("Depends on");
    append(dependencies, "p", parents.map(edge => nodes.get(edge.source).name).join(", "));
  }
  if (node.categories) showCategories(node, before, controls.categories ??= {});

  sizeInspectorEquations();
  if (dataPlot) renderChart(dataPlot, {
    kind: "binned", ...node.summary.histogram, color: colors[node.role],
  });
  if (node.ordered_observations) showOrderedObservations(node);
  timePlot?.render();
  const coordinateDetail = () => {
    const showPrior = node.distribution && !parents.length &&
      (!hasOverview || controls.arrayDetail || !node.chart?.axes);
    const syncPrior = showPrior
      ? showModelChart(node, selection, () => {
        if (!source) controls.arrayDetail = true;
        drawControls?.syncCoordinates();
      }, coordinateParent) : undefined;
    if (source && (!hasOverview || controls.arrayDetail)) {
      drawControls = showDraws(node, draws, highlightCoordinate, selection, syncPrior, coordinateParent, controls.draws);
    }
  };
  if (forest && !forestOpen && !hasTime && draws.posterior.probability_axis == null) {
    highlightCoordinate = showForest(node, draws.posterior, onForestSelect, false);
  }
  if (coordinateParent.tagName === "DETAILS" && !coordinateParent.open) {
    coordinateParent.addEventListener("toggle", function initialize() {
      if (!coordinateParent.open || !coordinateParent.isConnected) return;
      coordinateParent.removeEventListener("toggle", initialize);
      coordinateDetail();
    });
  } else {
    coordinateDetail();
  }
  for (const entry of targets) {
    if (entry === primaryRelationship) continue;
    showRelationship(node, entry, relationships, before, controls.relationships.get(entry));
  }
  if (timePlot && !timePlot.hasPlot) details.append(timePlot.panel);
  inspector.scrollTop = scroll;
}

new ResizeObserver(() => {
  if (!inspector.open) return;
  layoutEquations();
  for (const plot of details.querySelectorAll(".js-plotly-plot")) {
    if (plot.clientWidth && plot.clientHeight) {
      // The inspector can change size without a window resize.
      Plotly.Plots.resize(plot).catch(() => {});
    }
  }
}).observe(details);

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

document.title = model.title + " · Prior Glass";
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
const variableItems = new Map();
function updateVariableSummary(node) {
  const { button, viewLabel } = variableItems.get(node.id);
  const preview = activeCard(node);
  const override = viewOverride(node);
  viewLabel.hidden = !override;
  viewLabel.textContent = override ?? "";
  if (preview) {
    button.setAttribute("aria-description",
      [...preview.lines, preview.source, override].filter(Boolean).join(". "));
  }
}

for (const node of model.nodes) {
  const item = append(variableList, "li");
  const button = append(item, "button", undefined, "variable");
  button.type = "button";
  swatch(button, node.role);
  append(button, "span", node.name);
  const viewLabel = append(item, "span", undefined, "node-view-label");
  viewLabel.setAttribute("aria-hidden", "true");
  button.addEventListener("click", () => {
    variablePanel.hidePopover();
    showNode(node, variableToggle);
    document.getElementById("close").focus();
  });
  variableItems.set(node.id, { item, button, viewLabel, searchName: node.name.toLowerCase() });
  updateVariableSummary(node);
}

variableFilter.addEventListener("input", () => {
  const query = variableFilter.value.trim().toLowerCase();
  let anyMatches = false;
  for (const { item, searchName } of variableItems.values()) {
    item.hidden = !searchName.includes(query);
    if (!item.hidden) anyMatches = true;
  }
  variableList.scrollTop = 0;
  document.getElementById("no-matches").hidden = anyMatches;
});

function buildGraph() {
  graphElement.tabIndex = 0;
  const { positions, routes } = model.layout;
  const elements = graphElements(model.nodes, model.edges, positions);
  model.nodes.forEach((node, index) => { elements[index].data.color = colors[node.role]; });
  const defaultMinZoom = 0.01;
  const graph = cytoscape({
    container: graphElement,
    elements,
    layout: { name: "preset", fit: false },
    minZoom: defaultMinZoom,
    maxZoom: graphMaxZoom,
    boxSelectionEnabled: false,
    style: [
      ...graphStyle,
      { selector: "node", style: {
        label: "data(label)", color: "data(color)", "border-color": "data(color)",
        "background-color": "#fff", "text-outline-width": 0,
      }},
      { selector: "node.view-override", style: { "border-style": "dashed", "border-width": 2.5 } },
    ],
  });
  applyGraphRoutes(graph, routes);
  attachGraphPreviews(graph, graphElement, model, nodes);
  graph.on("drag", "node", event => {
    // The exported route belongs to the initial layout. Let the dragged edge follow its node.
    event.target.connectedEdges().removeStyle();
  });
  graph.on("tap", "node", event => showNode(nodes.get(event.target.id()), graphElement));
  function fitGraph() {
    graph.resize();
    const width = graph.width();
    const height = graph.height();
    const padding = graphPadding(width, height);
    const bounds = graph.elements().boundingBox();
    const fitZoom = Math.min((width - 2 * padding) / bounds.w, (height - 2 * padding) / bounds.h);
    if (!Number.isFinite(fitZoom) || fitZoom <= 0) return;
    // Let Fit reach the full graph even when it needs a lower zoom than usual.
    graph.minZoom(Math.min(defaultMinZoom, fitZoom));
    graph.fit(bounds, padding);
  }
  document.getElementById("fit").addEventListener("click", fitGraph);
  fitGraph();
  new ResizeObserver(() => graph.resize()).observe(graphElement);
  for (const [id, factor] of [["zoom-in", 1.2], ["zoom-out", 1 / 1.2]]) {
    document.getElementById(id).addEventListener("click", () => graph.zoom({
      level: graph.zoom() * factor,
      renderedPosition: { x: graph.width() / 2, y: graph.height() / 2 },
    }));
  }
  return graph;
}

if (count) {
  graph = buildGraph();
} else {
  graphElement.hidden = true;
  document.getElementById("empty").hidden = false;
  variableToggle.disabled = true;
  for (const button of document.querySelectorAll(".controls button")) button.disabled = true;
}
