"use strict";

const groupSelection = new Map();
const chartConfig = { responsive: true, displayModeBar: false };

function showGroupCounts(groupId, group) {
  const panel = section("Observations by group");
  const list = append(panel, "ul", undefined, "group-counts");
  group.labels.forEach((label, index) => {
    const item = append(list, "li");
    const button = append(item, "button", label);
    button.type = "button";
    button.setAttribute("aria-pressed", String((groupSelection.get(groupId) ?? 0) === index));
    append(item, "span", group.counts[index].toLocaleString());
    button.addEventListener("click", () => {
      groupSelection.set(groupId, index);
      list.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
    });
  });
}

function showForest(node, posterior, selectCoordinate, initiallyOpen) {
  const { probability, group, rows } = posterior.forest;
  const interval = Math.round(probability * 100) + "% HDI";
  const { name, labels } = posterior.axes[0];
  const panel = section(group === null ? "Posterior by " + name : "Posterior by group");
  const rowHeight = 25;
  const visibleRows = Math.min(rows.length, 11);
  let selected = -1;
  let chart;

  function markerColors() {
    return rows.map(row => row.index === selected ? colors.Observed : colors[node.role]);
  }

  function render() {
    Plotly.react(chart, [{
      type: "scatter", mode: "lines",
      x: rows.flatMap(row => [row.lower, row.upper, null]),
      y: rows.flatMap((_, index) => [index, index, null]),
      line: { color: colors[node.role], width: 2 },
      hoverinfo: "skip",
    }, {
      type: "scatter", mode: "markers",
      x: rows.map(row => row.median),
      y: rows.map((_, index) => index),
      customdata: rows.map(row => [plotLabel(labels[row.index]), row.lower, row.upper]),
      hovertemplate: "%{customdata[0]}<br>Median %{x:.3g}<br>" + interval
        + " [%{customdata[1]:.3g}, %{customdata[2]:.3g}]<extra></extra>",
      marker: { size: 8, color: markerColors() },
    }], {
      showlegend: false,
      margin: { t: 10, r: 15, l: 15, b: 45 },
      xaxis: { title: { text: plotLabel(node.name) }, automargin: true, fixedrange: true },
      yaxis: {
        tickvals: rows.map((_, index) => index),
        ticktext: rows.map(row => plotLabel(labels[row.index])),
        range: [visibleRows - 0.5, -0.5], automargin: true, fixedrange: true,
      },
    }, chartConfig);
  }

  function open(parent) {
    append(parent, "p", "Medians and " + interval + " from the full supplied posterior.", "muted");
    const viewport = append(parent, "div", undefined, "forest-viewport");
    chart = append(viewport, "div", undefined, "plot forest-plot");
    const height = Math.max(220, visibleRows * rowHeight + 55);
    chart.style.height = height + "px";
    render();
    if (rows.length > visibleRows) {
      viewport.style.height = height + "px";
      viewport.setAttribute("role", "region");
      viewport.setAttribute("aria-label", "Forest plot rows");
      viewport.tabIndex = 0;
      const spacer = append(viewport, "div");
      spacer.style.height = (rows.length - visibleRows) * rowHeight + "px";
      viewport.addEventListener("scroll", () => {
        const first = viewport.scrollTop / rowHeight;
        Plotly.relayout(chart, { "yaxis.range": [first + visibleRows - 0.5, first - 0.5] });
      });
    }
    chart.on("plotly_click", event => {
      const row = rows[event.points[0]?.y];
      if (row) selectCoordinate(row.index);
    });
  }

  if (!initiallyOpen) {
    const fold = append(panel, "details");
    append(fold, "summary", "Open forest plot");
    fold.addEventListener("toggle", () => {
      if (fold.open && !chart) open(fold);
    });
  } else {
    open(panel);
  }
  return index => {
    if (selected === index) return;
    selected = index;
    if (chart) Plotly.restyle(chart, { "marker.color": [markerColors()] }, [1]);
  };
}

function showGroupedCoefficients(groups, selection, state, changeSource, inspect, showExact) {
  const { axes, values, group_comparison: comparison, total } = groups.posterior;
  const [group, coefficient] = axes;
  const groupLabels = coordinateLabels(group);
  const coefficientLabels = coordinateLabels(coefficient);
  const retained = values[0].length;
  const panel = section("Posterior by group and " + coefficient.name);
  panel.classList.add("coefficient-comparison");
  overviewSource(panel, groups, "posterior", changeSource);
  const controls = append(panel, "div", undefined, "draw-coordinates");
  const selectedGroups = rangePicker(controls, group.name + " range", axisOrder(group),
    groupLabels, 12, state, "groupRange", selection.index(group), render);
  const selectedCoefficients = rangePicker(controls, coefficient.name + " range", axisOrder(coefficient),
    coefficientLabels, 4, state, "coefficientRange", selection.index(coefficient), render);
  const interval = comparison.rows ? Math.round(comparison.probability * 100) + "% HDI" : null;
  append(panel, "p", interval ? "Medians and " + interval + " from the full supplied posterior."
    : "Posterior draw 1 of " + retained + " retained", "draw-overview-status");
  if (!interval && total !== retained) append(panel, "p", total + " supplied draws", "muted");
  const plots = append(panel, "div");
  const exact = append(panel, "button", "Exact values", "draw-detail-link");
  exact.type = "button";
  exact.addEventListener("click", showExact);

  function render() {
    for (const chart of plots.querySelectorAll(".js-plotly-plot")) Plotly.purge(chart);
    plots.replaceChildren();
    const displayedGroups = selectedGroups();
    const tickvals = displayedGroups.map((_, index) => index);
    for (const coefficientIndex of selectedCoefficients()) {
      const wrapper = append(plots, "div", undefined, "coefficient-panel");
      const label = coefficientLabels[coefficientIndex];
      append(wrapper, "h4", label);
      const chart = append(wrapper, "div", undefined, "plot coefficient-plot");
      chart.style.height = Math.max(130, displayedGroups.length * 22 + 60) + "px";
      const offsets = displayedGroups.map(index => index * coefficient.labels.length + coefficientIndex);
      const summaries = comparison.rows && offsets.map(offset => comparison.rows[offset]);
      const points = summaries ? summaries.map(row => row?.median ?? null) : offsets.map(offset => values[offset][0]);
      const traces = summaries ? [{
        type: "scatter", mode: "lines", hoverinfo: "skip",
        x: summaries.flatMap(row => [row?.lower ?? null, row?.upper ?? null, null]),
        y: tickvals.flatMap(index => [index, index, null]),
        line: { color: colors.Free, width: 2 },
      }] : [];
      traces.push({
        type: "scatter", mode: "markers", x: points, y: tickvals,
        customdata: displayedGroups.map(index => plotLabel(groupLabels[index])),
        hovertemplate: "%{customdata}<br>" + (interval ? "Median " : "") + "%{x}<extra></extra>",
        marker: { size: 9, color: displayedGroups.map(index =>
          index === selection.index(group, -1) ? colors.Observed : colors.Free) },
      });
      Plotly.react(chart, traces, {
        showlegend: false, margin: { t: 8, r: 12, b: 35, l: 15 },
        xaxis: { fixedrange: true, automargin: true },
        yaxis: { tickvals, ticktext: displayedGroups.map(index => plotLabel(groupLabels[index])),
          range: [displayedGroups.length - 0.5, -0.5], fixedrange: true, automargin: true },
      }, chartConfig);
      chart.on("plotly_click", event => {
        const point = event.points[0];
        if (point?.curveNumber !== traces.length - 1) return;
        selection.set(axes, 0, displayedGroups[point.pointNumber]);
        selection.set(axes, 1, coefficientIndex);
        inspect("posterior");
      });
    }
  }
  render();
}

function showCategoryTotals(totals, state) {
  const { name, labels, counts } = totals;
  const panel = section("Observed counts by " + name);
  const displayLabels = coordinateLabels(totals);
  const selected = rangePicker(panel, "Category range", counts.map((_, index) => index),
    displayLabels, 12, state, "range", 0, render);
  const chart = append(panel, "div", undefined, "plot category-count-plot");
  const exact = append(panel, "details");
  append(exact, "summary", "Exact values");
  const values = append(exact, "div");
  function render() {
    const indices = selected();
    const x = indices.map(index => plotLabel(displayLabels[index]));
    Plotly.react(chart, [{
      type: "bar", x, y: indices.map(index => counts[index]),
      marker: { color: colors.Observed }, hovertemplate: "%{x}<br>Count %{y}<extra></extra>",
    }], {
      margin: { t: 10, r: 12, b: 45, l: 45 },
      xaxis: { type: "category", categoryorder: "array", categoryarray: x,
        title: { text: plotLabel(name) }, fixedrange: true, automargin: true },
      yaxis: { title: { text: "Count" }, rangemode: "tozero", fixedrange: true, automargin: true },
    }, chartConfig);
    values.replaceChildren();
    description(values, indices.map(index => [labels[index], counts[index].toLocaleString()]), "summary-stats");
  }
  exact.open = Boolean(state.exact);
  exact.addEventListener("toggle", () => { state.exact = exact.open; });
  render();
}

const timeSeriesColors = ["#005fcc", "#aa4100", "#087446", "#6e35a6", "#9d285d", "#246c82"];

function timeSeriesColor(index) {
  if (index < timeSeriesColors.length) return timeSeriesColors[index];
  // Space successive hues around the wheel so nearby series get different colors.
  const hue = (47 + (index - timeSeriesColors.length) * 137.508) % 360;
  return `hsl(${hue}, 76%, 34%)`;
}

function timeSeries(group, axisIndex, rows) {
  const strides = arrayStrides(group.axes);
  let series = [{ base: 0, labels: [], keys: [] }];
  group.axes.forEach((axis, i) => {
    if (i === axisIndex) return;
    const keys = coordinateKeys(axis);
    const order = axis.model_order ?? axis.labels.map((_, index) => index);
    series = series.flatMap(entry => order.map(index => ({
      base: entry.base + index * strides[i],
      labels: [...entry.labels, axis.labels[index]],
      keys: [...entry.keys, [
        axis.position ?? axis.name, axis.saved_coordinates ?? false, keys[index],
      ]],
    })));
  });
  return series.flatMap(entry => {
    const indices = rows.map(row => entry.base + row * strides[axisIndex]);
    if (!indices.some(index => group.values[index].some(Number.isFinite))) return [];
    return [{ indices, key: JSON.stringify(entry.keys), label: entry.labels.join(" · ") }];
  });
}

function timeDrawHasValues(values, entry, sample) {
  return entry.indices.some(index => Number.isFinite(values[index][sample]));
}

function timeDrawIndices(values, series) {
  const limit = series.length === 1 ? 20 : 3;
  const retained = values[0].length;
  const available = new Set();
  for (const row of values) {
    row.forEach((value, index) => {
      if (Number.isFinite(value)) available.add(index);
    });
    if (available.size === retained) break;
  }
  const usable = [...available].sort((a, b) => a - b);
  const count = Math.min(limit, usable.length);
  const spaced = Array.from({ length: count }, (_, index) =>
    usable[count === 1 ? 0 : Math.floor(index * (usable.length - 1) / (count - 1))]);
  const hasValues = (entry, sample) => timeDrawHasValues(values, entry, sample);
  if (series.every(entry => spaced.some(sample => hasValues(entry, sample)))) return spaced;

  // Use one shared set of draws, chosen independently of the checkboxes.
  const coverage = new Map([...new Set([...spaced, ...usable])].map(sample => [
    sample, series.filter(entry => hasValues(entry, sample)),
  ]));
  const uncovered = new Set(series);
  const selected = new Set();
  while (selected.size < count && uncovered.size) {
    let best;
    let most = 0;
    for (const [sample, entries] of coverage) {
      // Include the first series in large collections, where it is the default.
      if (series.length > 6 && !selected.size && !entries.includes(series[0])) continue;
      const covered = entries.filter(entry => uncovered.has(entry)).length;
      if (covered > most) {
        best = sample;
        most = covered;
      }
    }
    if (!most) break;
    selected.add(best);
    for (const entry of coverage.get(best)) uncovered.delete(entry);
    coverage.delete(best);
  }
  return [...new Set([...selected, ...spaced])].slice(0, count).sort((a, b) => a - b);
}

function showTimePlot(node, draws, state, activeSource, showCategoriesAtTime) {
  const groups = node.time_values ? { recorded: node.time_values } : draws;
  const sources = Object.keys(groups).filter(key => groups[key].time);
  if (!sources.length) return null;
  const titles = {
    posterior: "Posterior paths",
    prior: "Prior paths",
    recorded: node.role === "Observed" ? "Observed values" : "Data values",
  };
  const panel = section("Over time");
  const source = drawSelector(panel, "Path source", sources.map(key => titles[key]));
  source.parentElement.hidden = sources.length < 2;
  const defaultAxis = ({ time }) => time.default;
  const preferred = sources.includes(activeSource) ? activeSource
    : sources.find(key => defaultAxis(groups[key]) != null) ?? sources[0];
  source.selectedIndex = sources.indexOf(sources.includes(state.source) ? state.source : preferred);
  const axis = drawSelector(panel, "Plot over…", []);
  const controls = append(panel, "div", undefined, "time-series");
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  const plot = append(panel, "div", undefined, "plot time-path-plot");

  function selectAxis() {
    controls.replaceChildren();
    const key = sources[source.selectedIndex];
    const group = groups[key];
    const choice = group.time.choices[axis.selectedIndex - 1];
    if (!choice) {
      plot.hidden = true;
      status.textContent = "";
      if (plot.classList.contains("js-plotly-plot")) Plotly.purge(plot);
      return;
    }
    const axisIndex = group.axes.findIndex(item => item.name === choice.axis);
    if (group.opening === "probabilities" && axisIndex !== group.probability_axis) {
      const categories = append(controls, "button", "Category probabilities at one time");
      categories.type = "button";
      categories.addEventListener("click", () => showCategoriesAtTime(key, choice.axis));
    }
    const series = timeSeries(group, axisIndex, choice.rows);
    const id = group.axes[axisIndex].position ?? choice.axis;
    const selection = state.series ??= new Map();
    if (!selection.has(id)) selection.set(id, { colors: new Map(), visibility: new Map() });
    const { colors: palette, visibility } = selection.get(id);
    const isEnabled = entry => visibility.get(entry.key) ?? (series.length <= 6 || entry === series[0]);
    for (const entry of series) {
      if (!palette.has(entry.key)) {
        palette.set(entry.key, timeSeriesColor(palette.size));
      }
    }
    const recorded = key === "recorded";
    const samples = recorded ? [0] : timeDrawIndices(group.values, series);
    const date = choice.scale === "date";
    const x = date ? choice.x.map(value => new Date(value).toISOString()) : choice.x;
    const suffix = date && choice.utc ? " (UTC)" : {
      elapsed: " (seconds since first timestamp)",
      order: " (timestamp order)",
    }[choice.scale] ?? "";
    const hover = (choice.labels ?? choice.x).map(plotLabel);
    const revision = JSON.stringify([key, id]);
    const search = series.length > 6 ? append(controls, "input") : null;
    if (search) {
      search.type = "search";
      search.placeholder = "Find a series";
      search.setAttribute("aria-label", "Find a series");
    }
    const list = append(controls, "div", undefined, "time-series-list");
    if (series.length > 1 || (series.length === 1 && visibility.has(series[0].key))) {
      list.setAttribute("role", "group");
      list.setAttribute("aria-label", "Series");
      for (const entry of series) {
        const label = append(list, "label");
        const box = append(label, "input");
        box.type = "checkbox";
        box.checked = isEnabled(entry);
        const swatch = append(label, "span", undefined, "swatch");
        swatch.style.backgroundColor = palette.get(entry.key);
        append(label, "span", entry.label);
        box.addEventListener("change", () => {
          visibility.set(entry.key, box.checked);
          render();
        });
        search?.addEventListener("input", () => {
          label.hidden = !entry.label.toLowerCase().includes(search.value.trim().toLowerCase());
        });
      }
    }

    function render() {
      const displayed = series.filter(isEnabled);
      plot.hidden = displayed.length === 0;
      if (!displayed.length) {
        status.textContent = "Select a series to display";
        return;
      }
      const shown = new Set();
      function path(entry, sample, additional = false) {
        const y = entry.indices.map(index => group.values[index][sample]);
        if (!y.some(Number.isFinite)) return [];
        shown.add(sample);
        const isolated = y.some((value, i) => value !== null && y[i - 1] == null && y[i + 1] == null);
        return [{
          type: "scatter", x, y, connectgaps: false, customdata: hover,
          mode: recorded || isolated ? "lines+markers" : "lines",
          hovertemplate: "%{customdata}<br>%{y}" + (additional ? "<br>Additional retained draw" : ""),
          name: plotLabel(entry.label || titles[key]),
          opacity: additional || samples.length === 1 ? 1 : 0.62,
          line: { color: palette.get(entry.key), width: 2, dash: additional ? "dash" : "solid" },
          marker: { symbol: additional ? "circle-open" : "circle" },
        }];
      }
      let hasAdditional = false;
      const traces = displayed.flatMap(entry => {
        const shared = samples.flatMap(sample => path(entry, sample));
        if (shared.length) return shared;
        // Each listed series has at least one plottable retained draw.
        const sample = group.values[entry.indices[0]].findIndex((_, index) =>
          timeDrawHasValues(group.values, entry, index));
        hasAdditional = true;
        return path(entry, sample, true);
      });
      status.textContent = titles[key] + (recorded ? "" : " · " + shown.size + " of " + group.total
        + " draws shown") + (hasAdditional ? " · Dashed lines and open markers use additional draws" : "");
      Plotly.react(plot, traces, {
        showlegend: false, margin: { t: 10, r: 12, l: 55, b: 55 },
        xaxis: {
          title: { text: plotLabel(choice.label) + suffix }, type: date ? "date" : "linear",
          range: [x[0], x.at(-1)],
          uirevision: revision,
        },
        yaxis: { title: { text: plotLabel(node.name) }, automargin: true },
      }, chartConfig);
    }
    render();
  }

  function selectSource() {
    const group = groups[sources[source.selectedIndex]];
    const { choices } = group.time;
    const initial = defaultAxis(group);
    axis.replaceChildren();
    append(axis, "option", "Choose a coordinate");
    choices.forEach(choice => append(axis, "option", choice.label));
    const selected = choices.findIndex(choice => choice.axis === state.axis);
    axis.selectedIndex = (selected < 0 ? initial ?? -1 : selected) + 1;
    axis.parentElement.hidden = choices.length === 1 && initial != null;
    selectAxis();
  }

  axis.addEventListener("change", () => {
    state.axis = groups[sources[source.selectedIndex]].time.choices[axis.selectedIndex - 1]?.axis;
    selectAxis();
  });
  source.addEventListener("change", () => {
    state.source = sources[source.selectedIndex];
    selectSource();
  });
  const key = sources[source.selectedIndex];
  const group = groups[key];
  const selectedSource = !activeSource || key === activeSource || key === state.source;
  const hasPlot = selectedSource && (
    defaultAxis(group) != null || group.time.choices.some(item => item.axis === state.axis)
  );
  return { panel, render: selectSource, hasPlot };
}

function showOrderedObservations(node) {
  const panel = section("Observed values in order");
  const { x, y } = node.ordered_observations;
  const chart = append(panel, "div", undefined, "plot ordered-observation-plot");
  const missing = x.filter((_, index) => y[index] === null);
  if (missing.length) {
    append(panel, "p", "Missing observations at " + missing.join(", ") + ".", "muted");
  }
  Plotly.react(chart, [{
    x, y, type: "scatter", mode: "lines+markers", connectgaps: false,
    line: { color: colors.Observed },
  }], {
    margin: { t: 10, r: 15, l: 55, b: 45 },
    xaxis: { title: { text: "Row coordinate" }, tickformat: "d" },
    yaxis: { title: { text: plotLabel(node.name) }, rangemode: "tozero" },
    shapes: missing.map(value => ({
      type: "line", x0: value, x1: value, y0: 0, y1: 1, yref: "paper",
      line: { dash: "dot", width: 1, color: "#657d7e" },
    })),
  }, chartConfig);
}

function coordinateIndex(target, source, index, savedSources = false) {
  if (target === source) return index;
  const savedLabels = target.saved_coordinates || source.saved_coordinates ||
    (savedSources && (target.position == null || target.position !== source.position));
  if (savedLabels && (!savedSources || target.name !== source.name)) return -1;
  const sourceKeys = coordinateKeys(source, savedLabels);
  const targetKeys = coordinateKeys(target, savedLabels);
  if (!sourceKeys || !targetKeys) return -1;
  const key = sourceKeys[index];
  if (key == null) return -1;
  const match = targetKeys.indexOf(key);
  return match >= 0 && targetKeys.lastIndexOf(key) === match &&
    sourceKeys.indexOf(key) === index && sourceKeys.lastIndexOf(key) === index ? match : -1;
}

function coordinateKeys(axis, savedLabels) {
  if (savedLabels && axis.saved_keys !== undefined) return axis.saved_keys;
  return axis.keys ?? axis.labels.map(label => "label:" + label);
}

function matchingAxes(target, source, savedSources) {
  const matches = target.map(axis => source.findIndex(other =>
    axis === other || (axis.position != null && axis.position === other.position)));
  if (!savedSources) return matches;
  // Only saved arrays can identify an otherwise unbound dimension by its name.
  // Reserve every known position first so a name cannot claim the same source axis.
  target.forEach((axis, i) => {
    if (matches[i] >= 0) return;
    const j = source.findIndex(other => axis.name === other.name &&
      (axis.position == null || other.position == null));
    if (j >= 0 && !matches.includes(j)) matches[i] = j;
  });
  return matches;
}

function matchingCoordinateRow(targetAxes, sourceAxes, indices, savedSources = false) {
  if (targetAxes.length !== sourceAxes.length) return -1;
  const axes = matchingAxes(targetAxes, sourceAxes, savedSources);
  let row = 0;
  for (const [i, axis] of targetAxes.entries()) {
    const dim = axes[i];
    if (dim < 0) return -1;
    const index = coordinateIndex(axis, sourceAxes[dim], indices[dim], savedSources);
    if (index < 0) return -1;
    row = row * axis.labels.length + index;
  }
  return row;
}

function canCompareDrawAxes(target, source, savedSources) {
  if (target.length !== source.length) return false;
  const matches = matchingAxes(target, source, savedSources);
  return target.every((axis, i) => {
    if (matches[i] < 0) return false;
    const other = source[matches[i]];
    const savedLabels = axis.saved_coordinates || other.saved_coordinates ||
      (savedSources && (axis.position == null || axis.position !== other.position));
    if (savedLabels && (!savedSources || axis.name !== other.name)) return false;
    const unique = values => {
      const counts = new Map();
      for (const key of values ?? []) counts.set(key, (counts.get(key) ?? 0) + 1);
      return counts;
    };
    const seen = unique(coordinateKeys(other, savedLabels));
    return [...unique(coordinateKeys(axis, savedLabels))].some(
      ([key, count]) => key != null && count === 1 && seen.get(key) === 1,
    );
  });
}

function matchingPrior(chart, axes, indices) {
  if (!chart?.axes) return chart;
  const row = matchingCoordinateRow(chart.axes, axes, indices);
  return row < 0 ? null : chart.curves[chart.indices[row]];
}

function comparisonTraces(prior, priorDraws, posterior, discrete) {
  function empirical(values, name, color) {
    if (!discrete) {
      return {
        x: values, name, type: "histogram", histnorm: "probability density",
        bingroup: "comparison", opacity: 0.55, marker: { color },
      };
    }
    const counts = new Map();
    for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
    const x = [...counts.keys()].sort((a, b) => a - b);
    return { x, y: x.map(value => counts.get(value) / values.length), name,
      type: "bar", opacity: 0.55, marker: { color } };
  }
  return [
    prior ? {
      x: prior.x, y: prior.y, name: "Model prior",
      type: prior.kind === "mass" ? "bar" : "scatter", mode: "lines",
      marker: { color: colors.Free }, line: { color: colors.Free, width: 2 },
    } : empirical(priorDraws, "Prior draws", colors.Free),
    empirical(posterior, "Posterior draws", colors.Deterministic),
  ];
}
