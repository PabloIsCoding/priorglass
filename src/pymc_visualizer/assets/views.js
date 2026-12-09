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

function showForest(node, posterior, selectCoordinate) {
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

  if (group === null) {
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

function showPaths(node, groups, state) {
  const sources = Object.keys(groups).filter(source => groups[source].time);
  if (!sources.length) return;
  const panel = section("Paths over time");
  const fold = append(panel, "details");
  append(fold, "summary", "Open time paths");
  fold.open = Boolean(state.open);
  fold.addEventListener("toggle", () => {
    if (!fold.isConnected) return;
    state.open = fold.open;
    if (!fold.open || fold.querySelector(".plot")) return;
    const source = drawSelector(fold, "Path source", sources.map(key =>
      key === "prior" ? "Prior paths" : "Posterior paths"));
    source.parentElement.hidden = sources.length === 1;
    const coordinate = drawSelector(fold, "", []);
    const status = append(fold, "p", undefined, "muted");
    const plot = append(fold, "div", undefined, "plot time-path-plot");
    function selectSource() {
      const key = sources[source.selectedIndex];
      const stateAxis = groups[key].axes[1];
      coordinate.parentElement.hidden = !stateAxis;
      if (stateAxis) {
        const selected = state.coordinate
          ? coordinateIndex(stateAxis, state.coordinate.axis, state.coordinate.index, true) : -1;
        coordinate.setAttribute("aria-label", stateAxis.name);
        coordinate.parentElement.firstChild.textContent = stateAxis.name;
        coordinate.replaceChildren();
        stateAxis.labels.forEach(value => append(coordinate, "option", value));
        coordinate.selectedIndex = Math.max(0, selected);
      }
      render();
    }
    function render() {
      const { axes, values, total, time } = groups[sources[source.selectedIndex]];
      const [axis, stateAxis] = axes;
      const label = plotLabel(axis.name);
      let rows = values;
      if (stateAxis) {
        const index = coordinate.selectedIndex;
        state.coordinate = { axis: stateAxis, index };
        rows = time.rows.map(row => values[row * stateAxis.labels.length + index]);
      }
      const hoverLabels = (stateAxis ? time.x : axis.labels).map(plotLabel);
      const dateAxis = time.scale === "date";
      // ISO strings keep Plotly from shifting numeric dates into the browser's time zone.
      const x = dateAxis ? time.x.map(timestamp => new Date(timestamp).toISOString()) : time.x;
      const unit = dateAxis ? (time.utc ? " (UTC)" : "")
        : time.scale === "elapsed" ? " (seconds since first timestamp)"
          : time.scale === "order" ? " (timestamp order)" : "";
      const count = Math.min(20, rows[0].length);
      const traces = Array.from({ length: count }, (_, index) => {
        const sample = count === 1 ? 0 : Math.floor(index * (rows[0].length - 1) / (count - 1));
        return {
          type: "scatter", mode: "lines", x, y: rows.map(row => row[sample]),
          customdata: hoverLabels, hovertemplate: "%{customdata}<br>%{y}",
          opacity: 0.55, line: { color: colors[node.role], width: 1.5 },
          name: "Draw " + (sample + 1), connectgaps: false,
        };
      });
      status.textContent = source.options[source.selectedIndex].textContent +
        " · " + count + " of " + total + " draws shown";
      Plotly.react(plot, traces, {
        showlegend: false, margin: { t: 10, r: 15, l: 55, b: 50 },
        xaxis: { title: { text: label + unit }, type: dateAxis ? "date" : "linear" },
        yaxis: { title: { text: plotLabel(node.name) }, automargin: true },
      }, chartConfig);
    }
    source.addEventListener("change", selectSource);
    coordinate.addEventListener("change", render);
    selectSource();
  });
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
