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
    button.setAttribute("aria-pressed", String(groupSelection.get(groupId) === index));
    append(item, "span", group.counts[index].toLocaleString());
    button.addEventListener("click", () => {
      groupSelection.set(groupId, index);
      list.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
    });
  });
}

function quantile(sorted, probability) {
  const position = (sorted.length - 1) * probability;
  const index = Math.floor(position);
  const fraction = position - index;
  return sorted[index] * (1 - fraction) + sorted[Math.ceil(position)] * fraction;
}

function showForest(node, posterior, groupId, group) {
  if (posterior?.axes.length !== 1) return;
  const labels = posterior.axes[0].labels;
  const rows = group.labels.flatMap((label, position) => {
    const index = labels.indexOf(label);
    const values = posterior.values[index]?.filter(Number.isFinite).sort((a, b) => a - b);
    if (!values?.length) return [];
    const [lower, median, upper] = [0.05, 0.5, 0.95].map(p => quantile(values, p));
    return [{ label, position, lower, median, upper }];
  });
  if (!rows.length) return;
  const panel = section("Posterior by group");
  const fold = append(panel, "details");
  append(fold, "summary", "Open forest plot");
  fold.addEventListener("toggle", () => {
    if (!fold.open || fold.querySelector(".plot")) return;
    append(fold, "p", "Medians and 90% equal-tailed intervals from retained posterior draws.", "muted");
    const viewport = append(fold, "div", undefined, "forest-viewport");
    const chart = append(viewport, "div", undefined, "plot forest-plot");
    chart.style.height = Math.max(220, rows.length * 25 + 55) + "px";
    function render() {
      Plotly.react(chart, [{
        type: "scatter", mode: "markers",
        x: rows.map(row => row.median),
        y: rows.map(row => row.position),
        customdata: rows.map(row => plotLabel(row.label)),
        hovertemplate: "%{customdata}<br>Median %{x:.3g}<extra></extra>",
        marker: { size: 7, color: rows.map(row =>
          groupSelection.get(groupId) === row.position ? colors.Observed : colors.Free) },
        error_x: {
          type: "data", symmetric: false,
          array: rows.map(row => row.upper - row.median),
          arrayminus: rows.map(row => row.median - row.lower),
        },
      }], {
        margin: { t: 10, r: 15, l: 15, b: 45 },
        xaxis: { title: { text: plotLabel(node.name) }, automargin: true },
        yaxis: {
          tickvals: rows.map(row => row.position), ticktext: rows.map(row => plotLabel(row.label)),
          autorange: "reversed", automargin: true, fixedrange: true,
        },
      }, chartConfig);
    }
    chart.addEventListener("group-selection", render);
    render();
    chart.on("plotly_click", event => {
      const position = event.points[0]?.y;
      if (position === undefined) return;
      const selector = details.querySelector(".group-coordinate");
      if (selector) {
        const index = Array.from(selector.options).findIndex(option =>
          option.textContent === group.labels[position]);
        if (index >= 0) {
          selector.selectedIndex = index;
          selector.dispatchEvent(new Event("change"));
          return;
        }
      }
      groupSelection.set(groupId, position);
      render();
    });
  });
}

function showPaths(node, groups) {
  const sources = Object.keys(groups).filter(source => {
    const { axes } = groups[source];
    if (axes.length !== 1 || axes[0].labels.length < 2) return false;
    const dates = axes[0].labels.map(label =>
      /^\d{4}-\d{2}-\d{2}(?:$|[T ])/.test(label) ? Date.parse(label) : NaN);
    return dates.every((date, index) => Number.isFinite(date) && (!index || date > dates[index - 1]));
  });
  if (!sources.length) return;
  const panel = section("Paths over time");
  const fold = append(panel, "details");
  append(fold, "summary", "Open time paths");
  fold.addEventListener("toggle", () => {
    if (!fold.open || fold.querySelector(".plot")) return;
    const source = drawSelector(fold, "Path source", sources.map(key =>
      key === "prior" ? "Prior paths" : "Posterior paths"));
    source.parentElement.hidden = sources.length === 1;
    const status = append(fold, "p", undefined, "muted");
    const plot = append(fold, "div", undefined, "plot time-path-plot");
    function render() {
      const key = sources[source.selectedIndex];
      const { axes, values, total } = groups[key];
      const count = Math.min(20, values[0].length);
      const traces = Array.from({ length: count }, (_, index) => {
        const sample = count === 1 ? 0 : Math.floor(index * (values[0].length - 1) / (count - 1));
        return {
          type: "scatter", mode: "lines", x: axes[0].labels, y: values.map(row => row[sample]),
          opacity: 0.55, line: { color: colors[node.role], width: 1.5 },
          name: "Draw " + (sample + 1), connectgaps: false,
        };
      });
      status.textContent = source.options[source.selectedIndex].textContent +
        " · " + count + " of " + total + " draws shown";
      Plotly.react(plot, traces, {
        showlegend: false, margin: { t: 10, r: 15, l: 55, b: 50 },
        xaxis: { title: { text: plotLabel(axes[0].name) }, type: "date" },
        yaxis: { title: { text: plotLabel(node.name) }, automargin: true },
      }, chartConfig);
    }
    source.addEventListener("change", render);
    render();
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

function matchingPrior(chart, axes, labels) {
  if (!chart?.axes) return chart;
  if (chart.axes.length !== axes.length) return null;
  let row = 0;
  for (const [dimension, axis] of chart.axes.entries()) {
    const index = axis.labels.indexOf(labels[dimension]);
    if (index < 0 || !axis.labels.every(label => axes[dimension].labels.includes(label))) return null;
    row = row * axis.labels.length + index;
  }
  return chart.curves[chart.indices[row]];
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
