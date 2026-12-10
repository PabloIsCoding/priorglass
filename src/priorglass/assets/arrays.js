"use strict";

const overviewLimit = 12;

function overviewDimensions(group) {
  const varying = group.axes.flatMap((axis, dim) => axis.labels.length > 1 ? [dim] : []);
  if (!varying.length) return [];
  if (varying.length <= 2 && group.values.length <= overviewLimit) return varying;
  const eligible = varying.filter(dim => group.axes[dim].labels.length <= overviewLimit);
  if (eligible.includes(group.probability_axis)) return [group.probability_axis];
  return eligible.slice(-1);
}

function arrayStrides(axes) {
  let stride = 1;
  const result = axes.slice().reverse().map(axis => {
    const offset = stride;
    stride *= axis.labels.length;
    return offset;
  });
  return result.reverse();
}

function retainedMedian(row) {
  const finite = row.filter(Number.isFinite).sort((a, b) => a - b);
  if (!finite.length) return null;
  const lo = finite[Math.floor((finite.length - 1) / 2)];
  const hi = finite[Math.floor(finite.length / 2)];
  const total = lo + hi;
  return Number.isFinite(total) ? total / 2 : lo / 2 + hi / 2;
}

function overviewSource(panel, groups, source, changeSource) {
  const sources = Object.keys(groups);
  if (sources.length < 2) return;
  const select = drawSelector(panel, "Draw source", sources.map(key => drawTitles[key] + " draws"));
  select.selectedIndex = sources.indexOf(source);
  select.addEventListener("change", () => changeSource(sources[select.selectedIndex]));
}

function overviewDrawControl(parent, retained, change) {
  if (retained <= 1) return () => {};
  if (retained <= 3) {
    const labels = Array.from({ length: retained }, (_, index) => "Draw " + (index + 1));
    const control = coordinatePicker(parent, { name: "Retained draw", labels }, index => change(index + 1));
    return draw => { control.selectedIndex = draw - 1; };
  }
  const input = retainedDrawInput(parent, retained, {});
  input.addEventListener("input", () => {
    const value = input.valueAsNumber;
    if (Number.isInteger(value) && value >= 1 && value <= retained) change(value);
  });
  return draw => { if (input.valueAsNumber !== draw) input.value = String(draw); };
}

function axisOrder(axis) {
  return axis.model_order ?? axis.labels.map((_, index) => index);
}

function firstPopulatedSlice(values, axes, order, strides, fixed, selection) {
  const current = axes.map(axis => selection.index(axis, null));
  const indices = current.map((index, dim) => index ?? order[dim][0]);
  const unset = fixed.filter(dim => current[dim] == null);
  if (!unset.length || fixed.some(dim => indices[dim] < 0)) return indices;
  const chosen = fixed.filter(dim => current[dim] != null);
  const ranks = new Map(unset.map(dim => [dim, order[dim].reduce((inverse, index, rank) => {
    inverse[index] = rank;
    return inverse;
  }, [])]));
  const indexAt = (row, dim) => Math.floor(row / strides[dim]) % order[dim].length;
  let bestRank = Infinity;
  for (const [row, series] of values.entries()) {
    if (chosen.some(dim => indexAt(row, dim) !== indices[dim])) continue;
    const rank = unset.reduce((rank, dim) =>
      rank * order[dim].length + ranks.get(dim)[indexAt(row, dim)], 0);
    if (rank >= bestRank || !series.some(Number.isFinite)) continue;
    bestRank = rank;
    unset.forEach(dim => { indices[dim] = indexAt(row, dim); });
    if (rank === 0) break;
  }
  return indices;
}

function rangePicker(parent, name, indices, labels, size, state, key, initial, render) {
  const ranges = [];
  for (let start = 0; start < indices.length; start += size) ranges.push(indices.slice(start, start + size));
  if (ranges.length > 1) {
    const options = ranges.map(range => range.length === 1 ? labels[range[0]]
      : labels[range[0]] + " – " + labels[range.at(-1)]);
    const picker = drawSelector(parent, name, options);
    picker.selectedIndex = state[key] ?? Math.max(0, ranges.findIndex(range => range.includes(initial)));
    picker.addEventListener("change", () => {
      state[key] = picker.selectedIndex;
      render();
    });
    return () => ranges[picker.selectedIndex];
  }
  return () => indices;
}

function exactDrawTable(parent, rowAxis, rows, colAxis, columns, valueFor, visit, current) {
  const table = append(parent, "table", undefined, "draw-overview-table");
  table.setAttribute("aria-label", "Draw values by " + rowAxis.name +
    (colAxis == null ? "" : " and " + colAxis.name));
  const header = append(append(table, "thead"), "tr");
  const rowLabels = coordinateLabels(rowAxis);
  const colLabels = colAxis == null ? [] : coordinateLabels(colAxis);
  append(header, "th", colAxis == null ? rowAxis.name : rowAxis.name + " / " + colAxis.name).scope = "col";
  columns.forEach(index => { append(header, "th", colAxis == null ? "Probability" : colLabels[index]).scope = "col"; });
  const body = append(table, "tbody");
  for (const row of rows) {
    const tr = append(body, "tr");
    append(tr, "th", rowLabels[row]).scope = "row";
    for (const col of columns) {
      const { indices, location, value } = valueFor(row, col);
      const td = append(tr, "td");
      if (colAxis != null) append(td, "span", colLabels[col], "draw-overview-heading").setAttribute("aria-hidden", "true");
      const button = append(td, "button", value == null ? "—" : String(value));
      button.type = "button";
      button.setAttribute("aria-label", location.join(" / ") + ", " + (value ?? "missing"));
      if (indices.every((index, dim) => index === current[dim])) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => visit(indices));
    }
  }
  return table;
}

function showProbabilityComparison(groups, source, selection, state, time, changeSource, inspect) {
  const { axes, values, probability_axis: category, total } = groups[source];
  const retained = values[0].length;
  const order = axes.map(axisOrder);
  const labels = axes.map(coordinateLabels);
  const stride = arrayStrides(axes);
  const categoryCount = order[category].length;
  const batch = axes.flatMap((axis, dim) =>
    dim !== category && axis.name !== time?.axis && axis.labels.length > 1 ? [dim] : []);
  const countSeries = dims => dims.reduce((count, dim) => count * order[dim].length, 1);
  const batchCount = countSeries(batch);
  const together = batchCount <= 4 && (categoryCount > 12 || batchCount * categoryCount <= 24);
  const seriesAxes = together ? batch : batch.slice(-1);
  const seriesCount = countSeries(seriesAxes);
  const chooseSeries = seriesCount > 4 || (categoryCount <= 12 && seriesCount * categoryCount > 24);
  const fixed = axes.flatMap((_, dim) => dim === category || (seriesAxes.includes(dim) && !chooseSeries) ? [] : [dim]);
  const seriesName = seriesAxes.map(dim => axes[dim].name).join(" and ");
  const indices = firstPopulatedSlice(values, axes, order, stride, fixed, selection);
  const panel = section("Category probabilities");
  panel.classList.add("probability-comparison");
  overviewSource(panel, groups, source, changeSource);
  const filters = append(panel, "div", undefined, "draw-coordinates");
  fixed.forEach(dim => {
    const axis = axes[dim];
    let display = axis;
    if (time?.axis === axis.name && time.rows.length === axis.labels.length) {
      const times = time.labels ?? time.x.map(String);
      labels[dim] = axis.labels.slice();
      time.rows.forEach((index, position) => { labels[dim][index] = times[position]; });
      display = { name: time.label, labels: labels[dim], model_order: time.rows };
    }
    const picker = coordinatePicker(filters, display, index => {
      indices[dim] = index;
      selection.set(axes, dim, index);
      render();
    });
    picker.selectedIndex = indices[dim];
  });
  const selectedCategories = rangePicker(filters, "Category range", order[category], labels[category],
    Math.min(12, Math.floor(24 / (chooseSeries ? 1 : seriesCount))), state, "categoryRange", indices[category], render);
  const syncDraw = overviewDrawControl(filters, retained, draw => {
    state.draw = draw;
    render();
  });
  const status = append(panel, "p", undefined, "draw-overview-status");
  status.setAttribute("role", "status");
  if (total !== retained) append(panel, "p", total + " supplied draws", "muted");
  const warning = append(panel, "p", undefined, "probability-warning");
  warning.setAttribute("role", "status");
  const chart = append(panel, "div", undefined, "plot probability-plot");
  chart.tabIndex = -1;
  const legend = append(panel, "ul", undefined, "comparison-legend");
  legend.setAttribute("aria-label", seriesName || "Probability series");
  const table = append(panel, "div");
  const toggle = append(panel, "button", undefined, "draw-detail-link");
  toggle.type = "button";
  toggle.addEventListener("click", () => {
    state.exact = !state.exact;
    render();
  });
  const detail = append(panel, "button", "At one coordinate", "draw-detail-link");
  detail.type = "button";
  detail.addEventListener("click", () => {
    fixed.forEach(dim => selection.remember(axes, dim, indices[dim]));
    inspect(source);
  });

  function cellIndices(series, option) {
    const cell = series.slice();
    cell[category] = option;
    return cell;
  }
  function inspectCell(cell) {
    cell.forEach((index, dim) => selection.set(axes, dim, index));
    inspect(source);
  }
  function row(series, option) {
    return cellIndices(series, option).reduce((offset, index, dim) => offset + index * stride[dim], 0);
  }

  function render() {
    const series = chooseSeries ? [indices] : seriesAxes.reduce((entries, dim) =>
      entries.flatMap(entry => order[dim].map(index => {
        const selected = entry.slice();
        selected[dim] = index;
        return selected;
      })), [indices]);
    const categories = selectedCategories();
    const unavailable = fixed.some(dim => indices[dim] < 0);
    const first = unavailable || state.draw != null ? -1 : values[0].findIndex((_, draw) =>
      series.some(index => order[category].some(option => Number.isFinite(values[row(index, option)][draw]))));
    const draw = state.draw ?? Math.max(0, first) + 1;
    syncDraw(draw);
    status.textContent = unavailable ? unavailableCoordinate
      : drawTitles[source] + " draw " + draw + " of " + retained + " retained";
    table.replaceChildren();
    legend.replaceChildren();
    const distributions = unavailable ? [] : series.map(positions => {
      const location = positions.flatMap((coordinate, dim) =>
        dim === category ? [] : [labels[dim][coordinate]]);
      const valid = probabilityVectorTotal(order[category].map(option => values[row(positions, option)][draw - 1])) != null;
      const colorIndex = batch.reduce((rank, dim) =>
        rank * order[dim].length + order[dim].indexOf(positions[dim]), 0);
      const label = seriesAxes.map(dim => labels[dim][positions[dim]]).join(" · ") || "Probability";
      return { positions, valid, location, color: timeSeriesColor(colorIndex), label };
    });
    const invalid = distributions.filter(item => !item.valid);
    warning.hidden = !invalid.length;
    warning.textContent = invalid.length ? "Incomplete or invalid probability vector" +
      (invalid[0].location.length ? " at " + invalid.map(item => item.location.join(" / ")).join(", ") : "") + "." : "";
    toggle.hidden = unavailable;
    toggle.textContent = state.exact ? "Probability plot" : "Exact values";
    const showPlot = !unavailable && !state.exact;
    chart.hidden = legend.hidden = !showPlot;
    if (!showPlot) {
      if (chart.classList.contains("js-plotly-plot")) Plotly.purge(chart);
      if (unavailable) return;
      const grouped = seriesAxes.length > 0;
      const rowAxis = grouped ? { name: seriesName, labels: distributions.map(item => item.label) } : axes[category];
      const rows = grouped ? series.map((_, index) => index) : categories;
      exactDrawTable(table, rowAxis, rows, grouped ? axes[category] : null, grouped ? categories : [0], (a, b) => {
        const positions = grouped ? series[a] : series[0];
        const option = grouped ? b : a;
        const cell = cellIndices(positions, option);
        return {
          indices: cell,
          location: cell.map((index, dim) => labels[dim][index]),
          value: values[row(positions, option)][draw - 1],
        };
      }, inspectCell, axes.map(axis => selection.index(axis, -1)));
      return;
    }

    const valid = distributions.filter(item => item.valid);
    for (const item of distributions) {
      const entry = append(legend, "li");
      const marker = append(entry, "span", undefined, "swatch");
      if (item.valid) marker.style.backgroundColor = item.color;
      else marker.style.border = "1px solid " + item.color;
      append(entry, "span", item.label + (item.valid ? "" : " (invalid)"));
    }
    legend.hidden = !seriesAxes.length;
    const x = categories.map(index => plotLabel(labels[category][index]));
    const needsListener = !chart.classList.contains("js-plotly-plot");
    // Keep an axis even when no vector in this view can be plotted.
    const traces = valid.length ? valid.map(item => ({
      type: "bar", x, y: categories.map(option => values[row(item.positions, option)][draw - 1]),
      name: plotLabel(item.label), marker: { color: item.color },
      customdata: categories.map(option => cellIndices(item.positions, option)),
      hovertemplate: "%{x}<br>Probability %{y}<extra>%{fullData.name}</extra>",
    })) : [{ type: "bar", x, y: x.map(() => null), hoverinfo: "skip" }];
    Plotly.react(chart, traces, {
      barmode: "group", showlegend: false,
      margin: { t: 10, r: 12, b: 45, l: 45 },
      xaxis: { type: "category", categoryorder: "array", categoryarray: x, fixedrange: true,
        title: { text: plotLabel(axes[category].name) }, automargin: true },
      yaxis: { title: { text: "Probability" }, range: [0, 1], fixedrange: true, dtick: 0.25 },
    }, chartConfig);
    if (needsListener) chart.on("plotly_click", event => {
      const cell = event.points[0]?.customdata;
      if (cell) inspectCell(cell);
    });
  }
  render();
}

function showDrawOverview(groups, source, dimensions, selection, state, changeSource, inspect) {
  const data = groups[source];
  const { axes, values, probability_axis: category } = data;
  const retained = values[0].length;
  const medianAvailable = retained > 3 && category == null;
  const labels = axes.map(coordinateLabels);
  const order = axes.map(axisOrder);
  const strides = arrayStrides(axes);
  const fixed = axes.flatMap((_, dim) => dimensions.includes(dim) ? [] : [dim]);
  const indices = firstPopulatedSlice(values, axes, order, strides, fixed, selection);
  const [rows, columns] = dimensions;
  const rowLength = order[rows].length;
  const unavailable = () => fixed.some(dim => indices[dim] < 0);

  function sliceRows() {
    const base = fixed.reduce((offset, dim) => offset + indices[dim] * strides[dim], 0);
    return order[rows].flatMap(row => {
      const start = base + row * strides[rows];
      return columns == null ? [start] : order[columns].map(column => start + column * strides[columns]);
    });
  }

  const panel = section("Draw overview");
  panel.classList.add("draw-overview");
  overviewSource(panel, groups, source, changeSource);
  const filters = append(panel, "div", undefined, "draw-coordinates");
  fixed.forEach(dim => {
    const picker = coordinatePicker(filters, axes[dim], index => {
      indices[dim] = index;
      selection.set(axes, dim, index);
      render();
    });
    picker.selectedIndex = indices[dim];
  });

  const settings = append(panel, "div", undefined, "draw-coordinates");
  if (medianAvailable) {
    const statistic = coordinatePicker(settings, { name: "Show", labels: ["Median", "Single draw"] }, index => {
      state.single = index === 1;
      render();
    });
    statistic.selectedIndex = Number(Boolean(state.single));
  }
  const drawOptions = append(settings, "div", undefined, "draw-coordinates");
  const status = append(panel, "p", undefined, "draw-overview-status");
  status.setAttribute("role", "status");
  const count = append(panel, "p", undefined, "muted");
  count.textContent = data.total + " supplied draws";
  const warning = append(panel, "p", undefined, "probability-warning");
  warning.setAttribute("role", "status");

  const table = append(panel, "table", undefined, "draw-overview-table");
  table.setAttribute("aria-label", "Draw values by " + dimensions.map(dim => axes[dim].name).join(" and "));
  const header = append(append(table, "thead"), "tr");
  append(header, "th", columns == null ? axes[rows].name : axes[rows].name + " / " + axes[columns].name).scope = "col";
  const headings = columns == null ? [category == null ? "Value" : "Probability"]
    : order[columns].map(index => labels[columns][index]);
  headings.forEach(label => { append(header, "th", label).scope = "col"; });
  const body = append(table, "tbody");
  const cells = Array.from({ length: rowLength }, (_, row) => {
    const tr = append(body, "tr");
    const rowIndex = order[rows][row];
    append(tr, "th", labels[rows][rowIndex]).scope = "row";
    return headings.map((heading, col) => {
      const td = append(tr, "td");
      if (columns != null) append(td, "span", heading, "draw-overview-heading").setAttribute("aria-hidden", "true");
      const button = append(td, "button");
      button.type = "button";
      const position = row * headings.length + col;
      button.addEventListener("click", () => {
        const selected = sliceRows()[position];
        axes.forEach((axis, dim) => {
          selection.set(axes, dim, Math.floor(selected / strides[dim]) % axis.labels.length);
        });
        inspect(source);
      });
      return button;
    });
  }).flat();
  const detail = append(panel, "button", "At one coordinate", "draw-detail-link");
  detail.type = "button";
  detail.addEventListener("click", () => {
    fixed.forEach(dim => selection.remember(axes, dim, indices[dim]));
    inspect(source);
  });

  let syncDraw;
  function render() {
    const missingChoice = unavailable();
    table.hidden = missingChoice;
    settings.hidden = missingChoice;
    count.hidden = missingChoice || retained === data.total;
    if (missingChoice) {
      warning.hidden = true;
      status.textContent = unavailableCoordinate;
      return;
    }
    const rows = sliceRows();
    const single = !medianAvailable || state.single;
    const first = single && state.draw == null
      ? values[0].findIndex((_, draw) => rows.some(row => Number.isFinite(values[row][draw]))) : -1;
    const draw = state.draw ?? Math.max(0, first) + 1;
    drawOptions.hidden = !single || retained === 1;
    if (!drawOptions.hidden) {
      syncDraw ??= overviewDrawControl(drawOptions, retained, value => {
        state.draw = value;
        render();
      });
      syncDraw(draw);
    }
    const title = drawTitles[source];
    status.textContent = single ? title + " draw " + draw + " of " + retained + " retained"
      : title + " median of " + retained + " retained draws";
    const selected = axes.map(axis => selection.index(axis, -1));
    const currentRow = coordinateRow(axes, selected);
    const invalid = new Set();
    const checked = new Set();
    cells.forEach((button, cell) => {
      const row = rows[cell];
      const value = single ? values[row][draw - 1] : retainedMedian(values[row]);
      const location = labels.map((axis, dim) => axis[Math.floor(row / strides[dim]) % axis.length]);
      button.textContent = value == null ? "—" : String(value);
      button.setAttribute("aria-label", location.join(" / ") + ", " + (value ?? "missing"));
      if (row === currentRow) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
      if (category != null) {
        const stride = strides[category];
        const start = row - (Math.floor(row / stride) % order[category].length) * stride;
        if (!checked.has(start)) {
          checked.add(start);
          const vector = order[category].map(index => values[start + index * stride][draw - 1]);
          if (probabilityVectorTotal(vector) === null) {
            invalid.add(location.filter((_, dim) => dim !== category).join(" / "));
          }
        }
      }
    });
    warning.hidden = !invalid.size;
    warning.textContent = invalid.size
      ? "Incomplete or invalid probability vector" + (invalid.has("") ? "." : " at " + [...invalid].join(", ") + ".")
      : "";
  }
  render();
}
