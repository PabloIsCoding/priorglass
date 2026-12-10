"use strict";

const previewFont = "11px system-ui, sans-serif";
const previewTickFont = "10px system-ui, sans-serif";
const previewLabelZoom = 0.9;
const previewPlotZoom = 1;
const previewNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 });
const previewCount = new Intl.NumberFormat();

function previewTicks(low, high) {
  const magnitude = Math.max(Math.abs(low), Math.abs(high));
  const span = high - low;
  const digits = low === high ? 3 : Math.min(17, Math.max(3,
    Math.floor(Math.log10(magnitude)) - Math.floor(Math.log10(span)) + 2,
  ));
  const formatter = digits === 3 ? previewNumber :
    new Intl.NumberFormat(undefined, { maximumSignificantDigits: digits });
  return (low === high ? [low] : [low, high]).map(value =>
    (Math.abs(value) >= 1e5 || (value !== 0 && Math.abs(value) < 0.001))
      ? value.toExponential(digits - 1) : formatter.format(value),
  );
}

function previewText(ctx, text, x, y, width) {
  // Allow slight font-dependent overflow to fit before shortening the label.
  if (ctx.measureText(text).width > width * 1.2) {
    const characters = Array.from(text);
    // Bound the text measurement even for very long expressions and labels.
    characters.length = Math.min(characters.length, 64);
    while (characters.length && ctx.measureText(characters.join("") + "…").width > width) {
      characters.pop();
    }
    text = characters.join("") + "…";
  }
  ctx.fillText(text, x, y, width);
}

function previewScale(min, max) {
  if (min === max) return () => 0.5;
  const span = max - min;
  if (Number.isFinite(span)) return value => (value - min) / span;
  return value => (value / 2 - min / 2) / (max / 2 - min / 2);
}

function previewDrawBins(row) {
  const values = row.filter(Number.isFinite);
  let low = Infinity, high = -Infinity;
  for (const value of values) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  const bins = low === high ? 1 : Math.min(20, Math.ceil(Math.sqrt(values.length)));
  const scale = previewScale(low, high);
  const y = Array(bins).fill(0);
  for (const value of values) y[Math.min(bins - 1, Math.floor(scale(value) * bins))]++;
  return { y, low, high, kind: "binned" };
}

function previewSeries({ x, y, width, low = x?.[0], high = x?.at(-1), kind }, plotWidth) {
  const maxY = Math.max(...y);
  let starts, ends;
  if (kind === "binned" && width) {
    starts = x.map((center, i) => center - width[i] / 2);
    ends = x.map((center, i) => center + width[i] / 2);
    if (Number.isFinite(starts[0]) && Number.isFinite(ends.at(-1))) {
      low = starts[0];
      high = ends.at(-1);
    } else {
      starts = ends = undefined;
    }
  }
  const scale = previewScale(low, high);
  const path = new Path2D();
  for (let i = 0; i < y.length; i++) {
    const vertical = 17 * (1 - y[i] / (maxY || 1));
    if (kind === "binned") {
      const start = starts ? scale(starts[i]) : i / y.length;
      const end = ends ? scale(ends[i]) : (i + 1) / y.length;
      const gap = Math.min(0.008, (end - start) / 8);
      path.rect((start + gap) * plotWidth, vertical, (end - start - 2 * gap) * plotWidth, 17 - vertical);
    } else {
      const horizontal = scale(x[i]) * (kind === "mass" ? plotWidth - 3 : plotWidth);
      if (kind === "mass") {
        path.moveTo(horizontal, 17);
        path.lineTo(horizontal, vertical);
      } else if (i === 0) {
        path.moveTo(horizontal, vertical);
      } else {
        path.lineTo(horizontal, vertical);
      }
    }
  }
  const discrete = starts && x.every((value, i) => Number.isInteger(value) && width[i] === 1);
  if (discrete) {
    return { kind, ticks: previewTicks(x[0], x.at(-1)), tickInset: plotWidth * scale(x[0]), path };
  }
  return { kind, ticks: previewTicks(low, high), tickInset: 0, path };
}

function graphPreview(model, node, { kind, draw_row }, width) {
  const draws = model.draws?.[node.id];
  if (kind === "prior") {
    const chart = node.chart;
    return previewSeries(chart.axes ? chart.curves[chart.indices[0]] : chart, width);
  }
  if (kind === "histogram") return previewSeries({ ...node.summary.histogram, kind: "binned" }, width);
  if (kind === "posterior" || kind === "priorDraws") {
    const draw = draws[kind === "posterior" ? "posterior" : "prior"];
    return previewSeries(previewDrawBins(draw.values[draw_row]), width);
  }
  if (kind === "counts") {
    const { labels, counts } = model.relationships.group_summaries[node.id];
    return { kind, labels, counts, high: Math.max(...counts, 1) };
  }
  const { axes, forest } = draws.posterior;
  const { rows } = forest;
  const low = Math.min(...rows.map(row => Math.min(row.lower, row.median)));
  const high = Math.max(...rows.map(row => Math.max(row.upper, row.median)));
  return { kind, rows, labels: axes[0].labels, ticks: previewTicks(low, high), scale: previewScale(low, high) };
}

function previewAxis(ctx, ticks, x, width, y) {
  ctx.fillStyle = "#506568";
  ctx.font = previewTickFont;
  const [first, last] = ticks;
  if (ticks.length === 1) {
    ctx.textAlign = "center";
    ctx.fillText(first, x + width / 2, y, width);
  } else {
    const labelWidth = width / 2 - 2;
    ctx.fillText(first, x, y, labelWidth);
    ctx.textAlign = "right";
    ctx.fillText(last, x + width, y, labelWidth);
  }
  ctx.textAlign = "left";
}

function paintSeries(ctx, series, width, y, color) {
  const inset = series.kind === "mass" ? 1.5 : 0;
  const axisWidth = width - 2 * inset;
  ctx.fillStyle = "#d3dedb";
  ctx.fillRect(inset, y + 17, axisWidth, 1);
  ctx.save();
  ctx.translate(inset, y);
  if (series.kind === "binned") {
    ctx.fillStyle = color;
    ctx.fill(series.path);
  } else {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = color;
    ctx.stroke(series.path);
  }
  ctx.restore();
  const tickInset = series.tickInset;
  previewAxis(ctx, series.ticks, inset + tickInset, axisWidth - 2 * tickInset, y + 27);
}

function paintGroupPreview(ctx, series, width, y, color) {
  const labelWidth = width * 0.48;
  const countWidth = series.kind === "counts" ? 28 : 0;
  const plotWidth = width - labelWidth - countWidth - 3;
  ctx.font = previewTickFont;
  const indices = series.rows?.map(row => row.index) ?? series.labels.map((_, i) => i);
  for (const [i, index] of indices.entries()) {
    const baseline = y + 7 + i * 10;
    ctx.fillStyle = "#506568";
    previewText(ctx, series.labels[index], 0, baseline, labelWidth - 4);
    ctx.fillStyle = color;
    if (series.kind === "counts") {
      const count = series.counts[index];
      ctx.fillRect(labelWidth, baseline - 6, plotWidth * count / series.high, 5);
      ctx.textAlign = "right";
      ctx.fillText(previewCount.format(count), width, baseline, countWidth);
      ctx.textAlign = "left";
    } else {
      const row = series.rows[i];
      const start = labelWidth + plotWidth * series.scale(row.lower);
      const end = labelWidth + plotWidth * series.scale(row.upper);
      const median = labelWidth + plotWidth * series.scale(row.median);
      ctx.fillRect(start, baseline - 4, end - start, 1.5);
      ctx.beginPath();
      ctx.arc(median, baseline - 3.25, 2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  if (series.kind === "forest") {
    previewAxis(ctx, series.ticks, labelWidth, width - labelWidth, y + 49);
  }
}

function attachGraphPreviews(graph, container, model, nodes) {
  let canvas, ctx;
  const seriesByCard = new WeakMap();
  graph.on("render", () => {
    const zoom = graph.zoom();
    if (zoom < previewLabelZoom) {
      if (canvas) canvas.hidden = true;
      return;
    }
    if (!canvas) {
      canvas = append(container, "canvas", undefined, "graph-previews");
      canvas.setAttribute("aria-hidden", "true");
      ctx = canvas.getContext("2d");
    }
    if (!ctx) return;
    canvas.hidden = false;
    const width = graph.width();
    const height = graph.height();
    const ratio = window.devicePixelRatio || 1;
    const pixelsWide = Math.round(width * ratio);
    const pixelsHigh = Math.round(height * ratio);
    if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
    if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;
    ctx.resetTransform();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const element of graph.nodes()) {
      const node = nodes.get(element.id());
      const preview = activeCard(node);
      if (!preview) continue;
      const position = element.renderedPosition();
      const cardWidth = element.data("width");
      const cardHeight = element.data("height");
      const left = position.x - cardWidth * zoom / 2;
      const top = position.y - cardHeight * zoom / 2;
      if (left >= width || top >= height || left + cardWidth * zoom <= 0 ||
          top + cardHeight * zoom <= 0) continue;
      ctx.setTransform(zoom * ratio, 0, 0, zoom * ratio, (left + 9 * zoom) * ratio, top * ratio);
      const innerWidth = cardWidth - 18;
      const override = viewOverride(node);
      if (override) {
        ctx.font = previewTickFont;
        ctx.textAlign = "right";
        ctx.fillStyle = "#04645a";
        ctx.fillText(override, innerWidth, cardHeight - 5, innerWidth);
      }
      ctx.font = previewFont;
      ctx.textAlign = "left";
      ctx.fillStyle = "#172f32";
      let y = 31;
      for (const text of preview.lines) {
        previewText(ctx, text, 0, y, innerWidth);
        y += 12;
      }
      if (!preview.kind || zoom < previewPlotZoom) continue;
      ctx.fillStyle = "#506568";
      previewText(ctx, preview.source, 0, y, innerWidth);
      if (!seriesByCard.has(preview)) {
        seriesByCard.set(preview, graphPreview(model, node, preview, innerWidth));
      }
      const series = seriesByCard.get(preview);
      const color = preview.kind === "forest" || preview.kind === "posterior"
        ? colors.Deterministic : colors[node.role];
      if (series.kind === "forest" || series.kind === "counts") {
        paintGroupPreview(ctx, series, innerWidth, y + 4, color);
      } else {
        paintSeries(ctx, series, innerWidth, y + 3, color);
      }
    }
  });
}
