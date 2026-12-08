"use strict";

const functionLabels = {
  model: "Model function",
  prior: "Prior functions",
  posterior: "Posterior functions",
};

function plotLabel(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function plotRange(values) {
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  if (min === Infinity) return undefined;
  if (min !== max) return [min, max];
  const padding = Math.abs(min) * 0.05 || 1;
  return [min - padding, max + padding].every(Number.isFinite)
    ? [min - padding, max + padding]
    : undefined;
}

function relationshipAxis(label, values, discrete) {
  return {
    title: { text: plotLabel(label) },
    range: plotRange(values),
    ...(discrete ? { tickvals: values } : {}),
  };
}

function supportsSurface() {
  const canvas = document.createElement("canvas");
  try {
    const gl = canvas.getContext("webgl2") ?? canvas.getContext("webgl");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch {
    return false;
  }
}

function predictiveTrace(layer, group, surface, slice) {
  const rows = layer.rows.filter(row =>
    row.group === group && (slice === undefined || row.x[1] === slice));
  if (!rows.length) return null;
  const intervals = Object.hasOwn(rows[0], "lower");
  const values = rows.map(row => row.value);
  const errors = {
    type: "data",
    symmetric: false,
    array: rows.map(row => row.upper - row.value),
    arrayminus: rows.map(row => row.value - row.lower),
  };
  return {
    name: intervals ? "Predictive median and 90% interval" : "Predictive fraction of ones",
    type: surface ? "scatter3d" : "scatter",
    mode: "markers",
    marker: { size: 5, color: colors.Observed },
    x: rows.map(row => row.x[0]),
    y: surface ? rows.map(row => row.x[1]) : values,
    ...(surface ? { z: values } : {}),
    ...(intervals ? { [surface ? "error_z" : "error_y"]: errors } : {}),
  };
}

function showRelationship(node, entry, relationships) {
  const panel = section(entry.parameter ? "Relationship · " + (
    greekNames.get(entry.parameter) ?? entry.parameter
  ) : "Relationship");
  if (entry.note) {
    append(panel, "p", entry.note, "muted");
    return;
  }
  const relationship = relationships.plots[entry.plot];
  const target = entry.parameter
    ? node.name + " · " + (greekNames.get(entry.parameter) ?? entry.parameter)
    : node.name;
  if (relationship.note) append(panel, "p", relationship.note, "muted");
  if (Object.keys(relationship.fixed).length) {
    description(panel, Object.entries(relationship.fixed).map(([name, value]) => [
      name, Array.isArray(value) ? JSON.stringify(value) : String(value),
    ]), "relationship-fixed");
  }
  if (!Object.keys(relationship.sources).length && !entry.predictive && !entry.observed_points) return;

  const fold = append(panel, "details", undefined, "relationship");
  append(fold, "summary", "Open relationship plot");
  fold.addEventListener("toggle", () => {
    if (fold.open && !fold.querySelector(".relationship-controls")) {
      mountRelationship(fold, target, entry, relationship);
    }
  });
}

function mountRelationship(panel, target, entry, relationship) {
  const { axes, groups, sources } = relationship;
  const [first, second] = axes;
  const twoNumeric = second && !first.discrete && !second.discrete;
  const surfaceAvailable = twoNumeric && supportsSurface();
  const controls = append(panel, "div", undefined, "relationship-controls draw-coordinates");
  const sourceKeys = Object.keys(sources);
  const source = sourceKeys.length > 1
    ? drawSelector(controls, "Function source", sourceKeys.map(key => functionLabels[key]))
    : null;
  const group = groups ? drawSelector(controls, groups.label, groups.values) : null;
  if (group) {
    const positions = relationship.group_positions;
    const previous = positions.indexOf(groupSelection.get(relationship.group_input));
    if (previous >= 0) group.selectedIndex = previous;
    group.addEventListener("change", () =>
      groupSelection.set(relationship.group_input, positions[group.selectedIndex]));
  }
  const view = surfaceAvailable ? drawSelector(controls, "View", [
    sourceKeys.length ? "Surface" : "3D", "2D slice",
  ]) : null;
  let sliceValues = second?.values;
  if (second && !sourceKeys.length) {
    // Predictive-only reports can slice at every saved location, including
    // locations that fall between the model grid's slice positions.
    const observedSlices = Object.values(entry.predictive).flatMap(layer =>
      layer.rows.map(row => row.x[1]));
    sliceValues = [...new Set(observedSlices)].sort((a, b) => a - b);
  }
  const slice = second ? drawSelector(controls, second.label, sliceValues.map(String)) : null;
  const draw = surfaceAvailable ? drawSelector(controls, "Surface draw", []) : null;
  if (slice) slice.selectedIndex = Math.floor(sliceValues.length / 2);
  const predictiveKeys = Object.keys(entry.predictive ?? {});
  const prediction = predictiveKeys.length
    ? drawSelector(controls, "Predictive outcomes", ["Hidden", ...predictiveKeys.map(key =>
      key === "prior" ? "Prior predictive" : "Posterior predictive")])
    : null;
  const observations = entry.observed_points
    ? drawSelector(controls, "Observed points", ["Hidden", "Shown"])
    : null;
  if (observations && !sourceKeys.length && !predictiveKeys.length) observations.selectedIndex = 1;
  const scale = sourceKeys.length + predictiveKeys.length + Number(Boolean(observations)) > 1
    ? drawSelector(controls, "Outcome scale", ["Selected layers", "Shared across layers"])
    : null;
  const expand = append(controls, "button", "Expand plot");
  expand.type = "button";
  expand.setAttribute("aria-expanded", "false");
  expand.addEventListener("click", () => {
    const expanded = inspector.classList.toggle("relationship-expanded");
    expand.textContent = expanded ? "Shrink plot" : "Expand plot";
    expand.setAttribute("aria-expanded", String(expanded));
    if (plot.classList.contains("js-plotly-plot")) Plotly.Plots.resize(plot);
  });

  if (twoNumeric) {
    append(panel, "p", "Model evaluation over marginal ranges.", "muted");
  }
  const fallback = append(panel, "p",
    (sourceKeys.length ? "Surface" : "3D plot") + " unavailable. Showing a 2D slice.", "muted");
  fallback.hidden = !twoNumeric || surfaceAvailable;
  const status = append(panel, "p", undefined, "muted");
  status.setAttribute("role", "status");
  const plot = append(panel, "div", undefined, "plot relationship-plot");
  plot.setAttribute("aria-label", "Relationship plot for " + target);
  let generation = 0;
  let currentSource;

  function render() {
    const revision = ++generation;
    const sourceKey = sourceKeys[source?.selectedIndex ?? 0];
    const functions = sources[sourceKey];
    const groupIndex = group?.selectedIndex ?? 0;
    const surface = Boolean(view && !view.disabled && view.selectedIndex === 0);
    const sliceIndex = slice?.selectedIndex;
    if (slice) slice.parentElement.hidden = surface;
    if (draw) {
      draw.parentElement.hidden = !surface || !functions || functions.values.length < 2;
      if (currentSource !== sourceKey) {
        draw.replaceChildren();
        (functions?.values ?? []).forEach((_, index) => {
          append(draw, "option", String(index + 1)).value = String(index);
        });
      }
    }
    currentSource = sourceKey;
    const name = functionLabels[sourceKey];
    const values = functions?.values.map(sample => sample[groupIndex]) ?? [];
    const predictive = entry.predictive?.[predictiveKeys[(prediction?.selectedIndex ?? 0) - 1]];
    const observed = observations?.selectedIndex === 1 ? entry.observed_points : [];
    const shared = scale?.selectedIndex === 1;
    const functionLayers = shared ? Object.values(sources) : [functions];
    const predictiveLayers = shared ? Object.values(entry.predictive ?? {}) : [predictive];
    const observationLayers = shared ? entry.observed_points ?? [] : observed;
    // Keep comparisons across groups, slices, and draws on the same scale within each layer.
    const range = plotRange([
      ...functionLayers.map(layer => layer?.values),
      ...predictiveLayers.map(layer => layer?.rows.map(row => [row.lower, row.value, row.upper])),
      ...observationLayers.map(points => points.y),
    ].flat(Infinity));
    const traces = surface
      ? values.length ? [{
        type: "surface", x: first.values, y: second.values,
        z: values[draw?.selectedIndex ?? 0], showscale: false,
        colorscale: "Viridis", cmin: range?.[0], cmax: range?.[1], name,
      }] : []
      : values.map(value => ({
        type: "scatter",
        mode: first.discrete || first.values.length === 1 ? "markers" : "lines",
        x: first.values, y: second ? value[sliceIndex] : value,
        line: { color: colors.Deterministic, width: 1.5 },
        marker: { color: colors.Deterministic },
        opacity: values.length === 1 ? 1 : 0.38, connectgaps: false, name, showlegend: false,
      }));
    let predictiveLine;
    if (predictive) {
      predictiveLine = predictiveTrace(predictive, groupIndex, surface,
        !surface && second ? sliceValues[sliceIndex] : undefined);
      if (predictiveLine) traces.push(predictiveLine);
    }
    const points = observed[groupIndex];
    if (points?.x.length) {
      traces.push({
        x: points.x, y: points.y, type: "scatter", mode: "markers",
        name: entry.observed_points_label ?? "Observed outcomes",
        marker: { size: 5, color: colors.Observed, opacity: 0.6 },
      });
    }
    status.textContent = [
      functions ? sourceKey === "model" ? name
        : name + " · " + values.length + " of " + functions.total + " draws retained" : "",
      predictive ? predictiveLine
        ? "Predictive outcomes · " + predictive.retained + " of " + predictive.total + " draws"
        : "No predictive rows match this setting." : "",
      traces.length ? "" : "Choose a data layer to show its outcomes.",
    ].filter(Boolean).join(" · ");
    plot.hidden = !traces.length;
    if (!traces.length) {
      if (plot.classList.contains("js-plotly-plot")) Plotly.purge(plot);
      return;
    }
    const xaxis = relationshipAxis(first.label, first.values, first.discrete);
    const outcome = { title: { text: plotLabel(target) }, range };
    const layout = {
      margin: surface ? { t: 10, r: 0, l: 0, b: 0 } : { t: 10, r: 18, l: 65, b: 50 },
      showlegend: Boolean(predictiveLine || points?.x.length),
      ...(surface ? {
        scene: { xaxis, yaxis: relationshipAxis(second.label, second.values, false), zaxis: outcome },
      } : { xaxis, yaxis: outcome }),
    };
    function useSlice() {
      if (!surface || !panel.isConnected || revision !== generation) return;
      fallback.hidden = false;
      view.selectedIndex = 1;
      view.disabled = true;
      Plotly.purge(plot);
      render();
    }
    const config = { responsive: true, displayModeBar: false };
    try {
      Plotly.react(plot, traces, layout, config).catch(useSlice);
      if (surface && typeof plot.once === "function") plot.once("plotly_webglcontextlost", useSlice);
    } catch {
      useSlice();
    }
  }
  controls.querySelectorAll("select").forEach(select => select.addEventListener("change", render));
  render();
}
