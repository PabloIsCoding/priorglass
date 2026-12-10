"""Build the gallery in a temporary directory and browse it offline."""

import subprocess
import sys
from hashlib import sha256
from itertools import combinations, pairwise
from math import dist
from pathlib import Path
from shutil import copy2, copytree

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def side(start, end, point):
    x, y = start
    return (end[0] - x) * (point[1] - y) - (end[1] - y) * (point[0] - x)


def segments_intersect(a, b, c, d):
    def straddles(start, end, first, second):
        left, right = sorted((side(start, end, first), side(start, end, second)))
        return left <= 1e-7 and right >= -1e-7

    return (
        straddles(a, b, c, d)
        and straddles(c, d, a, b)
        and all(
            max(min(p, q), min(r, s)) <= min(max(p, q), max(r, s)) + 1e-7
            for p, q, r, s in zip(a, b, c, d, strict=True)
        )
    )


def point_on_segment(point, a, b):
    return abs(side(a, b, point)) < 1e-7 and all(
        min(p, q) - 1e-7 <= coord <= max(p, q) + 1e-7
        for p, q, coord in zip(a, b, point, strict=True)
    )


def edge_intersections(edges):
    crossings, coincident = 0, []
    for (u, v, first), (w, z, second) in combinations(edges, 2):
        first_ends = {u: first[0], v: first[-1]}
        second_ends = {w: second[0], z: second[-1]}
        common = [
            first_ends[node]
            for node in first_ends.keys() & second_ends.keys()
            if dist(first_ends[node], second_ends[node]) < 1e-7
        ]
        crosses = False
        overlaps = []
        touches = []
        for a, b in pairwise(first):
            for c, d in pairwise(second):
                if not segments_intersect(a, b, c, d):
                    continue
                collinear = abs(side(a, b, c)) < 1e-7 and abs(side(a, b, d)) < 1e-7
                if collinear and any(
                    min(max(p, q), max(r, s)) - max(min(p, q), min(r, s)) > 1e-7
                    for p, q, r, s in zip(a, b, c, d, strict=True)
                ):
                    overlaps.append((a, b, c, d))
                    continue
                touch = next(
                    (
                        p
                        for p in (a, b, c, d)
                        if point_on_segment(p, a, b) and point_on_segment(p, c, d)
                    ),
                    None,
                )
                if touch is None:
                    crosses = True
                else:
                    touches.append(touch)
        if overlaps:
            coincident.append(((u, v), (w, z)))
        if crosses or any(
            all(dist(point, end) >= 1e-7 for end in common)
            and not any(
                point_on_segment(point, a, b) and point_on_segment(point, c, d)
                for a, b, c, d in overlaps
            )
            for point in touches
        ):
            crossings += 1
    return crossings, coincident


def graph_geometry(page):
    edges, nodes = page.locator("#graph").evaluate("""element => {
      const graph = element._cyreg.cy;
      const xy = point => [point.x, point.y];
      return [
        graph.edges().map(edge => {
          const points = [edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []),
                          edge.targetEndpoint()];
          if (edge.controlPoints()?.length ||
              points.some(point => !Number.isFinite(point?.x) || !Number.isFinite(point?.y))) {
            throw new Error("Expected a visible straight or segmented edge");
          }
          return [edge.source().id(), edge.target().id(), points.map(xy)];
        }),
        graph.nodes().map(node =>
          [node.id(), node.boundingBox({includeLabels: false, includeOverlays: false})]),
      ];
    }""")
    crossings, coincident = edge_intersections(edges)
    overlaps = [
        (a, b)
        for (a, first), (b, second) in combinations(nodes, 2)
        if all(
            first[f"{axis}1"] < second[f"{axis}2"] and second[f"{axis}1"] < first[f"{axis}2"]
            for axis in "xy"
        )
    ]
    obstructed = []
    for source, target, points in edges:
        for node, box in nodes:
            if node in (source, target):
                continue
            x1, x2, y1, y2 = (box[key] for key in ("x1", "x2", "y1", "y2"))
            corners = [(x1, y1), (x1, y2), (x2, y2), (x2, y1), (x1, y1)]
            if any(
                segments_intersect(a, b, c, d)
                for a, b in pairwise(points)
                for c, d in pairwise(corners)
            ):
                obstructed.append((source, target, node))
    return crossings, overlaps, obstructed, coincident


def select_variable(page, name):
    if page.get_by_role("dialog").is_visible():
        page.keyboard.press("Escape")
    page.get_by_role("button", name="Variables", exact=True).click()
    page.get_by_role("searchbox", name="Filter variables").fill(name)
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()
    return page.get_by_role("dialog", name=name, exact=True)


def coordinate_radio(panel, axis, name):
    return panel.get_by_role("group", name=axis, exact=True).get_by_role(
        "radio", name=name, exact=True
    )


def inspect_scale(page, name, scale, shape=None):
    node = select_variable(page, name)
    distribution = node.locator("section", has_text="Model distribution")
    family = "Exponential" if shape is None else "Gamma"
    expect(distribution.locator("math")).to_contain_text(family)
    expect(distribution.locator("math")).to_contain_text("scale=")
    if shape is not None:
        expect(distribution.locator("math")).to_contain_text(f"shape={shape}")
    distribution.get_by_text("Plain text", exact=True).click()
    text = distribution.locator("code").inner_text()
    numerator, _, denominator = text.split("scale=", 1)[1].rstrip(")").partition("/")
    assert float(numerator) / float(denominator or 1) == scale
    return node


def inspect_linear(page, named_predictor):
    slope = select_variable(page, "slope")
    source = slope.get_by_role("combobox", name="Draw source")
    expect(source).to_have_value("0")
    source.select_option(label="Prior draws")
    expect(slope.get_by_role("status")).to_contain_text("80 of 80 draws")
    slope.get_by_role("checkbox", name="Compare prior and posterior").check()
    comparison = slope.locator(".js-plotly-plot").last
    expect(slope.get_by_role("status")).to_contain_text("80 of 200 posterior draws")
    assert comparison.evaluate("el => el.data.map(trace => trace.name)") == [
        "Model prior",
        "Posterior draws",
    ]
    assert comparison.evaluate("el => el.data[1].histnorm") == "probability density"
    y = select_variable(page, "y")
    expect(y.get_by_text("Observed data", exact=True)).to_be_visible()
    expect(y.locator(".summary-stats").get_by_text("200", exact=True)).to_be_visible()
    if not named_predictor:
        expect(y.locator("math")).to_contain_text("Intercept+slope·fixed array (shape 200)")
        y.get_by_text("Plain text", exact=True).click()
        expect(y.locator(".equation-text code")).to_contain_text(
            "mu=Intercept + slope * fixed array (shape 200)"
        )
    y.get_by_text("Open relationship plot", exact=True).click()
    plot = y.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    expect(plot.locator(".xtitle")).to_have_text("x" if named_predictor else "Predictor")
    before = plot.evaluate("el => el.data[0].y")
    y.get_by_role("combobox", name="Function source").select_option(label="Prior functions")
    assert plot.evaluate("el => el.data[0].y") != before
    y.get_by_role("combobox", name="Observed points").select_option(label="Shown")
    assert plot.evaluate("el => el.data.at(-1).name") == "Observed outcomes"
    assert plot.evaluate("el => el.data.at(-1).x.length") == 200


def inspect_radon(page):
    expect(page.locator(".graph-previews")).to_be_visible()
    cards = page.evaluate("""() => Object.fromEntries(
      model.nodes.map(node => [node.name, activeCard(node)])
    )""")
    assert cards["mu_a"]["source"] == "Posterior draws"
    assert cards["alpha"]["lines"] == ["Normal(mu_a, sigma_a)", "county × 4 · conditional"]
    assert cards["alpha"]["source"] == "Posterior · 94% HDI"
    assert cards["county_idx"]["source"] == "Rows per group"
    assert cards["y_like"]["source"] == "Observed · n=96"
    page.get_by_role("button", name="Variables", exact=True).click()
    expect(page.get_by_role("button", name="alpha", exact=True)).to_have_attribute(
        "aria-description", "Normal(mu_a, sigma_a). county × 4 · conditional. Posterior · 94% HDI"
    )
    page.keyboard.press("Escape")
    groups = select_variable(page, "county_idx")
    expect(groups.locator(".group-counts li")).to_have_text(
        ["Aitkin14", "Anoka24", "Becker30", "Beltrami28"]
    )
    expect(groups.get_by_text("Summary statistics")).to_have_count(0)
    groups.get_by_role("button", name="Becker").click()
    alpha = select_variable(page, "alpha")
    expect(coordinate_radio(alpha, "county", "Becker")).to_be_checked()
    forest = alpha.locator(".forest-plot")
    expect(forest.locator(".point")).to_have_count(4)
    expected = forest.evaluate("""el => {
      const report = JSON.parse(document.getElementById("model-data").textContent);
      const { id } = report.nodes.find(node => node.name === "alpha");
      return report.draws[id].posterior.forest.rows;
    }""")
    expect(alpha.get_by_text("Medians and 94% HDI", exact=False)).to_be_visible()
    np.testing.assert_allclose(
        forest.evaluate("el => el.data[1].x"), [row["median"] for row in expected]
    )
    assert forest.evaluate("el => el.data[0].x") == [
        bound for row in expected for bound in (row["lower"], row["upper"], None)
    ]
    source = alpha.get_by_role("combobox", name="Draw source")
    source.select_option(label="Prior draws")
    point = forest.locator(".point").nth(1)
    point.scroll_into_view_if_needed()
    box = point.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    county = coordinate_radio(alpha, "county", "Anoka")
    expect(county).to_be_checked()
    expect(source).to_have_value("0")
    alpha.get_by_role("checkbox", name="Compare prior and posterior").check()
    comparison = alpha.locator(".js-plotly-plot").last
    assert comparison.evaluate("el => el.data.map(trace => trace.name)") == [
        "Prior draws",
        "Posterior draws",
    ]
    view = page.get_by_role("group", name="Model view")
    view.get_by_role("button", name="Before fitting").click()
    expect(county).to_be_checked()
    expect(forest).to_have_count(0)
    view.get_by_role("button", name="After fitting").click()
    expect(county).to_be_checked()
    expect(forest.locator(".point")).to_have_count(4)
    y = select_variable(page, "y_like")
    y.get_by_text("Open relationship plot", exact=True).click()
    plot = y.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    posterior_range = plot.evaluate("el => el.layout.yaxis.range")
    assert -1 < posterior_range[0] < 0 and 1 < posterior_range[1] < 2
    a = plot.evaluate("el => el.data[0].y")
    selector = y.get_by_role("combobox", name="county_idx")
    expect(selector).to_have_value("1")
    selector.select_option(label="Aitkin")
    assert plot.evaluate("el => el.data[0].y") != a
    assert plot.evaluate("el => el.layout.yaxis.range") == posterior_range
    source = y.get_by_role("combobox", name="Function source")
    source.select_option(label="Prior functions")
    prior_range = plot.evaluate("el => el.layout.yaxis.range")
    assert prior_range[0] < -20 and prior_range[1] > 20
    source.select_option(label="Posterior functions")
    assert plot.evaluate("el => el.layout.yaxis.range") == posterior_range
    prediction = y.get_by_role("combobox", name="Predictive outcomes")
    prediction.select_option(label="Posterior predictive")
    expect(y.get_by_role("status")).to_contain_text("Predictive outcomes · 80 of 200 draws")
    assert plot.evaluate("el => el.data.at(-1).error_y.array.length") == 14
    predictive_range = plot.evaluate("el => el.layout.yaxis.range")
    assert -2 < predictive_range[0] < -1 and 2 < predictive_range[1] < 3
    prediction.select_option(label="Hidden")
    assert plot.evaluate("el => el.layout.yaxis.range") == posterior_range
    view = page.get_by_role("group", name="Model view")
    for fitting in ("Before fitting", "After fitting"):
        view.get_by_role("button", name=fitting).click()
        for name in ("sigma_a", "sd_y"):
            inspect_scale(page, name, 1)


def inspect_disasters(page):
    switchpoint = select_variable(page, "switchpoint")
    expect(switchpoint.get_by_text("Probability", exact=True)).to_be_visible()
    distribution = switchpoint.locator("section", has_text="Model distribution")
    expect(distribution.locator("math")).to_contain_text("lower=1851,upper=1961")
    distribution.get_by_text("Plain text", exact=True).click()
    expect(distribution.locator("code")).to_have_text(
        "switchpoint ~ DiscreteUniform(lower=1851, upper=1961)"
    )
    compact = inspect_scale(page, "early_rate", 1).bounding_box()["width"]
    assert compact == 400
    inspect_scale(page, "late_rate", 1)
    measured = select_variable(page, "disasters_observed")
    expect(measured.locator(".summary-stats").get_by_text("109", exact=True)).to_be_visible()
    expect(measured.locator("math mtable")).to_contain_text("early_rate")
    expect(measured.locator("math mtable")).to_contain_text("late_rate")
    expect(measured.get_by_text("Missing observations at 1890, 1934.")).to_be_visible()
    plot = measured.locator(".ordered-observation-plot")
    assert plot.evaluate("el => el.data[0].y.filter(value => value === null).length") == 2
    missing = select_variable(page, "disasters_unobserved")
    expect(missing.locator("#inspector-role")).to_have_text("Free variable")
    assert compact < missing.bounding_box()["width"] < 1280 * 2 / 3
    equation = missing.get_by_role("region", name="Equation")
    assert equation.evaluate("el => el.scrollWidth === el.clientWidth")
    expect(equation.locator(".equation-lines")).to_have_count(0)
    for term in (
        "disasters_unobserved",
        "Poisson",
        "early_rate",
        "late_rate",
        "switchpoint≥row coordinate",
        "[selected rows]",
    ):
        expect(equation.locator("math")).to_contain_text(term)
    expect(equation.locator("math")).to_have_css("font-size", "17.92px")
    assert select_variable(page, "early_rate").bounding_box()["width"] == compact
    combined = select_variable(page, "disasters")
    formula = combined.locator("section", has_text="Formula")
    expect(formula.locator("math")).to_contain_text(
        "restore_row_order(disasters_observed,disasters_unobserved)"
    )
    expect(formula).to_contain_text("Recorded rows come from disasters_observed.")
    expect(formula).to_contain_text("Missing rows come from disasters_unobserved.")
    expect(formula).to_contain_text("The two sources fill their original positions.")


def check_coal_layout(page):
    graph = page.locator("#graph")
    assert graph.evaluate("""element => {
      const cy = element._cyreg.cy;
      return cy.nodes().length === 6 && cy.edges().length === 8 &&
        cy.nodes().every(node => cy.renderer().getLabelText(node) === node.data("label") &&
          parseFloat(node.renderedStyle("font-size")) >= 14);
    }""")
    snapshot = """element => {
      const cy = element._cyreg.cy;
      const node = cy.nodes().filter(node => node.data("label") === "switchpoint")[0];
      return {
        position: node.position(),
        rendered: node.renderedPosition(),
        arrows: node.outgoers("edge").map(edge => ({
          source: edge.sourceEndpoint(), bends: edge.segmentPoints() ?? [],
          target: edge.target().data("label"),
        })),
      };
    }"""
    before = graph.evaluate(snapshot)
    assert all(arrow["bends"] for arrow in before["arrows"])
    assert {arrow["target"] for arrow in before["arrows"]} == {
        "disasters_observed",
        "disasters_unobserved",
    }
    x, y = before["rendered"]["x"], before["rendered"]["y"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 75, y, steps=8)
    page.mouse.up()
    after = graph.evaluate(snapshot)
    assert after["position"]["x"] > before["position"]["x"]
    for original, moved in zip(before["arrows"], after["arrows"], strict=True):
        assert moved["source"] != original["source"]
        assert moved["target"] == original["target"]
        assert not moved["bends"]
    graph.click(position=after["rendered"])
    inspector = page.get_by_role("dialog", name="switchpoint", exact=True)
    expect(inspector).to_be_visible()
    inspector.get_by_role("button", name="Close", exact=True).click()
    page.get_by_role("button", name="Fit graph").click()
    fitted = graph.evaluate(snapshot)
    assert fitted["position"] == after["position"]
    assert fitted["arrows"] == after["arrows"]


def inspect_volatility(page):
    inspect_scale(page, "step_size", 0.1)
    inspect_scale(page, "nu", 10)
    volatility = select_variable(page, "volatility")
    distribution = volatility.locator("section").filter(has_text="Model distribution")
    expect(distribution.locator("math")).to_contain_text("Initial value=Normal(μ=0,σ=100)")
    expect(distribution.locator("math")).to_contain_text("Increment=Normal(μ=0.0,σ=step_size)")
    expect(distribution.locator("math")).to_contain_text("Length=28")
    distribution.get_by_text("Plain text", exact=True).click()
    expect(distribution.locator("code")).to_contain_text(
        "Increment=Normal(mu=0.0, sigma=step_size)"
    )
    distribution.get_by_text("Plain text", exact=True).click()
    volatility.get_by_text("At one coordinate", exact=True).click()
    histogram = volatility.locator(".plot-disclosure .js-plotly-plot").last
    first = histogram.evaluate("el => Array.from(el.data[0].x)")
    volatility.get_by_role("combobox", name="time", exact=True).select_option(label="2008-05-06")
    other = histogram.evaluate("el => Array.from(el.data[0].x)")
    assert len(first) == len(other) == 80
    assert first != other
    paths = volatility.locator(".time-path-plot")
    expect(paths.locator(".scatterlayer")).to_be_visible()
    first_path = paths.evaluate("el => el.data[0].y")
    assert first_path[:2] == [first[0], other[0]]
    exponentiated = select_variable(page, "exp_volatility")
    exp_paths = exponentiated.locator(".time-path-plot")
    expect(exp_paths.locator(".scatterlayer")).to_be_visible()
    np.testing.assert_allclose(exp_paths.evaluate("el => el.data[0].y"), np.exp(first_path))
    returns = select_variable(page, "returns")
    distribution = returns.locator("section").filter(has_text="Model distribution")
    math = distribution.locator("math")
    expect(math).to_contain_text("StudentT")
    expect(math).to_contain_text("σ=abs(exp(−2·volatility))−0.5·sign(exp(−2·volatility))")
    expect(distribution).not_to_contain_text("Unsupported operation")
    distribution.get_by_text("Plain text", exact=True).click()
    expect(distribution.locator("code")).to_contain_text(
        "sigma=abs(exp(-2 * volatility)) ** (-0.5) * sign(exp(-2 * volatility))"
    )
    expect(returns.get_by_role("status")).to_have_text("Observed values")
    assert returns.locator(".time-path-plot").evaluate("el => el.data[0].y.length") == 28
    returns.get_by_text("All values", exact=True).click()
    expect(returns.get_by_text("Observed data", exact=True)).to_be_visible()


def inspect_zero_inflated_poisson(page):
    expect(page.locator("#static-view")).to_be_visible()
    outcome = select_variable(page, "y_obs")
    expect(outcome.get_by_text("al, ap", exact=True)).to_be_visible()
    distribution = outcome.locator("section", has_text="Model distribution")
    expect(distribution.locator("math")).to_contain_text("Structural-zero probability=sigmoid(ap)")
    expect(distribution.locator("math")).to_contain_text("Poisson weight=1−sigmoid(ap)")
    expect(distribution.locator("math")).to_contain_text("Poisson rate=exp(al)")
    expect(distribution).to_contain_text("The Poisson component can also produce 0")
    expect(outcome.locator(".summary-stats dd").first).to_have_text("8")
    plot = outcome.locator(".js-plotly-plot")
    assert plot.evaluate("el => el.data[0].y[el.data[0].x.indexOf(0)]") == 3


def inspect_censored_normal(page):
    expect(page.locator("#static-view")).to_be_visible()
    outcome = select_variable(page, "obs")
    expect(outcome.get_by_text("mu, sigma", exact=True)).to_be_visible()
    distribution = outcome.locator("section", has_text="Model distribution")
    expect(distribution.locator("math")).to_contain_text("Normal(μ=μ,σ=σ)")
    expect(distribution.locator("math")).to_contain_text("Lower bound=−1")
    expect(distribution.locator("math")).to_contain_text("Upper bound=1")
    expect(distribution).to_contain_text("Values at or below the lower bound are recorded")
    expect(distribution).to_contain_text("Values at or above the upper bound are recorded")
    expect(distribution).to_contain_text("Values between the bounds are recorded unchanged")
    for label, count in [("Count", "4"), ("At lower bound", "2"), ("At upper bound", "1")]:
        term = outcome.locator(".summary-stats").get_by_text(label, exact=True)
        expect(term.locator("xpath=following-sibling::dd[1]")).to_have_text(count)


def inspect_forest_counts(page, marginalized):
    counts = select_variable(page, "counts")
    distribution = counts.locator("section", has_text="Model distribution").locator("math")
    expect(distribution).to_contain_text("DirichletMultinomial" if marginalized else "Multinomial")
    expect(distribution).to_contain_text("n=10")
    expect(distribution).to_contain_text("a=frac·conc" if marginalized else "p=p")
    totals = counts.locator("section", has_text="Observed counts by species")
    chart = totals.locator(".category-count-plot")
    expect(chart.locator(".barlayer .point")).to_have_count(3)
    assert chart.evaluate("el => [el.data[0].x, el.data[0].y, el.layout.yaxis.title.text]") == [
        ["pine", "oak", "ebony"],
        [9, 7, 4],
        "Count",
    ]
    totals.get_by_text("Exact values", exact=True).click()
    expect(totals.locator("dt")).to_have_text(["pine", "oak", "ebony"])
    expect(totals.locator("dd")).to_have_text(["9", "7", "4"])
    expected_parents = "conc, frac" if marginalized else "p"
    expect(counts.locator("section", has_text="Depends on").locator("p")).to_have_text(
        expected_parents
    )
    if marginalized:
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Variables", exact=True).click()
        expect(
            page.get_by_role("navigation").get_by_role("button", name="p", exact=True)
        ).to_have_count(0)
        return
    probability = select_variable(page, "p")
    expect(probability.locator("math")).to_contain_text("Dirichlet(a=frac·conc)")
    chart = probability.locator(".probability-plot")
    for draw, expected in enumerate(
        [[[0.6, 0.3, 0.1], [0.15, 0.55, 0.3]], [[0.65, 0.2, 0.15], [0.3, 0.4, 0.3]]], 1
    ):
        coordinate_radio(probability, "Retained draw", f"Draw {draw}").check()
        assert chart.evaluate("el => el.data.map(trace => trace.name)") == ["North", "South"]
        np.testing.assert_array_equal(
            chart.evaluate("el => el.data.map(trace => trace.y)"), expected
        )
    probability.get_by_role("button", name="Exact values").click()
    probability.get_by_role("button", name="South / oak,").click()
    plot = probability.locator(".draw-details .plot")
    assert plot.evaluate("el => Array.from(el.data[0].x)") == [0.55, 0.4]


def inspect_trolley(page):
    outcome = select_variable(page, "resp_obs")
    expect(outcome.locator("math")).to_contain_text("Categorical(p=p)")
    table = outcome.get_by_role("table", name="Category probabilities")
    expect(table.locator("tbody th")).to_have_text(list("1234567"))
    expect(table.locator("tbody td:nth-child(2)")).to_have_text(list("0123456"))
    scenario = coordinate_radio(outcome, "scenario", "Action and intention")
    scenario.check()
    status = outcome.locator("section", has_text="Category probabilities").get_by_role("status")
    expect(status).to_have_text("Posterior draw 1 of 2 retained")
    draw = outcome.get_by_role("spinbutton", name="Retained draw")
    expected_vectors = {}
    for i, cutpoints, predictors in [
        (1, [-2.0, -1.2, -0.4, 0.3, 1.1, 2.4], [0.0, -0.5, -2.0]),
        (2, [-1.8, -0.8, 0.0, 0.6, 1.2, 2.7], [0.0, -0.75, -2.0]),
    ]:
        draw.fill(str(i))
        cumulative = 1 / (1 + np.exp(np.array(predictors)[:, None] - np.array(cutpoints)))
        expected = np.diff(np.column_stack([np.zeros(3), cumulative, np.ones(3)]), axis=1)
        displayed = list(map(float, table.locator("tbody td:last-child").all_text_contents()))
        expected_vectors[i] = expected, displayed
        np.testing.assert_allclose(displayed, expected[1], atol=1e-8)
        assert abs(sum(displayed) - 1) < 5e-8
        assert float(table.locator("tfoot td").inner_text()) == 1
    view = page.get_by_role("group", name="Model view")
    view.get_by_role("button", name="Before fitting").click()
    expect(status).to_have_text("No aligned probability draws in this view.")
    expect(table.get_by_role("columnheader", name="Probability", exact=True)).to_have_count(0)
    view.get_by_role("button", name="After fitting").click()
    expect(scenario).to_be_checked()
    expect(draw).to_have_value("2")

    p = select_variable(page, "p")
    chart = p.locator(".probability-plot")
    expect(chart.locator(".barlayer .point")).to_have_count(21)
    assert chart.evaluate("el => el.data.map(trace => trace.name)") == [
        "Baseline",
        "Action and intention",
        "Action and contact",
    ]
    assert chart.evaluate("el => el.data.map(trace => trace.x)") == [list("1234567")] * 3
    for number, (expected, observed_vector) in expected_vectors.items():
        coordinate_radio(p, "Retained draw", f"Draw {number}").check()
        plotted = chart.evaluate("el => el.data.map(trace => trace.y)")
        np.testing.assert_allclose(plotted, expected)
        np.testing.assert_allclose(plotted[1], observed_vector, atol=1e-8)
    expect(p.locator("math")).to_contain_text("p_cum[:,1:]−p_cum[:,:−1]")
    cumulative = select_variable(page, "p_cum")
    expect(cumulative.locator("math")).to_contain_text("sigmoid(a−dimshuffle(φ")
    expect(cumulative.locator("math")).to_contain_text("alloc(0.0,3,1)")
    expect(cumulative.locator("math")).to_contain_text("alloc(1.0,3,1)")
    for name in ("p", "p_cum"):
        node = select_variable(page, name)
        relationship = node.locator("section", has_text="Relationship")
        for fitting in ("Before fitting", "After fitting"):
            view.get_by_role("button", name=fitting).click()
            expect(relationship).to_contain_text("This calculation works across a category axis.")
            expect(relationship).to_contain_text(
                "In After fitting, open Category probabilities on resp_obs "
                "to see all 7 probabilities for a scenario."
            )
    cutpoints = select_variable(page, "a")
    expect(cutpoints).to_contain_text("The model constrains the values to be increasing.")
    coordinate_radio(cutpoints, "cutpoint", "3").check()
    expect(cutpoints.locator(".draw-details .js-plotly-plot")).to_be_visible()
    view.get_by_role("button", name="Before fitting").click()
    prior = cutpoints.locator("section", has_text="Prior distribution")
    expect(prior).to_contain_text("The 6 values on the cutpoint axis are ordered.")
    expect(prior).to_contain_text(
        "This report has no model density for individual cutpoint values."
    )
    expect(prior.locator(".js-plotly-plot")).to_have_count(0)
    predictor = select_variable(page, "phi")
    for term in ("bA·action", "bI·intention", "bC·contact"):
        expect(predictor.locator("math")).to_contain_text(term)
    relationship = predictor.locator("section", has_text="Relationship")
    expect(relationship).to_contain_text("Select After fitting to see them.")
    expect(relationship.locator(".relationship-fixed dt")).to_have_text("contact")
    expect(relationship.locator(".relationship-fixed dd")).to_have_text("0")
    view.get_by_role("button", name="After fitting").click()
    expect(relationship.get_by_role("status")).to_have_text(
        "Posterior functions · 2 of 2 draws retained"
    )
    plot = relationship.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    intention = relationship.get_by_role("combobox", name="intention")
    for setting, expected in [
        ("0", [[0, -0.75], [0, -0.5]]),
        ("1", [[0.25, -0.5], [-0.25, -0.75]]),
    ]:
        intention.select_option(label=setting)
        assert plot.evaluate("el => el.data.map(trace => Array.from(trace.x))") == [[0, 1], [0, 1]]
        assert plot.evaluate("el => el.data.map(trace => Array.from(trace.y))") == expected


def inspect_measurement_error(page):
    prior = select_variable(page, "mar_est")
    table = prior.get_by_role("table", name="Draw values by region")
    assert list(map(float, table.locator("tbody td").all_inner_texts())) == [5.1, 7.2, 9.3]
    expect(
        prior.get_by_text("Flat is an improper prior. Its density cannot be normalized.")
    ).to_be_visible()
    divorce = select_variable(page, "div_est")
    expect(divorce.locator("math")).to_contain_text("bR·mar_est")
    view = page.get_by_role("group", name="Model view")
    for name, latent, scale, values in [
        ("div_obs", "div_est", "div_sd", ["9.4", "0.7", "9.1"]),
        ("mar_obs", "mar_est", "mar_sd", ["8", "0.45", "7.2"]),
    ]:
        outcome = select_variable(page, name)
        expect(outcome.locator("math")).to_contain_text(f"Normal(μ={latent},σ={scale})")
        panel = outcome.locator("section", has_text="Measurement by region")
        chart = panel.locator(".measurement-plot")
        assert chart.evaluate(
            "el => [el.data[0].y[1], el.data[0].error_y.array[1], el.data[1].y[1]]"
        ) == list(map(float, values))
        region = coordinate_radio(panel, "region", "Central")
        region.check()
        expect(panel.locator("dd")).to_have_text(values)
        expect(panel.get_by_role("status")).to_have_text("Posterior draw 1 of 2 retained")
        view.get_by_role("button", name="Before fitting").click()
        expect(panel.locator("dd")).to_have_text([*values[:2], "—"])
        expect(panel.get_by_role("status")).to_have_text("No aligned latent draws in this view.")
        view.get_by_role("button", name="After fitting").click()
        expect(region).to_be_checked()
        expect(panel.locator("dd")).to_have_text(values)
    panel.get_by_role("spinbutton", name="Retained draw").fill("2")
    expect(panel.locator("dd")).to_have_text(["8", "0.45", "7.5"])


def inspect_cafe_waiting_times(page):
    prior = select_variable(page, "chol_cov")
    expect(prior.locator("math")).to_contain_text("LKJCholeskyCov")
    expect(prior.locator("math")).to_contain_text("HalfCauchy(β=2)")
    chol = select_variable(page, "chol")
    expect(chol.locator("math")).to_contain_text("expand_packed_triangular(2,chol_cov)")
    coefficients = select_variable(page, "ab_cafe")
    expect(coefficients.locator("math")).to_contain_text("MvNormal(μ=ab,cov=chol×transpose(chol))")
    expect(coefficients.locator(".coefficient-panel h4")).to_have_text(
        ["Intercept", "Afternoon slope"]
    )
    plots = coefficients.locator(".coefficient-plot")
    for index, expected in enumerate([[4.5, 8.5], [-1.25, 2.25]]):
        assert plots.nth(index).evaluate("el => [el.layout.yaxis.ticktext, el.data[0].x]") == [
            ["Harbor", "Market"],
            expected,
        ]
    coefficients.get_by_role("button", name="Exact values").click()
    table = coefficients.get_by_role("table", name="Draw values by café and coefficient")
    expect(table.get_by_role("rowheader")).to_have_text(["Harbor", "Market"])
    expect(table.get_by_role("columnheader")).to_have_text(
        ["café / coefficient", "Intercept", "Afternoon slope"]
    )
    assert list(map(float, table.locator("tbody td").all_inner_texts())) == [4.5, -1.25, 8.5, 2.25]
    expect(coefficients.get_by_role("group", name="Retained draw")).to_have_count(0)
    histogram = coefficients.locator(".draw-details .plot")
    for cafe, draws in [
        ("Harbor", [[4.5], [-1.25]]),
        ("Market", [[8.5], [2.25]]),
    ]:
        for label, expected in zip(("Intercept", "Afternoon slope"), draws, strict=True):
            table.get_by_role("button", name=f"{cafe} / {label},").click()
            assert histogram.evaluate("el => Array.from(el.data[0].x)") == expected
            coefficients.get_by_role("button", name="Back to overview").click()

    view = page.get_by_role("group", name="Model view")
    coefficients.get_by_role("button", name="Coefficient plots").click()
    plots.nth(1).evaluate("el => el.scrollIntoView({block: 'center'})")
    box = plots.nth(1).locator(".point").nth(1).bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert histogram.evaluate("el => Array.from(el.data[0].x)") == [2.25]
    index = select_variable(page, "cafe_idx")
    expect(index.get_by_role("button", name="Market")).to_have_attribute("aria-pressed", "true")
    for fitting in ("Before fitting", "After fitting"):
        view.get_by_role("button", name=fitting).click()
        expect(index.locator(".group-counts li")).to_have_text(["Harbor4", "Market4"])
        index.get_by_role("button", name="Market", exact=True).click()
        expect(index.get_by_role("button", name="Market")).to_have_attribute("aria-pressed", "true")
    wait = select_variable(page, "wait")
    wait.get_by_text("Open relationship plot", exact=True).click()
    plot = wait.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    cafe = wait.get_by_role("combobox", name="cafe_idx")
    expect(cafe.locator("option:checked")).to_have_text("Market")
    assert plot.evaluate("el => el.data.map(trace => Array.from(trace.y))") == [[8.5, 10.75]]
    for label, expected in [
        ("Harbor", [[4.5, 3.25]]),
        ("Market", [[8.5, 10.75]]),
    ]:
        cafe.select_option(label=label)
        assert plot.evaluate("el => el.data.map(trace => Array.from(trace.x))") == [[0, 1]]
        assert plot.evaluate("el => el.data.map(trace => Array.from(trace.y))") == expected
    view.get_by_role("button", name="Before fitting").click()
    expect(cafe.locator("option:checked")).to_have_text("Market")
    assert plot.evaluate("el => el.data.map(trace => trace.name)") == ["Observed outcomes"]
    view.get_by_role("button", name="After fitting").click()
    expect(cafe.locator("option:checked")).to_have_text("Market")


def inspect_spatial_tool_counts(page):
    g = select_variable(page, "g")
    expect(g.get_by_text("Dmatsq, etasq, rhosq", exact=True)).to_be_visible()
    expect(g.locator("math")).to_contain_text("exp(neg(rhosq)·Dmatsq)")
    coordinate_radio(g, "society", "Reef").check()
    histogram = g.locator("section", has_text="Posterior draws").locator(".js-plotly-plot")
    expect(histogram).to_be_visible()
    assert histogram.evaluate("el => Array.from(el.data[0].x)") == [0.25, 0.9]

    rate = select_variable(page, "log_rate")
    expect(rate.locator("math")).to_contain_text("g[society_idx]")
    plot = rate.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    society = rate.get_by_role("combobox", name="society_idx")
    for label, logpop, expected in [
        ("Reef", 1.5, [1.875, 2.575]),
        ("Harbor", 2.25, [1.1375, 2.3625]),
        ("Atoll", 3.0, [2.75, 2.25]),
    ]:
        society.select_option(label=label)
        assert plot.evaluate("el => el.data.map(trace => trace.name)") == [
            "Posterior functions",
            "Posterior functions",
        ]
        values = plot.evaluate(
            "(el, x) => el.data.map(trace => trace.y[Array.from(trace.x).indexOf(x)])", logpop
        )
        np.testing.assert_allclose(values, expected)
    counts = select_variable(page, "total_tools")
    expect(counts.locator("math")).to_contain_text("Poisson(μ=exp(log_rate))")
    expect(counts.locator(".summary-stats dd").first).to_have_text("3")


def inspect_marginal_gp(page):
    expect(page.locator("#static-view")).to_be_visible()
    inspect_scale(page, "ell", 1, shape=2)
    outcome = select_variable(page, "y")
    expect(outcome.get_by_text("X, ell, eta, sigma", exact=True)).to_be_visible()
    distribution = outcome.locator("section", has_text="Model distribution")
    expect(distribution).to_contain_text("integrates out the training function")
    expect(distribution.locator("math")).to_contain_text("Matern52(X,ell)")
    distribution.get_by_text("Plain text", exact=True).click()
    expect(distribution.locator("code")).to_contain_text(
        "eta ** 2 * Matern52(X, ell) + (sigma ** 2 + 1e-06) * eye(rows(X))"
    )
    expect(outcome.locator(".summary-stats dd").first).to_have_text("4")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Variables", exact=True).click()
    expect(
        page.get_by_role("navigation").get_by_role("button", name="g", exact=True)
    ).to_have_count(0)


def inspect_black_box_likelihood(page):
    expect(page.locator("#static-view")).to_be_visible()
    likelihood = select_variable(page, "likelihood")
    distribution = likelihood.locator("section", has_text="Model distribution")
    expect(distribution).to_contain_text("CustomDist")
    expect(distribution).to_contain_text(
        "The custom log-likelihood calculation is unavailable in this report."
    )
    expect(likelihood.get_by_text("c, m", exact=True)).to_be_visible()
    expect(likelihood.locator(".summary-stats dd").first).to_have_text("10")
    for name in ("m", "c"):
        prior = select_variable(page, name)
        expect(prior.locator("math")).to_contain_text("Uniform")
        chart = prior.locator(".js-plotly-plot")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data[0].y.every(value => Math.abs(value - 0.05) < 1e-8)")


def inspect_lotka_volterra(page):
    observed = select_variable(page, "Y_obs")
    expect(observed.get_by_text("4 × 2", exact=True)).to_be_visible()
    expect(observed.get_by_text("time, species", exact=True)).to_be_visible()
    expect(observed.locator("math")).to_contain_text("Normal(μ=trajectory,σ=σ)")
    expect(observed.get_by_role("status")).to_have_text("Observed values")
    measured = observed.locator(".time-path-plot")
    assert measured.evaluate("el => el.data.map(trace => trace.y[2])") == [35, 7]
    observed.get_by_text("All values", exact=True).click()
    expect(observed.locator(".summary-stats dd").first).to_have_text("8")
    trajectory = select_variable(page, "trajectory")
    expect(
        trajectory.get_by_text("alpha, beta, delta, gamma, xto, yto", exact=True)
    ).to_be_visible()
    expect(trajectory.locator("math")).to_contain_text("DifferentialEquation([xto,yto],[α,β,γ,δ])")
    expect(trajectory.locator(".summary-stats")).to_have_count(0)
    panel = trajectory.locator("section", has_text="Over time")
    expect(panel.get_by_text("Posterior paths · 2 of 2 draws shown")).to_be_visible()
    plot = panel.locator(".time-path-plot.js-plotly-plot")
    expect(plot).to_be_visible()
    trajectories = {
        "Hare": [[20, 21.720278, 24.353342, 26.474170], [23, 27.925950, 35.553434, 39.143796]],
        "Lynx": [[7, 7.034202, 7.506906, 8.541399], [5, 5.571742, 7.942963, 13.625353]],
    }
    for label, expected in trajectories.items():
        traces = plot.evaluate("(el, name) => el.data.filter(trace => trace.name === name)", label)
        assert [trace["x"] for trace in traces] == [[0, 0.5, 1.25, 2]] * 2
        np.testing.assert_allclose([trace["y"] for trace in traces], expected, rtol=1e-6)

    hare = panel.get_by_role("checkbox", name="Hare")
    lynx = panel.get_by_role("checkbox", name="Lynx")
    expect(hare).to_be_checked()
    expect(lynx).to_be_checked()
    hare.focus()
    hare.press("Space")
    expect(hare).not_to_be_checked()
    np.testing.assert_allclose(
        plot.evaluate("el => el.data.map(trace => trace.y)"), trajectories["Lynx"]
    )
    trajectory.get_by_text("At one coordinate", exact=True).click()
    coordinate_radio(trajectory, "species", "Lynx").check()
    histogram = trajectory.locator(".plot-disclosure .js-plotly-plot").last
    coordinate_radio(trajectory, "time", "1.25").check()
    np.testing.assert_allclose(
        histogram.evaluate("el => el.data[0].x"), [7.506906, 7.942963], rtol=1e-6
    )

    view = page.get_by_role("group", name="Model view")
    view.get_by_role("button", name="Before fitting").click()
    expect(trajectory.locator(".time-path-plot")).to_have_count(0)
    expect(trajectory.locator("math")).to_contain_text("DifferentialEquation")
    view.get_by_role("button", name="After fitting").click()
    expect(hare).not_to_be_checked()
    expect(lynx).to_be_checked()
    assert plot.evaluate("el => el.data.map(trace => trace.name)") == ["Lynx", "Lynx"]

    view.get_by_role("button", name="Before fitting").click()
    for name, center in (("alpha", 0.55), ("gamma", 0.72)):
        inspector = select_variable(page, name)
        prior = inspector.locator("section", has_text="Prior distribution")
        chart = prior.locator(".js-plotly-plot")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.layout.yaxis.title.text") == "Density"
        x, y = chart.evaluate("el => [el.data[0].x, el.data[0].y]")
        np.testing.assert_allclose(x[np.argmax(y)], center, atol=1e-6)
        assert 0 < x[0] < center < x[-1]


def inspect_fractional_years(page):
    level = select_variable(page, "level")
    plot = level.locator(".time-path-plot")
    expect(plot).to_be_visible()
    series = plot.evaluate("el => el.data.map(trace => [trace.name, Array.from(trace.x)])")
    assert {name for name, _ in series} == {"North", "South"}
    assert all(times == [0, 0.125, 0.75] for _, times in series)


def inspect_fitted_regression(page):
    beta = select_variable(page, "beta")
    forest = beta.locator(".forest-plot")
    expect(forest.locator(".point")).to_have_count(2)
    expected = forest.evaluate("""el => {
      const { id } = model.nodes.find(node => node.name === "beta");
      return model.draws[id].posterior.forest.rows;
    }""")
    assert forest.evaluate("el => el.layout.yaxis.ticktext") == ["length", "width"]
    assert forest.evaluate("el => el.data[1].x") == [row["median"] for row in expected]
    assert forest.evaluate("el => el.data[0].x") == [
        bound for row in expected for bound in (row["lower"], row["upper"], None)
    ]
    point = forest.locator(".point").nth(1)
    point.scroll_into_view_if_needed()
    box = point.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    expect(coordinate_radio(beta, "feature", "width")).to_be_checked()
    histogram = beta.locator(".draw-details .plot")
    assert histogram.evaluate("""el => {
      const { id } = model.nodes.find(node => node.name === "beta");
      return el.data[0].x.every((value, i) => value === model.draws[id].posterior.values[1][i]);
    }""")
    page.get_by_role("group", name="Model view").get_by_role(
        "button", name="Before fitting"
    ).click()
    expect(beta.get_by_text("Same marginal for each coordinate.")).to_be_visible()


def inspect_group_only_relationships(page):
    for name in ("probability", "observed"):
        node = select_variable(page, name)
        panel = node.locator("section", has_text="Relationship")
        expect(panel).to_contain_text("uses group membership and has no independent predictor")
        expect(panel).to_contain_text("Open group_index for observations by group.")
        expect(node.locator("math")).to_be_visible()
    index = select_variable(page, "group_index")
    expect(index.locator(".group-counts li")).to_have_text(["North10", "Central10", "South10"])


def test_moved_gallery_offline(tmp_path):
    built = tmp_path / "built"
    command = [
        sys.executable,
        "-I",
        str(ROOT / "examples/gallery/build.py"),
        "--output",
        str(built),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    radon = built / "tutorials" / "radon.html"
    index_file = built / "index.html"
    assert radon.is_file()
    before = {
        file: (file.stat().st_mtime_ns, sha256(file.read_bytes()).digest())
        for file in built.rglob("*")
        if file.is_file() and file != radon and file != index_file
    }
    assert len(before) == 21
    assert all(file.suffix == ".html" for file in before)
    radon.unlink()
    subprocess.run([*command, "radon"], cwd=ROOT, check=True)
    assert radon.is_file()
    assert {
        file: (file.stat().st_mtime_ns, sha256(file.read_bytes()).digest())
        for file in built.rglob("*")
        if file.is_file() and file != radon and file != index_file
    } == before

    gallery = tmp_path / "moved"
    copytree(built, gallery)
    checks = {
        "Linear regression": lambda page: inspect_linear(page, named_predictor=False),
        "Linear regression with a named predictor": lambda page: inspect_linear(
            page, named_predictor=True
        ),
        "Multilevel radon regression": inspect_radon,
        "Coal mine disasters": inspect_disasters,
        "Stochastic volatility": inspect_volatility,
        "Zero-inflated Poisson": inspect_zero_inflated_poisson,
        "Censored Normal": inspect_censored_normal,
        "Forest counts with explicit probabilities": lambda page: inspect_forest_counts(
            page, False
        ),
        "Marginalized forest counts": lambda page: inspect_forest_counts(page, True),
        "Ordinal trolley responses": inspect_trolley,
        "Measurement error in marriage and divorce rates": inspect_measurement_error,
        "Café waiting times": inspect_cafe_waiting_times,
        "Spatial tool counts": inspect_spatial_tool_counts,
        "Marginal Gaussian process regression": inspect_marginal_gp,
        "Black-box likelihood": inspect_black_box_likelihood,
        "Lotka–Volterra predator–prey model": inspect_lotka_volterra,
    }
    features = {
        "Linear regression before fitting": None,
        "Hierarchical logistic regression": inspect_group_only_relationships,
        "Two-feature regression": inspect_fitted_regression,
        "Linear relationships": None,
        "Grouped logistic relationships": None,
        "Fractional years": inspect_fractional_years,
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        requests = []
        errors = []
        page.on("request", lambda request: requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        index = (gallery / "index.html").as_uri()
        page.goto(index)
        assert not page.evaluate("navigator.onLine")
        assert "Prior Glass" in page.title()
        expect(page.get_by_role("heading", level=1)).to_contain_text("Prior Glass")
        expect(page.locator("main > section > h2")).to_have_text(
            ["Tutorial models", "Feature examples"]
        )
        expect(page.locator("article h3 a")).to_have_count(len(checks) + len(features))
        reports = set()
        for title, inspect in (checks | features).items():
            page.get_by_role("link", name=title, exact=True).click()
            reports.add(page.url)
            expect(page.locator("#graph canvas").first).to_be_visible()
            assert "Prior Glass" in page.title()
            group = "tutorials" if title in checks else "features"
            assert page.url.startswith((gallery / group).as_uri() + "/")
            if title in checks:
                crossings, overlaps, obstructed, coincident = graph_geometry(page)
                print(f"{title} has {crossings} crossing edge pairs")
                assert crossings == 0, title
                assert not overlaps, (title, overlaps)
                assert not obstructed, (title, obstructed)
                assert not coincident, (title, coincident)
            if title == "Coal mine disasters":
                check_coal_layout(page)
            if inspect:
                inspect(page)
            page.go_back()
        assert len(reports) == len(checks) + len(features)
        assert set(requests) == reports | {index}
        assert all(url.startswith(gallery.as_uri() + "/") for url in requests)
        standalone = tmp_path / "standalone"
        standalone.mkdir()
        report = standalone / "fractional_years.html"
        copy2(gallery / "features" / report.name, report)
        page.goto(report.as_uri())
        inspect_fractional_years(page)
        assert requests[-1] == report.as_uri()
        assert not errors, errors
        browser.close()
