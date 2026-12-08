"""Run explicitly with Playwright after generating the full gallery."""

from itertools import combinations, pairwise
from pathlib import Path
from shutil import copytree

import numpy as np
from playwright.sync_api import expect, sync_playwright

GALLERY = Path(__file__).resolve().parents[1] / "reports" / "gallery"


def segments_intersect(a, b, c, d):
    def side(start, end, point):
        x, y = start
        return (end[0] - x) * (point[1] - y) - (end[1] - y) * (point[0] - x)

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


def graph_geometry(page):
    edges, nodes = page.locator("#graph").evaluate("""element => {
      const graph = element._cyreg.cy;
      const xy = point => [point.x, point.y];
      return [
        graph.edges().map(edge => {
          const points = [edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []),
                          edge.targetEndpoint()];
          if (edge.controlPoints()?.length || points.some(point => !point)) {
            throw new Error("Expected a visible straight or segmented edge");
          }
          return [edge.source().id(), edge.target().id(), points.map(xy)];
        }),
        graph.nodes().map(node =>
          [node.id(), node.boundingBox({includeLabels: false, includeOverlays: false})]),
      ];
    }""")
    crossings = sum(
        any(segments_intersect(a, b, c, d) for a, b in pairwise(first) for c, d in pairwise(second))
        for (u, v, first), (w, z, second) in combinations(edges, 2)
        if len({u, v, w, z}) == 4
    )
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
    return crossings, overlaps, obstructed


def select_variable(page, name):
    if page.get_by_role("dialog").is_visible():
        page.keyboard.press("Escape")
    page.get_by_role("button", name="Variables", exact=True).click()
    page.get_by_role("searchbox", name="Filter variables").fill(name)
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()
    return page.get_by_role("dialog", name=name, exact=True)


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
    groups = select_variable(page, "county_idx")
    expect(groups.locator(".group-counts li")).to_have_text(
        ["Aitkin14", "Anoka24", "Becker30", "Beltrami28"]
    )
    expect(groups.get_by_text("Summary statistics")).to_have_count(0)
    groups.get_by_role("button", name="Becker").click()
    alpha = select_variable(page, "alpha")
    county = alpha.get_by_role("combobox", name="county", exact=True)
    expect(county).to_have_value("2")
    alpha.get_by_text("Open forest plot").click()
    forest = alpha.locator(".forest-plot")
    expect(forest.locator(".point")).to_have_count(4)
    expected = forest.evaluate("""el => {
      const report = JSON.parse(document.getElementById("model-data").textContent);
      return report.draws[report.nodes.find(node => node.name === "alpha").id].posterior.values;
    }""")
    lower, median, upper = np.quantile(expected, [0.05, 0.5, 0.95], axis=1)
    np.testing.assert_allclose(forest.evaluate("el => el.data[0].x"), median)
    np.testing.assert_allclose(forest.evaluate("el => el.data[0].error_x.array"), upper - median)
    np.testing.assert_allclose(
        forest.evaluate("el => el.data[0].error_x.arrayminus"), median - lower
    )
    point = forest.locator(".point").nth(1)
    point.scroll_into_view_if_needed()
    box = point.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    expect(county).to_have_value("1")
    alpha.get_by_role("checkbox", name="Compare prior and posterior").check()
    comparison = alpha.locator(".js-plotly-plot").last
    assert comparison.evaluate("el => el.data.map(trace => trace.name)") == [
        "Prior draws",
        "Posterior draws",
    ]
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


def inspect_disasters(page):
    switchpoint = select_variable(page, "switchpoint")
    expect(switchpoint.get_by_text("Probability", exact=True)).to_be_visible()
    for name in ("early_rate", "late_rate"):
        select_variable(page, name)
    measured = select_variable(page, "disasters_observed")
    expect(measured.locator(".summary-stats").get_by_text("109", exact=True)).to_be_visible()
    expect(measured.locator("math mtable")).to_contain_text("early_rate")
    expect(measured.locator("math mtable")).to_contain_text("late_rate")
    expect(measured.get_by_text("Missing observations at 1890, 1934.")).to_be_visible()
    plot = measured.locator(".ordered-observation-plot")
    assert plot.evaluate("el => el.data[0].y.filter(value => value === null).length") == 2
    missing = select_variable(page, "disasters_unobserved")
    expect(missing.locator("#inspector-role")).to_have_text("Free variable")
    combined = select_variable(page, "disasters")
    expect(combined.get_by_text("Unsupported operation: AdvancedIncSubtensor.")).to_be_visible()


def inspect_volatility(page):
    for name in ("step_size", "nu"):
        select_variable(page, name)
    volatility = select_variable(page, "volatility")
    histogram = volatility.locator(".js-plotly-plot")
    first = histogram.evaluate("el => Array.from(el.data[0].x)")
    volatility.get_by_role("combobox", name="time", exact=True).select_option(label="2008-05-06")
    other = histogram.evaluate("el => Array.from(el.data[0].x)")
    assert len(first) == len(other) == 80
    assert first != other
    volatility.get_by_text("Open time paths").click()
    paths = volatility.locator(".time-path-plot")
    expect(paths.locator(".scatterlayer")).to_be_visible()
    first_path = paths.evaluate("el => el.data[0].y")
    assert first_path[:2] == [first[0], other[0]]
    exponentiated = select_variable(page, "exp_volatility")
    exponentiated.get_by_text("Open time paths").click()
    exp_paths = exponentiated.locator(".time-path-plot")
    expect(exp_paths.locator(".scatterlayer")).to_be_visible()
    np.testing.assert_allclose(exp_paths.evaluate("el => el.data[0].y"), np.exp(first_path))
    returns = select_variable(page, "returns")
    expect(returns.locator("math")).to_contain_text("StudentT")
    expect(returns.get_by_text("Observed data", exact=True)).to_be_visible()


def test_moved_gallery_offline(tmp_path):
    gallery = tmp_path / "moved"
    copytree(
        GALLERY,
        gallery,
        ignore=lambda _, files: [name for name in files if not name.endswith(".html")],
    )
    checks = {
        "Linear regression": lambda page: inspect_linear(page, named_predictor=False),
        "Linear regression with a named predictor": lambda page: inspect_linear(
            page, named_predictor=True
        ),
        "Multilevel radon regression": inspect_radon,
        "Coal mine disasters": inspect_disasters,
        "Stochastic volatility": inspect_volatility,
    }
    crossing_limits = {"Coal mine disasters": 3}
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
        expect(page.locator("article h2 a")).to_have_count(len(checks))
        expect(page.locator(".failed")).to_have_count(0)
        reports = set()
        for title, inspect in checks.items():
            page.get_by_role("link", name=title, exact=True).click()
            reports.add(page.url)
            expect(page.locator("#graph canvas").first).to_be_visible()
            crossings, overlaps, obstructed = graph_geometry(page)
            print(f"{title} has {crossings} crossing edge pairs")
            assert crossings <= crossing_limits.get(title, 0), title
            assert not overlaps, (title, overlaps)
            if title == "Multilevel radon regression":
                assert not obstructed, obstructed
            inspect(page)
            page.go_back()
        assert set(requests) == reports | {index}
        assert all(url.startswith(gallery.as_uri() + "/") for url in requests)
        assert not errors, errors
        browser.close()
