"""Run explicitly with Playwright and the installed wheel."""

import json
import re
from itertools import pairwise

import arviz as az
import numpy as np
import pymc as pm
import pytest
from playwright.sync_api import expect, sync_playwright
from quickjs import Context

from pymc_visualizer import export_html
from pymc_visualizer._layout import _layout_script


def open_variable(page, name):
    page.get_by_role("button", name="Variables", exact=True).click()
    page.get_by_role("searchbox", name="Filter variables").fill(name)
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()
    return page.get_by_role("dialog", name=name, exact=True)


def assert_graph_fits(graph):
    assert graph.evaluate("""el => {
      const cy = el._cyreg.cy;
      return cy.nodes().every(node => {
        const box = node.renderedBoundingBox({includeLabels: false, includeOverlays: false});
        return box.x1 >= 0 && box.y1 >= 0 && box.x2 <= cy.width() && box.y2 <= cy.height();
      });
    }""")


def test_offline_preview_labels_keep_dimensions_and_distinguish_close_ticks(tmp_path):
    with pm.Model(coords={"county": ["A", "B", "C"], "feature": ["x", "y"]}) as model:
        pm.Normal("coef", mu=[0.0, 2.0], dims=("county", "feature"))
        pm.Normal("concentrated", mu=1000.0, sigma=0.01)
        county = pm.Data("planned_county", [0, 0, 1])
        alpha = pm.Normal("alpha", dims="county")
        pm.Deterministic("planned_mean", alpha[county])

    report = export_html(model, tmp_path / "previews.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            offline=True, locale="en-US", viewport={"width": 1280, "height": 900}
        )
        page.add_init_script("""(() => {
          window.previewLabels = new Set();
          const fillText = CanvasRenderingContext2D.prototype.fillText;
          CanvasRenderingContext2D.prototype.fillText = function (text, ...args) {
            if (this.canvas.classList.contains("graph-previews")) window.previewLabels.add(text);
            return fillText.call(this, text, ...args);
          };
        })();""")
        page.goto(report.as_uri())
        expect(page.locator(".graph-previews")).to_be_visible()
        labels = page.evaluate("Array.from(window.previewLabels)")
        assert "county × 3 · feature × 2" in labels
        assert "feature=x (1 of 2)" in labels
        assert "Rows per group" in labels
        assert "999.9742" in labels
        assert "1,000.026" in labels
        browser.close()


def test_offline_layered_layout(tmp_path):
    with pm.Model() as model:
        root = pm.Normal("root")
        middle = pm.Deterministic("middle", root * 2)
        end = pm.Deterministic("end", middle + root)
        pm.Normal("outcome", mu=end, observed=[0.0, 1.0])
        pm.Normal("disconnected")

    report = export_html(model, tmp_path / "layout.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        graph = page.locator("#graph")
        previews = graph.locator(".graph-previews")
        expect(previews).to_be_visible()
        assert previews.evaluate("""canvas => {
          const ctx = canvas.getContext("2d");
          return ctx.getImageData(0, 0, canvas.width, canvas.height).data.some(
            (value, i) => i % 4 === 3 && value > 0
          );
        }""")
        snapshot = """el => {
          const cy = el._cyreg.cy;
          return {
            positions: Object.fromEntries(cy.nodes().map(n => [n.data("label"), n.position()])),
            edges: cy.edges().map(e => [e.source().data("label"), e.target().data("label"),
                                       e.style("target-arrow-shape")]),
          };
        }"""
        initial = graph.evaluate(snapshot)
        graph.evaluate("el => { el._cyreg.cy.zoom(0.5); }")
        expect(previews).to_be_hidden()
        page.get_by_role("button", name="Fit graph").click()
        expect(previews).to_be_visible()
        assert graph.evaluate(snapshot) == initial
        assert {tuple(edge) for edge in initial["edges"]} == {
            ("root", "middle", "triangle"),
            ("root", "end", "triangle"),
            ("middle", "end", "triangle"),
            ("end", "outcome", "triangle"),
        }
        assert all(
            initial["positions"][a]["y"] < initial["positions"][b]["y"]
            for a, b, _ in initial["edges"]
        )
        page.reload()
        assert graph.evaluate(snapshot) == initial

        edge = """el => {
          const edge = el._cyreg.cy.edges().filter(e =>
            e.source().data("label") === "root" && e.target().data("label") === "end")[0];
          return { source: edge.sourceEndpoint(), target: edge.targetEndpoint(),
                   bends: edge.segmentPoints() ?? [] };
        }"""
        routed = graph.evaluate(edge)
        assert routed["bends"]
        end_position = graph.evaluate(
            """el => el._cyreg.cy.nodes()
               .filter(n => n.data("label") === "end")[0].renderedPosition()"""
        )
        bounds = graph.bounding_box()
        x, y = bounds["x"] + end_position["x"], bounds["y"] + end_position["y"]
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 75, y, steps=8)
        page.mouse.up()
        moved = graph.evaluate(snapshot)
        assert moved["positions"]["end"]["x"] > initial["positions"]["end"]["x"]
        rerouted = graph.evaluate(edge)
        assert rerouted["target"] != routed["target"]
        assert not rerouted["bends"]
        graph.click(position={"x": end_position["x"] + 75, "y": end_position["y"]})
        inspector = page.get_by_role("dialog", name="end", exact=True)
        expect(inspector).to_be_visible()
        inspector.get_by_role("button", name="Close", exact=True).click()
        page.get_by_role("button", name="Zoom in").click()
        page.get_by_role("button", name="Fit graph").click()
        assert graph.evaluate(snapshot) == moved
        assert_graph_fits(graph)
        browser.close()


def test_offline_staggered_layout_matches_exported_geometry(tmp_path):
    with pm.Model() as model:
        z = pm.Normal("z")
        x = pm.Normal("x")
        w = pm.Normal("w")
        first = pm.Deterministic("positive", z + x + w)
        second = pm.Deterministic("signed", z - x - w)
        pm.Deterministic("combined", first - second)
    report = export_html(model, tmp_path / "layout.html")
    repeated = export_html(model, tmp_path / "repeat.html")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        payload = json.loads(page.locator("#model-data").text_content())
        layout = payload["layout"]
        assert len(payload["edges"]) == 8
        assert any(layout["routes"])
        rendered = page.locator("#graph").evaluate("""element => {
          const cy = element._cyreg.cy;
          return {
            positions: Object.fromEntries(cy.nodes().map(node => [node.id(), node.position()])),
            paths: cy.edges().map(edge => [
              edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []), edge.targetEndpoint(),
            ]),
          };
        }""")
        assert rendered["positions"] == layout["positions"]

        context = Context()
        context.eval(_layout_script())
        context.set("payload", json.dumps(payload))
        expected = json.loads(
            context.eval("""
          const {nodes, edges, layout} = JSON.parse(payload);
          const graph = cytoscape({
            headless: true, styleEnabled: true, style: graphStyle,
            layout: {name: "preset", fit: false}, elements: graphElements(nodes, edges),
          });
          const geometry = measureGraph(graph, layout);
          JSON.stringify({paths: geometry.paths, score: graphScore(edges, layout, geometry)});
        """)
        )
        assert expected["score"][:4] == [0, 0, 0, 0]
        for drawn, measured in zip(rendered["paths"], expected["paths"], strict=True):
            for drawn_point, measured_point in zip(drawn, measured, strict=True):
                assert drawn_point == pytest.approx(measured_point, abs=1e-6)

        page.goto(repeated.as_uri())
        assert json.loads(page.locator("#model-data").text_content())["layout"] == layout
        browser.close()


@pytest.mark.parametrize(
    ("chain_length", "width", "height"),
    [
        pytest.param(0, 1280, 900, id="shared_branches"),
        pytest.param(300, 844, 390, id="short_viewport"),
        pytest.param(600, 1280, 900, id="deep_chain"),
    ],
)
def test_offline_layout_recovers_from_unusable_candidates(tmp_path, chain_length, width, height):
    with pm.Model() as model:
        if chain_length:
            chain = [pm.Normal("step_0")]
            for i in range(1, chain_length):
                chain.append(pm.Normal(f"step_{i}", mu=chain[-1]))
            expected_edges = {(a.name, b.name) for a, b in pairwise(chain)}
        else:
            roots = [pm.Normal(f"weight_{i}") for i in range(6)]
            branches = [pm.Normal(name, mu=sum(roots), observed=0) for name in ("left", "right")]
            expected_edges = {(root.name, branch.name) for root in roots for branch in branches}

    filename = f"chain_{chain_length}.html" if chain_length else "shared_branches.html"
    report = export_html(model, tmp_path / filename)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": width, "height": height})
        page.goto(report.as_uri())
        graph = page.locator("#graph")
        assert_graph_fits(graph)
        page.get_by_role("button", name="Zoom in").click()
        page.get_by_role("button", name="Fit graph").click()
        assert_graph_fits(graph)
        edges = graph.evaluate("""element => {
          const cy = element._cyreg.cy;
          return cy.edges().map(edge => {
            const points = [edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []),
                            edge.targetEndpoint()];
            if (points.some(point => !Number.isFinite(point?.x) || !Number.isFinite(point?.y))) {
              throw new Error("Missing edge " + edge.id());
            }
            return [edge.source().data("label"), edge.target().data("label")];
          });
        }""")
        assert len(edges) == len(expected_edges)
        assert {tuple(edge) for edge in edges} == expected_edges
        browser.close()


def test_offline_review_views(tmp_path):
    with pm.Model(coords={"county": ["north", "south"], "feature": ["length", "width"]}) as model:
        county = pm.Data("county_idx", [0, 0, 1])
        alpha = pm.Normal("alpha", dims="county")
        pm.Normal("coefficient", dims="feature")
        pm.Normal("y", mu=alpha[county], observed=[1.0, 2.0, 3.0])
        x = pm.Data("x", [0.0, 1.0, 2.0])
        pm.Binomial("wins", 10, pm.math.sigmoid(x), observed=[5, 7, 9])
        years = np.arange(2000, 2006)
        switch = pm.DiscreteUniform("switch", lower=2000, upper=2005)
        early = pm.Exponential("early", 1)
        late = pm.Exponential("late", 1)
        rate = pm.math.switch(switch >= years, early, late)
        pm.Poisson("survey", rate[years % 2 == 0], observed=[0, 1, 2])

    draws = az.from_dict(
        posterior={"alpha": [[[1.0, 2.0], [1.5, 2.5]]], "coefficient": [[[0, 1], [1, 2]]]},
        coords={"county": ["north", "south"], "feature": ["length", "width"]},
        dims={"alpha": ["county"], "coefficient": ["feature"]},
    )
    report = export_html(model, tmp_path / "review.html", idata=draws, include_observed_points=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        page.goto(report.as_uri())
        inspector = open_variable(page, "county_idx")
        expect(inspector.locator(".group-counts li span")).to_have_text(["2", "1"])
        inspector.get_by_role("button", name="south", exact=True).click()
        page.keyboard.press("Escape")
        inspector = open_variable(page, "alpha")
        expect(inspector.get_by_role("combobox", name="county")).to_have_value("1")
        expect(inspector.locator(".forest-plot .point")).to_have_count(2)
        page.keyboard.press("Escape")

        inspector = open_variable(page, "coefficient")
        expect(inspector.locator(".forest-plot")).to_have_count(0)
        inspector.get_by_text("Open forest plot").click()
        expect(inspector.locator(".forest-plot .point")).to_have_count(2)
        page.keyboard.press("Escape")

        inspector = open_variable(page, "wins")
        inspector.get_by_text("Open relationship plot").click()
        inspector.get_by_role("combobox", name="Observed points").select_option(label="Shown")
        plot = inspector.locator(".relationship-plot")
        expect(plot.locator(".legend")).to_contain_text("Observed proportions")
        assert plot.evaluate("el => el.data.at(-1).y") == [0.5, 0.7, 0.9]
        page.keyboard.press("Escape")

        inspector = open_variable(page, "survey")
        ordered = inspector.locator(".ordered-observation-plot")
        expect(ordered.locator(".scatterlayer")).to_be_visible()
        assert ordered.evaluate("el => el.data[0].x") == [2000, 2002, 2004]
        expect(inspector.get_by_text("Missing observations at")).to_have_count(0)
        assert requests == [report.as_uri()]
        assert not errors, errors
        browser.close()


def test_offline_large_forest_keeps_axis_and_group_in_sync(tmp_path):
    counties = [f"County {index:02}" for index in range(85)]
    with pm.Model(coords={"county": counties}) as model:
        county = pm.Data("county_idx", np.repeat(np.arange(len(counties)), 2))
        floor = pm.Data("floor", np.tile([0, 1], len(counties)))
        alpha = pm.Normal("alpha", dims="county")
        scale = pm.HalfNormal("scale", dims="county")
        pm.Normal("y", mu=alpha[county] + floor, sigma=scale[county], observed=np.ones(170))
    samples = np.stack([np.arange(85), np.arange(85) + 1.0])[None, ...]
    idata = az.from_dict(
        posterior={"alpha": samples, "scale": samples + 1.0},
        coords={"county": counties[::-1]},
        dims={"alpha": ["county"], "scale": ["county"]},
    )
    report = export_html(model, tmp_path / "counties.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.as_uri())
        alpha = open_variable(page, "alpha")
        expect(alpha.get_by_role("combobox", name="county")).to_have_value("84")
        chart = alpha.locator(".forest-plot")
        expect(chart.locator(".ytick").first).to_have_text("County 00")
        assert chart.evaluate("el => el.data[1].marker.color.indexOf('#aa4100')") == 0
        axis_tick = chart.locator(".xtick").first
        tick_before_scroll = axis_tick.bounding_box()
        assert tick_before_scroll is not None
        ticks = chart.locator(".xtick").all_text_contents()

        viewport = alpha.get_by_role("region", name="Forest plot rows")
        viewport.evaluate("el => { el.scrollTop = el.scrollHeight; }")
        expect(chart.locator(".ytick").last).to_have_text("County 84")
        assert chart.locator(".xtick").all_text_contents() == ticks
        assert axis_tick.bounding_box() == tick_before_scroll
        point = chart.locator(".point").last.bounding_box()
        assert point is not None
        page.mouse.click(point["x"] + point["width"] / 2, point["y"] + point["height"] / 2)
        expect(alpha.get_by_role("combobox", name="county")).to_have_value("0")
        page.keyboard.press("Escape")

        scale = open_variable(page, "scale")
        expect(scale.locator(".forest-plot")).to_be_visible()
        expect(scale.get_by_role("combobox", name="county")).to_have_value("0")
        page.keyboard.press("Escape")
        groups = open_variable(page, "county_idx")
        expect(groups.get_by_role("button", name="County 84")).to_have_attribute(
            "aria-pressed", "true"
        )
        page.keyboard.press("Escape")
        likelihood = open_variable(page, "y")
        likelihood.get_by_text("Open relationship plot", exact=True).click()
        expect(likelihood.get_by_role("combobox", name="county_idx")).to_have_value("84")
        assert not errors, errors
        browser.close()


def test_offline_wheel_report(tmp_path, hierarchical_model, probability_name):
    observations = 100_000
    small = export_html(hierarchical_model(), tmp_path / "small.html")
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    model = hierarchical_model(repeats=observations // 5)
    draws = az.from_dict(
        posterior={"offset": [[[1.0, 3.0], [2.0, 4.0]]]},
        coords={"group": list(model.coords["group"])},
        dims={"offset": ["group"]},
    )
    report = export_html(model, isolated / "report.html", idata=draws)
    report_bytes = report.stat().st_size
    # The report embeds summaries rather than serializing 100,000 values.
    assert report_bytes - small.stat().st_size < 4096

    requests = []
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            offline=True, locale="en-US", viewport={"width": 1280, "height": 900}
        )
        page.on("request", lambda request: requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: errors.append(message.text) if message.type == "error" else None,
        )
        page.goto(report.as_uri())
        assert not page.evaluate("navigator.onLine")
        graph = page.locator("#graph")
        expect(graph.locator("canvas").first).to_be_visible()
        duration = page.evaluate("performance.getEntriesByType('navigation')[0].loadEventEnd")
        print(
            f"Offline report with {observations:,} observations: "
            f"{report_bytes:,} bytes, {duration:.0f} ms to load"
        )

        position = graph.evaluate(
            """element => element._cyreg.cy.nodes()
                .filter(node => node.data("label") === "observed")[0].renderedPosition()"""
        )
        graph.click(position=position)
        inspector = page.get_by_role("dialog", name="observed")
        expect(inspector.get_by_role("heading", level=3).first).to_have_text("Observed data")
        expect(inspector.locator(".barlayer .point")).to_have_count(2)
        expect(inspector.locator(".summary-stats dd").first).to_have_text("100,000")
        assert inspector.locator(".plot").evaluate("el => Array.from(el.data[0].y)") == [
            40_000,
            60_000,
        ]
        expect(inspector.locator("math")).to_have_text(f"observed∼Bernoulli(p={probability_name})")
        page.keyboard.press("Escape")
        expect(inspector).to_be_hidden()
        expect(graph).to_be_focused()

        variables = page.get_by_role("button", name="Variables", exact=True)
        variables.focus()
        page.keyboard.press("Enter")
        search = page.get_by_role("searchbox", name="Filter variables")
        expect(search).to_be_focused()
        page.keyboard.type(probability_name)
        results = page.get_by_role("navigation", name="Model variables").get_by_role("button")
        expect(results).to_have_count(1)
        page.keyboard.press("Tab")
        expect(results.first).to_be_focused()
        page.keyboard.press("Enter")
        inspector = page.get_by_role("dialog", name=probability_name)
        expect(inspector.locator("math")).to_have_text(
            f"{probability_name}=sigmoid(offset[group_index])"
        )
        expect(inspector.get_by_role("button", name="Close")).to_be_focused()
        plain = inspector.get_by_text("Plain text", exact=True)
        expect(inspector.locator("code")).to_be_hidden()
        plain.focus()
        page.keyboard.press("Enter")
        expect(inspector.locator("code")).to_have_text(
            f"{probability_name} = sigmoid(offset[group_index])"
        )
        expect(inspector.locator("code")).to_be_visible()
        assert page.locator("img").count() == 0
        page.keyboard.press("Escape")
        expect(inspector).to_be_hidden()
        expect(variables).to_be_focused()

        variables.click()
        search.fill("offset")
        results.get_by_text("offset", exact=True).click()
        inspector = page.get_by_role("dialog", name="offset")
        groups = inspector.get_by_role("combobox", name="group")
        expect(groups.locator("option")).to_have_text(["north", "<south>"])
        groups.select_option(label="<south>")
        expect(inspector.get_by_role("status")).to_have_text("2 of 2 draws shown")
        histogram = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        assert histogram.locator(".plot").evaluate("el => Array.from(el.data[0].x)") == [3, 4]
        assert inspector.locator(".forest-plot").evaluate("el => el.data[1].marker.color") == [
            "#005fcc",
            "#aa4100",
        ]
        page.keyboard.press("Escape")
        inspector = open_variable(page, "regularizer")
        expect(
            inspector.get_by_role("heading", name="Log-probability contribution")
        ).to_be_visible()
        expect(inspector.locator("math msup")).to_have_text("offset2")
        page.keyboard.press("Escape")
        inspector = open_variable(page, "reshaped")
        expect(inspector.get_by_text("Unsupported operation: Reshape.")).to_be_visible()

        assert requests == [report.as_uri()]
        assert not errors, errors
        browser.close()


def test_offline_math_layout_and_fallback(tmp_path):
    long_name = "predictor_" + "abcdefgh" * 25
    with pm.Model() as model:
        x = pm.Data(long_name, [[1.0, 2.0], [3.0, 4.0]])
        alpha = pm.Normal("alpha")
        other_alpha = pm.Normal("α")
        beta = pm.Normal("beta", shape=2)
        linear = pm.Deterministic("mu", alpha + x @ beta)
        pm.Deterministic("fraction", (alpha + other_alpha) ** 2 / (linear + 1))
        pm.Deterministic("typed_sum", linear.sum(axis=0, dtype="int64"))
        pm.Normal("y", mu=linear, sigma=1, observed=[1.0, 2.0])
    report = export_html(model, tmp_path / "math.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 720})
        page.goto(report.as_uri())
        inspector = open_variable(page, "fraction")
        fraction = inspector.locator("math mfrac")
        expect(fraction).to_be_visible()
        expect(fraction.locator("msup > mrow")).to_have_text("(alpha+α)")
        expect(fraction.locator(":scope > mrow")).to_have_text("μ+1")
        page.keyboard.press("Escape")

        inspector = open_variable(page, "typed_sum")
        expect(inspector.locator("math")).to_have_text('typed_sum=sum(μ,axis=(0,),dtype="int64")')
        page.keyboard.press("Escape")
        inspector = open_variable(page, "mu")
        expect(inspector.locator("math")).to_have_text(f"μ=alpha+{long_name}×β")
        expect(
            inspector.get_by_text(
                "This plot needs sampled values for alpha and beta. "
                "Export the report again with samples from the prior or from a fitted model."
            )
        ).to_be_visible()
        viewport = inspector.get_by_role("region", name="Equation")
        assert viewport.evaluate("el => el.scrollWidth > el.clientWidth")
        page.keyboard.press("Escape")
        inspector = open_variable(page, "y")
        expect(inspector.locator("math")).to_have_text("y∼Normal(μ=μ,σ=1)")

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("window.MathMLElement = undefined")
        fallback.goto(report.as_uri())
        inspector = open_variable(fallback, "mu")
        expect(inspector.locator("code")).to_be_visible()
        expect(inspector.locator("code")).to_have_text(f"mu = alpha + {long_name} @ beta")
        browser.close()


def test_offline_random_walk_distribution_before_sampling(tmp_path):
    with pm.Model(coords={"time": range(6)}) as model:
        step_size = pm.Exponential("step_size", 10)
        pm.GaussianRandomWalk(
            "volatility", sigma=step_size, dims="time", init_dist=pm.Normal.dist(0, 100)
        )
        pm.RandomWalk(
            "scaled_walk",
            dims="time",
            init_dist=pm.Normal.dist(0, 1),
            innovation_dist=pm.Exponential.dist(scale=0.25),
        )

    report = export_html(model, tmp_path / "volatility.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "volatility")
        distribution = inspector.locator("section").filter(has_text="Model distribution")
        equation = distribution.locator("math")
        expect(equation).to_be_visible()
        expect(equation).to_have_text(
            "volatility∼RandomWalk(Initial value=Normal(μ=0,σ=100),"
            "Increment=Normal(μ=0.0,σ=step_size),Length=6)"
        )
        distribution.get_by_text("Plain text", exact=True).click()
        plain = distribution.locator("code")
        expect(plain).to_be_visible()
        expect(plain).to_have_text(
            "volatility ~ RandomWalk(Initial value=Normal(mu=0, sigma=100), "
            "Increment=Normal(mu=0.0, sigma=step_size), Length=6)"
        )
        page.keyboard.press("Escape")

        inspector = open_variable(page, "scaled_walk")
        distribution = inspector.locator("section").filter(has_text="Model distribution")
        expect(distribution.locator("math")).to_contain_text("Increment=Exponential(scale=0.25)")
        distribution.get_by_text("Plain text", exact=True).click()
        expect(distribution.locator("code")).to_contain_text("Increment=Exponential(scale=0.25)")
        browser.close()


def test_offline_relationship_plots(tmp_path):
    with pm.Model(coords={"group": ["north", "south"]}) as grouped:
        x = pm.Data("x", [-2.0, 0.0, 2.0])
        group = pm.Data("group_index", [0, 1, 1])
        intercept = pm.Normal("intercept", dims="group")
        slope = pm.Normal("slope")
        p = pm.Deterministic("probability", pm.math.sigmoid(intercept[group] + slope * x))
        pm.Bernoulli("observed", p=p, observed=[0, 0, 1])
    draws = az.from_dict(
        posterior={"intercept": [[[0.0, 1.0]]], "slope": [[1.0]]},
        prior={"intercept": [[[2.0, -1.0]]], "slope": [[-2.0]]},
        posterior_predictive={"observed": [[[0, 0, 1]]]},
        constant_data={"x": [-2.0, 0.0, 2.0], "group_index": [0, 1, 1]},
        coords={"group": ["north", "south"]},
        dims={"intercept": ["group"]},
    )
    lines = export_html(grouped, tmp_path / "curves.html", idata=draws, include_predictive=True)
    with pm.Model(coords={"feature": ["length", "width"]}) as matrix:
        x = pm.Data("features", [[1.0, 2.0], [5.0, 6.0]], dims=(None, "feature"))
        beta = pm.Normal("beta", dims="feature")
        alpha = pm.Normal("alpha")
        pm.Deterministic("mu", alpha + x @ beta)
    draws = az.from_dict(
        posterior={"beta": [[[1.0, 2.0], [3.0, 4.0]]], "alpha": [[1.0, 2.0]]},
        coords={"feature": ["length", "width"]},
        dims={"beta": ["feature"]},
    )
    surface = export_html(matrix, tmp_path / "surfaces.html", idata=draws)
    assert surface.stat().st_size > lines.stat().st_size

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ]
        )
        requests = []
        errors = []
        for report, target in ((lines, "probability"), (surface, "mu")):
            requests.clear()
            errors.clear()
            page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
            page.on("request", lambda request: requests.append(request.url))
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda msg: errors.append(msg.text) if msg.type == "error" else None,
            )
            page.goto(report.as_uri())
            duration = page.evaluate("performance.getEntriesByType('navigation')[0].loadEventEnd")
            print(f"{report.name}: {report.stat().st_size:,} bytes, {duration:.0f} ms to load")
            inspector = open_variable(page, target)
            inspector.get_by_text("Open relationship plot", exact=True).click()
            plot = inspector.locator(".relationship-plot")
            expect(plot).to_have_class(re.compile("js-plotly-plot"))
            if report == lines:
                status = inspector.get_by_role("status").filter(has_text="functions")
                expect(status).to_have_text("Posterior functions · 1 of 1 draws retained")
                first = plot.evaluate("el => el.data[0].y[40]")
                inspector.get_by_role("combobox", name="group_index").select_option(label="south")
                assert first == 0.5
                assert plot.evaluate("el => el.data[0].y[40]") > first
                inspector.get_by_role("combobox", name="Outcome scale").select_option(
                    label="Shared across layers"
                )
                ranges = plot.evaluate("el => [el.layout.xaxis.range, el.layout.yaxis.range]")
                inspector.get_by_role("combobox", name="Function source").select_option(
                    label="Prior functions"
                )
                expect(status).to_have_text("Prior functions · 1 of 1 draws retained")
                assert (
                    plot.evaluate("el => [el.layout.xaxis.range, el.layout.yaxis.range]") == ranges
                )
                expand = inspector.get_by_role("button", name="Expand plot")
                original_width = inspector.bounding_box()["width"]
                expand.click()
                expect(inspector.get_by_role("button", name="Shrink plot")).to_have_attribute(
                    "aria-expanded", "true"
                )
                assert inspector.bounding_box()["width"] > original_width
                page.keyboard.press("Escape")
                outcomes = open_variable(page, "observed")
                outcomes.get_by_text("Open relationship plot", exact=True).click()
                expect(outcomes.get_by_role("combobox", name="group_index")).to_have_value("1")
                outcomes.get_by_role("combobox", name="Predictive outcomes").select_option(
                    label="Posterior predictive"
                )
                expect(outcomes.get_by_role("status")).to_contain_text(
                    "Predictive outcomes · 1 of 1 draws"
                )
                assert outcomes.locator(".relationship-plot").evaluate(
                    "el => el.data.at(-1).y"
                ) == [0, 1]
            else:
                expect(plot.locator("canvas").first).to_be_visible()
                assert plot.evaluate("el => el.data[0].z[0][0]") == 6
                inspector.get_by_role("combobox", name="Surface draw").select_option(label="2")
                assert plot.evaluate("el => el.data[0].z[0][0]") == 13
                inspector.get_by_role("combobox", name="View").select_option(label="2D slice")
                inspector.get_by_role("combobox", name="width").select_option(label="2")
                assert plot.evaluate("el => el.data.map(trace => trace.y[0])") == [6, 13]
            assert requests == [report.as_uri()]
            assert not errors, errors
            page.close()

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("""
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...args) {
              return type.includes("webgl") ? null : original.call(this, type, ...args);
            };
        """)
        fallback.goto(surface.as_uri())
        inspector = open_variable(fallback, "mu")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        expect(inspector.get_by_text("Surface unavailable. Showing a 2D slice.")).to_be_visible()
        inspector.get_by_role("combobox", name="width").select_option(label="2")
        assert inspector.locator(".relationship-plot").evaluate(
            "el => el.data.map(trace => trace.y[0])"
        ) == [6, 13]
        browser.close()


def test_offline_predictive_only_surface_preserves_outcome_axis(tmp_path):
    with pm.Model() as model:
        length = pm.Data("length", [0.0, 1.0, 2.0])
        width = pm.Data("width", [0.0, 0.3, 3.0])
        b = pm.Normal("b")
        pm.Normal("y", mu=length + b * width, observed=[0.0, 1.0, 2.0])
    draws = az.from_dict(
        posterior_predictive={"y": [[[1.0, 2.0, 3.0], [3.0, 5.0, 4.0]]]},
        constant_data={"length": [0.0, 1.0, 2.0], "width": [0.0, 0.3, 3.0]},
    )
    report = export_html(model, tmp_path / "predictive.html", idata=draws, include_predictive=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "y")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        expect(
            inspector.get_by_role("combobox", name="View").locator("option:checked")
        ).to_have_text("3D")
        inspector.get_by_role("combobox", name="Predictive outcomes").select_option(
            label="Posterior predictive"
        )
        plot = inspector.locator(".relationship-plot")
        expect(plot.locator("canvas").first).to_be_visible()
        assert plot.evaluate("el => el._fullData[0].type") == "scatter3d"
        assert plot.evaluate("el => Array.from(el._fullData[0].z)") == [2.0, 3.5, 3.5]

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("""
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...args) {
              return type.includes("webgl") ? null : original.call(this, type, ...args);
            };
        """)
        fallback.goto(report.as_uri())
        inspector = open_variable(fallback, "y")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        inspector.get_by_role("combobox", name="Predictive outcomes").select_option(
            label="Posterior predictive"
        )
        inspector.get_by_role("combobox", name="width").select_option(label="0.3")
        assert inspector.locator(".relationship-plot").evaluate(
            "el => Array.from(el._fullData[0].y)"
        ) == [3.5]
        browser.close()
